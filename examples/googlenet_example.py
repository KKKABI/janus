import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision
import numpy as np
import time
import pynvml
import threading
from Opara import GraphCapturer

class GPUMonitor:
    def __init__(self, gpu_index=0, interval=0.001): 
        """GPU利用率监控器
        
        Args:
            gpu_index: 监控的GPU索引
            interval: 采样间隔（秒）
        """
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self.interval = interval
        self.samples = []
        self.monitoring = False
        
    def start(self):
        """开始监控GPU利用率"""
        if self.monitoring:
            return
            
        self.monitoring = True
        self.samples = []
        self.thread = threading.Thread(target=self._monitor_loop)
        self.thread.daemon = True
        self.thread.start()
    
    def _monitor_loop(self):
        """监控循环（内部方法）"""
        while self.monitoring:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
                self.samples.append(util.gpu)
            except Exception:
                pass
            time.sleep(self.interval)
            
    def stop(self):
        """停止监控"""
        self.monitoring = False
        if self.thread.is_alive():
            self.thread.join()
            
    @property
    def avg_utilization(self):
        """计算平均利用率"""
        if not self.samples:
            return 0.0
        return np.mean(self.samples)
        
    @property
    def max_utilization(self):
        """计算最大利用率"""
        if not self.samples:
            return 0.0
        return np.max(self.samples)
        
    @property
    def min_utilization(self):
        """计算最小利用率"""
        if not self.samples:
            return 0.0
        return np.min(self.samples)
        
    def __enter__(self):
        self.start()
        return self
        
    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

def run_torch_model(model, inputs, iterations, warm_ups):
    print("\n🔥 Running Native PyTorch benchmark...")
    
    gpu_monitor = GPUMonitor()
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]    
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    
    # Warmup steps
    with torch.no_grad():
        for _ in range(warm_ups):
            model(*inputs)  # don't record time
            
        gpu_monitor.start()
        for i in range(iterations):
            flush_cache()
            torch.cuda._sleep(1_000_000)
            start_events[i].record()
            y = model(*inputs)
            end_events[i].record()
            
        torch.cuda.synchronize()
        gpu_monitor.stop()
        
        times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
        std = np.std(times)
        avg_time = np.mean(times)
        
        output_str = (
            'Time of native PyTorch:', 
            f'{avg_time:.3f} ± {std:.3f} ms', 
            f'Util: {gpu_monitor.avg_utilization:.1f}%'
        )
        print('{:<25} {:<20} {:<15}'.format(*output_str))
    
    return y

def run_sequence_graph(symbolic_traced, inputs, iterations, warm_ups, start_index, end_index):
    print("\n🔥 Running Sequential CUDA Graph benchmark...")
    
    gpu_monitor = GPUMonitor()
    
    with torch.no_grad():
        for i in range(warm_ups):
            symbolic_traced(*inputs)

        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            out_torch_graph_without_stream = symbolic_traced(*inputs)

        time_list = []
        torch.cuda.synchronize()
        
        gpu_monitor.start()
        for i in range(iterations):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            g1.replay()
            end.record()
            end.synchronize()
            time_list.append(start.elapsed_time(end))
        
        gpu_monitor.stop()
        
        time_list = time_list[start_index: end_index]
        average_time = np.mean(time_list) if time_list else 0
        std = np.std(time_list) if time_list else 0
        
        output_str = (
            'Time of sequential CUDA Graph:', 
            f'{average_time:.3f} ± {std:.3f} ms', 
            f'Util: {gpu_monitor.avg_utilization:.1f}%'
        )
        print('{:<25} {:<20} {:<15}'.format(*output_str))
        
        return out_torch_graph_without_stream

def run_parallel_graph(Opara, inputs, iterations, warm_ups, start_index, end_index):
    print("\n🔥 Running Opara benchmark...")
    
    gpu_monitor = GPUMonitor()
    time_list = []
    
    # Warmup steps
    with torch.no_grad():
        for i in range(warm_ups):
            Opara(*inputs)
    
    gpu_monitor.start()
    for i in range(iterations):
        flush_cache()
        torch.cuda._sleep(1_000_000)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = Opara(*inputs)
        end.record()
        end.synchronize()
        time_list.append(start.elapsed_time(end))
    
    gpu_monitor.stop()
    
    time_list = time_list[start_index: end_index]
    average_time = np.mean(time_list) if time_list else 0
    std = np.std(time_list) if time_list else 0
    
    output_str = (
        'Time of Opara:', 
        f'{average_time:.3f} ± {std:.3f} ms', 
        f'Util: {gpu_monitor.avg_utilization:.1f}%'
    )
    print('{:<25} {:<20} {:<15}'.format(*output_str))
    
    return output

cache = torch.empty(int(4 * (1024 ** 2)), dtype=torch.int8, device='cuda')
def flush_cache():
    cache.zero_()

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
DEVICE = os.environ.get("CUDA_VISIBLE_DEVICES")

if __name__ == '__main__':
    # Print GPU information for reference
    pynvml.nvmlInit()
    device_count = pynvml.nvmlDeviceGetCount()
    for i in range(device_count):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        name = pynvml.nvmlDeviceGetName(handle)
        print(f"📊 GPU {i}: {name.decode('utf-8')}")
    pynvml.nvmlShutdown()
    
    warm_ups = 10
    iterations = 300
    x = torch.randint(low=0, high=256, size=(1, 3, 224, 224), dtype=torch.float32).to(device="cuda:0")
    model = torchvision.models.googlenet().eval()

    inputs = (x,)
    model = model.to(device="cuda:0").eval()
    
    # Run benchmarks
    y = run_torch_model(model, inputs, iterations, warm_ups)
    seq_output = run_sequence_graph(model, inputs, iterations, warm_ups, 0, 300)
    
    # Prepare Opara
    Opara_wrapper = GraphCapturer.capturer(inputs, model)
    
    # Run Opara benchmark
    opara_output = run_parallel_graph(Opara_wrapper, inputs, iterations, warm_ups, 0, 300)
    
    # Verify results
    res = opara_output[0]
    if res.dtype == torch.float16:
        res = res.float()
    
    print("\n🔍 Verification Results:")
    print("PyTorch vs Sequential Graph:", torch.allclose(y, seq_output, rtol=1e-05, atol=1e-05, equal_nan=False))
    print("PyTorch vs Opara:", torch.allclose(y, res, rtol=1e-05, atol=1e-05, equal_nan=False))

  
    
    # Detailed difference analysis
    if not torch.allclose(y, res, rtol=1e-05, atol=1e-05, equal_nan=False):
        diff = torch.abs(y - res)
        max_diff = torch.max(diff)
        mean_diff = torch.mean(diff)
        print(f"Absolute difference: max={max_diff.item():.6f}, mean={mean_diff.item():.6f}")