import torch
from torch.fx import symbolic_trace
import torch.profiler
from torch.fx import Interpreter
import torch._dynamo.eval_frame
import os

class Executor(Interpreter):
    def run_node(self, n):       
        for event in n.event_to_wait:
            # print(n.name, n.stream)
            n.stream.wait_event(event)
       
        torch.cuda.set_stream(stream=n.stream)

        args, kwargs = self.fetch_args_kwargs_from_env(n)
        assert isinstance(args, tuple)
        assert isinstance(kwargs, dict)
        
        self.env[n] = getattr(self, n.op)(n.target, args, kwargs)
        
        n.event.record(n.stream)

       
        return self.env[n]
        
    def run(self, *args):
       
        self.env = {}
        self.args_iter = iter(args)      
        for node in self.module.graph.nodes:        
            
            self.env[node] = self.run_node(node)
            # print(node.event_to_wait)

            if node.op == 'output':
                output_val = self.env[node]
                return output_val
    

def profile_serial(symbolic_traced, inputs, path):

    interpreter = Interpreter(symbolic_traced)
    
    
    def trace_handler(p):
        p.export_chrome_trace(path)
    
    
    with torch.profiler.profile(
        on_trace_ready=trace_handler,
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        with_stack=True,
        # with_flops=True
    ) as p:
        for i in range(1):
            out_torch = interpreter.run(*inputs)
            # out_torch = model(*inputs)
            p.step()
    return 


def profile_parallel_cudagraph(symbolic_traced, inputs, path , all_streams , copy_outputs: bool = False):

    interpreter = Executor(symbolic_traced)
    assert isinstance(inputs, (list, tuple)), f"inputs is of type {type(inputs)} instead of list"
    static_inputs = [torch.zeros_like(x, device='cuda') for x in inputs]
    all_events = [torch.cuda.Event() for _ in range(len(all_streams))]
    first_stream = all_streams[0]
    first_event = all_events[0]

    with torch.no_grad():
        for i in range(3):
            interpreter.run(*inputs)
    with torch.no_grad():
        # capture
        g = torch.cuda.CUDAGraph()

        with torch.cuda.graph(g, stream=first_stream):
            first_event.record(first_stream)

            for i, stream in enumerate(all_streams):
                if i > 0:
                    stream.wait_event(first_event)
            
            static_outputs = interpreter.run(*static_inputs)
            
            torch.cuda.set_stream(first_stream)
            for i, event in enumerate(all_events):
                if i > 0:
                    event.record(all_streams[i])
            for i, event in enumerate(all_events):
                if i > 0:
                    first_stream.wait_event(event)

        torch.cuda.synchronize()

        if not isinstance(static_outputs, (list, tuple)):
            static_outputs = (static_outputs,)

    def run(*new_inputs):
        assert isinstance(new_inputs, (list, tuple)), f"inputs is of type {type(new_inputs)} instead of list"
        assert len(static_inputs) == len(new_inputs), f"{len(static_inputs)} == {len(new_inputs)}"
        for dst, src in zip(static_inputs, new_inputs):
            dst.copy_(src)  # cuda graph can only read data from the same address
        with torch.no_grad():
            g.replay()
        for stream in all_streams:
            stream.synchronize()
        torch.cuda.synchronize() 
        if copy_outputs:
            return [x.clone() for x in static_outputs]
        else:
            return static_outputs
    
    
    def trace_handler(p):
        p.export_chrome_trace(path)

    # output = run(*inputs)
    # print(output)
    
    
    with torch.profiler.profile(
        on_trace_ready=trace_handler,       
        activities=[
            # torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        with_stack=False,
        # schedule=torch.profiler.schedule(
        #     wait=1,
        #     warmup=1,
        #     active=2  # 增加active步骤确保捕获
        # )
        # with_flops=True
    ) as p:
        for i in range(1):
            output = run(*inputs)
            
            p.step()
           
    return 

    
