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


def profile_parallel(symbolic_traced, inputs, path):

    interpreter = Executor(symbolic_traced)
    
    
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

    
