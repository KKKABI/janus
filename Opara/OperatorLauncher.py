from functools import reduce
from operator import mul
from torch.cuda.streams import Stream, Event
from Opara import ModelProfiler
import sys
from collections import deque
from Opara.Scheduler import Scheduler, OperatorTask, KernelProfile, ResourceModel, VirtualSM
import os
path = os.path.abspath(os.path.dirname(__file__))
output_file_path = path + '/profile_result/output.txt'
output_file = open(output_file_path, "w")

def pop_lowPriorty_from_queue(queue ):
    lowpriority = []
    for node in list(queue):
        if len(node.info) > 0:
            if len(node.info) > 1:
                for i in range(len(node.info)):
                    if i == 0:
                        continue
                    node.info[0]["dur"] += node.info[i]["dur"]
                    node.info[0]["args"]["warps per SM"] += node.info[i]["args"]["warps per SM"]
                node.info[0]["args"]["warps per SM"] = node.info[0]["args"]["warps per SM"]/len(node.info)
            
            # if node.info[0]["dur"] < 20 and node.info[0]["args"]["warps per SM"] < 50:
            if node.info[0]["dur"] < 20 and node.info[0]["args"]["warps per SM"] < 100:
                node.is_lowpriority = True
                queue.remove(node)
                lowpriority.append(node)
    return lowpriority





def launch(nodes , in_degree, sharedMemPerMultiprocessor, regsPerMultiprocessor, maxThreadsPerMultiprocessor, numSms , all_streams ,max_width):

    sm_specs = {
        'shared_mem_total': sharedMemPerMultiprocessor,
        'register_total': regsPerMultiprocessor,
        'warp_total': maxThreadsPerMultiprocessor//32
    }
    resource_model = ResourceModel(sm_count=numSms, sm_specs=sm_specs)
    scheduler = Scheduler(resource_model)
    current_time = 0.0

    
    # 从 FX node 构建 KernelProfile 列表
    def kernel_profiles_from_node(node):
        return [
            KernelProfile(
                name=info["name"],
                duration=info["dur"] / 1000.0,
                shared_mem=info["args"].get("shared memory", 0),
                registers=info["args"].get("registers per thread", 0) * 
                          info["args"]["block"][0] * info["args"]["block"][1] * info["args"]["block"][2],
                warps=(info["args"]["block"][0] * info["args"]["block"][1] * info["args"]["block"][2] + 32 - 1) // 32,
                blocks=info["args"]["grid"][0] * info["args"]["grid"][1] * info["args"]["grid"][2]
            )
            for info in node.info
        ]
           # 初始化队列
    queue = deque()
    prestage_ops = []
    result = []
    # 当前轮 ready 节点（每轮使用新的容器记录 ready 节点）
    
    def enqueue_ready_nodes(queue):
        ready_ops = []             
        for node in queue:            
            kernels = kernel_profiles_from_node(node)            
            ready_ops.append(OperatorTask(node.name, kernels))
        return ready_ops

    for node ,deg in  in_degree.items():
        if deg == 0:
            queue.append(node)

    while queue:
        lowpriority_ops = pop_lowPriorty_from_queue(queue)
        ready_ops = enqueue_ready_nodes(queue)        
        scheduled_ops = scheduler.schedule(ready_ops, current_time)

        allocate_streams = []
        # for i , op in enumerate(scheduled_ops):
        #     result.append(op.name)
        #     node = nodes[op.name]
        #     stream = all_streams[i]
        #     node.stream = stream
        #     # print(node.stream)
        for op in scheduled_ops: 
            node = nodes[op.name]            
            for input_node in node.all_input_nodes:
                if input_node.name in prestage_ops and input_node.node_to_bool is False:
                    result.append(op.name)
                    node.stream = input_node.stream
                    allocate_streams.append(node.stream)
                    input_node.node_to_bool = True
                    break
            for pre_op in prestage_ops:
                pre_node = nodes[pre_op]
                if node.stream != pre_node.stream:
                    node.event_to_wait.append(pre_node.event)
        for op in scheduled_ops:
            node = nodes[op.name]
            if node.stream is None:
                for i in range(max_width):
                    if all_streams[i] not in allocate_streams:
                        result.append(op.name)
                        node.stream = all_streams[i]
                        allocate_streams.append(node.stream)
                        break
            # print(node.stream)
            for pre_op in prestage_ops:
                pre_node = nodes[pre_op]
                if node.stream != pre_node.stream:
                    node.event_to_wait.append(pre_node.event)
        prestage_ops.clear()
        for op in scheduled_ops:
            prestage_ops.append(op.name)

        for node in lowpriority_ops:
            result.append(node.name)
            for input_node in node.all_input_nodes:
                if input_node.node_to_bool is False and input_node.is_lowpriority is True:
                    node.stream = input_node.stream
                    # print(node.stream)
                    input_node.node_to_bool = True
                    break
            if node.stream is None:
                node.stream = Stream()
                # print(node.stream)
                all_streams.append(node.stream)
        
        new_queue = deque()
        scheduled_node_names = []
        for op in scheduled_ops:
            scheduled_node_names.append(op.name)
        for node in lowpriority_ops:
            scheduled_node_names.append(node.name)
        
        for node in queue:
            if node.name not in scheduled_node_names:
                new_queue.append(node)
        queue = new_queue 
        # current_time = resource_model.run_until_next_launchable()      
        # 更新下一阶段
  
        for name  in scheduled_node_names:
            for user in nodes[name].users:
                in_degree[user] -= 1
                if in_degree[user] == 0:
                    queue.append(user)
    return result
    
    


       
   
import json
import os

def get_resource_from_json(path):
    with open(path) as f:
        data = json.load(f)

    step_num = 0
    for event in data["traceEvents"]:
        if "torch/fx/interpreter.py(97): run" in event["name"] and "run_node" not in event["name"]:
            step_num += 1
    # print("step_num", step_num)
    # 获取run_node事件、kernel_launch事件、kernel事件
    run_node_events = []
    kernel_launch_events = []
    kernel_events = []
    for event in data["traceEvents"]:
        if "run_node" in event["name"]:
            run_node_events.append(event)

        if event["name"] == "cudaLaunchKernel":
            kernel_launch_events.append(event)

        if event.get("cat", "None") == "kernel":
            kernel_events.append(event)


    # 计算获取一个step中的run_node事件、kernel_launch事件、kernel事件
    one_step_range_of_node = len(run_node_events) // step_num
    one_step_range_of_kernel_launch = len(kernel_launch_events) // step_num
    one_step_range_of_kernel = len(kernel_events) // step_num
    start = step_num - 1
    end = step_num
    run_node_events = run_node_events[start*one_step_range_of_node:end*one_step_range_of_node]
    kernel_launch_events = kernel_launch_events[start*one_step_range_of_kernel_launch:end*one_step_range_of_kernel_launch]
    kernel_events = kernel_events[start*one_step_range_of_kernel:end*one_step_range_of_kernel]


    # 根据时间轴范围获取由node事件触发的kernel_launch事件
    node2kernels = []
    kernel_num = 0
    for i, node_event in enumerate(run_node_events):
        node2kernels.append([])
        for j, kernel_launch_event in enumerate(kernel_launch_events):
            if node_event["ts"] <= kernel_launch_event["ts"] and node_event["ts"] + node_event["dur"] >= kernel_launch_event["ts"]:
                node2kernels[i].append(kernel_events[j])
                kernel_num += 1

    sharedMemPerMultiprocessor = data['deviceProperties'][0]['sharedMemPerMultiprocessor']
    regsPerMultiprocessor = data['deviceProperties'][0]['regsPerMultiprocessor']
    maxThreadsPerMultiprocessor = data['deviceProperties'][0]['maxThreadsPerMultiprocessor']
    numSms = data['deviceProperties'][0]["numSms"]


    return node2kernels, sharedMemPerMultiprocessor, regsPerMultiprocessor, maxThreadsPerMultiprocessor , numSms



         
# def get_topo(fx_nodes):
#     nodes = {node.name: node for node in fx_nodes}
#     in_degree = {node.name: 0 for node in nodes.values()}
#     for node in nodes.values():
#         for input_node in node.all_input_nodes:
#             in_degree[node.name] += 1
#     visited = set()
#     return in_degree, nodes

def get_topo(fx_nodes):
    nodes = {node.name: node for node in fx_nodes}
    in_degree = {node: 0 for node in fx_nodes }
    for node in fx_nodes:
        for input_node in node.all_input_nodes:
           in_degree[node] += 1
    return nodes , in_degree

def recompile(model_class_name, graph_module, inputs, all_streams, max_width):
    
    path = os.path.abspath(os.path.dirname(__file__))
    # model_class_name = graph_module.__class__.__name__
    for i in inputs:
        model_class_name += "_" + str(i.shape)
    path += "/profile_result/" + model_class_name + ".pt.trace.json"

    if os.path.exists(path) is False:
        ModelProfiler.profile_serial(graph_module, inputs, path)
    node2kernels, sharedMemPerMultiprocessor, regsPerMultiprocessor, maxThreadsPerMultiprocessor , numSms = get_resource_from_json(path)

    for i, node in enumerate(graph_module.graph.nodes):
        if not hasattr(node, 'info'):
            setattr(node, 'info', node2kernels[i])
       

    torch_nodes , in_degree = get_topo(graph_module.graph.nodes)

    result = launch(torch_nodes , in_degree, sharedMemPerMultiprocessor, regsPerMultiprocessor, maxThreadsPerMultiprocessor, numSms , all_streams, max_width)
    
    # for stream in all_streams:
    #     print(stream)
        
    size = len(result)
    for i in range(size - 1):
        torch_nodes[result[i]].append(torch_nodes[result[i+1]])
    
    graph_module.graph.lint()
    graph_module.recompile()

    # with open('output.txt', 'w') as f:
    #     sys.stdout = f
    #     for node in graph_module.graph.nodes:
    #         if node.info:  
    #             names = [kernel["name"] for kernel in node.info]
    #             print(';'.join(names))
    #             # print(node.endtime)  
    #     sys.stdout = sys.__stdout__
    

    # path = os.path.abspath(os.path.dirname(__file__))    
    
    # path += "/profile_result/" + model_class_name + "_parallel_CudaGraph(1)" +".pt.trace.json"

    # # if os.path.exists(path) is False:
    # ModelProfiler.profile_parallel_cudagraph(graph_module, inputs, path , all_streams)

    # get_endtime_from_json(path , graph_module.graph.nodes)
    # in_degree, torch_nodes = get_topo(graph_module.graph.nodes)
    # launch_2(torch_nodes , in_degree)

    # for node in graph_module.graph.nodes:
    #     print(node.need_record)

    
    

    with open('output.txt', 'w') as f:
        sys.stdout = f
        for node in graph_module.graph.nodes:
            if node.info:  
                names = [kernel["name"] for kernel in node.info]
                print(';'.join(names))  
        sys.stdout = sys.__stdout__



    # with open('node2kernels.txt', 'w') as f:
    #     sys.stdout = f
    #     count = 0
    #     num = 0
    #     for item in node2kernels:
    #         if len(item) > 1:
    #            count = count + 1
    #         if len(item) > num:
    #             num = len(item)
    #         print(item)
    #     print("num = ", num)
    #     print("count = ", count)
    # sys.stdout = sys.__stdout__
    
