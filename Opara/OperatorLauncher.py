from functools import reduce
from operator import mul
from torch.cuda.streams import Stream, Event
from Opara import ModelProfiler
import sys
from collections import deque
import os
path = os.path.abspath(os.path.dirname(__file__))
output_file_path = path + '/profile_result/output.txt'
output_file = open(output_file_path, "w")


def is_mem_access_intensive(node):
        memory_intensive_op = ['add', 'cast', 'ceil', 'clip', 'concat', 'exp', 'floor', 'log', 
                            'gelu', 'neg', 'pow', 'reciprocal', 'relu', 'sigmoid', 'slice', 'relu',
                            'sqrt', 'sub', 'tanh', 'transpose', 'unsqueeze', 'view', 'avg_pool',
                            'reshape', 'max_pool', 'adaptive_avg_pool', 'adaptive_max_pool', 'premute',
                            'flatten', 'dropout', 'batch_norm', 'layer_norm', 'instance_norm', 'contiguous', 'ones', 'to']
        for op in memory_intensive_op:
            if op in node.name:
                # print("memory_intensive_op:", node.name)
                return True
        return False

def launch(nodes,  in_degree, sharedMemPerBlock, regsPerBlock, maxThreadsPerBlock, all_streams, Priority_range):  
    def pop_from_queue(q):
        ret_node_name = q[0]

        min_metric = 2
        for node_name in q:
            if len(nodes[node_name].info) > 0:
                achieved_occupancy = nodes[node_name].info[0]["args"]["est. achieved occupancy %"]
                blocksPerSM = nodes[node_name].info[0]["args"]["blocks per SM"]
                shared_memory = nodes[node_name].info[0]["args"]["shared memory"] / sharedMemPerBlock
                thread_num = reduce(mul, nodes[node_name].info[0]["args"]["block"]) / maxThreadsPerBlock
                registers_num = thread_num * nodes[node_name].info[0]["args"]["registers per thread"] / regsPerBlock
                request = [shared_memory, thread_num, registers_num]
                # metric = max(shared_memory, max(thread_num, registers_num))
                # metric = thread_num
                # metric = achieved_occupancy
                metric = shared_memory
                # if metric == min_metric:
                #     print("same metric:", node_name, ret_node_name)
                if metric < min_metric:
                    min_metric = metric
                    ret_node_name = node_name
        q.remove(ret_node_name)

        return ret_node_name
    
     # 初始化队列
    memory_queue = deque()
    compute_queue = deque()
    last_stage_nodes = []
    result = []


    # 当前轮 ready 节点（每轮使用新的容器记录 ready 节点）
    ready_nodes = [name for name, deg in in_degree.items() if deg == 0]
    
    def enqueue_ready_nodes(ready_nodes):
        memory_queue.clear()
        compute_queue.clear()
        for name in ready_nodes:
            if is_mem_access_intensive(nodes[name]):
                memory_queue.append(name)
            else:
                compute_queue.append(name)

    enqueue_ready_nodes(ready_nodes)

    flag = True
    while memory_queue or compute_queue:
        current_stage_nodes = []
      
        current_ready_set = set(memory_queue) | set(compute_queue)

        while memory_queue or compute_queue:
            flag = not flag
            q = memory_queue if (flag and memory_queue) else compute_queue if compute_queue else memory_queue
            node_name = pop_from_queue(q)
            # print(node_name)
            node = nodes[node_name]
          

            # 分配流（越早分配流优先级越高）
            stream = all_streams[len(current_stage_nodes) % len(all_streams)]
            node.stream = stream
           


            # 显式同步：等待上个阶段所有节点
            if last_stage_nodes:
                for i, prev_node_name in enumerate(last_stage_nodes):
                    prenode = nodes[prev_node_name]
                    if prenode.stream != node.stream:
                        node.event_to_wait.append(prenode.event)
                        

            current_stage_nodes.append(node_name)
            result.append(node_name)

        # 更新下一阶段
        next_ready = []
        for name in current_ready_set:
            for user in nodes[name].users:
                in_degree[user.name] -= 1
                if in_degree[user.name] == 0:
                    next_ready.append(user.name)

        enqueue_ready_nodes(next_ready)       
        last_stage_nodes = current_stage_nodes
       
    return result

# def launch_2(nodes,  in_degree): 

#     last_stage_nodes = []
#     queue = deque()
#     ready_nodes = [name for name, deg in in_degree.items() if deg == 0]

#     def enqueue_ready_nodes(ready_nodes):
#         queue.clear()        
#         for name in ready_nodes:                    
#             queue.append(name)
           
#     enqueue_ready_nodes(ready_nodes) 
    
#     while queue:
#         current_stage_nodes = []
      
#         current_ready_set = set(queue)

#         while queue:
#             node_name = queue.pop()
#             node = nodes[node_name]
#             if last_stage_nodes:
#                 for i, prev_node_name in enumerate(last_stage_nodes):
#                     if i == 0:
#                         prenode = nodes[prev_node_name]
#                     else:
#                         if nodes[prev_node_name].endtime > prenode.endtime:
#                             prenode = nodes[prev_node_name]
#                 node.event_wait = prenode.event
#                 prenode.need_record = True                   
                    
#             current_stage_nodes.append(node_name)
           
#         # 更新下一阶段
#         next_ready = []
#         for name in current_ready_set:
#             for user in nodes[name].users:
#                 in_degree[user.name] -= 1
#                 if in_degree[user.name] == 0:
#                     next_ready.append(user.name)

#         enqueue_ready_nodes(next_ready)       
#         last_stage_nodes = current_stage_nodes
       
   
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

    sharedMemPerBlock = data['deviceProperties'][0]['sharedMemPerBlock']
    regsPerBlock = data['deviceProperties'][0]['regsPerBlock']
    maxThreadsPerBlock = data['deviceProperties'][0]['maxThreadsPerBlock']


    return node2kernels, sharedMemPerBlock, regsPerBlock, maxThreadsPerBlock 


# def kernel_endtime_from_json(nodes , path ,step):
#     with open(path) as f:
#         data = json.load(f)
#     run_node_events = []    
#     for event in data["traceEvents"]:      
#         if "run_node" in event["name"]:
#             run_node_events.append(event)
#     one_step_range_of_kernel = len(run_node_events) // step
#     start = step - 1
#     end = step
#     run_node_events = run_node_events[start*one_step_range_of_kernel:end*one_step_range_of_kernel]

#     for i , node in enumerate(nodes):
#         node.endtime = run_node_events[i]["ts"] + run_node_events[i]["dur"]


# def get_endtime_from_json(path , nodes):
#     with open(path) as f:
#         data = json.load(f)

#     step_num = 0
#     for event in data["traceEvents"]:
#         if "Opara/ModelProfiler.py(27): run" in event["name"] and "run_node" not in event["name"]:
#             step_num += 1
    
#     run_node_events = []
#     kernel_launch_events = []
#     kernel_events = []
#     for event in data["traceEvents"]:
#         if "run_node" in event["name"]:
#             run_node_events.append(event)

#         if event["name"] == "cudaLaunchKernel":
#             kernel_launch_events.append(event)

#         if event.get("cat", "None") == "kernel":
#             kernel_events.append(event)


#     # 计算获取一个step中的run_node事件、kernel_launch事件、kernel事件
#     one_step_range_of_node = len(run_node_events) // step_num
#     one_step_range_of_kernel_launch = len(kernel_launch_events) // step_num
#     one_step_range_of_kernel = len(kernel_events) // step_num
#     start = step_num - 1
#     end = step_num
#     run_node_events = run_node_events[start*one_step_range_of_node:end*one_step_range_of_node]
#     kernel_launch_events = kernel_launch_events[start*one_step_range_of_kernel_launch:end*one_step_range_of_kernel_launch]
#     kernel_events = kernel_events[start*one_step_range_of_kernel:end*one_step_range_of_kernel]


#     # 根据时间轴范围获取由node事件触发的kernel_launch事件
#     node2kernels = []
#     kernel_num = 0
#     for i, node_event in enumerate(run_node_events):
#         node2kernels.append([])
#         for j, kernel_launch_event in enumerate(kernel_launch_events):
#             if node_event["ts"] <= kernel_launch_event["ts"] and node_event["ts"] + node_event["dur"] >= kernel_launch_event["ts"]:
#                 node2kernels[i].append(kernel_events[j])
#                 kernel_num += 1
    
#     for i , node in enumerate(nodes):
#         if node2kernels[i]:
#             for kernel in node2kernels[i]:
#                 if kernel["ts"] + kernel["dur"] > node.endtime:
#                     node.endtime = kernel["ts"] + kernel["dur"]

         
def get_topo(fx_nodes):
    nodes = {node.name: node for node in fx_nodes}
    in_degree = {node.name: 0 for node in nodes.values()}
    for node in nodes.values():
        for input_node in node.all_input_nodes:
            in_degree[node.name] += 1
    visited = set()
    return in_degree, nodes

def recompile(model_class_name, graph_module, inputs, all_streams, Priority_range):
    
    path = os.path.abspath(os.path.dirname(__file__))
    # model_class_name = graph_module.__class__.__name__
    for i in inputs:
        model_class_name += "_" + str(i.shape)
    path += "/profile_result/" + model_class_name + ".pt.trace.json"

    if os.path.exists(path) is False:
        ModelProfiler.profile_serial(graph_module, inputs, path)
    node2kernels, sharedMemPerBlock, regsPerBlock, maxThreadsPerBlock = get_resource_from_json(path)

    for i, node in enumerate(graph_module.graph.nodes):
        if not hasattr(node, 'info'):
            setattr(node, 'info', node2kernels[i])
        if not hasattr(node, 'endtime'):
            setattr(node, 'endtime', 0)   

    in_degree, torch_nodes = get_topo(graph_module.graph.nodes)

    result = launch(torch_nodes,  in_degree, sharedMemPerBlock, regsPerBlock, maxThreadsPerBlock, all_streams, Priority_range)
    size = len(result)
    for i in range(size - 1):
        torch_nodes[result[i]].append(torch_nodes[result[i+1]])
    
    graph_module.graph.lint()
    graph_module.recompile()

    path = os.path.abspath(os.path.dirname(__file__))    
    for i in inputs:
        model_class_name += "_" + str(i.shape)
    path += "/profile_result/" + model_class_name + "_parallel_CudaGraph" +".pt.trace.json"

    if os.path.exists(path) is False:
        ModelProfiler.profile_parallel_cudagraph(graph_module, inputs, path , all_streams)

    # get_endtime_from_json(path , graph_module.graph.nodes)
    # in_degree, torch_nodes = get_topo(graph_module.graph.nodes)
    # launch_2(torch_nodes , in_degree)

    # for node in graph_module.graph.nodes:
    #     print(node.need_record)

    # with open('output.txt', 'w') as f:
    #     sys.stdout = f
    #     for node in graph_module.graph.nodes:
    #         if node.info:  
    #             names = [kernel["name"] for kernel in node.info]
    #             print(';'.join(names))
    #             print(node.endtime)  
    #     sys.stdout = sys.__stdout__
    
    

    # with open('output.txt', 'w') as f:
    #     sys.stdout = f
    #     for node in graph_module.graph.nodes:
    #         if node.info:  
    #             names = [kernel["name"] for kernel in node.info]
    #             print(';'.join(names))  
    #     sys.stdout = sys.__stdout__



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
    
