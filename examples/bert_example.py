import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer
from Opara import GraphCapturer
from googlenet_example import run_torch_model, run_sequence_graph, run_parallel_graph, flush_cache

# 自定义BERT包装器（处理输入输出格式）
class BERTWrapper(nn.Module):
    def __init__(self, model_name='bert-base-uncased'):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        
    def forward(self, inputs):
        """处理BERT输入格式：input_ids, attention_mask"""
        input_ids, attention_mask = inputs
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state  # 返回最后一层隐藏状态

def prepare_bert_inputs(batch_size=8, seq_length=128):
    """准备BERT模型的虚拟输入"""
    # 随机生成输入token IDs
    input_ids = torch.randint(low=0, high=30000, 
                             size=(batch_size, seq_length),
                             dtype=torch.long).to(device="cuda:0")
    
    # 创建attention mask（所有位置有效）
    attention_mask = torch.ones_like(input_ids).to(device="cuda:0")
    
    return (input_ids, attention_mask)

if __name__ == '__main__':
    # 配置参数 (BERT模型内存需求大)
    warm_ups = 50
    iterations = 100
    batch_size = 4    # 根据GPU内存调整
    seq_length = 128  # 序列长度
    
    # 准备输入数据
    inputs = prepare_bert_inputs(batch_size, seq_length)
    
    # 创建BERT模型包装器
    model = BERTWrapper('bert-base-uncased')
    model = model.to(device="cuda:0").eval()
    
    # 测试原生PyTorch性能
    print("\n" + "="*80)
    print(f"Testing Native PyTorch BERT (batch={batch_size}, seq_len={seq_length})")
    print("="*80)
    y = run_torch_model(model, inputs, iterations, warm_ups)
    
    # 测试顺序CUDA图性能
    print("\n" + "="*80)
    print("Testing Sequential CUDA Graph")
    print("="*80)
    run_sequence_graph(model, inputs, iterations, warm_ups, 0, iterations)
    
    # 使用Opara捕获模型并测试并行性能
    print("\n" + "="*80)
    print("Testing Opara Parallel Execution")
    print("="*80)
    Opara = GraphCapturer.capturer(inputs, model)
    output = run_parallel_graph(Opara, inputs, iterations, warm_ups, 0, iterations)
    
    # 验证输出一致性
    res = output[0] if isinstance(output, tuple) else output
    
    # BERT输出是float32，但确保类型一致
    if res.dtype != y.dtype:
        res = res.to(y.dtype)
    
    # 比较前5个样本的前5个token的前5个维度（减少计算量）
    sample_size = min(5, batch_size)
    token_size = min(5, seq_length)
    dim_size = min(5, y.shape[-1])
    
    y_sample = y[:sample_size, :token_size, :dim_size]
    res_sample = res[:sample_size, :token_size, :dim_size]
    
    is_close = torch.allclose(y_sample, res_sample, rtol=1e-03, atol=1e-03, equal_nan=False)
    max_diff = torch.max(torch.abs(y_sample - res_sample))
    
    print("\nValidation Results (Partial Output):")
    print(f"Output of PyTorch == Output of Opara: {is_close}")
    print(f"Absolute difference: {max_diff.item():.6f}")
    
    # 内存使用报告
    print("\nMemory Usage Report:")
    print(f"Max memory allocated: {torch.cuda.max_memory_allocated() / 1024 / 1024:.2f} MB")
    print(f"Max memory reserved: {torch.cuda.max_memory_reserved() / 1024 / 1024:.2f} MB")
    
    # BERT特有分析：参数统计
    total_params = sum(p.numel() for p in model.parameters())
    embedding_params = sum(p.numel() for n, p in model.named_parameters() if 'embeddings' in n)
    encoder_params = sum(p.numel() for n, p in model.named_parameters() if 'encoder' in n)
    
    print(f"\nBERT Architecture Analysis:")
    print(f"Total parameters: {total_params:,}")
    print(f"Embedding parameters: {embedding_params:,} ({embedding_params/total_params:.1%})")
    print(f"Encoder parameters: {encoder_params:,} ({encoder_params/total_params:.1%})")
    print("="*80)
    
    # 清除内存以进行更大batch测试
    del model, Opara, y, output
    torch.cuda.empty_cache()
    
    # 可选：测试不同batch size的性能变化
    for test_batch in [1, 2, 4, 8]:
        if test_batch > 8:  # 限制最大batch防止OOM
            continue
            
        print(f"\nTesting Batch Size: {test_batch}")
        inputs = prepare_bert_inputs(test_batch, seq_length)
        model = BERTWrapper('bert-base-uncased').to("cuda:0").eval()
        
        # 只测试Opara性能
        Opara = GraphCapturer.capturer(inputs, model)
        
        # 预热
        for _ in range(10):
            Opara(*inputs)
        
        # 正式测试
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        start.record()
        for _ in range(iterations):
            Opara(*inputs)
        end.record()
        torch.cuda.synchronize()
        
        time_ms = start.elapsed_time(end) / iterations
        print(f"Opara Average Time: {time_ms:.2f}ms per inference")
        
        del model, Opara
        torch.cuda.empty_cache()