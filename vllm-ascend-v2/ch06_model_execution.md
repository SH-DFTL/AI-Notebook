# 第6章 模型加载与执行引擎

## 6.1 模型加载流程

vllm-ascend的模型加载遵循vLLM的加载框架，同时针对昇腾平台进行了特殊优化。

### 6.1.1 加载流水线

```
模型权重文件 (Safetensors / PyTorch)
  └─> 权重加载器 (model_loader/)
      ├─> 权重分片（TP/PP场景）
      ├─> 格式转换（FP16 -> FP8 等）
      └─> 设备加载（CPU -> NPU HBM）
          │
          v
模型实例 (models/)
  ├─> Transformer Layer堆叠
  ├─> Embedding层
  ├─> LM Head（输出层）
  └─> KV Cache (初始为空)
```

### 6.1.2 模型目录

`vllm_ascend/models/`目录包含各种LLM的实现：

```
models/
├── __init__.py
├── layer/            # 通用Layer实现
├── common/           # 共享模型组件
├── deepseek_v4/      # DeepSeek V4模型
├── deepseek_v41/     # DeepSeek V4.1模型
├── qwen4_exp/        # Qwen4实验版本
├── glm5next/         # GLM-5 Next版本
├── kimi_k3/          # Kimi K3模型
├── minimax_m3/       # MiniMax M3模型
├── step5/            # Step5模型
├── llama_eagle3/     # LLaMA Eagle3投机解码
├── llama_eagle3_vwn/
├── qwen3_dflash2/    # Qwen3 DFlight2
├── qwen3_dspark/     # Qwen3 DSparks
├── gemma4_mm/        # Gemma4多模态
├── d3.py             # D3模型
├── deepseek_mtp.py   # DeepSeek MTP
├── clef_flash.py     # CLEF-Flash模型
└── host_offload.py   # Host卸载支持
```

## 6.2 模型执行引擎

### 6.2.1 前向传播流程

vllm-ascend的模型执行引擎遵循标准的Transformer前向传播流程：

```python
def forward(self, input_ids, positions, kv_caches, ...):
    # 1. Embedding查找
    hidden_states = self.embedding(input_ids)

    # 2. Transformer Layers
    for layer in self.layers:
        hidden_states = layer(
            hidden_states,
            positions=positions,
            kv_cache=kv_caches[layer.layer_id],
            ...

    # 3. LM Head (输出投影)
    logits = self.lm_head(hidden_states)

    return logits
```

### 6.2.2 Transformer Layer

每个Transformer Layer包含：
1. **注意力层**（Attention）：QKV投影 → Attention计算 → Output投影
2. **前馈网络**（FFN/MLP）：Gate投影 → Up投影 → SiLU激活 → Down投影
3. **归一化层**（RMSNorm/LayerNorm）：Pre-Norm或Post-Norm
4. **残差连接**：注意力输出 + FFN输出

### 6.2.3 昇腾特定优化

模型执行引擎针对昇腾硬件进行了多项优化：

**权重布局优化**：
```python
# vllm_ascend/quantization/nz.py
# NZ (Non-Zero) 格式转换 - 昇腾特有的权重格式
# 与标准的线性布局不同，NZ格式按block组织权重
```

**算子选择**：
```python
# 根据硬件能力选择最优算子
if profile.supports(HardwareCapability.FP8_ATTENTION):
    attn_output = fp8_attention(q, k, v)
else:
    attn_output = bf16_attention(q, k, v)
```

## 6.3 MoE模型执行

### 6.3.1 MoE Layer架构

MoE（Mixture of Experts）模型在FFN层使用多个专家（Expert），每个Token只激活部分专家。

```python
class MoELayer:
    def forward(self, hidden_states):
        # 1. Gating - 决定每个Token分配给哪些专家
        routing_weights = self.gate(hidden_states)
        # 2. Expert dispatch - 将Token路由到对应专家
        # 3. Expert computation
        # 4. Combine - 加权合并专家输出
```

### 6.3.2 vllm-ascend的MoE优化

vllm-ascend对MoE推理进行了深度优化：

**MegaMoE (CANN)**：
- A2/A3/A5支持通过CANN的MegaMoE算子实现MoE加速
- Fused MC2（Matrix Multiplication + Communication融合）
- 共享专家融合（Shared Expert Fusion）

**EPLB (Expert Parallel Load Balancer)**：
```python
vllm_ascend/distributed/eplb/eplb_state.py
# 专家并行负载均衡
```

## 6.4 连续批处理（Continuous Batching）

vLLM的核心创新之一就是连续批处理。vllm-ascend完全继承了这一机制：

```
传统批处理：等待所有序列完成后再处理下一批
  [Req1][Req2][Req3] | [Req4][Req5][Req6]

连续批处理：随时可以加入/退出序列
  [Req1][Req2] | [Req1][Req3] | [Req1][Req4] | [Req2][Req3]
```

关键实现：
- **Block Manager**：管理KV Cache的物理块分配
- **Scheduler**：决定每次前向传播处理哪些序列
- **Batch Invariance**：确保不同Batch大小下计算结果一致

## 6.5 Batch Invariance（批处理不变性）

vllm-ascend中有一个专门处理Batch不变性的模块：

```python
vllm_ascend/batch_invariant.py
```

当Batch大小变化时，某些算子（特别是LayerNorm等归约操作）可能产生数值差异。batch_invariant机制确保无论batch如何变化，单条序列的输出结果保持一致。

## 6.6 小结

模型加载与执行引擎是vllm-ascend推理能力的核心。它通过高效的权重加载、优化的算子选择、MoE支持和连续批处理等机制，实现了在昇腾NPU上的高性能LLM推理。
