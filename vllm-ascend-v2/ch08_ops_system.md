# 第8章 算子体系：自定义算子与高性能实现

## 8.1 概述

算子（Operator）是vllm-ascend性能优化的核心战场。昇腾NPU的算子体系分为三个层次：

1. **CANN原生算子**：通过ACLNN接口调用，如`npu_fusion_attention`
2. **自定义C++算子**：通过`_C_ascend`命名空间注册，编译为C++扩展
3. **Triton算子**：通过Triton语言编写的昇腾内核

## 8.2 算子目录结构

```
ops/
├── __init__.py
├── register_custom_ops.py    # 自定义算子注册入口
├── linear.py                 # 线性层算子
├── linear_op.py              # 线性层操作
├── activation.py             # 激活函数
├── layernorm.py              # LayerNorm
├── transformers_rms_norm.py  # Transformers RMSNorm
├── rotary_embedding.py       # RoPE (旋转位置编码)
├── rope_dsv4.py              # DeepSeek V4 RoPE
├── conv.py                   # 卷积算子
├── causal_conv1d.py          # 因果卷积1D
├── vocab_parallel_embedding.py # 词表并行Embedding
├── cv_linear.py              # CV (Computer Vision) 线性层
├── head_parallel.py          # 头并行
├── fused_rms_norm_gated.py   # 融合RMSNorm+Gated
├── fused_moe/               # 融合MoE
├── triton/                   # Triton内核
├── tilelang/                 # TileLang内核
├── triton_ple.py             # Triton PLE
├── cann_keypool.py           # CANN KeyPool
├── kda.py                    # KDA (Knowledge Distillation Attention)
├── kda_recoverssm_records.py # KDA RecoverySSM记录
├── kda_state_copy_plan.py    # KDA状态复制计划
├── kimi_kda.py               # Kimi KDA
├── kimi_mla.py               # Kimi MLA
├── kimi_pixel_norm.py        # Kimi PixelNorm
├── mla.py                    # MLA相关算子
├── packaged_attention.py     # 打包的注意力
├── qwen2_decoder.py          # Qwen2 Decoder特定算子
├── bailing_moe_linear_attn.py # Bailing MoE线性注意力
├── gbsa.py                   # GBSA (Gated Banded Self-Attention)
├── gdn_checkpoint.py         # GDN Checkpoint
├── mm_encoder_attention.py   # 多模态编码器注意力
├── mmrs.py                   # MMRS算子
├── mrope_vit_setup.py        # M-RoPE ViT设置
├── dsa.py                    # DSA算子
├── recurrent_pcp.py          # 循环PCP
├── rel_pos_attention.py      # 相对位置注意力
├── transformers_rms_norm.py  # Transformers RMSNorm
└── ...
```

## 8.3 自定义算子注册

### 8.3.1 _C_ascend 命名空间

自定义算子通过PyTorch的`Library`机制注册：

```python
# vllm_ascend/ops/register_custom_ops.py
from torch.library import Library

lib = Library("_C_ascend", "IMPL")

# 注册算子
lib.define(
    "flash_attention(Tensor query, Tensor key, Tensor value, "
    "int head_num, str input_layout, float scale, "
    "Tensor? atten_mask) -> Tensor"
)

# 实现算子
@torch.library.impl(lib, "flash_attention", "PrivateUse1")
def flash_attention_impl(query, key, value, head_num, input_layout, scale, atten_mask):
    return torch_npu.npu_fusion_attention(
        query, key, value, head_num, input_layout, scale, atten_mask
    )
```

### 8.3.2 Meta实现

为了让`torch.compile`和aclgraph能够处理自定义算子，需要提供Meta（形状推导）实现：

```python
# vllm_ascend/meta_registration.py
def register_meta_if_necessary(ns, op_name, fn, overload=""):
    # 检查是否已有Meta实现
    # 如果没有则注册
    lib.impl(op_name, fn, "Meta")
```

```python
def bgmv_expand_meta(x, weight, indices, y, slice_offset, slice_size):
    # 返回正确形状的空Tensor，不执行实际计算
    return torch.empty_like(y)
```

## 8.4 关键算子详解

### 8.4.1 Linear (线性层)

线性层是LLM中最基本的算子。vllm-ascend对Linear进行了多种优化：

```python
# ops/linear.py
class AscendLinear(torch.nn.Module):
    def forward(self, x):
        # 1. 检查是否需要NZ格式转换
        x = maybe_transform_input(x)

        # 2. 检查量化配置
        if self.quant_method is not None:
            return self.quant_method.apply(x, self.weight)

        # 3. 标准矩阵乘
        return torch.matmul(x, self.weight.T)
```

**权重布局**：
- NZ (Non-Zero)格式：昇腾特有的16x16分块布局
- 标准布局：行优先存储
- 可通过`WeightLayoutPolicy`配置（A5支持`CONFIGURABLE`）

### 8.4.2 Fused MoE (融合MoE)

MoE算子是LLM推理中最复杂的算子之一。vllm-ascend在`ops/fused_moe/`中实现了融合MoE：

```python
# ops/fused_moe/ 目录包含融合MoE算子的多种实现
# - MegaMoe (CANN): 通过CANN算子实现
# - 自定义MoE: 自定义tiling和调度
```

MoE算子的关键优化维度：
1. **Gating开销**：Top-K门控计算的并行化
2. **Token分发**：Token到Expert的高效路由
3. **Expert计算**：每个Expert的矩阵乘
4. **结果合并**：加权合并多个Expert输出

### 8.4.3 RoPE (旋转位置编码)

```python
# ops/rotary_embedding.py
# ops/rope_dsv4.py  (DeepSeek V4版本)
```

RoPE在昇腾上的实现通过三角函数计算和矩阵运算的结合完成。

### 8.4.4 LayerNorm / RMSNorm

```python
# ops/layernorm.py
# ops/transformers_rms_norm.py
# ops/fused_rms_norm_gated.py (融合版本)
```

归一化算子在Vector Unit上执行，融合版本将归一化和门控操作合并，减少内存访问。

## 8.5 Triton内核

`ops/triton/`目录包含使用Triton语言编写的昇腾内核。Triton是一种领域特定语言（DSL），用于编写GPU/NPU内核。

```python
# ops/triton/ 目录下的Triton内核
# Triton PLE (Programmable Logic Engine)
```

关键Triton特性：
- `TRITON_BATCH_MEMCPY` (A5): 批量内存拷贝加速
- Triton自定义注意力内核

## 8.6 TileLang内核

TileLang是另一种昇腾内核DSL，在`ops/tilelang/`目录中实现。

## 8.7 算子性能优化策略

### 8.7.1 融合（Fusion）

将多个相邻算子合并为一个，减少中间数据读写：

```python
# 融合示例：RMSNorm + SiLU + Gate
# ops/fused_rms_norm_gated.py
class FusedRMSNormGated(torch.nn.Module):
    def forward(self, x, gate_weight):
        # 一次读取x，同时计算RMSNorm和Gating
        # 减少HBM访问次数
```

### 8.7.2 NZ格式优化

NZ（Non-Zero）格式是昇腾特有的数据布局格式。将权重重排为NZ格式可以提高Cube Unit的利用率。

### 8.7.3 混合精度（FP16/BF16/FP8）

根据硬件能力和精度需求选择合适的计算精度：
- A2: FP16为主
- A3: BF16/FP8
- A5: FP8/MXFP8/FP16

## 8.8 小结

算子体系是vllm-ascend性能优化的核心。通过组合CANN原生算子、自定义C++算子和Triton内核，vllm-ascend在不同昇腾平台上实现了高效的推理计算。
