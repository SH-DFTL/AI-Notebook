# 第7章 注意力机制：从PagedAttention到FlashAttention

## 7.1 概述

注意力（Attention）机制是Transformer模型的核心运算，也是LLM推理中最复杂的部分。vllm-ascend在`vllm_ascend/attention/`目录中实现了丰富的注意力算子集合，针对不同硬件平台和模型架构进行优化。

## 7.2 注意力目录结构

```
attention/
├── __init__.py
├── attention_v1.py           # V1版本注意力
├── attention_mask.py         # 注意力掩码
├── flash_attention_v3.py     # 第三代FlashAttention封装
├── fa_v1.py                  # FlashAttention V1
├── fa3_v1.py                 # FA3 V1实现
├── sfa_v1.py                 # 稀疏FlashAttention V1
├── sfa_hisparse.py           # 稀疏FlashAttention hi-sparse
├── sfa_kv_offload.py         # 稀疏FA KV卸载
├── dsa_attn_kv_plan.py       # DSA注意力KV规划
├── dsa_v1.py                 # DSA V1实现
├── dsa_v41.py                # DSA V4.1实现
├── attention_c8_mxfp.py      # MXFP8注意力
├── mla_v1.py                 # Multi-head Latent Attention V1
├── mla_prefill.py            # MLA预填充
├── flashmla.py               # FlashMLA实现
├── sparse_flash_mla.py       # 稀疏FlashMLA
├── mixed_quant_sparse_flash_mla.py  # 混合量化稀疏MLA
├── gdn.py                    # GDN (Gated Differential Network)
├── gdn_attn_builder.py       # GDN注意力构建器
├── gdn_recoverssm_metadata.py# GDN Recovery SSM metadata
├── recoverssm_gdn.py         # Recovery SSM GDN
├── recoverssm_metadata.py    # Recovery SSM metadata
├── indexer.py                # 索引器
├── indexer_kpool.py          # 索引器Key Pool
├── a3_mla_sink.py            # A3 MLA Sink
└── context_parallel/         # 上下文并行注意力
```

## 7.3 PagedAttention基础

PagedAttention是vLLM的核心创新，它通过分页管理KV Cache来解决显存碎片问题。

### 7.3.1 分页原理

```
逻辑KV Cache           物理KV Cache (NPU HBM)
+----------+           +----+----+----+----+
| Seq A, L0|    -->    | B0 | A0 | C0 | D0 |
+----------+    -->    +----+----+----+----+
| Seq A, L1|    -->    | A1 | B1 | D1 | C1 |
+----------+           +----+----+----+----+
```

**优点**：
- 消除内部碎片：不需要为序列预留连续内存
- 按需分配：只有需要时才分配物理块
- 内存共享：多个序列可以共享同一物理块（如前缀缓存）

### 7.3.2 在昇腾上的实现

在昇腾NPU上，PagedAttention通过`SCATTER_ND_CACHE_STORE`能力实现：

```python
# 使用scatter_nd操作将KV Cache写入分页内存
if profile.supports(HardwareCapability.SCATTER_ND_CACHE_STORE):
    # 使用scatter_nd内核写入分页KV Cache
    scatter_nd_cache_store(key, value, block_table, ...)
```

A5平台还支持增强的`SCATTER_ND_STRIDED_CACHE_STORE`和`SCATTER_ND_FP8_CACHE_STORE`。

## 7.4 FlashAttention NPU实现

### 7.4.1 标准FlashAttention

FlashAttention通过分块计算和近似算法，在不存储完整Attention Score Matrix的情况下计算注意力输出，大幅降低显存占用。

vllm-ascend通过CANN的`npu_fusion_attention`调用FlashAttention：

```python
import torch_npu

output = torch_npu.npu_fusion_attention(
    query,           # [B, H, S, D]
    key,             # [B, H, S, D]
    value,           # [B, H, S, D]
    head_num=n_heads,
    input_layout="BSH",
    scale=scale,
    atten_mask=attn_mask,
)
```

### 7.4.2 FlashAttention NPU 3（第三代）

`FLASH_ATTN_NPU_3`是A2/A3/A5平台支持的最新一代FlashAttention：

**支持的模型**：
- A2: FlashAttention NPU 3模型集合
- A3: FlashAttention NPU 3模型集合（更多模型支持）
- A5: 默认为CANN flash_attn，Step5模型使用FA3

**性能优势**：
- 设备端tiling（`DEVICE_LENGTH_FLASH_ATTN`）
- 分页GQA K/V（分组查询注意力支持的Paged KV Cache）
- 更高的计算效率

### 7.4.3 FlashAttention后端选择

注意力后端根据`HardwareProfile`的`attention_backend_family`选择：

| 后端族 | 平台 | 特点 |
|--------|------|------|
| `COMPAT` | 310P | 兼容性实现 |
| `PAGED` | A2/A3 | 分页注意力 |
| `STANDARD` | A5 | 标准高性能注意力 |

## 7.5 稀疏注意力

### 7.5.1 SFA (Sparse FlashAttention)

对于长上下文场景，vllm-ascend实现了稀疏FlashAttention：

- `sfa_v1.py`: 基本稀疏FA V1
- `sfa_hisparse.py`: 高度稀疏的FA
- `sfa_kv_offload.py`: 结合KV卸载的稀疏FA

### 7.5.2 DSA (Dynamic Sparse Attention)

DSA是vllm-ascend实现的动态稀疏注意力机制：

- `dsa_v1.py`: DSA V1实现
- `dsa_v41.py`: DSA V4.1实现
- `dsa_attn_kv_plan.py`: KV分配规划

### 7.5.3 索引器（Indexer）

`indexer.py`和`indexer_kpool.py`实现了基于索引的注意力机制，通过索引器管理稀疏注意力模式，减少不必要的KV Cache访问。

## 7.6 MLA（Multi-head Latent Attention）

MLA是DeepSeek-V2/V3等模型使用的注意力变体，通过低秩压缩减少KV Cache大小。

### 7.6.1 MLA原理

```
标准MHA:                 MLA:
Q: [n_heads, d]         Q: [n_heads, d]
K: [n_heads, d]   →    K: [d_latent] (压缩)
V: [n_heads, d]         V: [d_latent] (压缩)
```

MLA将KV投影到一个低维隐空间，显著减少KV Cache大小（通常减少50-75%）。

### 7.6.2 vllm-ascend的MLA实现

vllm-ascend在以下文件中实现了MLA支持：

- `mla_v1.py`: MLA V1实现
- `mla_prefill.py`: MLA预填充
- `flashmla.py`: FlashMLA（优化的MLA计算）
- `sparse_flash_mla.py`: 稀疏FlashMLA
- `mixed_quant_sparse_flash_mla.py`: 混合量化+稀疏的MLA

MLA在昇腾上的关键优化：
- **MLA Flash** (`MLA_FLASH`能力): 使用FlashAttention风格的tiling计算MLA
- **MLAPO原生权重** (`MLAPO_NATIVE_WEIGHTS`): A5支持的原生MLA权重格式
- **非受限MLA** (`UNRESTRICTED_MLAPO`): A5支持的不受限MLA变体

## 7.7 GDN（Gated Differential Network）

GDN是昇腾特有的注意力变体，主要用于A5平台：

- `gdn.py`: GDN核心实现
- `gdn_attn_builder.py`: GDN注意力构建器
- `gdn_recoverssm_metadata.py`: GDN Recovery SSM元数据

GDN的关键能力：
- `FLA_GDN_PREFILL`: GDN预填充能力
- `FLA_GDN_RECURRENT_FUSION`: GDN循环融合
- `FLA_GDN_PREFILL_CHUNK32`: 32块预填充（A5特有）

## 7.8 注意力算子选择策略

vllm-ascend根据以下因素选择注意力算子：

```python
def select_attention_backend(model_config, profile):
    # 1. 检查硬件能力
    if profile.supports(HardwareCapability.FLASH_ATTN_NPU_3):
        base = FlashAttentionNPU3()
    else:
        base = CompatAttention()

    # 2. 检查模型特性
    if model_config.is_mla:
        base = MLAAttention(base)
    if model_config.is_moe and profile.supports(HardwareCapability.FP8_ATTENTION):
        base = FP8Attention(base)

    # 3. 检查上下文长度
    if model_config.max_model_len > 32768:
        base = SparseAttention(base)

    return base
```

## 7.9 小结

注意力机制是LLM推理的核心，vllm-ascend通过丰富的注意力算子集合，在不同昇腾平台上实现了从标准FlashAttention到MLA、SDN等高级机制的完整支持。注意力后端的正确选择是性能优化的关键一步。
