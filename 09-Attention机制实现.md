# 第九章：Attention 机制实现

> MLA、FlashAttention、DSA、SFA 的实现细节

---

## 9.1 四种 Attention 机制

DeepSeekV4 支持四种注意力机制：

| 注意力类型 | 缩写 | 用途 |
|-----------|------|------|
| FlashAttention | FA3 | 通用场景，加速注意力计算 |
| Multi-head Latent Attention | MLA | KV Cache 压缩，长上下文 |
| DeepSeek Sparse Attention | DSA | 稀疏注意力，超长序列 |
| Sparse Flash Attention | SFA | 混合稀疏注意力 |

## 9.2 MLA（Multi-head Latent Attention）

MLA 是 DeepSeek 的核心创新，大幅压缩 KV Cache。

### 9.2.1 原理

传统 Multi-Head Attention：

```
Q = x @ W_Q    形状: [h, h]
K = x @ W_K    形状: [h, h]
V = x @ W_V    形状: [h, h]
KV Cache: 每层 2 × h × h × 2 bytes
```

MLA 将 KV 压缩到低维空间：

```
kv_c = x @ W_kv_a    形状: [kv_lora_rank, h]  ← 压缩到低维
k_rope = RoPE(kv_c[:qk_rope_head_dim])
v = kv_b_proj(kv_c)  解压回高维

KV Cache 存储:
  kv_c: [kv_lora_rank]  ← 压缩后的 KV（很小！）
  k_rope: [qk_rope_head_dim]  ← RoPE 位置编码

传统 KV Cache vs MLA KV Cache:
  传统: 2 × 40 × 128 = 10240 个元素/层
  MLA: 512 + 64 = 576 个元素/层
  压缩比: 约 18:1
```

### 9.2.2 MLA 的 forward

```python
class DeepseekV4Attention:
    def forward(self, x, position_ids, kv_cache):
        batch, seq_len, _ = x.shape

        # 1. 计算压缩的 Q
        q_a = self.q_a_proj(x)  # [batch, seq, q_lora_rank]
        q = self.q_b_proj(q_a)  # [batch, seq, num_heads * head_dim]

        # 2. 计算压缩的 KV
        kv_c = self.kv_a_proj(x)  # [batch, seq, kv_lora_rank]
        k_rope, v = self.kv_b_proj(kv_c)

        # 3. RoPE 位置编码（只编码部分维度）
        q_rope, k_rope = apply_rotary_emb(q, k_rope, position_ids)

        # 4. 更新 KV Cache（只缓存压缩后的 kv_c + k_rope）
        kv_cache.update(kv_c, k_rope)

        # 5. 从 KV Cache 获取完整序列的 KV
        full_kv_c, full_k_rope = kv_cache.get_all()

        # 6. 解压 KV
        full_k = self.kv_b_proj(full_kv_c)
        full_v = ...

        # 7. 计算注意力
        attn_output = scaled_dot_product_attention(
            q, full_k, full_v
        )

        # 8. 输出投影
        output = self.o_proj(attn_output)
        return output
```

虽然 MLA 在计算时需要解压 KV（多了 kv_b_proj），但 KV Cache 的大小从约 **10K 元素/层**降到约 **576 元素/层**，在长上下文场景下优势巨大。

## 9.3 FlashAttention 实现

vllm-ascend 封装了 Ascend 的 FlashAttention：

```python
# vllm_ascend/attention/fa3_v1.py
class AscendFlashAttentionBackend:
    def forward(self, query, key, value, attn_mask=None):
        # 调用 torch_npu 的 flash attention
        return torch_npu.npu_fusion_attention(
            query, key, value,
            head_num=num_heads,
            input_layout="BSH",
            pse=attn_mask,
            scale=1.0 / math.sqrt(head_dim),
        )
```

支持的 FlashAttention 变体：
- **FA3 v1**: 标准 FlashAttention
- **DSA**: DeepSeek Sparse Attention（稀疏注意力）
- **SFA**: Sparse Flash Attention（混合注意力）

## 9.4 滑动窗口注意力（SWA）

DeepSeekV4 支持滑动窗口注意力：

```python
class DeepseekV4SWACache:
    """滑动窗口 KV Cache。只保留最近 W 个 token。"""
    def __init__(self, window_size=4096):
        self.window_size = window_size
        self.k_cache = []
        self.v_cache = []

    def append(self, k, v):
        self.k_cache.append(k)
        self.v_cache.append(v)
        if len(self.k_cache) > self.window_size:
            self.k_cache.pop(0)
            self.v_cache.pop(0)
```

## 9.5 索引器（Indexer）

vllm-ascend 实现了闪电索引器（Lightning Indexer），用于高效处理稀疏注意力的索引：

```python
# vllm_ascend/attention/indexer.py
class LightningIndexer:
    """高效管理稀疏注意力的 token 索引。"""
    def build_index(self, seq_lens, block_tables):
        """构建注意力计算的索引表。"""
        ...
```

## 9.6 本章总结

- **MLA** 通过 KV 压缩（18:1 压缩比）显著减少 KV Cache 显存
- **FlashAttention** 加速注意力计算
- **DSA / SFA** 支持稀疏注意力，适合超长序列
- **滑动窗口**控制 KV Cache 大小
- vllm-ascend 通过 `torch_npu.npu_fusion_attention` 调用 Ascend 原生的 FlashAttention

---

**下一篇：** 第十章：MoE 算子实现
