# 第六章：调度器与 KV Cache 管理

> 内存是推理的生命线，调度器是心脏

---

## 6.1 问题：KV Cache 为什么是核心瓶颈？

一个 4096 token 的序列，在 DeepSeekV4 中需要的 KV Cache 大小：

```
num_hidden_layers = 64
num_key_value_heads = 40
head_dim = 128
kv_lora_rank = 512

每个 token 的 KV Cache:
  K cache: 64 × 512 × 2 bytes = 65,536 bytes  (约 64 KB)
  V cache: 64 × 40 × 128 × 2 bytes = 655,360 bytes  (约 640 KB)
  合计: 约 704 KB 每 token

4096 tokens: 约 2.75 GB
65536 tokens: 约 44 GB（几乎占满一张 910B）
```

KV Cache 是大模型推理的主要显存消耗者。如何高效管理它，是 vLLM 的核心创新。

## 6.2 PagedAttention 与 Block Manager

### 6.2.1 传统做法 vs PagedAttention

**传统 Attention（如 HuggingFace Transformers）：**

```
┌──────────────────────────────────────────┐
│ KV Cache 是连续内存                        │
│                                           │
│  Seq A: [K0][K1][K2]...[K4095]           │
│  Seq B: [K0][K1]...[K511] [预留]          │
│                                           │
│ 问题:                                      │
│  - 需要预先分配最大长度（浪费显存）           │
│  - 长度变化需要重新分配（碎片化）             │
│  - 批处理时各序列长度不一致（填充浪费）       │
└──────────────────────────────────────────┘
```

**vLLM 的 PagedAttention：**

```
┌──────────────────────────────────────────┐
│ KV Cache 按"Block"（页）分配               │
│                                           │
│ Block 0: [K0..K63]   Block 3: [K..]      │
│ Block 1: [K64..K127] Block 4: [K..]      │
│ Block 2: [K128..K191]                     │
│                                           │
│ 逻辑上连续，物理上不连续                    │
│ 类似操作系统的虚拟内存                      │
└──────────────────────────────────────────┘
```

**优势：**
- 按需分配，不用提前为最坏情况预留
- 没有内存碎片
- 序列之间独立增长
- 可以共享相同前缀的 block

### 6.2.2 Block 分配算法

vLLM 的 Block Manager 维护一个**空闲 Block 列表**：

```python
class BlockManager:
    def __init__(self, total_blocks, block_size=64):
        self.free_blocks = list(range(total_blocks))
        # token → block 映射表
        self.block_table = {}  # seq_id → [block_id, block_id, ...]

    def allocate_blocks(self, seq_id, num_blocks):
        """分配 num_blocks 个空闲 block。"""
        if len(self.free_blocks) < num_blocks:
            raise OOM("显存不足")
        allocated = self.free_blocks[:num_blocks]
        self.free_blocks = self.free_blocks[num_blocks:]
        self.block_table[seq_id] = allocated
        return allocated

    def free_blocks(self, seq_id):
        """释放一个序列的 block。"""
        blocks = self.block_table.pop(seq_id, [])
        self.free_blocks.extend(blocks)
```

### 6.2.3 物理 Block 到逻辑 Block 的映射

模型的 Attention 层只知道"逻辑 block 编号"，不知道物理位置：

```python
# Attention 层中的 KV Cache 访问
class PagedAttention:
    def forward(self, query, key, value, block_table):
        # block_table: [num_blocks] 逻辑 block → 物理 block
        #
        # 例如 block_table = [5, 8, 12, 3]
        # 表示第 0 个逻辑 block 在物理 block 5
        #     第 1 个逻辑 block 在物理 block 8
        #     ...

        # 通过 block_table 在物理内存中收集 KV
        physical_k = self.k_cache[:, block_table, :, :]
        physical_v = self.v_cache[:, block_table, :, :]

        # 计算 attention
        attn_output = scaled_dot_product_attention(
            query, physical_k, physical_v
        )
        return attn_output
```

## 6.3 Scheduler 的工作原理

Scheduler 是推理引擎的"大脑"，它决定：

1. **哪些请求进入下一个 batch**
2. **如何分配 KV Cache block**
3. **如何处理 prefill 和 decode 的混合**

### 6.3.1 调度循环

```
while True:
    # 1. 从等待队列取新请求
    new_requests = waiting_queue.get()

    # 2. 检查是否能加入 running batch
    available_blocks = block_manager.free_blocks_count()
    needed_blocks = sum(
        request.needed_blocks() for request in new_requests
    )

    if available_blocks >= needed_blocks:
        # 3. 调度到 running batch
        schedule(new_requests)
    else:
        # 4. 需要抢占（preempt）一些请求
        preempt_requests()
        schedule(new_requests)

    # 5. 执行 batch
    output = execute_model(running_batch)

    # 6. 处理输出
    for seq in output:
        if seq.finished():
            block_manager.free_blocks(seq.id)
        else:
            # 为下一步分配新 block
            block_manager.allocate_block(seq.id)
```

### 6.3.2 Prefill 和 Decode 的混合调度

vLLM 的核心优势之一是**Continuous Batching** — 将 prefill 和 decode 请求混合在同一 batch 中执行。

```
时间 →
Batch 0: [A_prefill, B_prefill]           ← A, B 刚进入
Batch 1: [A_decode, B_decode, C_prefill]   ← C 进入，A,B 在 decode
Batch 2: [A_decode, C_decode, D_prefill]   ← A 快结束
Batch 3: [C_decode, D_decode, E_prefill]   ← A 结束
```

**混合调度的挑战：**

prefill 和 decode 的计算特性不同：

| 阶段 | 计算特性 | 主要瓶颈 |
|------|---------|---------|
| Prefill | 计算密集（compute-bound） | 大量矩阵乘，占满计算单元 |
| Decode | 内存密集（memory-bound） | 读取 KV Cache，计算量小 |

vLLM 通过**分块 prefill（chunked prefill）** 来混合：

```python
class Scheduler:
    def schedule(self):
        running = self.running_batch

        # 把 prefill 请求的 prompt 分成 chunk
        # 每个 chunk 足够小，可以和 decode 请求在一个 batch 里跑
        prefill_chunks = []
        for request in self.waiting_queue:
            for chunk in request.split_into_chunks(chunk_size=512):
                prefill_chunks.append(chunk)

        # 混合调度
        batch = []
        for chunk in prefill_chunks[:max_chunks]:
            batch.append(chunk)
        for seq in running[:max_decode]:
            batch.append(seq)

        return batch
```

## 6.4 vllm-ascend 的调度器优化

vllm-ascend 对 vLLM 的调度器做了两个重要优化：

### 6.4.1 短请求优先调度（Short Request First Scheduler）

```python
# vllm_ascend/core/short_request_first_scheduler.py

class ShortRequestFirstScheduler:
    """短查询优先调度器：优先处理短请求，减少平均延迟。"""
    def schedule(self):
        # 按请求长度排序
        waiting_queue.sort(key=lambda r: r.num_tokens)

        # 优先调度短请求
        short_first = []
        for r in waiting_queue:
            if len(short_first) < max_batch_size:
                short_first.append(r)
            else:
                break

        return short_first
```

**效果：** 短查询的平均响应时间减少，用户体验提升。

### 6.4.2 重计算调度器（Recompute Scheduler）

```python
# vllm_ascend/core/recompute_scheduler.py
class RecomputeScheduler:
    """在 KV Cache 不足时，通过重计算来腾出空间。"""
    def preempt(self, request):
        # 不直接释放 KV Cache
        # 而是标记为"可重计算"
        # 当资源充足时，重新 compute KV Cache
        request.mark_recomputable()
        self.recomputable_requests.append(request)
```

## 6.5 KV Cache 管理策略

### 6.5.1 显存预分配

在 Worker 初始化时，vLLM 会根据配置预分配 KV Cache 使用的显存：

```python
# 配置示例
# --gpu-memory-utilization 0.9 表示使用 90% 的 NPU 显存
# --max-model-len 8192
# --block-size 64

total_memory = torch.npu.get_device_properties(0).total_memory
usable_memory = total_memory * 0.9

# 减去模型权重占用的显存
model_memory = estimate_model_memory()
available_for_cache = usable_memory - model_memory

# 计算可分配的 block 数量
block_size = 64  # 每个 block 存储 64 个 token 的 KV
kv_cache_size = estimate_kv_cache_size(block_size)
num_blocks = available_for_cache // kv_cache_size

# 分配连续的显存空间
num_layers = config.num_hidden_layers
k_cache = torch.empty(
    num_blocks, num_layers, block_size, kv_lora_rank,
    dtype=torch.bfloat16, device="npu"
)
v_cache = torch.empty(
    num_blocks, num_layers, block_size, v_head_dim,
    dtype=torch.bfloat16, device="npu"
)
```

### 6.5.2 滑动窗口 KV Cache

DeepSeekV4 使用滑动窗口注意力（Sliding Window Attention, SWA）：

```python
class SlidingWindowKVCache:
    """只保留最近 W 个 token 的 KV Cache。"""
    def __init__(self, window_size=4096):
        self.window_size = window_size
        self.cache = []

    def append(self, k, v):
        self.cache.append((k, v))
        if len(self.cache) > self.window_size:
            # 丢弃最早的 token
            self.cache.pop(0)

    def get_all(self):
        return list(self.cache)
```

### 6.5.3 KV Cache 量化

为了减少 KV Cache 的显存占用，vllm-ascend 支持 KV Cache 量化：

```
原始 KV Cache: BF16 × 2 bytes
量化后: INT8 × 1 bytes 或 FP8 × 1 bytes

显存减半，但需要额外的量化和反量化计算。
```

详见第 16 章量化方案。

## 6.6 本章总结

- **KV Cache 是显存的主要消耗者**，决定了最大 batch size 和序列长度
- **PagedAttention** 通过 Block 管理实现高效显存利用，类似虚拟内存
- **Scheduler** 负责混合 prefill 和 decode 请求，实现 Continuous Batching
- **分块 prefill** 让 prefill 和 decode 能在同一 batch 中执行
- vllm-ascend 提供**短请求优先调度**和**重计算调度**等优化
- **滑动窗口 KV Cache** 和 **KV Cache 量化**进一步减少显存需求

---

**下一篇：** 第七章：算子层全景
