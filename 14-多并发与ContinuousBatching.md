# 第十四章：多并发与 Continuous Batching

> 让服务同时服务成百上千个请求

---

## 14.1 为什么需要 Concurrent Batching？

大模型推理的一个特点是**逐 token 生成**。一个请求可能需要多次 iteration：

```
请求 A: 生成 256 个 token → 256 次 forward
请求 B: 生成 128 个 token → 128 次 forward

如果串行处理：
  时间 = 256 + 128 = 384 次 iteration

如果并发 batching：
  时间 ≈ max(256, 128) = 256 次 iteration
```

没有 batching 时，一张 NPU 卡一次只能服务一个请求的 decode 阶段，利用率极低。

## 14.2 Continuous Batching

vLLM 的核心创新：**在每个 iteration 结束时重新调度**，而不是等整个 batch 完成。

```python
# 传统 batching（静态）
batch = [A, B, C]
for iteration in range(max_len):
    # 所有请求一起跑，直到最慢的完成
    batch.run_one_step()
    A.finish()
    B.finish()
    C.finish()

# Continuous Batching（动态）
while True:
    batch = scheduler.schedule()  # 每次重新调度
    if not batch:
        break
    outputs = engine.execute(batch)
    for seq in outputs:
        if seq.finished():
            scheduler.free_sequence(seq)
        else:
            scheduler.add_to_running(seq)
    # 新请求可以立即加入下一个 batch
    scheduler.add_new_requests(waiting_queue)
```

## 14.3 调度策略

```python
# vllm_ascend/core 中的调度器
class Scheduler:
    def schedule(self):
        running = self.running_queue
        waiting = self.waiting_queue

        batch = []
        max_batch_size = self.calculate_max_batch()

        # 1. 优先调度 decode 阶段的请求
        for seq in running:
            if len(batch) < max_batch_size:
                batch.append(seq)

        # 2. 如果有剩余 slot，加入 prefill 请求
        remaining = max_batch_size - len(batch)
        for seq in waiting[:remaining]:
            batch.append(seq)
            waiting.remove(seq)

        return batch
```

vllm-ascend 实现了 **短请求优先调度器**：

```python
class ShortRequestFirstScheduler:
    """优先处理短请求，降低平均延迟。"""
    def schedule(self):
        waiting.sort(key=lambda r: r.num_tokens)
        # 短请求先进入 batch
```

## 14.4 抢占（Preemption）

当显存不足时，Scheduler 需要抢占一些请求：

```python
class Scheduler:
    def preempt(self):
        """显存不足时抢占请求。"""
        # 选择抢占的请求（通常是最新的）
        victim = self.running_queue.pop()

        # 两种抢占方式：
        if self.config.preemption_mode == "swap":
            # 将 KV Cache 交换到 CPU 内存
            self.cpu_cache.store(victim)
            victim.state = "swapped"
        else:
            # 直接丢弃 KV Cache（需要时重新计算）
            self.block_manager.free(victim)
            victim.state = "recompute"

        self.swapped_queue.append(victim)
```

**交换到 CPU vs 重计算：**

| 方式 | 优点 | 缺点 |
|------|------|------|
| Swap to CPU | 保留 KV Cache | CPU ↔ NPU 传输慢，带宽有限 |
| Recompute | 无需额外显存 | 需要重新计算 KV Cache |

## 14.5 分块 Prefill（Chunked Prefill）

当 prefill 和 decode 混合时，长 prefill 会阻塞 decode：

```python
class ChunkedPrefill:
    """将长 prompt 分成小块，和小 batch 的 decode 混合。"""
    CHUNK_SIZE = 512  # token

    def process_prefill(self, request):
        for chunk in request.chunk(self.CHUNK_SIZE):
            # 在 batch 中作为一个"伪 decode"请求
            yield chunk

    def schedule(self):
        batch = []
        # 加入 decode 请求
        for seq in self.running:
            batch.append(seq)

        # 加入 prefill chunk
        for chunk in self.prefill_chunks:
            if len(batch) < max_batch:
                batch.append(chunk)

        return batch
```

## 14.6 本章总结

- **Continuous Batching** 在每个 iteration 结束时重新调度
- 支持 **prefill + decode 混合调度**
- **抢占**机制在显存不足时保护关键请求
- **分块 Prefill** 避免长 prompt 阻塞其他请求
- vllm-ascend 提供**短请求优先**等优化调度策略

---

**下一篇：** 第十五章：性能优化专题
