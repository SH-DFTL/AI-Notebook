# 第17章 调度器策略与Batch优化

## 17.1 概述

调度器（Scheduler）是vLLM推理引擎的决策核心。它决定每次前向传播处理哪些序列、如何处理新到达的请求、以及如何管理KV Cache资源。vllm-ascend在`vllm_ascend/core/`中实现了多种调度策略。

## 17.2 调度器架构

### 17.2.1 调度流程

```
请求队列 (Waiting Queue)
  |
  v
调度器 (Scheduler)
  ├─> 选择待处理的序列
  ├─> 分配KV Cache块
  ├─> 构建Batch
  └─> 输出给ModelRunner
      |
      v
模型执行 (ModelRunner)
  |
  v
输出队列 (Running Queue -> Finished)
```

### 17.2.2 三种调度器

vllm-ascend实现了三种调度器：

1. **Batch Job Aware Scheduler**
   - 文件名: `batch_job_aware_scheduler.py`
   - 特点: 感知Batch作业的调度策略
   - 适用: 常规推理场景

2. **Short Request First Scheduler**
   - 文件名: `short_request_first_scheduler.py`
   - 特点: 短请求优先处理
   - 适用: 延迟敏感场景

3. **Dyntra LB Scheduler**
   - 文件名: `dyntra_lb_scheduler.py`
   - 特点: 动态传输负载均衡
   - 适用: 分布式场景

## 17.3 Batch优化

### 17.3.1 连续批处理（Continuous Batching）

Continuous Batching是vLLM的核心创新之一。其核心思想是：每次前向传播可以随时加入新序列、移除已完成序列。

```
传统批处理:
时间 →
[Req1 Req2 Req3] [等待] [Req4 Req5 Req6]

连续批处理:
时间 →
[Req1 Req2] [Req1 Req3] [Req2 Req4] [Req5 Req6]
```

### 17.3.2 Batch Size优化

Batch Size对性能的影响：

| Batch Size | 场景 | 吞吐 | 延迟 |
|-----------|------|------|------|
| 小 (1-4) | 延迟敏感 | 低 | 低 |
| 中 (8-32) | 平衡 | 中 | 中 |
| 大 (64-256) | 吞吐优先 | 高 | 高 |

适当的Batch Size取决于：
- NPU HBM大小
- 模型大小
- 请求输入/输出长度分布
- 延迟SLA要求

### 17.3.3 Chunked Prefill

当有长Prompt需要处理时，可以将其拆分为多个Chunk，与其他Decode请求混合调度：

```python
# CHUNKED_PREFILL_PHASE_SPLIT (A3/A5能力)
# 将混合Chunked Prefill批次拆分为独立的Prefill和Decode调用

# 优点：
# 1. Prefill和Decode互不阻塞
# 2. 更细粒度的调度
# 3. 减少Decode阶段的延迟波动
```

## 17.4 调度策略选择

### 17.4.1 延迟优先策略

```python
# 使用 ShortRequestFirstScheduler
# - 短请求优先处理
# - 最小化用户体验到的延迟
# - 适用于聊天、交互式应用
```

### 17.4.2 吞吐优先策略

```python
# 使用 BatchJobAwareScheduler
# - 最大化Batch Size
# - 增加KV Cache复用
# - 适用于离线批处理
```

### 17.4.3 混合调度

不可忽视的折中方案：
```python
# 自动调整Batch Size
# 根据当前负载动态切换调度策略
```

## 17.5 请求插入策略

### 17.5.1 Prefill优先

新到达的请求优先进入Prefill阶段：

优点：
- 减少TTFT
- 改善用户体验

缺点：
- 可能打断Decode的连续执行
- 降低整体吞吐

### 17.5.2 Decode优先

正在Decode的序列优先，新请求排队等待：

优点：
- 稳定的Decode延迟
- 较高的整体吞吐

缺点：
- TTFT较高
- 长Prompt请求等待时间长

## 17.6 Block管理

Block Manager负责KV Cache物理块的分配和回收：

```python
class BlockManager:
    def __init__(self, num_blocks, block_size):
        self.free_blocks = set(range(num_blocks))
        self.allocated_blocks = {}

    def allocate(self, num_blocks):
        # 从空闲池中分配
        pass

    def free(self, seq_id):
        # 释放序列占用的块
        pass
```

## 17.7 调度器配置调优

### 17.7.1 关键参数

| 参数 | 作用 | 推荐值 |
|------|------|--------|
| max_num_seqs | 最大序列数 | 根据显存调整，通常128-512 |
| max_num_batched_tokens | 每批最大Token数 | 根据模型调整 |
| block_size | KV Cache块大小 | 16或32 |

### 17.7.2 调优建议

1. **延迟敏感场景**：减少max_num_seqs，使用ShortRequestFirstScheduler
2. **吞吐优先场景**：增大max_num_seqs，使用BatchJobAwareScheduler
3. **长上下文场景**：增加block_size，减少块管理开销

## 17.8 小结

调度器策略和Batch优化直接影响推理吞吐和延迟。vllm-ascend提供了多种调度器实现，可以根据不同的业务需求选择合适的策略。通过合理的Batch Size配置和Chunked Prefill等高级特性，可以在吞吐和延迟之间找到最佳平衡点。
