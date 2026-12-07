# 第16章 内存优化与显存管理

## 16.1 概述

显存（HBM）是昇腾NPU最宝贵的资源之一。在LLM推理中，模型权重、KV Cache、中间激活都竞争有限的显存。本章介绍vllm-ascend的内存优化策略。

## 16.2 显存使用分析

### 16.2.1 显存占用分布

```
NPU HBM (以32GB为例):
+------------------------+
| 模型权重: 16GB (50%)  |
| KV Cache: 12GB (37%)  |
| 中间激活: 2GB (6%)   |
| 其他: 2GB (7%)        |
+------------------------+
```

实际分布取决于模型大小、Batch Size、上下文长度等因素。

### 16.2.2 显存计算

```python
# 模型权重显存
weight_memory = num_parameters * bytes_per_param * quantization_ratio

# KV Cache显存
kv_cache_per_layer = 2 * num_blocks * block_size * num_heads * head_dim
total_kv_cache = kv_cache_per_layer * num_layers

# 总显存需求
total_memory = weight_memory + total_kv_cache + activation_memory + overhead
```

## 16.3 内存池管理

### 16.3.1 CaMem分配器

vllm-ascend使用CaMem（Cache-Aware Memory）分配器管理NPU显存：

```python
# device_allocator/camem.py
class CaMemAllocator:
    def __init__(self, device, mem_pool_size):
        # 预分配大块显存池
        self.pool = self._allocate_pool(mem_pool_size)

    def allocate(self, size):
        # 从池中分配
        return self.pool.allocate(size)

    def free(self, ptr):
        # 释放回池中
        self.pool.free(ptr)
```

优势：
- 减少显存碎片
- 加速分配/释放操作
- 支持大块连续分配

### 16.3.2 睡眠模式管理

```python
# device_allocator/sleep_mem_optimized.py
class SleepWakeupManager:
    # 管理NPU的睡眠/唤醒状态
    # 在低负载时让NPU进入低功耗状态
    def sleep(self):
        pass

    def wakeup(self):
        pass
```

## 16.4 KV Cache优化

### 16.4.1 数据类型优化

```python
# 选择KV Cache的数据类型
kv_cache_options = {
    "fp16": 2 bytes/element,   # 标准精度
    "fp8": 1 byte/element,     # A3/A5支持，50%节省
    "fp8_e5m2": 1 byte/element,# A5支持，更大动态范围
}
```

### 16.4.2 缓存卸载（Cache Offload）

当显存不足时，将不活跃的KV Cache卸载到CPU内存：

```python
# sfa_kv_offload.py 和 sparse_kv_offload/
# 支持异步卸载和按需加载

class KVOffloadManager:
    def offload(self, cache_block):
        # 异步复制到CPU内存
        # 释放NPU内存
        pass

    def reload(self, cache_block):
        # 异步从CPU加载回NPU
        pass
```

### 16.4.3 前缀缓存共享

相同Prompt前缀的KV Cache共享，减少重复计算和存储：

```python
# Prefix Caching
# 自动检测公共前缀
# 共享前缀的KV Cache块
```

## 16.5 激活内存优化

### 16.5.1 激活检查点（Activation Checkpointing）

在训练场景中，通过丢弃中间激活并在反向传播时重计算来节省显存。推理场景中通常不需要。

### 16.5.2 Paged激活

vLLM的Paged思想也可以扩展到激活值管理。

## 16.6 内存配置调优

### 16.6.1 gpu_memory_utilization

```bash
# 控制显存利用率，默认0.9
--gpu-memory-utilization 0.85
```

减小此值：保留更多显存给其他用途
增大此值：更多显存给KV Cache，支持更长上下文

### 16.6.2 max_num_seqs

```bash
# 控制最大并发序列数
--max-num-seqs 256
```

增大此值：提高吞吐，但增加显存压力
减小此值：降低显存压力，但可能降低吞吐

### 16.6.3 swap_space

```bash
# 控制CPU交换空间（用于KV Offload）
--swap-space 16  # 单位GB
```

## 16.7 显存碎片管理

### 16.7.1 分页机制减少碎片

PagedAttention的分页机制是减少内存碎片的关键：
- 内部碎片：每一页最后可能浪费几个Token的空间
- 外部碎片：分页消除了大块连续内存需求

vllm-ascend通过`SCATTER_ND_CACHE_STORE`能力在昇腾上支持分页KV Cache。

### 16.7.2 内存回收

```python
# 定期回收空闲内存块
def reclaim_unused_memory():
    # 1. 扫描空闲块列表
    # 2. 合并相邻空闲块
    # 3. 释放大块空闲内存
```

## 16.8 小结

内存优化是vllm-ascend性能调优的关键。通过CaMem分配器、KV Cache数据类型优化、Cache Offload、前缀缓存共享等技术，可以在有限的NPU显存中最大化推理吞吐和上下文长度。
