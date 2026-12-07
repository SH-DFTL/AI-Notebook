# 第10章 KV Cache管理：分配、放置与调度

## 10.1 概述

KV Cache是LLM推理中最关键的中间数据，也是最大的显存占用者。vllm-ascend在`vllm_ascend/core/`目录中实现了完整的KV Cache管理机制。

## 10.2 KV Cache管理目录

```
core/
├── __init__.py
├── kv_cache_interface.py      # KV Cache接口定义
├── kv_cache_config_builder.py # Cache配置构建器
├── kv_cache_placement.py      # Cache放置策略
├── kv_cache_compat.py         # Cache兼容性
├── kv_cache_dtype_handlers.py # Cache数据类型处理
├── single_type_kv_cache_manager.py  # 单类型Cache管理器
├── scheduler_output.py        # 调度器输出
├── batch_job_aware_scheduler.py     # Batch作业感知调度
├── short_request_first_scheduler.py # 短请求优先调度
├── dyntra_lb_scheduler.py     # 动态传输负载均衡
└── recompute_scheduler.py     # 重计算调度
```

## 10.3 KV Cache架构

### 10.3.1 基本结构

```
KV Cache = Layer x [Key Cache, Value Cache]
其中
- Key Cache: num_blocks x block_size x num_heads x head_dim
- Value Cache: num_blocks x block_size x num_heads x head_dim
- block_size: 通常为16或32 Token
```

### 10.3.2 分页管理

vllm-ascend继承了vLLM的PagedAttention实现，使用Block Table管理物理块：

```
逻辑块表 (Block Table):
Seq A: [Block 3, Block 7, Block 12, ...]

物理块 (NPU HBM):
Block 0: [Token 0-15 K/V of Seq B]
Block 1: [Token 16-31 K/V of Seq B]
Block 2: [Token 32-47 K/V of Seq B]
Block 3: [Token 0-15 K/V of Seq A]
...
```

## 10.4 KV Cache配置

### 10.4.1 缓存配置构建器

```python
# kv_cache_config_builder.py
# 根据模型配置和硬件能力构建KV Cache配置

def get_kv_cache_config_builder(vllm_config, ...):
    # 1. 确定Cache dtype (FP16/BF16/FP8)
    # 2. 确定Block Size
    # 3. 确定Cache Layer个数
    # 4. 计算总Cache大小
    # 5. 返回配置
```

### 10.4.2 数据类型处理

```python
# kv_cache_dtype_handlers.py
# 根据HardwareProfile选择合适的Cache数据类型
# - FP16: 通用精度
# - BF16: A3+推荐精度
# - FP8 (E4M3/E5M2): A5支持的低精度缓存
```

## 10.5 Cache放置策略

### 10.5.1 物理放置

`kv_cache_placement.py`实现Cache在NPU内存中的放置优化：

```python
class KVPPPhysicalCachePlan:
    # KV Cache的物理放置方案
    # 在多卡场景中，决定Cache放在哪个NPU上
    pass

def create_kvpp_cache_allocation_plan(...):
    # 创建多卡Cache分配计划
    pass
```

### 10.5.2 层间Cache布局

```python
# kv_cache_compat.py
class KVCacheGroupSpec:
    # 层组Cache规格
    # 支持Sliding Window等高级Cache模式
    pass

def get_group_layer_layouts(...):
    # 获取层组布局
    pass
```

## 10.6 高级Cache特性

### 10.6.1 KV Cache Offload

当显存不足时，将不活跃序列的KV Cache卸载到Host内存：

```python
# 通过 sfa_kv_offload.py 实现
# 卸载不活跃的KV Cache，需要时再加载回NPU
```

### 10.6.2 前缀缓存（Prefix Caching）

多个请求共享相同前缀时，复用前缀部分的KV Cache：

```python
# 相同Prompt前缀的KV Cache可以被多个请求共享
# 大幅减少Prefill计算量
```

### 10.6.3 ENGram压缩缓存

A5平台支持ENGram（Enhanced Gram）压缩缓存：

```python
# 通过ENGRAM_UNROTATED_GATE和ENGRAM_MXFP8能力实现
# 使用更高效的压缩格式存储KV Cache
```

### 10.6.4 分布式KV Cache转移

在多卡场景中，KV Cache可以在不同设备间转移：

```python
# vllm_ascend/distributed/kv_transfer/
# 支持异步KV Cache转移
```

## 10.7 调度器与Cache

调度器（Scheduler）在决定哪些序列参与推理时，需要考虑KV Cache的状态：

```python
class Scheduler:
    def schedule(self):
        # 1. 检查可用KV Cache块
        # 2. 优先调度不需要新分配Cache块的序列
        # 3. 决定何时预取KV Cache
```

## 10.8 小结

KV Cache管理是LLM推理性能和容量的关键瓶颈。vllm-ascend通过分页管理、数据类型优化、Cache Offload、前缀共享等技术，在有限的NPU显存中最大化推理吞吐。
