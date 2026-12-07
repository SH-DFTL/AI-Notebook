# 第11章 分布式推理：TP、PP、EP与MoE

## 11.1 概述

分布式推理是将大模型切分到多个NPU上并行计算的关键技术。vllm-ascend在`vllm_ascend/distributed/`目录中实现了完整的分布式支持。

## 11.2 分布式目录结构

```
distributed/
├── __init__.py
├── parallel_state.py                 # 并行状态管理
├── utils.py                          # 工具函数
├── kvpp.py                           # KV Cache并行
├── device_communicators/             # 设备通信
├── ec_transfer/                      # EC (Error Correction) 传输
├── eplb/                             # 专家并行负载均衡
├── expert_transfer/                  # 专家传输
├── kv_transfer/                      # KV Cache传输
│   ├── kv_pool/                      # KV池
│   │   └── ascend_store/             # Ascend存储后端
│   └── sparse_kv_offload/            # 稀疏KV卸载
└── weight_transfer/                  # 权重传输
```

## 11.3 并行策略概览

### 11.3.1 三种并行策略

```
张量并行 (TP):
将每个张量沿head/feature维度切分到多个NPU
每个NPU计算部分结果，通过All-Reduce合并
适用：注意力层和FFN层的计算拆分

流水线并行 (PP):
将模型层均匀分配到多个NPU
每个NPU计算部分Layer，结果传递到下一个NPU
适用：层数较多的模型

专家并行 (EP):
MoE模型的专家分布到不同NPU
每个Token只路由到对应的NPU
适用：MoE架构（DeepSeek, Qwen-MoE等）
```

### 11.3.2 通信模式

| 并行类型 | 通信操作 | 通信量 | 延迟敏感度 |
|---------|---------|-------|-----------|
| TP | All-Reduce / ReduceScatter | 大 | 高 |
| PP | P2P Send/Recv | 小 | 中 |
| EP | All-to-All | 中等 | 中 |

## 11.4 并行状态管理

```python
# parallel_state.py
# 管理所有并行配置的状态

# 关键参数
tp_size = parallel_config.tensor_parallel_size
pp_size = parallel_config.pipeline_parallel_size
ep_size = parallel_config.expert_parallel_size

# 初始化分布式环境
def init_ascend_model_parallel(parallel_config, engram_config):
    # 1. 创建通信组
    tp_group = get_tp_group()
    pp_group = get_pp_group()
    ep_group = get_expert_parallel_group()
    # 2. 初始化集合通信（HCCS）
    init_distributed_environment(...)
```

## 11.5 通信优化

### 11.5.1 HCCS互联

昇腾NPU之间的高速互联使用HCCS（Huawei Cache Coherence System）：

```python
# 算子通信融合
# vllm_ascend/compilation/passes/mm_reduce_scatter_fusion_pass.py
# 矩阵乘+ReduceScatter融合，减少通信延迟
```

### 11.5.2 MC2 层次化通信

```python
# MC2_HIERARCHY_COMM (A5能力)
# 层次化矩阵乘通信，优化TP场景
```

### 11.5.3 EC传输

`ec_transfer/`目录实现了纠错码传输机制，提高分布式通信的可靠性。

## 11.6 专家并行（EP）

### 11.6.1 EP负载均衡

```python
# eplb/eplb_state.py
# AscendEplbState - 专家并行负载均衡状态管理器

class AscendEplbState:
    def balance_experts(self, expert_loads):
        # 1. 收集各Expert的负载统计
        # 2. 计算最优分配方案
        # 3. 重新分配Expert到各NPU
```

### 11.6.2 MoE通信策略

根据`HardwareProfile`的`moe_comm_policy`选择：

| 策略 | 平台 | 说明 |
|------|------|------|
| CAPACITY_AND_WORLD_SIZE | A5 | 基于容量和World Size的通信 |

### 11.6.3 专家传输

```python
# expert_transfer/
# MoE推理中，Token路由到对应Expert所在的NPU
# 支持异步专家传输
```

## 11.7 KV Cache并行

### 11.7.1 KVPP (KV Cache Pipeline Parallel)

`kvpp.py`实现了KV Cache在流水线并行场景下的管理：

```python
# kv_cache_placement.py
# 为PP场景分配KV Cache
def create_kvpp_cache_allocation_plan(...):
    # 确定每个PP stage需要存储的KV Cache
    pass
```

### 11.7.2 分布式KV Transfer

```python
# kv_transfer/ 目录
# 跨NPU的KV Cache异步传输
# 支持稀疏KV卸载（sparse_kv_offload/）
```

## 11.8 大规模部署指南

### 11.8.1 4卡配置示例

```
4 x Atlas 800I A2:
- TP=4, PP=1, EP=1: 标准4卡并行
- TP=2, PP=2: 结合TP和PP
- TP=1, PP=1, EP=4: MoE专家并行
```

### 11.8.2 大规模EP部署

vllm-ascend v0.9.1+支持大规模Expert Parallelism（EP）部署，适用于DeepSeek等超大MoE模型。

## 11.9 小结

分布式推理是支持超大模型推理的关键技术。vllm-ascend通过TP、PP、EP三种并行策略的组合，结合HCCS高速互联和通信优化，实现了昇腾集群上的高效分布式推理。
