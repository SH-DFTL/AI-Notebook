# 第14章 可观测性与Profiling

## 14.1 概述

可观测性和Profiling是性能调优的基础。vllm-ascend在`vllm_ascend/observability/`和`vllm_ascend/profiler/`目录中实现了完整的监控和分析工具。

## 14.2 可观测性

### 14.2.1 目录结构

```
observability/
├── __init__.py
└── (各种可观测性实现)
```

vllm-ascend的可观测性框架提供：
- 性能指标收集
- 算子级耗时统计
- 内存使用监控
- KV Cache使用率

### 14.2.2 关键指标

| 指标类别 | 指标 | 说明 |
|---------|------|------|
| 吞吐 | Requests/s, Tokens/s | 整体吞吐量 |
| 延迟 | TTFT, TPOT, ITL | 首Token延迟和每个Token延迟 |
| 显存 | HBM使用率, KV Cache使用率 | 内存压力 |
| 批处理 | Batch Size, 序列数 | 调度效率 |
| 算子 | 算子耗时, 算子占比 | 计算热点 |

## 14.3 Profiling工具

### 14.3.1 Torch NPU Profiler

vllm-ascend通过`torch_npu.profiler`进行Profiling：

```python
# vllm_ascend/profiler/ 目录
from torch_npu.profiler import dynamic_profile as dp

# 动态Profiling
dp.start()
# ... 执行推理 ...
dp.stop()
# 生成Profiling报告
```

### 14.3.2 配置

```python
# vllm_ascend/profiling_config.py
# Profiling配置管理

class ProfilingConfig:
    enable_profiling: bool
    profiling_path: str
    trace_level: str  # "level0", "level1", "level2"
```

### 14.3.3 npu-smi健康检查

vllm-ascend Worker内置了基于npu-smi的健康检查：

```python
# worker/worker.py
def check_health(self):
    result = subprocess.run(
        ["npu-smi", "info", "-i", str(card_id), "-t", "health"]
    )
    # 解析Health状态
```

## 14.4 性能分析方法

### 14.4.1 热点分析

1. **算子级Profiling**: 识别耗时最长的算子
2. **流水线分析**: 识别Prefill/Decode的瓶颈
3. **通信分析**: 识别分布式通信的瓶颈

### 14.4.2 内存分析

1. **显存分配跟踪**: 监控HBM分配和释放
2. **KV Cache使用率**: 优化Block分配策略
3. **碎片分析**: 识别内存碎片问题

## 14.5 日志系统

```python
# vllm_ascend/logger.py
# 统一日志管理
```

## 14.6 性能基准测试

推荐的性能基准测试方法：
1. 使用固定的Model + Dataset进行多次测试
2. 关注P50/P95/P99延迟
3. 关注Throughput (tokens/s)
4. 关注TTFT (Time to First Token)

## 14.7 小结

可观测性和Profiling是性能调优的基础。通过系统化的指标收集和分析，可以快速定位性能瓶颈，指导后续的优化工作。
