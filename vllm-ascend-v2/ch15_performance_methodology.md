# 第15章 性能分析方法论

## 15.1 概述

性能调优是一个系统化的工程。本章介绍vllm-ascend性能调优的系统方法论，帮助读者建立系统化的调优思维。

## 15.2 性能分析框架

### 15.2.1 四步分析法

```
Step 1: 建立基线
├─> 使用标准配置运行基准测试
├─> 记录关键指标 (Throughput, Latency, Memory)
└─> 确认测量方法的可重复性

Step 2: 识别瓶颈
├─> 分析Prefill vs Decode耗时
├─> 识别计算密集型 vs 访存密集型阶段
├─> 使用Profiling定位热点算子

Step 3: 制定方案
├─> 针对瓶颈选择合适的优化技术
├─> 评估优化方案的成本和收益
└─> 制定实施计划

Step 4: 迭代验证
├─> 实施优化
├─> 对比基线验证效果
└─> 回退无效优化，继续尝试
```

### 15.2.2 Roofline分析

Roofline模型用于分析计算密集度和访存密集度：

```
Performance (FLOPS)
  ^
  |  --- 计算密集区 (Compute-bound)
  | /    解决方案: 提高计算利用率
  |/
  +-------> 访存密集区 (Memory-bound)
             解决方案: 减少访存，提高缓存命中率
```

- **Prefill阶段**: 通常在计算密集区（Cube Bound）
- **Decode阶段**: 通常在访存密集区（Memory Bound）

## 15.3 关键性能指标

### 15.3.1 吞吐指标

| 指标 | 公式 | 意义 |
|------|------|------|
| Request Throughput | requests / second | 系统处理能力 |
| Token Throughput | tokens / second | 生成速度 |
| Throughput per User | tokens / second / user | 用户体验 |

### 15.3.2 延迟指标

| 指标 | 含义 | 目标 |
|------|------|------|
| TTFT | 首Token延迟 | < 500ms |
| TPOT | 每Token输出时间 | < 50ms |
| ITL | 帧间延迟 (Token间) | < 100ms |
| P99 Latency | 99分位延迟 | 保证SLA |

### 15.3.3 资源利用率

| 指标 | 含义 |
|------|------|
| 显存利用率 | HBM使用量/总量 |
| Cube利用率 | Cube Unit计算单元使用率 |
| 显存带宽利用率 | 实际带宽/理论峰值带宽 |
| 通信带宽利用率 | 实际通信带宽/理论峰值 |

## 15.4 瓶颈诊断

### 15.4.1 常见瓶颈模式

| 症状 | 可能原因 | 诊断方法 |
|------|---------|---------|
| Prefill慢 | Cube利用率低 | Profiling查看Cube占用率 |
| Decode慢 | HBM带宽瓶颈 | 检查内存带宽利用率 |
| 显存溢出 | KV Cache过大 | 检查KV Cache使用量 |
| 通信慢 | HCCS带宽不足 | 检查通信带宽利用率 |
| 延迟波动 | 调度问题 | 检查Batch Size变化 |

### 15.4.2 vllm-ascend特有瓶颈

1. **aclgraph编译耗时**: 首次推理延迟高
2. **NZ格式转换**: 权重格式转换开销
3. **自定义算子开销**: C++扩展调用开销
4. **量化反量化开销**: FP8/INT8的scale计算

## 15.5 配置探测

### 15.5.1 关键配置项

```python
# ascend_config.py 中的关键配置
kv_cache_dtype: str           # KV Cache精度
use_acl_graph: bool           # 是否启用aclgraph
use_torch_compile: bool       # 是否启用torch.compile
max_num_seqs: int             # 最大Batch序列数
max_model_len: int            # 最大上下文长度
gpu_memory_utilization: float # 显存利用率
```

### 15.5.2 环境变量

```python
# envs.py 中的关键环境变量
VLLM_ASCEND_KV_CACHE_DTYPE    # KV Cache精度
VLLM_ASCEND_USE_ACL_GRAPH     # 启用aclgraph
VLLM_ASCEND_USE_TORCH_COMPILE # 启用torch.compile
```

## 15.6 性能调优工具链

### 15.6.1 推荐工具

| 工具 | 用途 | 命令 |
|------|------|------|
| torch_npu.profiler | 算子级Profiling | 代码内调用 |
| npu-smi | 设备监控 | `npu-smi info` |
| vllm benchmark | 基准测试 | `python benchmarks/benchmark_latency.py` |
| perf | 系统级分析 | `perf top` |

### 15.6.2 基准测试脚本

```bash
# 延迟基准测试
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-8B \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.9

# 使用benchmark脚本
python benchmarks/benchmark_latency.py \
    --model meta-llama/Llama-3.1-8B \
    --batch-size 1 2 4 8 \
    --input-len 512 --output-len 128
```

## 15.7 小结

系统化的性能分析方法论是vllm-ascend调优的基础。通过建立基线、识别瓶颈、制定方案、迭代验证的四步法，结合Roofline分析和关键指标的监控，可以高效定位和解决性能问题。
