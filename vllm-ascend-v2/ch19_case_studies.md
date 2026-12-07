# 第19章 实战：端到端性能调优案例

## 19.1 概述

本章通过两个完整的实战案例，展示vllm-ascend性能调优的系统流程。案例覆盖不同的硬件平台和调优目标。

## 19.2 案例1：Llama-3.1-8B在A2上的延迟优化

### 19.2.1 场景描述

- 硬件：Atlas 800I A2 x 1
- 模型：meta-llama/Llama-3.1-8B
- 目标：降低P50和P99延迟
- 场景：在线聊天服务

### 19.2.2 基线性能

```bash
# 初始配置
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-8B \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.9

# 基线结果
TTFT P50: 150ms | P99: 300ms
TPOT P50: 25ms  | P99: 50ms
Throughput: 120 tokens/s
```

### 19.2.3 瓶颈分析

通过Profiling发现：
1. **Decode阶段占70%时间**：Memory-bound特征明显
2. **KV Cache读取占35%**：主要的带宽消耗
3. **Softmax占15%**：Vector Unit上的归约操作

### 19.2.4 优化步骤

**Step 1: 优化KV Cache**

```bash
# 使用FP16精度
--kv-cache-dtype fp16
```
效果：TPOT降低5%

**Step 2: 启用aclgraph**

```bash
# 确保aclgraph启用（默认开启）
--enforce-eager=False  # 不使用Eager模式
```
效果：TPOT降低15%

**Step 3: 调整Batch Size**

```bash
# 减小Batch Size以降低延迟
--max-num-seqs 64
```
效果：TPOT P99降低20%，但Throughput降低10%

**Step 4: 使用ShortRequestFirst调度器**

代码配置：
```python
from vllm_ascend.core.short_request_first_scheduler import ShortRequestFirstScheduler
```
效果：短请求TTFT降低30%

### 19.2.5 优化结果

```bash
# 最终配置
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-8B \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.9 \
    --kv-cache-dtype fp16 \
    --max-num-seqs 64

# 优化后
TTFT P50: 100ms | P99: 200ms  (-33%)
TPOT P50: 18ms  | P99: 35ms   (-28%)
Throughput: 108 tokens/s       (-10%)
```

延迟降低了28-33%，吞吐降低了10%，实现了延迟优先的调优目标。

## 19.3 案例2：DeepSeek-V2在A5上的吞吐优化

### 19.3.1 场景描述

- 硬件：Atlas 950PR (A5) x 4
- 模型：DeepSeek-V2 (MoE + MLA)
- 目标：最大化推理吞吐
- 场景：离线批处理

### 19.3.2 基线性能

```bash
# 初始配置
python -m vllm.entrypoints.openai.api_server \
    --model deepseek-ai/DeepSeek-V2 \
    --tensor-parallel-size 4 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.9

# 基线结果
TTFT: 800ms
Throughput: 450 tokens/s
GPU Memory: 31.5/32 GB (98%)
```

### 19.3.3 瓶颈分析

1. **MoE专家分布不均**：部分Expert负载过高
2. **KV Cache占60%显存**：MLA压缩不够充分
3. **通信瓶颈**：TP通信开销大

### 19.3.4 优化步骤

**Step 1: 启用MLA优化**

A5支持MLA_FLASH和MLAPO_NATIVE_WEIGHTS，使用原生MLA优化：

```bash
# 启用MLA优化（默认行为）
```
效果：KV Cache减少40%

**Step 2: 启用FP8 KV Cache**

```bash
--kv-cache-dtype fp8
```
效果：KV Cache再减少50%，总显存腾出~20%

**Step 3: 启用MegaMoE**

```python
# 利用A5的CANN_MEGAMOE_MXFP能力
# 启用融合MegaMoE算子
```
效果：MoE计算加速~30%

**Step 4: 优化EP分布**

```python
# 使用EPLB负载均衡
from vllm_ascend.distributed.eplb import AscendEplbState
```
效果：Expert间延迟差异减少50%

**Step 5: 启用aclgraph+MM-ReduceScatter融合**

```python
# 启用图融合Pass
# GRAPH_MM_REDUCE_SCATTER_FUSION
```
效果：通信延迟减少20%

### 19.3.5 优化结果

```bash
# 最终配置
python -m vllm.entrypoints.openai.api_server \
    --model deepseek-ai/DeepSeek-V2 \
    --tensor-parallel-size 4 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.95 \
    --kv-cache-dtype fp8 \
    --max-num-seqs 128

# 优化后
TTFT: 650ms            (-19%)
Throughput: 820 tokens/s  (+82%)
GPU Memory: 30.2/32 GB   (94%)
```

吞吐提升了82%，主要来自：
- FP8 KV Cache → 更大的有效的KV Cache容量
- MegaMoE优化 → 更快的MoE计算
- MM-ReduceScatter融合 → 减少通信开销

## 19.4 通用调优检查清单

### 19.4.1 基础检查

- [ ] 使用正确的CANN版本 (9.2.1)
- [ ] 使用正确的PyTorch和TorchNPU版本
- [ ] aclgraph已启用
- [ ] NPU驱动正常

### 19.4.2 配置调优

- [ ] 根据场景选择合适的`gpu_memory_utilization`
- [ ] 根据BLAS/SLA选择Batch Size
- [ ] 选择合适的KV Cache dtype
- [ ] 启用/禁用Chunked Prefill
- [ ] 选择合适的调度器

### 19.4.3 高级调优

- [ ] 检查是否有图融合Pass可用
- [ ] 评估量化方案（FP8/INT8/MXFP8）
- [ ] 评估分布式配置（TP/PP/EP）
- [ ] 启用负载均衡（EPLB）

## 19.5 常见问题与解决方案

### 19.5.1 OOM（Out of Memory）

解决方案：
1. 降低`gpu_memory_utilization`
2. 启用FP8 KV Cache
3. 减少`max_num_seqs`
4. 减少`max_model_len`

### 19.5.2 首次推理慢

原因：aclgraph编译耗时
解决方案：
1. 增加预热请求数
2. 使用静态输入Shape

### 19.5.3 延迟波动大

原因：调度不稳定
解决方案：
1. 使用ShortRequestFirstScheduler
2. 启用Chunked Prefill
3. 调整Batch Size上限

## 19.6 小结

本章通过两个真实案例展示了vllm-ascend性能调优的完整流程。从瓶颈分析到优化实施，从配置调整到高级特性启用，系统化的方法论是成功调优的关键。性能调优永无止境，希望读者能在实践中不断积累经验，探索更多的优化可能性。

---

# 附录

## A. 环境变量速查

| 环境变量 | 说明 | 推荐值 |
|---------|------|--------|
| `ASCEND_RT_VISIBLE_DEVICES` | 可见NPU设备 | `0,1,2,3` |
| `ASCEND_HOME_PATH` | CANN安装路径 | `/usr/local/Ascend` |
| `VLLM_ASCEND_USE_ACL_GRAPH` | 启用aclgraph | `1` |
| `VLLM_ASCEND_KV_CACHE_DTYPE` | KV Cache精度 | `auto` |
| `VLLM_ASCEND_USE_TORCH_COMPILE` | 启用torch.compile | `1` |

## B. 关键配置参数

| 参数 | 说明 | 默认值 | 推荐范围 |
|------|------|--------|---------|
| `--gpu-memory-utilization` | 显存利用率 | 0.9 | 0.8-0.95 |
| `--max-num-seqs` | 最大并发序列数 | 256 | 64-512 |
| `--max-model-len` | 最大上下文长度 | 模型默认 | 4096-32768 |
| `--kv-cache-dtype` | KV Cache精度 | auto | fp16/fp8/auto |
| `--enforce-eager` | 禁用图模式 | False | 调试时开启 |

## C. 参考资源

- vllm-ascend GitHub: https://github.com/vllm-project/vllm-ascend
- vLLM Ascend文档: https://docs.vllm.ai/projects/ascend
- vLLM Ascend Blog: https://vllm-ascend.github.io/blog/
- DeepWiki: https://deepwiki.com/vllm-project/vllm-ascend
- 昇腾社区: https://www.hiascend.com
- HiDevLab: https://hidevlab.huawei.com
