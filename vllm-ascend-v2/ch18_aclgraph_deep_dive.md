# 第18章 aclgraph深度优化

## 18.1 概述

aclgraph是vllm-ascend性能优化的核心工具。它通过将一系列CANN算子调用编译为单个计算图，消除了CPU Launch开销，并提供了算子融合的机会。本章深入探讨aclgraph的优化技术。

## 18.2 aclgraph的性能收益

### 18.2.1 CPU Launch开销消除

在非图执行模式下，每个算子调用都需要：
1. CPU端构建算子描述（Kernel Launch Parameters）
2. 将描述提交到NPU的Command Queue
3. NPU端解析和执行算子

对于包含数百个算子的Transformer Layer，Launch开销累积可达数十毫秒。

图执行模式下，所有算子被编译为单个图，Launch开销只发生一次：

```python
# 非图执行: tokens/s ~ 800
for layer in layers:
    for op in layer.ops:
        launch_kernel(op)  # 每次都需要Launch

# 图执行: tokens/s ~ 900+
graph = capture_graph(layers)  # 一次性编译
for step in range(num_steps):
    graph.replay()  # 零Launch开销
```

### 18.2.2 算子融合

图编译过程中，相邻的算子可以融合：

```python
# 融合前:
# MatMul -> Add -> Reshape -> Transpose -> Softmax -> MatMul
# 6次HBM读写

# 融合后:
# FusedFlashAttention
# 2次HBM读写 (输入+输出)
```

## 18.3 aclgraph配置

### 18.3.1 启用配置

```python
# ascend_config.py
use_acl_graph: bool = True  # 默认启用

# 环境变量
VLLM_ASCEND_USE_ACL_GRAPH=1
```

### 18.3.2 图类型选择

| 图类型 | 文件 | 适用场景 |
|--------|------|---------|
| 基础aclgraph | `acl_graph.py` | 标准推理 |
| 可中断图 | `breakable_aclgraph.py` | 动态Batch场景 |
| 可更新图 | `updatable_graph.py` | 需要动态更新参数的场景 |

## 18.4 图融合Pass详解

### 18.4.1 MM-ReduceScatter融合

```python
# passes/mm_reduce_scatter_fusion_pass.py
# 在TP并行中，矩阵乘后通常需要ReduceScatter通信
# 融合后：MM的计算结果直接送入ReduceScatter通信缓冲区
# 避免了中间结果的HBM写入和读取

# 必要条件: GRAPH_MM_REDUCE_SCATTER_FUSION
```

性能收益：TP场景下可减少15-25%的通信延迟。

### 18.4.2 Norm-Quant融合

```python
# passes/norm_quant_fusion_pass.py
# LayerNorm/RMSNorm后跟上量化操作时融合
# 将归一化和量化合并为一次计算
# 减少一次HBM读写
```

### 18.4.3 QK Norm-RoPE融合

```python
# passes/qknorm_rope_fusion_pass.py
# Attention中QK的归一化和RoPE旋转融合
# 减少中间Tensor的分配和写入
```

### 18.4.4 乘法加法融合

```python
# passes/muls_add_pass.py
# 多个element-wise乘法和加法操作融合
# 减少HBM访问次数
```

### 18.4.5 Noop消除

```python
# passes/noop_elimination.py
# 消除没有实际计算效果的算子
# 例如：形状不变的Reshape、Identity操作等
```

## 18.5 可中断图（Breakable AclGraph）

当Batch配置需要动态变化时，可中断图发挥作用：

```python
class BreakableAclGraph:
    def execute(self, scheduler_output):
        # 1. 检查是否需要中断
        if self.is_interruption_needed(scheduler_output):
            # 2. 中断当前图执行
            self.interrupt()
            # 3. 处理中断后的调度输出
            return self.process_interrupted(scheduler_output)

        # 4. 正常图执行
        return self.graph.replay()
```

适用场景：
- 新请求到达需要插入Batch
- 序列完成需要从Batch中移除
- 优先级调度需要重新排序

## 18.6 可更新图（Updatable AclGraph）

当模型参数需要动态更新时，可更新图避免重新编译：

```python
class UpdatableGraph:
    def update_weight(self, layer_id, new_weight):
        # 只更新指定层的权重
        # 不需要重新编译整个图
        self.graph.update_parameter(f"layer_{layer_id}.weight", new_weight)
```

适用场景：
- LoRA权重热更新
- 连续批处理中权重变化

## 18.7 图编译调试

### 18.7.1 编译日志

```bash
# 设置环境变量查看图编译详细信息
export ACL_GRAPH_DIR=/path/to/graph_dump
```

### 18.7.2 常见问题

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| 图编译失败 | 算子不兼容 | 检查算子是否支持图模式 |
| 图执行错误 | 输入Shape变化 | 确保输入Shape静态化 |
| 性能不升反降 | 图编译开销 | 增加预热步数 |

## 18.8 aclgraph vs torch.compile

vllm-ascend同时支持aclgraph和torch.compile：

| 特性 | aclgraph | torch.compile |
|------|---------|--------------|
| 原理 | CANN图编译 | PyTorch JIT编译 |
| 支持平台 | 所有Ascend | Ascend (通过Meta注册) |
| 算子融合 | 支持 | 支持 |
| 动态Shape | 有限支持 | 有限支持 |
| 调试难度 | 中等 | 较高 |

## 18.9 小结

aclgraph是vllm-ascend性能优化的核心工具。通过图编译消除CPU Launch开销、算子融合减少HBM访问、可中断图支持动态Batch等机制，可以显著提升推理性能。正确配置和使用aclgraph是昇腾NPU性能调优的关键技能。
