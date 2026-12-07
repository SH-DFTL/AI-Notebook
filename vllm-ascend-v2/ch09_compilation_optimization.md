# 第9章 编译优化：aclgraph与图融合

## 9.1 概述

编译优化是vllm-ascend性能优化的关键手段。通过将多个算子组合为一个计算图（aclgraph），可以消除CPU Launch开销、实现算子融合、优化内存使用。

## 9.2 aclgraph架构

aclgraph是CANN提供的图编译机制，类似于CUDA Graph。vllm-ascend在`vllm_ascend/compilation/`目录中封装了完整的图管理功能。

### 9.2.1 目录结构

```
compilation/
├── __init__.py
├── acl_graph.py               # 基础aclgraph封装
├── breakable_aclgraph.py      # 可中断的图执行
├── updatable_graph.py         # 支持参数更新的动态图
├── compiler_interface.py      # 编译接口抽象
├── graph_fusion_pass_manager.py  # 图融合Pass管理
├── static_kernel.py           # 静态内核运行时
└── passes/                    # 图融合Pass
    ├── __init__.py
    ├── allgather_chunk_noop_pass.py
    ├── base_pattern.py
    ├── mm_reduce_scatter_fusion_pass.py
    ├── muls_add_pass.py
    ├── noop_elimination.py
    ├── norm_quant_fusion_pass.py
    ├── qknorm_rope_fusion_pass.py
    └── utils/
```

## 9.3 aclgraph工作流程

```
1. 图捕获 (Capture)
   ├─> 开始记录所有CANN算子调用
   ├─> 执行一次"预热"推理
   └─> 记录算子序列和Tensor依赖关系

2. 图编译 (Compile)
   ├─> 构建计算图表示
   ├─> 应用图融合Pass
   ├─> 内存规划 (预分配中间Tensor)
   └─> 生成优化后的执行计划

3. 图执行 (Execute)
   ├─> 重复执行编译后的图
   ├─> 支持动态更新 (updatable_graph)
   └─> 支持中断恢复 (breakable_aclgraph)

4. 图销毁 (Destroy)
   └─> 释放图资源
```

### 9.3.1 图捕获

```python
# acl_graph.py
class AclGraph:
    def capture(self, func, *args, **kwargs):
        # 开始捕获
        torch.npu.cuda.CUDAGraph.start_capture()
        # 执行目标函数
        output = func(*args, **kwargs)
        # 结束捕获
        torch.npu.cuda.CUDAGraph.end_capture()
        # 编译图
        self.graph = torch.npu.cuda.CUDAGraph()
        return output
```

### 9.3.2 可中断图

`breakable_aclgraph.py`实现了可中断的图执行，支持在推理过程中动态插入新的Token序列：

```python
class BreakableAclGraph:
    def execute(self, scheduler_output):
        # 检查是否需要中断当前图
        if self.should_break(scheduler_output):
            self.interrupt()

        # 执行异步图
        result = self.graph.replay_async()

        # 处理中断序列
        if self.interrupted_sequences:
            self.process_interrupted()

        return result
```

### 9.3.3 可更新图

`updatable_graph.py`实现了支持参数更新的动态图：

```python
class UpdatableGraph:
    # 图捕获后可更新部分输入参数
    # 无需重新编译整个图
    def update_input(self, name, tensor):
        self.graph.update_input(name, tensor)
```

## 9.4 图融合Pass

### 9.4.1 MM-ReduceScatter融合

```python
# passes/mm_reduce_scatter_fusion_pass.py
# 将矩阵乘法和ReduceScatter通信融合
# [MatMul] + [ReduceScatter] -> [FusedMMRS]

# 在TP并行中，每个rank计算完部分结果后需要All-Reduce
# 融合后减少一次中间数据写入
```

通过`GRAPH_MM_REDUCE_SCATTER_FUSION`能力控制是否可用。

### 9.4.2 Normalization-Quantization融合

```python
# passes/norm_quant_fusion_pass.py
# [LayerNorm] + [Quantize] -> [FusedNormQuant]
# 归一化后立即量化，减少中间结果写入HBM
```

### 9.4.3 QK Norm-RoPE融合

```python
# passes/qknorm_rope_fusion_pass.py
# QK归一化 + RoPE旋转 -> 一次计算完成
```

### 9.4.4 乘法加法融合

```python
# passes/muls_add_pass.py
# 多个逐元素乘法和加法融合为一次操作
```

### 9.4.5 AllGather Chunk消除

```python
# passes/allgather_chunk_noop_pass.py
# 消除不必要的AllGather Chunk操作
```

## 9.5 静态内核（Static Kernel）

`static_kernel.py`管理静态内核的运行时：

```python
def initialize_static_kernel_runtime():
    # 加载预编译的静态内核
    # 这些内核在安装时针对特定芯片编译
    pass

def release_static_kernels():
    # 释放静态内核资源
    pass
```

## 9.6 torch.compile支持

vllm-ascend通过`meta_registration.py`提供Meta实现，使`torch.compile`能够处理自定义算子：

```python
# 通过为每个自定义算子注册Meta实现
# torch.compile可以在不解码实际计算的情况下推导形状
@torch.library.impl(lib, "my_op", "Meta")
def my_op_meta(x):
    return torch.empty_like(x)
```

Meta实现的三种方式：
1. **Python Meta实现**：在`meta_registration.py`中编写Python函数
2. **C++ Meta实现**：在`torch_binding_meta.cpp`中编写C++实现
3. **自动推导**：某些算子可通过PyTorch自动形状推导

## 9.7 图融合优化策略

### 9.7.1 算子选择策略

```python
def should_fuse(op1, op2):
    # 检查是否应该融合两个算子
    # 条件：
    # 1. 硬件能力支持（profile.supports）
    # 2. 融合后性能提升
    # 3. 数值精度可接受
```

### 9.7.2 内存规划

图编译时，所有中间Tensor的内存被一次性预分配：

```python
class MemoryPlanner:
    def plan(self, graph):
        # 分析Tensor生命周期
        # 复用不重叠的Tensor内存
        # 预分配所有中间Tensor
```

## 9.8 小结

编译优化是vllm-ascend性能调优的核心手段。通过aclgraph和图融合，可以减少CPU Launch开销、优化算子融合、降低内存带宽需求。在性能调优中，合理配置图编译参数往往能带来显著的吞吐提升。
