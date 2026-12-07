# 第2章 CANN软件栈详解

## 2.1 CANN概述

CANN（Compute Architecture for Neural Networks）是华为昇腾AI处理器的软件栈，提供从底层运行时到上层开发接口的完整软件体系。vllm-ascend的核心工作就是通过CANN提供的API与昇腾硬件交互。

CANN软件栈层次结构（从底向上）：

```
+--------------------------------------------------+
|  用户应用 (vllm-ascend, PyTorch, TensorFlow)      |
+--------------------------------------------------+
|  CANN 应用开发层                                   |
|  - ACL (Ascend Computing Language) 运行时          |
|  - ACLNN (ACL Neural Network) 算子级API           |
|  - GraphEngine 图引擎                              |
+--------------------------------------------------+
|  CANN 计算加速层                                   |
|  - BLAS 库 / 自定义算子                            |
|  - Fusion Engine (融合引擎)                        |
+--------------------------------------------------+
|  CANN 驱动层                                       |
|  - Device Driver / Runtime Driver                  |
+--------------------------------------------------+
|  昇腾 AI 硬件                                      |
+--------------------------------------------------+
```

## 2.2 AscendCL (ACL) 运行时

AscendCL是vllm-ascend最直接调用的CANN接口层。

### 2.2.1 核心接口

**设备管理**：
- `aclrtSetDevice()` — 绑定当前线程到指定NPU设备
- `aclrtGetRunMode()` — 获取运行模式（Host/Device）
- `aclrtSynchronizeDevice()` — 同步设备操作

**内存管理**：
- `aclrtMalloc()` / `aclrtFree()` — 在NPU上分配/释放内存
- `aclrtMemcpy()` — Host与Device之间的数据拷贝

**流（Stream）管理**：
- `aclrtCreateStream()` — 创建异步执行流
- `aclrtLaunchCallback()` — 在流中注册回调函数

## 2.3 GraphEngine 图引擎

GraphEngine是CANN的计算图执行引擎，将计算图编译并优化后在昇腾硬件上执行。

### 2.3.1 aclgraph 子系统

vllm-ascend中最重要的CANN特性之一是**aclgraph** — 昇腾版的CUDA Graph等价物。它在`vllm_ascend/compilation/`目录中实现：

| 文件 | 职责 |
|------|------|
| `acl_graph.py` | 基础aclgraph封装 |
| `breakable_aclgraph.py` | 可中断的图执行 |
| `updatable_graph.py` | 支持参数更新的动态图 |
| `compiler_interface.py` | 编译接口抽象 |
| `graph_fusion_pass_manager.py` | 图融合Pass管理 |
| `static_kernel.py` | 静态内核运行时 |

aclgraph通过以下方式实现性能提升：
1. **消除CPU Launch开销**：将一系列算子编译为单个图执行
2. **算子融合**：相邻算子合并，减少中间数据读写
3. **静态内存规划**：预分配所有中间Tensor，消除动态分配
4. **流水线优化**：自动调度计算与数据搬移

### 2.3.2 图融合Pass

`vllm_ascend/compilation/passes/`目录实现了多个图融合Pass：

| Pass文件 | 功能 |
|----------|------|
| `mm_reduce_scatter_fusion_pass.py` | 矩阵乘+ReduceScatter融合 |
| `muls_add_pass.py` | 乘法加法融合 |
| `norm_quant_fusion_pass.py` | 归一化+量化融合 |
| `qknorm_rope_fusion_pass.py` | QK归一化+RoPE融合 |
| `allgather_chunk_noop_pass.py` | AllGather chunk 消除 |
| `noop_elimination.py` | 无操作消除 |

## 2.4 CANN算子库

### 2.4.1 关键算子

vllm-ascend使用CANN提供的以下关键算子：

**注意力算子**：
- `npu_fusion_attention` — FlashAttention NPU实现
- `flash_attn_npu_3` — 第三代FlashAttention（A2/A3/A5支持）

**矩阵乘法**：
- Cube Unit原生GEMM
- 通过ACLNN封装的矩阵乘

**归一化**：
- LayerNorm / RMSNorm（Vector Unit上执行）

### 2.4.2 自定义算子路径

当CANN原生算子无法满足需求时，vllm-ascend通过`_C_ascend`命名空间注册自定义算子，这些算子通过C++扩展编译（`csrc/`目录中），直接调用AscendCL底层接口。

## 2.5 TorchNPU集成

vllm-ascend通过`torch_npu`（PyTorch的昇腾后端）与PyTorch生态系统集成：

| 组件 | 作用 |
|------|------|
| `torch_npu` | PyTorch的NPU后端，提供`torch.npu`接口 |
| `torch_npu.npu_fusion_attention` | FlashAttention封装 |
| `torch_npu.contrib` | 昇腾扩展算子集合 |
| `torch_npu.profiler` | Profiling工具 |

支持的版本：
```
PyTorch == 2.13.0
TorchNPU == 2.13.0.post1
CANN == 9.2.1
```

## 2.6 芯片检测与编译

在`setup.py`中，通过`npu-smi`工具自动检测芯片类型来决定编译哪些自定义算子代码：

```python
def get_chip_type():
    # 通过npu-smi命令获取芯片信息
    # 返回 "ascend910b1", "ascend910b3_xxx", "ascend950_xxx" 等
```

## 2.7 小结

CANN软件栈是vllm-ascend与昇腾硬件之间的桥梁。理解ACL运行时、GraphEngine、TorchNPU集成等组件，是深入掌握vllm-ascend工作机制的前提。下一章将介绍vllm-ascend项目的整体概览和插件架构。
