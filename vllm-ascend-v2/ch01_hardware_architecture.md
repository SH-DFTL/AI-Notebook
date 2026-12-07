# 第1章 昇腾AI处理器硬件架构

## 1.1 昇腾处理器概述

华为昇腾（Ascend）AI处理器是专为AI计算场景设计的专用芯片（ASIC）。vllm-ascend支持以下主要硬件平台：

| 硬件平台 | 芯片代号 | 设备类型 | FP16算力 | 定位 |
|---------|---------|---------|----------|------|
| Atlas 800I A2 | Ascend 910B | A2 | 282 TFLOPS | 训练与推理 |
| Atlas 800I A3 | Ascend 910C | A3 | 560 TFLOPS | 高性能推理 |
| Atlas 300I Duo | Ascend 310P | 310P | 70 TFLOPS | 边缘推理 |
| Atlas 950PR/950DT | Ascend 950 | A5 | 新一代 | 旗舰推理 |

代码中通过llm_ascend/device/hardware.py的AscendDeviceType枚举来标识：

`python
class AscendDeviceType(Enum):
    ASCEND310P = "ascend310p"
    A2 = "a2"
    A3 = "a3"
    A5 = "a5"
`

## 1.2 Da Vinci（达芬奇）架构

### 1.2.1 AI Core三层计算单元

昇腾AI Core采用经典的三层计算架构：

`
AI Core
+----------------------------+
| 1. Cube Unit (矩阵计算)     |
|    - FP16: 4096 MAC/cycle   |
|    - BF16: 4096 MAC/cycle   |
|    - INT8: 8192 MAC/cycle   |
| 2. Vector Unit (向量计算)    |
|    - 激活函数, 归一化        |
|    - 逐元素运算             |
| 3. Scalar Unit (标量控制)    |
|    - 循环, 地址计算, 分支    |
+----------------------------+
| Local Memory                |
| - L1 Buffer (Cube专用输入)  |
| - L0A / L0B (寄存器级缓存)  |
+----------------------------+
`

**Cube Unit**：采用脉动阵列（Systolic Array）设计，是昇腾最核心的计算单元。矩阵乘法在Cube中完成，通过分块（Tiling）策略适配L1 Buffer大小。

**Vector Unit**：处理非矩阵运算，包括各种激活函数（SiLU, GELU）、LayerNorm/RMSNorm、元素级操作。在LLM推理中，注意力机制中的softmax和归一化都在Vector Unit上执行。

**Scalar Unit**：控制流管理，包括地址生成、循环计数、条件分支等。在复杂的算子实现中，Scalar Unit协调Cube和Vector的工作流程。

### 1.2.2 存储层次结构

昇腾的存储层次是性能优化的关键考量：

`
Host DDR (几百GB)
    |
    v
HBM (High Bandwidth Memory, 典型32-64GB)
    |     <- 最大的性能瓶颈在这里
    v
片上共享内存 (Shared Memory, 几MB)
    |
    +-> L1 Buffer (Cube Unit专用)
    +-> L0A/L0B (寄存器级，最小延迟)
`

**关键设计原则**：
1. **数据本地性**：尽可能在片上缓存复用数据，减少HBM访问
2. **分块（Tiling）**：将大矩阵切分为适合L1 Buffer大小的小块
3. **流水线并行**：Load-Compute-Store三级流水线，隐藏搬移延迟

### 1.2.3 3D Cube流水线

`
        周期1    周期2    周期3    周期4
Load:   [A块]    [B块]    [C块]    [D块]
Cube:            [A块]    [B块]    [C块]
Store:                    [A块]    [B块]
`

通过三级流水线，计算和数据搬移可以重叠执行，理想情况下每个周期都能完成一个Block的矩阵乘计算。

## 1.3 各平台关键硬件特性对比

从llm_ascend/device/hardware_profile.py的HardwareCapability枚举可以反推各平台的硬件能力差异：

| 能力 | 310P | A2 | A3 | A5 |
|-----|------|----|----|----|
| FlashAttention NPU 3 | - | ✓ | ✓ | ✓ |
| FP8 Attention | - | - | ✓ | ✓ |
| CANN MegaMoE | - | ✓ | ✓ | ✓ |
| MXFP (A5特有) | - | - | - | ✓ |
| ENGram压缩缓存 | - | - | - | ✓ |
| Scatter ND Cache Store | - | ✓ | ✓ | ✓ |
| Chunked Prefill Phase Split | - | - | ✓ | ✓ |

**A5 (Ascend 950) 的独特优势**：
- MXFP8量化支持（ENGRAM_MXFP8, DYNAMIC_MX_QUANT_FUSION）
- 索引器量化缓存（INDEXER_QUANT_CACHE）
- 增强的MoE支持（CANN_MEGAMOE_MXFP, MOE_DISPATCH_EXTRA_ARGS）
- 更优的Attention后端（AttentionBackendFamily.STANDARD）
- FP8 E4M3/E5M2缓存存储能力

## 1.4 硬件特性对推理优化的指导意义

### 1.4.1 Prefill阶段：计算密集型
- 瓶颈在Cube Unit的矩阵乘法吞吐
- 优化方向：最大化Batch Size，提高Cube利用率
- 涉及操作：QKV投影、Attention Score计算、FFN层

### 1.4.2 Decode阶段：访存密集型
- 瓶颈在HBM带宽
- 优化方向：减少KV Cache读取、提高缓存命中率
- 涉及操作：KV Cache加载、单Token矩阵乘

### 1.4.3 多卡互联性能
- TP（张量并行）：依赖HCCS卡间互联带宽
- PP（流水线并行）：对互联带宽要求较低
- EP（专家并行）：MoE架构中的专家分发

## 1.5 小结

昇腾硬件架构是vllm-ascend一切优化的基础。不同平台的Cube Unit规模、HBM带宽、高速互联能力直接决定了算子实现策略和性能天花板。下一章将详细介绍构建在硬件之上的CANN软件栈。
