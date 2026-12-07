# 第4章 硬件抽象层：HardwareProfile与设备适配

## 4.1 概述

硬件抽象层是vllm-ascend架构中最关键的设计之一。它使得同一套业务代码可以适配不同型号的昇腾芯片（310P、A2、A3、A5），而无需在代码中显式判断设备名。

核心文件位于`vllm_ascend/device/`目录：

| 文件 | 职责 |
|------|------|
| `hardware.py` | 定义`AscendDeviceType`枚举 |
| `hardware_profile.py` | 定义`HardwareProfile`和`HardwareCapability` |
| `device_config.py` | 设备配置获取 |
| `device_op.py` | 设备操作封装 |
| `utils.py` | 工具函数 |

## 4.2 HardwareCapability 枚举

`HardwareCapability`是vllm-ascend中最核心的能力声明机制。每个枚举成员代表一个**独立的、可测试的二进制契约**。

### 4.2.1 设计原则

```python
# vllm_ascend/device/hardware_profile.py 中的注释
"""
[Role] Declare semantic profiles for supported Ascend hardware families.
[Invariants] Business code selects capabilities, not device-name strings.
"""
```

关键设计原则：
1. **语义选择，而非设备名判断**：业务代码通过`profile.supports(X)`询问能力，而非`if device == "a5"`
2. **精确窄化**：每个Capability只声明一个确切的契约
3. **独立性**：一个Capability的存在不隐含其他能力的存在

### 4.2.2 重要Capabilities

**注意力相关**：
```python
HardwareCapability.FLASH_ATTN_NPU_3       # 第三代FlashAttention
HardwareCapability.DEVICE_LENGTH_FLASH_ATTN  # 设备端FlashAttn metadata
HardwareCapability.FP8_ATTENTION           # FP8注意力
HardwareCapability.SCATTER_ND_CACHE_STORE  # Paged Cache写入
```

**MoE相关**：
```python
HardwareCapability.CANN_MEGAMOE            # CANN MegaMoe
HardwareCapability.CANN_MEGAMOE_MXFP       # A5 MXFP路径
HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION  # 共享专家融合
```

**量化相关**：
```python
HardwareCapability.DYNAMIC_MX_QUANT_FUSION  # 动态MX量化融合
HardwareCapability.INDEXER_QUANT_CACHE      # 索引器量化缓存
HardwareCapability.ENGRAM_MXFP8             # ENGram MXFP8缓存
```

**图编译相关**：
```python
HardwareCapability.NPUGRAPH_EX              # aclgraph增强版
HardwareCapability.GRAPH_MM_REDUCE_SCATTER_FUSION  # MM+RS融合
HardwareCapability.GRAPH_MULS_ADD_FUSION    # 乘法加法融合
```

## 4.3 HardwareProfile 数据结构

`HardwareProfile`是一个不可变的`dataclass`，包含设备的完整描述：

### 4.3.1 核心字段

```python
@dataclass(frozen=True)
class HardwareProfile:
    _device_type: AscendDeviceType    # 设备类型标识
    capabilities: frozenset           # 硬件能力集合
    attention_backend_family: ...     # 注意力后端族
    cpu_binding_mode: ...             # CPU绑定模式
    device_adaptor_family: ...        # 设备适配器族
    device_addressing_mode: ...       # 设备寻址模式
    weight_layout_policy: ...         # 权重布局策略
    moe_comm_policy: ...              # MoE通信策略
    quantization_backend_family: ...  # 量化后端族
    native_weight_formats: tuple      # 原生权重格式
    # ...
```

### 4.3.2 Platform Policy字段

除了`HardwareCapability`，Profile还包含多种Policy/Mode选择器：

| 字段 | 类型 | 含义 |
|------|------|------|
| `attention_backend_family` | `AttentionBackendFamily` | 选择注意力后端实现 |
| `cpu_binding_mode` | `CPUBindingMode` | CPU亲和性绑定模式 |
| `device_adaptor_family` | `DeviceAdaptorFamily` | 设备适配器实现族 |
| `device_addressing_mode` | `DeviceAddressingMode` | 设备寻址模式 |
| `weight_layout_policy` | `WeightLayoutPolicy` | 权重布局策略 |
| `moe_comm_policy` | `MoECommPolicy` | MoE通信策略 |

## 4.4 各平台Profile对比

### Ascend 310P Profile（最小配置）

```python
AscendDeviceType.ASCEND310P: HardwareProfile(
    attention_backend_family=AttentionBackendFamily.COMPAT,
    cpu_binding_mode=CPUBindingMode.SOCKET_AFFINITY,
    capabilities=frozenset({
        HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS,
        HardwareCapability.DISTRIBUTED_COMMUNICATION_ADAPTATION,
        # 缺少：FLASH_ATTN_NPU_3, SCATTER_ND_CACHE_STORE 等
    })
)
```

310P作为边缘推理芯片，能力集最小，主要使用兼容性算子实现。

### Ascend 910B (A2) Profile

```python
AscendDeviceType.A2: HardwareProfile(
    attention_backend_family=AttentionBackendFamily.PAGED,
    capabilities=frozenset({
        HardwareCapability.AUTO_ENABLE_CUSTOM_OPS,
        HardwareCapability.ATB_EXTENSIONS,
        HardwareCapability.SCATTER_ND_CACHE_STORE,
        HardwareCapability.CANN_MEGAMOE,
        HardwareCapability.FLASH_ATTN_NPU_3,
        HardwareCapability.LORA_CUSTOM_OPS,
        # ...
    })
)
```

A2是vllm-ascend最广泛支持的平台，拥有完整的能力集，包括FlashAttention、LoRA、MoE等。

### Ascend 950 (A5) Profile（最大配置）

A5拥有最多的Capabilities，包括：
- MXFP8相关能力（`ENGRAM_MXFP8`, `DYNAMIC_MX_QUANT_FUSION`）
- 增强的MoE支持（`CANN_MEGAMOE_MXFP`, `MOE_DISPATCH_EXTRA_ARGS`）
- 高级缓存特性（`INDEXER_QUANT_CACHE`, `DSV4_COMPRESSED_CACHE`）
- GDN注意力（`FLA_GDN_PREFILL`, `FLA_GDN_RECURRENT_FUSION`）

## 4.5 Capability的使用模式

业务代码中的典型使用模式：

```python
from vllm_ascend.device.hardware_profile import (
    get_current_hardware_profile,
    HardwareCapability,
)

profile = get_current_hardware_profile()

# 检查能力
if profile.supports(HardwareCapability.FLASH_ATTN_NPU_3):
    # 使用高性能的第三代FlashAttention
    use_flash_attn_3()
else:
    # 使用兼容性注意力实现
    use_compat_attention()

# 检查Policy
if profile.attention_backend_family == AttentionBackendFamily.STANDARD:
    # A5的Standard后端
    ...
elif profile.attention_backend_family == AttentionBackendFamily.PAGED:
    # A2/A3的Paged后端
    ...
```

## 4.6 设备探测与初始化

`vllm_ascend/device/device_config.py`负责运行时设备探测：

```python
def get_device_config():
    # 1. 调用npu-smi获取设备信息
    # 2. 解析芯片类型
    # 3. 返回对应的AscendDeviceType
    # 4. vllm_ascend.device.hardware_profile使用此类型选择Profile
```

整个初始化链路：
```
1. setup.py中get_chip_type() → 检测芯片
2. 安装时编译对应芯片的自定义算子
3. 运行时device_config.get_device_config() → 获取设备类型
4. hardware_profile.get_hardware_profile() → 加载对应Profile
5. 业务代码通过get_current_hardware_profile()获取Profile
```

## 4.7 小结

硬件抽象层是vllm-ascend架构的基石。通过`HardwareProfile` + `HardwareCapability`机制，vllm-ascend实现了声明式、可组合的硬件适配策略，使得同一套推理代码可以在不同的昇腾芯片上以最优方式运行，同时保持代码的清晰和可维护性。
