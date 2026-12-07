# 第12章 量化技术：FP8、MXFP与W8A8

## 12.1 概述

量化是将模型权重和激活值从高精度（FP16/BF16）降低到低精度（FP8/INT8）的技术，可以减少显存占用和计算带宽需求。vllm-ascend在`vllm_ascend/quantization/`目录中实现了完整的量化支持。

## 12.2 量化目录结构

```
quantization/
├── __init__.py
├── quant_type.py             # 量化类型定义
├── quant_parser.py           # 量化配置解析
├── method_adapters.py        # 量化方法适配器
├── nz.py                     # NZ格式转换
├── prepared_linear_input.py  # 量化线性层输入预处理
├── utils.py                  # 工具函数
├── configs/                  # 量化配置
└── methods/                  # 量化方法实现
```

## 12.3 支持的量化格式

### 12.3.1 量化类型

```python
# quant_type.py
# 定义支持的量化类型
```

| 量化格式 | 权重精度 | 激活精度 | 支持平台 | 压缩比vs FP16 |
|---------|---------|---------|---------|--------------|
| FP8 E4M3 | FP8 | FP8 | A3, A5 | 2x |
| FP8 E5M2 | FP8 | FP8 | A5 | 2x |
| INT8 W8A8 | INT8 | INT8 | A2, A3 | 2x |
| MXFP8 | MXFP8 | MXFP8 | A5 | 2x (块级缩放) |
| W8A16 | INT8 | FP16 | A2, A3 | 1.5x (仅权重压缩) |

### 12.3.2 原生权重格式

```python
# hardware_profile.py
# 各平台原生支持的权重格式

# A5的_FP8_WEIGHT_FORMATS
native_weight_formats = (
    WeightFormat.FP8_E4M3,
    WeightFormat.FP8_E5M2,
    WeightFormat.MXFP8,
)
```

## 12.4 量化方法

### 12.4.1 FP8量化

FP8量化支持E4M3和E5M2两种格式：

```python
# methods/ 目录下的FP8量化实现
# - E4M3: 3位指数+4位尾数，精度较高
# - E5M2: 5位指数+2位尾数，动态范围较大
```

FP8在注意力机制中的应用（`FP8_ATTENTION`能力，A5支持）：
- Attention Score计算使用FP8
- KV Cache存储使用FP8（`SCATTER_ND_FP8_CACHE_STORE`）

### 12.4.2 MXFP8量化

MXFP（Microscaling Format）是A5平台特有的量化格式：

```python
# DYNAMIC_MX_QUANT_FUSION (A5能力)
# 动态MX量化融合，在计算过程中动态选择缩放因子
# DYNAMIC_MX_QUANT_SCALE_ALG_ONE (A5能力)
# 使用算法一进行动态缩放因子计算
```

MXFP8的核心优势：
- **块级缩放**：每组元素使用独立的缩放因子
- **高精度**：在FP8基础上保持更好的精度
- **融合计算**：量化与计算可以融合执行

### 12.4.3 INT8 W8A8量化

标准的INT8量化，权重和激活都是INT8精度。A2和A3平台支持此格式。

需要注意的是，INT8计算在Cube Unit上吞吐是FP16的两倍（8192 vs 4096 MAC/cycle）。

## 12.5 NZ格式转换

```python
# quantization/nz.py
# NZ (Non-Zero) 格式是昇腾特有的权重数据布局
```

NZ格式按16x16的块组织权重，与标准行优先布局不同。这种布局更适合Cube Unit的分块计算。

## 12.6 量化配置

### 12.6.1 量化后端选择

根据`HardwareProfile`的`quantization_backend_family`选择：

```python
if profile.quantization_backend_family == QuantizationBackendFamily.STANDARD:
    # A5的标准量化后端
    quantizer = StandardQuantizer()
else:
    # A2/A3的兼容量化后端
    quantizer = CompatQuantizer()
```

### 12.6.2 量化配置解析

```python
# quant_parser.py
# 解析量化配置参数
def parse_quant_config(model_config):
    # 1. 检查模型是否支持量化
    # 2. 解析量化参数（scale, zero_point等）
    # 3. 返回量化配置
```

## 12.7 精度与性能权衡

| 量化格式 | 精度损失 (Perplexity) | 性能提升 | 显存节省 |
|---------|---------------------|---------|---------|
| FP16 (基准) | 0 | 1x | 1x |
| FP8 E4M3 | <0.5 | ~1.8x | 2x |
| INT8 W8A8 | ~0.5-1.0 | ~2x | 2x |
| MXFP8 | <0.3 | ~1.9x | 2x |

## 12.8 小结

量化是vllm-ascend性能优化的重要手段。通过FP8、INT8和MXFP8等量化格式，可以减少显存占用、降低带宽需求、提高计算吞吐。A5平台的MXFP8是当前最先进的量化技术。
