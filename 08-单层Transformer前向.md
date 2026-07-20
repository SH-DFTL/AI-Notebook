# 第八章：单层 Transformer 前向

> DeepSeekV4 的一层是怎么跑起来的

---

## 8.1 DeepSeekV4 模型整体结构

```
DeepseekV4ForCausalLM
├── model.embed_tokens         ← VocabParallelEmbedding
├── model.layers.0~63          ← 64 层 DecoderLayer
│   ├── self_attn              ← MLA / DSA
│   │   ├── q_a_proj           ← Query 压缩投影
│   │   ├── q_b_proj           ← Query 解压缩
│   │   ├── kv_a_proj          ← KV 联合压缩
│   │   ├── kv_b_proj          ← KV 解压缩
│   │   ├── o_proj             ← 输出投影
│   │   └── (RoPE / DSA gate)
│   ├── mlp                    ← MoE FFN
│   │   ├── gate_proj          ← 门控投影（路由用）
│   │   ├── up_proj            ← 上投影
│   │   ├── down_proj          ← 下投影
│   │   └── (专家选择器)
│   └── input_layernorm        ← RMSNorm
├── model.norm                 ← 最终 RMSNorm
└── lm_head                    ← 语言模型头（logits 输出）
```

## 8.2 DecoderLayer 的 forward

```python
# 简化后的 DeepSeekV4 DecoderLayer forward
class DeepseekV4DecoderLayer:
    def forward(self, hidden_states, **kwargs):
        # 1. 输入归一化
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # 2. 自注意力（MLA 或 DSA）
        attn_output = self.self_attn(
            hidden_states,
            position_ids=kwargs["position_ids"],
            kv_cache=kwargs["kv_cache"],
        )
        hidden_states = residual + attn_output  # 残差连接

        # 3. 后注意力归一化
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        # 4. MoE FFN
        moe_output = self.mlp(hidden_states)
        hidden_states = residual + moe_output  # 残差连接

        return hidden_states
```

**每层就这样重复 64 次。**

## 8.3 完整模型 forward

```python
class DeepseekV4ForCausalLM:
    def forward(self, input_ids, position_ids, kv_caches):
        # 1. Embedding
        hidden_states = self.model.embed_tokens(input_ids)

        # 2. 64 层 Decoder Layer
        for i, layer in enumerate(self.model.layers):
            hidden_states = layer(
                hidden_states,
                position_ids=position_ids,
                kv_cache=kv_caches[i],
            )

        # 3. 最终归一化
        hidden_states = self.model.norm(hidden_states)

        # 4. LM Head → logits
        logits = self.lm_head(hidden_states)

        return logits
```

**一次 forward 的显存消耗：**

```
输入激活: batch_size × seq_len × hidden_size × 2 bytes
          = 1024 × 128 × 5120 × 2 ≈ 1.25 GB

KV Cache 增量: 每层 1 个 block × 64 层 ≈ 忽略

总激活显存: ~1.25 GB / batch（核心占用）
```

## 8.4 Prefill vs Decode 的 forward 差异

**Prefill 模式（处理整个 prompt）：**

```python
# prefill: 输入是完整序列
hidden_states = embed(input_ids)  # [batch, prompt_len, hidden]
for layer in layers:
    hidden_states = layer(hidden_states)
    # 计算完整的注意力矩阵
    # 生成并存储完整的 KV Cache
```

**Decode 模式（逐个 token 生成）：**

```python
# decode: 输入是单个 token（除第一次外）
hidden_states = embed(input_ids[:, -1:])  # [batch, 1, hidden]
for layer in layers:
    hidden_states = layer(hidden_states)
    # 只计算最后一个位置的注意力
    # 追加新的 KV Cache
```

**性能差异：**

| 指标 | Prefill | Decode |
|------|---------|--------|
| 计算量 | O(n²) 注意力矩阵 | O(n) 注意力（每步只一个 token） |
| 瓶颈 | 计算（compute-bound） | 显存带宽（memory-bound） |
| 典型时间 | 10-100 ms | 5-20 ms/token |

## 8.5 vllm-ascend 的模型入口

在 vllm-ascend 中，模型 forward 的入口在 `ModelRunner`：

```python
# vllm_ascend/worker/model_runner_v1.py
class ModelRunner:
    def execute_model(self, model_input, kv_caches):
        # 从 model_input 获取 batch 数据
        input_tokens = model_input.input_tokens
        position_ids = model_input.position_ids

        # 执行模型 forward
        logits = self.model(
            input_ids=input_tokens,
            position_ids=position_ids,
            kv_caches=kv_caches,
        )

        # 返回 logits 给采样器
        return logits
```

`model_input` 由 Scheduler 生成，包含一个 batch 中所有请求的 token 和位置信息。

## 8.6 本章总结

- DeepSeekV4 有 **64 层 DecoderLayer**，每层包含 **Attention + MoE + 残差连接**
- 每层前向：**RMSNorm → Attention → 残差 → RMSNorm → MoE → 残差**
- **Prefill 计算整个序列**，**Decode 逐 token 生成**
- vllm-ascend 的 ModelRunner 封装了完整的 forward 流程

---

**下一篇：** 第九章：Attention 机制实现
