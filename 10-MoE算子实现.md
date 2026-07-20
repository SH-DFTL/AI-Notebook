# 第十章：MoE 算子实现

> Fused MoE、Grouped MatMul、Token Dispatch

---

## 10.1 MoE 层的整体流程

```
输入: hidden_states [batch, hidden]
    │
    ├─ ① Router：计算每个 token 到各专家的概率
    │    gate = hidden @ W_gate  → softmax → top-K
    │
    ├─ ② Token Dispatch：将 token 分配到对应专家所在的设备
    │    AlltoAll 通信（跨 EP 组）
    │
    ├─ ③ 专家计算：每个专家执行 SwiGLU FFN
    │    gate = x @ W_gate_expert
    │    up   = x @ W_up_expert
    │    hidden = SiLU(gate) * up
    │    out   = hidden @ W_down_expert
    │
    ├─ ④ Token Combine：合并各专家的输出
    │    AlltoAll 通信（跨 EP 组）
    │
    └─ ⑤ AllReduce：TP 组内归约
```

## 10.2 Fused MoE 实现

```python
# vllm_ascend/ops/fused_moe/fused_moe.py
class FusedMoE:
    def forward(self, x, expert_weights, top_k_weights, expert_ids):
        # 1. 选择专家（路由）
        routing_weights, selected_experts = select_experts(
            self.gate.weight, x, self.top_k
        )

        # 2. 构建 fused experts 输入
        fused_input = build_fused_experts_input(
            x, routing_weights, selected_experts
        )

        # 3. 调用 C++ 算子执行专家计算
        #    内部包含 dispatch、计算、combine
        output = torch.ops.vllm_ascend.fused_moe(
            fused_input,
            self.w13_weight,  # gate + up 合并权重
            self.w2_weight,   # down 权重
            ...
        )

        # 4. TP 组内 AllReduce
        output = tensor_model_parallel_all_reduce(output)
        return output
```

## 10.3 专家选择器

```python
# vllm_ascend/ops/fused_moe/experts_selector.py
def select_experts(gate_weight, hidden_states, top_k):
    """路由：计算每个 token 的 top-K 专家。"""
    # 门控计算
    logits = F.linear(hidden_states, gate_weight)  # [batch, num_experts]

    # 选择 top-K
    weights, indices = torch.topk(
        F.softmax(logits, dim=-1),
        k=top_k,
        dim=-1
    )

    return weights, indices
```

## 10.4 Token Dispatch 与 Combine

### 10.4.1 通信方法

```python
# vllm_ascend/ops/fused_moe/moe_comm_method.py
class AllGatherCommImpl:
    """通过 AllGather 实现 MoE 通信。"""
    def dispatch(self, tokens, expert_ids):
        # 收集所有卡上的 token
        gathered = all_gather(tokens)
        # 每张卡只保留分配给自己的 token
        local_tokens = gathered[local_expert_range]
        return local_tokens

    def combine(self, expert_outputs):
        # 收集所有卡的专家输出
        gathered = all_gather(expert_outputs)
        # 按原始顺序合并
        return combine_by_original_order(gathered)
```

### 10.4.2 AlltoAll 通信

对于跨 EP 组的通信，使用 AlltoAll：

```python
def alltoall_dispatch(tokens, ep_group):
    """将 token 发送到对应的 EP 卡。"""
    world_size = ep_group.world_size()
    split_tensors = tokens.chunk(world_size)
    gathered = [torch.empty_like(s) for s in split_tensors]
    torch.distributed.all_to_all(gathered, split_tensors, group=ep_group)
    return torch.cat(gathered)
```

## 10.5 Grouped MatMul

当多个专家需要并行计算时，使用 Grouped MatMul：

```python
# csrc/gmm/grouped_matmul_swiglu_quant/
class GroupedMatMulSwiGLU:
    """合并多个专家的 FFN 计算。"""
    def forward(self, tokens_by_expert, weights_by_expert):
        """
        tokens_by_expert: [专家 0 的 token, 专家 1 的 token, ...]
        weights_by_expert: [W0_gate, W0_up, W1_gate, W1_up, ...]
        """
        # 在一个 kernel 中同时计算所有专家的矩阵乘
        output = torch.ops.vllm_ascend.grouped_matmul(
            tokens_by_expert, weights_by_expert
        )
        return output
```

## 10.6 MC2 与 MoE 的集成

在 MoE 的输出之后，vllm-ascend 使用 MC2 算子融合通信和归一化：

```python
# MoE 输出后
moe_output = fused_moe(hidden_states, ...)

# MC2: Matmul + AllReduce + RMSNorm 融合
output, _ = matmul_allreduce_add_rmsnorm(
    moe_output,       # x1: MoE 输出
    none,             # x2: 不需要额外权重
    residual,         # 残差
    gamma,            # RMSNorm gamma
    group_tp,         # TP 通信组
    tp_rank_size,     # TP 大小
    tp_rank_id,       # 当前 rank
    epsilon=1e-6,
    is_trans_b=False,
    is_gather_add_out=False,
)
```

## 10.7 本章总结

- MoE 流程：**路由 → Dispatch → 专家计算 → Combine → AllReduce**
- **Fused MoE** 将 gate/up/down 三个权重合并计算
- **Grouped MatMul** 并行执行多个专家的矩阵乘
- **AlltoAll 通信**用于跨 EP 组的 token 分发和合并
- **MC2** 将 MoE 输出后的通信和归一化融合

---

**下一篇：** 第十一章：MC2 融合算子
