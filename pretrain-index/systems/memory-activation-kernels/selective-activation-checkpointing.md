---
id: selective-activation-checkpointing
name: Selective Activation Checkpointing (Recomputing Memory-Heavy, Low-FLOP Ops)
category: memory-activation-kernels
modalities:
  - modality-agnostic
era: 2022
summary: "Instead of full per-layer activation checkpointing (which costs ~33% extra FLOPs), recomputes only memory-heavy, compute-cheap activations (norms, activations, attention/up-proj outputs) while saving expensive GEMM inputs, slashing peak HBM by 50%-70% at <5%-10% compute overhead."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Selective Recomputation
  - SAC
  - Gradient Checkpointing
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - flash-attention-training-backward
    - tensor-sequence-parallelism
    - zero-fsdp-sharding
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Training Deep Nets with Sublinear Memory Cost (Chen et al.)"
    date: "2016-04"
    scale:
      params_total: "Deep ConvNets / RNNs"
      precision: "fp32"
    outcome: positive
    metric: "activation_memory"
    delta: "Reduced activation memory from O(L) to O(sqrt(L)) via full checkpointing at ~1 extra forward pass (~33% FLOP) cost"
    notes: "Classic 2016 foundation for full gradient checkpointing."
    source_url: "https://arxiv.org/abs/1604.06174"
    locator: "Section 3"
  - source_label: "Reducing Activation Recomputation in Large Transformer Models (Korthikanti et al., NVIDIA)"
    date: "2022-05"
    scale:
      params_total: "22B / 175B / 530B"
      precision: "bf16"
    outcome: positive
    metric: "memory_and_throughput"
    delta: "Selective recomputation cut activation memory by up to 70% while costing ~4%-10% compute vs ~33% for full per-layer recomputation, boosting end-to-end throughput up to 30% on 175B-530B models"
    notes: "Combined with Sequence Parallelism (SP), this became the standard memory recipe in Megatron-LM, TorchTitan, and DeepSeek-V3."
    source_url: "https://arxiv.org/abs/2205.05198"
    locator: "Section 4.2, Table 2, Figure 6"
sources:
  - title: "Reducing Activation Recomputation in Large Transformer Models"
    url: "https://arxiv.org/abs/2205.05198"
    kind: paper
  - title: "Training Deep Nets with Sublinear Memory Cost"
    url: "https://arxiv.org/abs/1604.06174"
    kind: paper
---

## Mechanism

In a Transformer block, **not all saved activations have the same FLOP-per-byte ratio**:
- Large linear GEMMs (`QKV`, `W_O`, `W_gate/up`, `W_down`) account for `>90%` of FLOPs, so recomputing them during backward (full checkpointing) burns ~33% extra step time.
- Elementwise / memory-bound ops (`RMSNorm`, `RoPE`, `SiLU/SwiGLU` gating, dropout, `MLP` intermediate activations, and `MLA` up-projections) consume a huge fraction of activation HBM bytes yet cost almost zero Tensor Core FLOPs to recompute!

**Selective Activation Checkpointing (SAC)** checkpoints *only* the high-bytes/low-FLOP ops (or recomputes every `k`-th GEMM via PyTorch's `create_selective_checkpoint_contexts` / TorchTitan `op_sac` policy), letting you fit larger micro-batches (raising GEMM arithmetic intensity and MFU!) at tiny compute cost.

## Minimal Clean-Room Pseudocode

```python
import torch
from torch.utils.checkpoint import checkpoint, CheckpointPolicy, create_selective_checkpoint_contexts

_SAVE_FLASH_OPS = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
)

# PyTorch Op-Level SAC: save every 2nd mm/addmm + FlashAttention; recompute all elementwise/norm/RoPE ops!
def sac_policy_fn(ctx, op, *args, **kwargs):
    if op in _SAVE_FLASH_OPS:
        return CheckpointPolicy.MUST_SAVE
    if op in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
        ctx.mm_count = getattr(ctx, "mm_count", 0) + 1
        return CheckpointPolicy.MUST_SAVE if ctx.mm_count % 2 == 1 else CheckpointPolicy.PREFER_RECOMPUTE
    return CheckpointPolicy.PREFER_RECOMPUTE

def run_block_with_sac(block, x):
    return checkpoint(block, x, use_reentrant=False, context_fn=lambda: create_selective_checkpoint_contexts(sac_policy_fn))
```

## Hyperparameter Knobs & Safe Defaults

- **Always set `use_reentrant=False`:** Legacy `use_reentrant=True` silently breaks `torch.compile`, FSDP2, and inputs without `requires_grad=True`.
- **DeepSeek-V3 selective recipe:** Recompute `RMSNorm`, `MLA` up-projections, and `SwiGLU` activations during backward—zero GEMM recomputation needed while cutting activation HBM drastically.

## 100-Step Smoke Test

- Compare `torch.cuda.max_memory_allocated()` and `tokens/sec` across 3 modes: `no_ckpt`, `selective_sac`, and `full_ckpt`. Healthy SAC drops peak HBM by `40–65%` while staying within `5–10%` of `no_ckpt` step time (and often runs *faster* end-to-end once you double micro-batch size!).

## Tradeoffs, Failure Modes & Scale Behavior

- If you have spare HBM headroom (e.g., `<1B` speedruns on H100 80GB), disable checkpointing completely to maximize raw step speed.
- When using `dropout > 0` (rare in modern LLM pre-training, which typically uses `dropout = 0.0`), verify RNG state preservation is enabled inside checkpointing.
