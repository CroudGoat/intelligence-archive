---
id: swiglu-and-gated-ffns
name: SwiGLU & Gated Linear Unit (GLU) Feed-Forward Networks
category: ffn-activations
modalities:
  - modality-agnostic
era: 2020
summary: "Replaces the 2-matrix ReLU/GELU MLP with a 3-matrix multiplicative gated FFN (SiLU(x W_gate) * (x W_up)) W_down at 8/3 * d_model hidden width, delivering consistent iso-FLOP perplexity gains across almost every modern Transformer."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - SwiGLU
  - GEGLU
  - Gated FFN
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - grouped-query-attention
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "GLU Variants Improve Transformer (Shazeer)"
    date: "2020-02"
    scale:
      params_total: "T5-Base (~220M)"
      precision: "fp32/bf16"
    outcome: positive
    metric: "val_perplexity_and_glue_superglue"
    delta: "SwiGLU and GEGLU (with d_ff = 8/3 * d_model for iso-parameter parity vs 4 * d_model ReLU/GELU) consistently outperformed ReLU and GELU across pre-training and downstream benchmarks"
    notes: "Became the universal FFN default in PaLM, Llama 1-3, DeepSeek-V2/V3, Qwen2/3, Gemma 2/3, and OLMo 2."
    source_url: "https://arxiv.org/abs/2002.05202"
    locator: "Section 2-3, Table 1-3"
sources:
  - title: "GLU Variants Improve Transformer"
    url: "https://arxiv.org/abs/2002.05202"
    kind: paper
---

## Mechanism

Standard Transformer MLPs compute `ReLU/GELU(x W_1) W_2` with intermediate dimension `4 d`. **SwiGLU** adds a multiplicative elementwise gate:

```
SwiGLU(x) = (SiLU(x W_gate) ⊙ (x W_up)) W_down
```

To keep total FFN parameter count and FLOPs identical to a `4d` two-matrix MLP (`2 × 4d² = 8d²`), SwiGLU reduces the intermediate dimension by `2/3` to `d_ff = (8/3) d` (rounded up to a hardware-friendly multiple of `128` or `256`, e.g., `256` for Tensor Core/FP8 tile alignment).

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        # Fuse W_gate and W_up into a single GEMM for higher Tensor Core utilization!
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)
```

## Hyperparameter Knobs & Safe Defaults

- **Hardware alignment:** Round `d_ff` to a multiple of `256` (or `128 * TP_degree`) so both BF16 Tensor Cores and `fp8-blockwise-training` (`1×128` tiles) avoid padding waste.
- **No biases (`bias=False`):** Removing FFN biases improves throughput and matches or slightly improves stability at scale.
- **Fuse `W_gate` + `W_up`:** Always fuse into one `d_model -> 2 * d_ff` matmul (and fuse `SiLU(gate) * up` via `torch.compile` or Liger Triton kernel) to save a full HBM round-trip.

## 100-Step Smoke Test

- Verify `d_ff % 128 == 0`, confirm fused `w_gate_up` runs as a single GEMM, and monitor `max(|SiLU(gate) * up|)` entering `w_down` (SwiGLU's product of two unbounded linear projections can produce severe quadratic outliers later in training!).

## Tradeoffs, Failure Modes & Scale Behavior

- **FP8 / FP4 Outlier Trap (important practitioner lore!):** Because `SiLU(x W_gate) * (x W_up)` multiplies two linear projections together, large weight norms can generate massive quadratic activation outliers right before `W_down`—the #1 source of coarse-FP8 training divergence! This motivates both `fp8-blockwise-training` and renewed 2025–2026 interest in `relu-squared-activation` (Nemotron-H, `modded-nanogpt`).
