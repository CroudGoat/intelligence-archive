---
id: muon-optimizer
name: Muon (MomentUm Orthogonalized by Newton-Schulz)
category: optimizers
modalities:
  - text
  - vision
era: 2024
summary: "Applies fast BF16 Newton-Schulz matrix orthogonalization to the momentum update of 2D hidden weight matrices (while keeping AdamW for 1D parameters and embeddings), delivering roughly 1.5x-2x compute efficiency over AdamW."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Muon
  - Orthogonalized Momentum
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - qk-norm
    - wsd-schedule
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
    - shampoo-and-soap-preconditioning
observations:
  - source_label: "modded-nanogpt speedrun (Keller Jordan)"
    date: "2024-10"
    scale:
      params_total: "124M"
      tokens: "0.8B-10B"
      seq_len: 1024
      precision: "bf16"
      hardware: "8xH100"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "~30-40% fewer steps and lower wall-clock time to 3.28 FineWeb val loss vs tuned AdamW"
    notes: "Used on 2D hidden matrices; AdamW retained for embeddings and lm_head."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README speedrun record log"
  - source_label: "Muon is Scalable for LLM Training / Moonlight (Liu et al., Moonshot AI)"
    date: "2025-02"
    scale:
      params_total: "3B-16B MoE (3B active)"
      tokens: "5.7T"
      precision: "bf16"
    outcome: positive
    metric: "isoflop_compute_efficiency"
    delta: "~2x computational efficiency vs AdamW on scaling-law ablations when adding weight decay + update-RMS matching"
    notes: "Showed vanilla Muon degrades over long horizons without decoupled weight decay and aspect-ratio RMS scaling matching AdamW (~0.2 * sqrt(max(A, B)))."
    source_url: "https://arxiv.org/abs/2502.16982"
    locator: "Section 2-3, Figure 1-3"
sources:
  - title: "Muon is Scalable for LLM Training"
    url: "https://arxiv.org/abs/2502.16982"
    kind: paper
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Standard elementwise adaptive optimizers (AdamW) often produce low-rank updates dominated by a handful of large singular directions in 2D Transformer weight matrices. Muon takes the Nesterov momentum matrix `G` of each 2D hidden weight tensor and runs 5 steps of a tuned quintic Newton-Schulz iteration in BF16 to approximate its nearest orthogonal polar factor `U V^T`. This equalizes step magnitudes across all singular directions at negligible FLOP cost (<1% of training FLOPs) while cutting optimizer state memory roughly in half vs AdamW (only first moment needed for 2D params).

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.compile
def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X
```

## Hyperparameter Knobs & Safe Defaults

- **Parameter split (mandatory):** Apply Muon **only** to 2D hidden weight matrices (`ndim == 2`, excluding token embeddings and `lm_head`). Use `adamw-decoupled` for embeddings, `lm_head`, norms, and biases.
- **Scale transfer (Moonlight recipe):** Add decoupled weight decay (`wd ~ 0.1`) and scale each 2D update by `0.2 * sqrt(max(rows, cols))` so update RMS matches AdamW and allows reusing AdamW learning rates.
- **Attention logit guard:** At large scale, pair Muon with `qk-norm` or logit clipping because denser orthogonal updates can accelerate attention logit growth.

## 100-Step Smoke Test

- Verify `newton_schulz_orthogonalize` output singular values cluster near `~1.0` (no NaNs in BF16), confirm embeddings/lm_head are NOT in the Muon param group, and check that Muon-updated parameter RMS matches AdamW-updated parameter RMS within `2x`.

## Tradeoffs, Failure Modes & Scale Behavior

- **Long-horizon failure without WD:** Vanilla speedrun Muon without weight decay can experience unbounded weight/logit growth past 100B+ tokens; Moonlight's decoupled WD + RMS matching fixes this.
- **Distributed ZeRO/FSDP complexity:** Orthogonalization requires the full 2D matrix (not an arbitrary flat shard), so distributed implementations gather/scatter 2D tensors per ZeRO rank (Distributed Muon).
