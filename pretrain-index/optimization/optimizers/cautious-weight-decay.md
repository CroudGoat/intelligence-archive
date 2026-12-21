---
id: cautious-weight-decay
name: Cautious Weight Decay (CWD)
category: optimizers
modalities:
  - modality-agnostic
era: 2025
summary: "A one-line drop-in modification to AdamW, Muon, and Lion that applies decoupled weight decay only to parameter coordinates whose sign aligns with the optimizer update direction, avoiding destructive fighting against gradients and improving final loss across scales."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - CWD
  - Sign-Gated Weight Decay
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off: []
blast_radius: optimizer-loop
symptoms_addressed:
  - late-stage-plateau
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - muon-optimizer
    - polar-express-and-normuon
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "Cautious Weight Decay (Chen et al., ICLR 2026)"
    date: "2025-10"
    scale:
      params_total: "130M-7B LLMs & Vision backbones"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_and_downstream_accuracy"
    delta: "Consistent validation perplexity and downstream gains across AdamW, Lion, and Muon with zero extra memory and zero new hyperparameters"
    notes: "Provably preserves stationary points of the original unregularized loss while inducing selective Pareto-optimal norm control."
    source_url: "https://arxiv.org/abs/2510.12402"
    locator: "Section 2-4, Table 1-3"
  - source_label: "modded-nanogpt speedrun (Cautious WD + ANVIL)"
    date: "2025-11"
    scale:
      params_total: "124M"
      tokens: "<350M"
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "Adopted in both Muon/NorMuon and ANVIL speedrun records with cautious decay tied to LR schedule"
    notes: "Confirmed zero overhead and clean compatibility with orthogonalized updates."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "Cautious Weight Decay"
    url: "https://arxiv.org/abs/2510.12402"
    kind: paper
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Standard decoupled weight decay shrinks every coordinate unconditionally (`w <- w - lr * wd * w - lr * u`), even on coordinates where the optimizer update `u` is actively trying to *increase* `|w|` (`u * w < 0`). **Cautious Weight Decay** applies a binary alignment mask `I(u * w >= 0)` so weight decay acts **only** when the update and the weight share the same sign (i.e., when optimization is already pulling the weight toward zero):

```
mask = (update * weight >= 0).to(weight.dtype)
weight = weight - lr * (update + wd * mask * weight)
```

Because `mask` is `0` whenever `u` opposes decay, CWD never creates an artificial gradient-vs-decay tug-of-war at stationary points, yet still bounds weight norms whenever updates oscillate around zero.

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def cautious_weight_decay_step(param: torch.Tensor, update: torch.Tensor, lr: float, wd: float):
    # update is the preconditioned step direction (e.g. Adam m_hat/(sqrt(v_hat)+eps) or Muon orthogonalized G)
    if wd != 0.0:
        mask = (update * param >= 0).to(param.dtype)
        param.add_(param * mask, alpha=-lr * wd)
    param.add_(update, alpha=-lr)
```

## Hyperparameter Knobs & Safe Defaults

- Drop-in with existing `wd` (`0.1` for AdamW/Muon), or optionally increase `wd` by `1.5×–2×` because roughly half of coordinates are masked at any given step.
- Works identically on top of `adamw-decoupled`, `muon-optimizer`, and `polar-express-and-normuon`.

## 100-Step Smoke Test

- Log `mean((update * param >= 0).float())` across hidden 2D layers: expect `~0.48–0.55` (near half of coordinates aligned). Confirm final parameter Frobenius norms stay bounded rather than drifting upward (if norms grow too fast, raise `wd` slightly to account for the ~50% duty cycle).

## Tradeoffs, Failure Modes & Scale Behavior

- Requires fusing the mask into custom/compiled optimizer kernels (`@torch.compile` or Triton) rather than calling stock `torch.optim.AdamW(fused=True)`, which does not yet expose the sign-mask flag natively.
- Because effective average decay is roughly halved when reusing the exact same scalar `wd`, verify weight-norm trajectories over multi-trillion horizons and retune `wd` upward if norms creep.
