---
id: cautious-optimizers-sign-masking
name: "Cautious Optimizers (C-AdamW / C-Lion Sign-Agreement Update Masking)"
category: optimizers
modalities:
  - modality-agnostic
era: 2024
summary: "Applies a one-line binary sign-agreement mask `I(u * g > 0)` (rescaled by mask density) directly to the gradient-step update of any momentum optimizer (AdamW, Lion, etc.) so coordinates only step when the momentum update aligns with the current stochastic gradient — distinct from Cautious Weight Decay."
optimizes:
  - sample-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - C-AdamW
  - C-Lion
  - Cautious AdamW
  - Sign-Masked Updates
secondary_categories:
  - training-stability
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off: []
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - cautious-weight-decay
    - lion-sign-momentum
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "Cautious Optimizers: Improving Training with One Line of Code (Liang et al., 2024)"
    date: "2024-11"
    scale:
      params_total: "60M-1B Llama-style LLMs & MAE"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_and_convergence_speed"
    delta: "Reported up to ~1.47x speedup for C-AdamW and ~1.28x for C-Lion over vanilla baselines with zero extra optimizer state memory"
    notes: "Provably preserves Hamiltonian/monotonic descent properties when rescaled by `d / max(sum(mask), 1)` (paper also writes `d / (sum(mask) + 1)`; negligible difference at LLM tensor sizes)."
    source_url: "https://arxiv.org/abs/2411.16085"
    locator: "Abstract, Section 2-4"
  - source_label: "Fantastic Pretraining Optimizers and Where to Find Them (Wen et al., 2025)"
    date: "2025-09"
    scale:
      params_total: "0.1B-1.2B"
      tokens: "1x-8x Chinchilla"
    outcome: mixed
    metric: "fair_tuned_speedup_vs_adamw"
    delta: "Under equal-budget hyperparameter tuning evaluated post-cooldown, scalar sign-masking gains were modest (<1.1x over tuned AdamW)"
    notes: "Treat as a cheap zero-memory ablation rather than expecting large speedups over well-tuned AdamW."
    source_url: "https://arxiv.org/abs/2509.02046"
    locator: "Abstract & Scalar Optimizer Comparison"
assumptions:
  relies_on:
    - "Batch size is large enough that current stochastic gradient `g_t` sign contains real directional signal rather than pure microbatch noise."
    - "Distinct from `cautious-weight-decay`: C-AdamW gates the *optimizer update* against the *gradient* (`u * g > 0`), whereas CWD gates *weight decay* against the *update* (`u * w >= 0`)."
  why_it_stalled: "Modest gains (<1.1x) under fair sweeps (`2509.02046`) and lack of native support in stock `torch.optim.AdamW(fused=True)` kept widespread production adoption behind CWD and matrix preconditioners."
sources:
  - title: "Cautious Optimizers: Improving Training with One Line of Code"
    url: "https://arxiv.org/abs/2411.16085"
    kind: paper
  - title: "Fantastic Pretraining Optimizers and Where to Find Them"
    url: "https://arxiv.org/abs/2509.02046"
    kind: paper
---

## Problem & Motivation

Momentum buffers help optimizers push through flat valleys and cancel stochastic noise, but momentum **overshoots**: right after passing a curvature corner or sharp ravine, the running average `m_t` keeps pushing parameters **uphill** against the current gradient `g_t` on coordinates where `u_t * g_t < 0`. **Cautious Optimizers** (Liang et al., 2024) eliminate momentum overshoot in a single line: zero out update coordinates that disagree in sign with the current gradient `g_t`, and rescale the surviving coordinates to preserve expected step magnitude.

*(Important distinction: `cautious-weight-decay` masks **weight decay** using `update * weight >= 0`; Cautious Optimizers mask the **gradient update** using `update * grad > 0`. Both can be applied together cleanly!)*

## Mechanism & Clean-Room Architecture

Given base optimizer update direction $u_t$ (for example, AdamW's $\hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$ or Lion's `sign(c_t)`) and current stochastic gradient $g_t$:

$$
\phi_t = \mathbb{I}(u_t \odot g_t > 0)
$$

$$
\tilde{u}_t = u_t \odot \phi_t \cdot \frac{d}{\max(\|\phi_t\|_1,\; 1)}
$$

Notice the inner product $\langle \tilde{u}_t, g_t \rangle \ge 0$ holds **strictly at every step** — guaranteeing descent direction w.r.t. the current mini-batch loss even when momentum carries stale directions!

```python
import math
import torch

@torch.no_grad()
def cautious_adamw_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    step: int,
    lr: float,
    wd: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    min_scale_floor: float = 0.0,  # optional stability guard if mask gets sparse
):
    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    update = (m / bc1) / ((v.sqrt() / math.sqrt(bc2)).add_(eps))

    # One-line cautious sign-agreement mask + density rescaling
    mask = (update * grad > 0).to(update.dtype)
    scale = mask.mean().clamp_min(1.0 / mask.numel())
    if min_scale_floor > 0.0:
        scale = scale.clamp_min(min_scale_floor)
    cautious_update = update * mask / scale

    if wd != 0.0:
        param.mul_(1.0 - lr * wd)
    param.add_(cautious_update, alpha=-lr)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Forgetting the `1 / mask.mean()` rescaling:** Without rescaling, zeroing ~30–50% of coordinates silently shrinks your effective learning rate by ~1.5–2×, confusing comparisons with unmasked AdamW! Conversely, if a tiny tensor happens to have `mask.mean() == 0.01`, dividing by `0.01` creates a **100× spike** — always guard with a safe floor or per-tensor/global denominator (`clamp_min(0.1)` or `clamp_min(1.0)`).
- **Small microbatch variance trap:** If the effective batch size is very small/noisy, `grad` sign flips randomly on flat coordinates, so cautious masking chases mini-batch noise and *hurts* convergence. Only apply with properly large effective batches.
- **Confusing C-AdamW with Cautious Weight Decay (CWD):** Keep both concepts separate in code reviews — C-AdamW modifies `update` against `grad`; CWD modifies `wd * param` against `update`.
- **Fair-tuning expectations (`2509.02046`):** Expect modest improvements (`<1.1×`) rather than dramatic `1.5×` speedups once the baseline AdamW's `lr`, `beta2`, and `wd` are equally tuned and evaluated post-cooldown.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `scale_denominator` | `mask.mean().clamp_min(0.1)` (per tensor) | Global vs per-tensor | Per-tensor gives layerwise normalization; floor prevents 100× spikes on tiny 1D biases. |
| `lr` / `wd` | Same as base AdamW/Lion | Slight LR tweak (`0.8x–1.1x`) | Retune LR slightly if combining with `cautious-weight-decay`. |
| `apply_to_1d` | Optional (often skip tiny biases/norms) | 2D+ only or all params | Tiny 1D tensors have noisier mask-density estimates. |

## 100-Step Smoke Test

1. Log `mask.mean()` per layer across steps 1–100: expect healthy agreement around **`~0.55 – 0.85`** (momentum usually agrees with current grad over half the time; if it drops below `0.3` persistently, LR or batch noise is excessive).
2. Confirm `torch.isfinite(cautious_update).all()` and watch for sudden spikes on tiny 1D LayerNorm weights.
3. Verify optimizer memory footprint matches baseline AdamW identically (`0` extra state tensors).

## When NOT to Use

- Do **not** use C-AdamW on ultra-noisy small-batch training where stochastic gradient signs are unreliable.
- Skip if switching away from PyTorch's fused `torch.optim.AdamW(fused=True)` kernel introduces more step-time overhead (via extra unfused Triton/eager launches) than the modest convergence gain.
