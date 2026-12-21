---
id: ademamix-dual-ema-momentum
name: "AdEMAMix (Dual Fast + Slow EMA Momentum)"
category: optimizers
modalities:
  - modality-agnostic
era: 2024
summary: "Augments AdamW by mixing a standard fast first-moment EMA (`beta1=0.9`) with a very slow long-horizon EMA (`beta3=0.9999`) weighted by `alpha`, enabling rapid response to recent gradients while retaining signal from tens of thousands of steps ago for up to ~2x data efficiency."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - AdEMAMix
  - Dual EMA AdamW
secondary_categories:
  - training-stability
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - cosine-lr-schedule
    - quantized-optimizer-states-8bit
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "The AdEMAMix Optimizer: Better, Faster, Older (Pagliardini, Ablin & Grangier, Apple, 2024)"
    date: "2024-09"
    scale:
      params_total: "1.3B (plus 110M-300M ablations & ViT)"
      tokens: "101B vs 197B baseline"
      precision: "bf16"
    outcome: positive
    metric: "data_efficiency_to_target_val_loss"
    delta: "1.3B LLM trained with AdEMAMix on 101B tokens matched AdamW trained on 197B tokens (~1.95x data efficiency) with <3% step-time overhead"
    notes: "Also slowed forgetting substantially across training; requires warmup schedules for `alpha` and `beta3` to avoid early-step instability."
    source_url: "https://arxiv.org/abs/2409.03137"
    locator: "Abstract, Section 3-4"
  - source_label: "Fantastic Pretraining Optimizers and Where to Find Them (Wen et al., 2025)"
    date: "2025-09"
    scale:
      params_total: "0.1B-1.2B"
      tokens: "1x-8x Chinchilla"
    outcome: mixed
    metric: "fair_tuned_speedup_vs_adamw"
    delta: "Scalar/elementwise Adam variants generally showed smaller (<1.1x) speedups over heavily retuned AdamW than originally reported once LR, beta, and WD were tuned equally at full cooldown"
    notes: "Important skeptical benchmark: always evaluate AdEMAMix after full LR decay against an equally tuned AdamW baseline with matching beta2/eps."
    source_url: "https://arxiv.org/abs/2509.02046"
    locator: "Abstract & Experimental Findings"
assumptions:
  relies_on:
    - "Extra HBM headroom is available for a third optimizer state buffer (`m2`, +33%-50% state memory vs AdamW) unless quantized to 8-bit/BF16."
    - "Long training horizons (`>= 10K-100K` steps) where `beta3 = 0.9999` actually spans meaningful history."
  why_it_stalled: "Extra state memory per parameter (+1 buffer) raises FSDP/HBM pressure at 70B+ scale, and follow-up fair-tuning sweeps (`2509.02046`) found smaller margin over aggressively tuned AdamW than the headline ~2x gain."
sources:
  - title: "The AdEMAMix Optimizer: Better, Faster, Older"
    url: "https://arxiv.org/abs/2409.03137"
    kind: paper
  - title: "ml-ademamix Official Reference Repository"
    url: "https://github.com/apple-aiml-research/ml-ademamix"
    kind: repository
---

## Problem & Motivation

Standard AdamW summarizes gradient history with a **single** exponential moving average (`beta1 = 0.9`), which effectively forgets gradients older than ~`1 / (1 - beta1) = 10` steps. Raising `beta1` directly (say to `0.999`) keeps older signal alive, but makes the optimizer painfully sluggish to react to recent curvature changes and causes instability. **AdEMAMix** breaks this single-timescale tradeoff cleanly by maintaining **two** momentum EMAs in parallel: a fast EMA (`beta1 = 0.9`) for rapid local steering and a very slow EMA (`beta3 = 0.9999`) that averages out stochastic noise over tens of thousands of steps.

## Mechanism & Clean-Room Architecture

For gradient $g_t$ at step $t$:

$$
m_{1,t} = \beta_1 m_{1,t-1} + (1 - \beta_1) g_t
$$

$$
m_{2,t} = \beta_3 m_{2,t-1} + (1 - \beta_3) g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
\theta_t = \theta_{t-1} - \eta_t \left( \frac{\hat{m}_{1,t} + \alpha_t m_{2,t}}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1} \right)
$$

Crucially, `m2` uses **no bias correction** — instead, both `alpha_t` (ramped linearly `0 -> alpha`) and `beta3_t` (scheduled smoothly from `beta1 -> beta3` using a half-life warmup) prevent early random-direction gradients from dominating or creating step-1 overshoot.

```python
import math
import torch

def ademamix_schedules(step: int, t_warmup: int, beta1: float, beta3_target: float, alpha_target: float):
    if t_warmup <= 0 or step >= t_warmup:
        return beta3_target, alpha_target
    frac = step / t_warmup
    alpha_t = frac * alpha_target
    # Half-life linear interpolation in log space (smooth transition from beta1 to beta3)
    hl_start = math.log(0.5) / math.log(beta1) - 1.0
    hl_end = math.log(0.5) / math.log(beta3_target) - 1.0
    hl_t = (1.0 - frac) * hl_start + frac * hl_end
    beta3_t = 0.5 ** (1.0 / (hl_t + 1.0))
    return beta3_t, alpha_t

@torch.no_grad()
def ademamix_step(param, grad, m1, m2, v, step, lr, wd, beta1=0.9, beta2=0.999, beta3=0.9999, alpha=5.0, eps=1e-8, t_alpha_beta3=50000):
    b3_t, a_t = ademamix_schedules(step, t_alpha_beta3, beta1, beta3, alpha)
    m1.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    m2.mul_(b3_t).add_(grad, alpha=1.0 - b3_t)
    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
    numer = (m1 / bc1) + a_t * m2

    if wd != 0.0:
        param.mul_(1.0 - lr * wd)
    param.addcdiv_(numer, denom, value=-lr)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Skipping `t_alpha_beta3` warmup causes early instability:** Enabling `alpha = 5..8` and `beta3 = 0.9999` immediately at step 1 lets initial random-init gradients pollute momentum for tens of thousands of steps. Always ramp `alpha` and `beta3` together over `t_alpha_beta3` (often set equal to total steps `T` or a large fraction of it).
- **Short-run caveat:** On tiny runs (`< 10,000` steps), `beta3 = 0.9999` has a half-life of `~6,931` steps — the slow buffer barely moves! Use smaller `beta3` (`0.99 – 0.999`) for short runs.
- **Hidden memory bill (+33–50% optimizer states):** Storing `m1`, `m2`, and `v` in FP32 takes `12 bytes/param` (vs `8` for AdamW). On tight HBM clusters, store `m2` in BF16 or combine with `quantized-optimizer-states-8bit`.
- **Fair-tuning skepticism:** Wen et al. (2025, `2509.02046`) caution that tuning `adamw-decoupled` equally hard (especially `beta2`, `lr`, `wd`) and evaluating strictly at the **end of LR decay** dramatically narrows reported speedups for scalar AdamW variants — always run an end-of-cooldown A/B before migrating a large cluster.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `alpha` | `5.0 – 8.0` | `2.0 – 10.0` | Larger values lean harder on slow history; scale inversely with gradient non-stationarity. |
| `beta3` | `0.9999` (long runs `>50K` steps) | `0.99 – 0.9999` | Match half-life `ln(0.5)/ln(beta3)` to roughly `5–20%` of total training steps. |
| `t_alpha_beta3` | `T_total` (or `50K – 100K`) | `0.1T – 1.0T` | Linear ramp avoids early-phase overshoot. |
| `beta1`, `beta2`, `eps` | `0.9`, `0.95 – 0.999`, `1e-8` | Standard AdamW ranges | Reuse tuned AdamW LR/WD as a starting point, then sweep LR slightly downward if needed. |

## 100-Step Smoke Test

1. Confirm setting `alpha=0.0` reproduces `torch.optim.AdamW` trajectories exactly (`max_abs_diff < 1e-6` in FP32).
2. Log `m2.norm() / m1.norm()` over steps 1–100 with `t_alpha_beta3 > 0`: ratio should start near `~0.1–1.0` and evolve smoothly with zero NaN/Inf.
3. Verify optimizer memory footprint matches expectations (`+1` buffer per trainable parameter).

## When NOT to Use

- Do **not** use AdEMAMix when you are strictly **optimizer-HBM bound** and cannot spare the extra momentum buffer (prefer `adamw-decoupled`, `adafactor-factored-moments`, or `lion-sign-momentum`).
- Avoid on highly non-stationary multi-stage curricula with abrupt domain switches unless you decay/reset `m2` at stage boundaries — stale `beta3=0.9999` momentum can fight the new distribution.
