---
id: linear-decay-to-zero-and-rsqrt-schedules
name: "Linear Decay-to-Zero (D2Z), `1-sqrt` Cooldown & Inverse-Sqrt (rsqrt) Schedules"
category: schedules-batching
modalities:
  - modality-agnostic
era: 2024
summary: "Covers the three major non-cosine LR decay families: horizon-agnostic inverse-sqrt (`rsqrt` / Noam), WSD `1-sqrt` cooldown curves (Hägele et al. 2024), and Straight-to-Zero linear decay (D2Z, Bergsma et al. 2025) showing decaying to `0` rather than `0.1 * peak_lr` yields major compute savings at compute-optimal budgets."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - D2Z
  - Straight to Zero
  - Linear Decay to Zero
  - 1-sqrt Cooldown
  - rsqrt Schedule
secondary_categories:
  - scaling-laws
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: config-only
symptoms_addressed:
  - late-stage-plateau
  - hp-transfer-failure
edges:
  requires: []
  synergizes_with:
    - wsd-schedule
    - checkpoint-averaging-wsm
    - weight-decay-ema-timescale-scaling
  conflicts_with:
    - cosine-lr-schedule
  evolved_from:
    - cosine-lr-schedule
observations:
  - source_label: "Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs (Bergsma et al., Cerebras, 2025)"
    date: "2025-02"
    scale:
      params_total: "LLM scaling suite across compute-optimal budgets"
      hardware: "Cerebras CS-3"
    outcome: positive
    metric: "tokens_per_param_to_target_val_loss"
    delta: "Linear decay-to-zero (D2Z) consistently outperformed standard cosine 10x decay (to 0.1 * peak_lr), matching lower loss targets with up to 60% fewer tokens-per-parameter at compute-optimal scales"
    notes: "Framed AdamW as an EMA balancing early bias reduction (high LR) and late variance reduction (decay to zero)."
    source_url: "https://arxiv.org/abs/2502.15938"
    locator: "Abstract, Section 2-4"
  - source_label: "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (Hägele et al., 2024)"
    date: "2024-05"
    scale:
      params_total: "210M-3B LLMs"
      precision: "bf16"
    outcome: positive
    metric: "scaling_law_reuse_and_final_val_loss"
    delta: "Constant LR followed by a short `1-sqrt` cooldown matched or outperformed fixed-horizon cosine schedules while allowing checkpoint reuse across arbitrary durations"
    notes: "Pairing constant LR with Stochastic Weight Averaging (SWA) reduced cooldown cost even further."
    source_url: "https://arxiv.org/abs/2405.18392"
    locator: "Abstract, Section 3-4"
  - source_label: "Scaling Vision Transformers (Zhai et al., 2021)"
    date: "2021-06"
    scale:
      params_total: "ViT-B to ViT-G (2B)"
    outcome: positive
    metric: "open_ended_training_and_cooldown"
    delta: "Showed inverse-sqrt (`rsqrt`) decay followed by short linear cooldown to zero enables infinite-horizon pretraining with flexible branch-off checkpoints"
    notes: "Canonical predecessor to modern WSD cooldown workflows."
    source_url: "https://arxiv.org/abs/2106.04560"
    locator: "Section 3 (Reciprocal Square-Root Schedule)"
assumptions:
  relies_on:
    - "Target training stop step `T` (or cooldown window `T_decay`) is known when decaying all the way to `0`."
    - "Post-training / continued pretraining after a `lr=0` checkpoint will explicitly re-warmup the LR rather than resuming at `0`."
  why_it_stalled: "Decades of BERT/GPT-3/Chinchilla recipes copied `min_lr = 0.1 * peak_lr` with cosine decay out of habit — practitioners feared `min_lr = 0` would hurt adaptability, even though decaying to zero cleanly suppresses late-stage gradient noise variance."
sources:
  - title: "Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs"
    url: "https://arxiv.org/abs/2502.15938"
    kind: paper
  - title: "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations"
    url: "https://arxiv.org/abs/2405.18392"
    kind: paper
  - title: "Scaling Vision Transformers"
    url: "https://arxiv.org/abs/2106.04560"
    kind: paper
---

## Problem & Motivation

Standard `cosine-lr-schedule` training almost universally sets `min_lr = 0.1 * peak_lr` (a 10× decay) and commits to a fixed total horizon `T` before step 1. That leaves **two major inefficiencies** on the table:
1. Stopping at `0.1 * peak_lr` leaves substantial stochastic gradient noise inside the final weights (preventing optimal variance reduction at the end of training — Bergsma et al. 2025).
2. Committing to a fixed cosine curve forbids extending or branching scaling-law experiments mid-run.

**Linear Decay-to-Zero (D2Z)** fixes the first problem directly (dropping `min_lr` from `0.1 * peak_lr` to **`0.0`** with a simple straight line!), while **`1-sqrt` WSD cooldown** and **horizon-agnostic `rsqrt`** fix both horizon lock-in and optimal variance collapse.

## Mechanism & Clean-Room Architecture

After linear warmup over $W$ steps to peak learning rate $\eta_{\max}$:

- **Linear D2Z (fixed horizon $T$):** $\eta(t) = \eta_{\max} \cdot \left(1 - \frac{t - W}{T - W}\right)$.
- **WSD `1-sqrt` cooldown (starts at $T_s = T - D$ for cooldown length $D$):** $\eta(t) = \eta_{\max} \cdot \left(1 - \sqrt{\frac{t - T_s}{D}}\right)$ — drops faster early in cooldown and lingers longer near low LRs to settle smoothly into the basin minimum.
- **Inverse-sqrt (`rsqrt`, Zhai et al. 2021) + short linear cooldown:** $\eta(t) = \eta_{\max} \cdot \frac{\sqrt{W + s_0}}{\sqrt{t + s_0}}$, then linearly decay $\to 0$ during final cooldown.

```python
import math

def get_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    mode: str = "linear_d2z",      # "linear_d2z" | "wsd_1_minus_sqrt" | "rsqrt"
    cooldown_frac: float = 0.2,
    rsqrt_timescale: int = 10000,
) -> float:
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(warmup_steps, 1)

    if mode == "linear_d2z":
        progress = min(1.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1))
        return peak_lr * (1.0 - progress)

    cooldown_steps = max(1, int(total_steps * cooldown_frac))
    decay_start = total_steps - cooldown_steps

    if mode == "wsd_1_minus_sqrt":
        if step < decay_start:
            return peak_lr
        u = min(1.0, (step - decay_start) / cooldown_steps)
        return peak_lr * (1.0 - math.sqrt(u))

    if mode == "rsqrt":
        base = peak_lr * math.sqrt((warmup_steps + rsqrt_timescale) / (step + rsqrt_timescale))
        if step < decay_start:
            return base
        # Linear tail cooldown to 0
        u = min(1.0, (step - decay_start) / cooldown_steps)
        return base * (1.0 - u)

    raise ValueError(f"Unknown schedule mode: {mode}")
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Zero LR hurts *mid-run* checkpoints if stopped early:** Under aggressive D2Z, the final 10–15% of training produces a sharp loss plunge; comparing a D2Z run against cosine at `50%` progress is misleading because rankings routinely flip during the final decay to zero (`2509.02046`).
- **Late data-mix shift warning:** Once LR falls below `~0.05 * peak_lr`, the model barely absorbs new factual domains. If running `mid-training-annealing-cooldown` with fresh high-quality data, start the domain switch at the *start* of cooldown (before LR approaches `0`).
- **Weight decay interaction at `lr -> 0`:** In decoupled AdamW (`w <- w * (1 - lr * wd)`), decaying `lr` to `0` naturally turns off weight decay smoothly at the end of training — which is desirable! Just double-check that custom WD hooks don't apply unscaled constant `wd` independently of `lr` when `lr = 0`.
- **Re-warming for continual pretraining:** If you intend to run Stage 2 continual pretraining from a D2Z checkpoint, apply a brief LR re-warmup (e.g. `1–5%` of Stage 2 steps) — or branch Stage 2 from a pre-cooldown `wsd_1_minus_sqrt` / `rsqrt` checkpoint!

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `min_lr` | `0.0` (exact zero!) | `0.0 – 0.01 * peak_lr` | Core D2Z finding: dropping from `0.1x` to `0.0` improves final loss significantly. |
| `cooldown_frac` (`WSD`) | `0.15 – 0.20` | `0.10 – 0.30` | `1-sqrt` beats linear inside short WSD cooldowns (Hägele et al. 2024). |
| `warmup_steps` | `0.5% – 5%` of run | `200 – 4000` steps | Use longer warmup if peak LR is near the stability edge. |
| `peak_lr` | Often slightly *higher* (`~1.1–1.3x`) for D2Z than cosine | Tune via proxy sweep | Because linear decays sooner than cosine, peak LR can tolerate slight increase. |

## 100-Step Smoke Test

1. Plot `get_lr(step)` over `[0, total_steps]` before launching: assert `lr(0) > 0`, peak equals `peak_lr` at `warmup_steps`, curve has **zero discontinuities**, and `lr(total_steps) == 0.0`.
2. Log `lr` directly from `optimizer.param_groups[0]["lr"]` (not just the config formula) to verify PyTorch/scheduler hooks aren't skipping steps or clamping `min_lr` unexpectedly.
3. Confirm AdamW weight decay scales down proportionally with `lr` as training enters cooldown.

## When NOT to Use

- Do **not** commit to a full-run `linear_d2z` from step 1 if you plan to evaluate/branch intermediate checkpoints at unknown future horizons (`2x`, `4x`, `8x` tokens) — use `wsd_1_minus_sqrt` or `rsqrt` so you keep a healthy pre-cooldown trunk!
- Avoid `min_lr = 0` during *continual* adaptation phases where you intend to keep training seamlessly on a stream of shifting online data without restarting cooldowns.
