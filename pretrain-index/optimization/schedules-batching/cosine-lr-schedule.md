---
id: cosine-lr-schedule
name: Warmup + Matched-Horizon Cosine Learning Rate Decay
category: schedules-batching
modalities:
  - modality-agnostic
era: 2016
summary: "Linearly warms up LR from 0 to peak lr_max and smoothly decays along a half-cosine curve to min_lr (typically 0.1 * lr_max or 0.0) matched strictly to the total token budget T; foundational baseline now increasingly superseded by horizon-free WSD schedules."
optimizes:
  - sample-efficiency
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - Cosine Decay
  - SGDR Cosine Schedule
  - Matched Cosine
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: config-only
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - chinchilla-isoflop-scaling
  conflicts_with:
    - schedule-free-optimization
    - linear-decay-to-zero-and-rsqrt-schedules
  evolved_from: []
observations:
  - source_label: "SGDR: Stochastic Gradient Descent with Warm Restarts (Loshchilov & Hutter, ICLR 2017)"
    date: "2016-08"
    scale:
      params_total: "CIFAR / ImageNet baselines"
      precision: "fp32"
    outcome: positive
    metric: "test_error"
    delta: "Introduced cosine annealing schedule, outperforming step-wise LR drops on deep networks"
    notes: "Modern LLM pre-training uses a single-cycle half-cosine (no restarts) preceded by linear warmup."
    source_url: "https://arxiv.org/abs/1608.03983"
    locator: "Section 3-4"
  - source_label: "Training Compute-Optimal LLMs / Chinchilla (Hoffmann et al., 2022)"
    date: "2022-03"
    scale:
      params_total: "70M -> 70B"
      tokens: "5B -> 1.4T"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_vs_cycle_mismatch"
    delta: "Proved that setting cosine cycle length >1.25x the actual training budget severely degrades final validation loss; matching cycle length strictly to T beat mismatched schedules across every scale"
    notes: "This exact horizon lock-in is why WSD (wsd-schedule) replaced cosine for continual/multi-branch frontier training in 2024-2026."
    source_url: "https://doi.org/10.52202/068431-2176"
    locator: "Section 3.1, Figure A1"
sources:
  - title: "SGDR: Stochastic Gradient Descent with Warm Restarts"
    url: "https://arxiv.org/abs/1608.03983"
    kind: paper
  - title: "Training Compute-Optimal Large Language Models"
    url: "https://doi.org/10.52202/068431-2176"
    kind: paper
---

## Mechanism

After a short linear warmup (`~0.5%–2%` of total steps, typically `500–2,000` steps) to let Adam's second moment `v_t` stabilize without early gradient overshoot, cosine decay smoothly lowers learning rate from `lr_max` down to `lr_min`:

```
lr(t) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * (t - T_w) / (T - T_w)))
```

## Minimal Clean-Room Pseudocode

```python
import math

def cosine_lr(step: int, warmup_steps: int, total_steps: int, max_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    min_lr = max_lr * min_lr_ratio
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
```

## Hyperparameter Knobs & Safe Defaults

- **`min_lr_ratio`:** Historically `0.1` (Chinchilla, Llama 1/2), though modern ablations (Llama 3, SmolLM2/3) show decaying all the way to **`0.01` or `0.0`** squeezes out additional final-stage loss reduction!
- **Warmup length:** Scale with global batch size (`~1B–8B` tokens warmup for multi-trillion runs; `100–500` steps for `<1B` proxy runs).

## 100-Step Smoke Test

- Print `lr` at steps `0`, `warmup_steps`, `total_steps // 2`, and `total_steps - 1` before launch to confirm `lr` reaches `max_lr` at `warmup_steps` and hits `min_lr` strictly at `total_steps` (not `10×` later!).

## Tradeoffs, Failure Modes & Scale Behavior

- **Fatal operational flaw:** You cannot cleanly extend a finished cosine run (LR is already crushed at `min_lr`, so re-warming LR causes an immediate loss spike and wasted compute) and you cannot fairly compare two intermediate checkpoints at `50%` of different target horizons. Use `wsd-schedule` whenever token budget may expand or multiple annealing branches are planned!
