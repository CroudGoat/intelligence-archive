---
id: pretraining-checkpoint-merging-and-lmc
name: "Pre-training Checkpoint Merging & Linear Mode Connectivity (Dense & MoE)"
category: model-growth-transfer
modalities:
  - text
  - multimodal
era: 2025
summary: "Applies weight merging directly across large-scale dense and MoE pre-training trajectories (beyond simple end-of-run cooldown EMA/WSM), showing that merging constant-LR checkpoints boosts downstream quality, helps recover from loss spikes without full restarts, and cheaply predicts annealing performance."
optimizes:
  - sample-efficiency
  - stability
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Pre-training Model Merging
  - Checkpoint Merging LMC
  - ByteDance Pre-training Merging
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: config-only
symptoms_addressed:
  - loss-spike
  - late-stage-plateau
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - wsd-schedule
    - branch-train-merge-and-mix
    - batch-skipping-and-checkpoint-rollback
  conflicts_with: []
  evolved_from:
    - checkpoint-averaging-wsm
observations:
  - source_label: "Li et al. (ByteDance, Model Merging in Pre-training of LLMs)"
    date: "2025-05"
    scale:
      params_total: "large-scale dense & MoE pre-training"
    outcome: positive
    metric: "downstream_quality_and_annealing_predictability"
    delta: "Merging constant-LR pre-training checkpoints consistently improved validation/downstream performance across dense and MoE models, reduced loss-spike damage, and served as a low-cost proxy for annealing behavior"
    notes: "Showed substantial linear mode connectivity (LMC) persists across checkpoints saved along the constant-LR phase of large LLM trajectories; distinct from post-training task vectors and pure cooldown-only EMA."
    source_url: "https://arxiv.org/abs/2505.12082"
    locator: "Abstract & Dense/MoE Pre-training Merging Experiments"
assumptions:
  relies_on:
    - "Checkpoints saved from the same pre-training trajectory (or closely branched trajectories) sharing linear mode connectivity"
    - "Consistent parameter alignment (crucial for MoE experts, which cannot be merged across unaligned independent permutations)"
  why_it_stalled: "Disk/storage footprint of keeping dozens of full-size checkpoints along a frontier run, plus loss-barrier risk if merging checkpoints taken too far apart in training steps or across abrupt data/LR shifts."
sources:
  - title: "Model Merging in Pre-training of Large Language Models"
    url: "https://arxiv.org/abs/2505.12082"
    kind: paper
---

## Problem & Motivation

Standard checkpoint averaging (`checkpoint-averaging-wsm`) is typically applied only at the *very end* of a run (or across the final cooldown/decay tail). During the long, expensive **constant-LR plateau** of WSD pre-training (`wsd-schedule`), teams normally evaluate noisy raw single checkpoints—spending massive GPU budgets running branched annealing probes just to judge checkpoint quality, or discarding progress when a spike hits mid-run.

Li et al. (ByteDance, 2025) investigated **checkpoint merging directly during pre-training** for both dense and sparse MoE LLMs and demonstrated three practical wins:
1. **Free quality lift**: Merging checkpoints along a constant-LR trajectory yields a sharp, consistent drop in loss and rise in downstream metrics (acting like an offline LR decay that cancels stochastic gradient noise!).
2. **Low-cost annealing proxy**: Merging constant-LR checkpoints predicts how the model will behave after an expensive cooldown/annealing branch—letting teams compare runs mid-flight at near-zero GPU cost.
3. **Loss-spike recovery**: Blending around or discarding a spiked segment preserves healthy momentum without rolling back tens of thousands of steps.

## Mechanism & Clean-Room Architecture

Given `K` checkpoints `{θ_{t_1}, ..., θ_{t_K}}` saved at regular intervals along a pre-training trajectory (typically during a constant-LR stage):

$$
\theta_{\text{merge}} = \sum_{i=1}^{K} w_i \, \theta_{t_i}, \qquad \sum_{i=1}^{K} w_i = 1, \quad w_i \ge 0
$$

- **Uniform / Windowed Average (`WSM`-style)**: Equal weights over the most recent `K` checkpoints (captures variance reduction over a rolling window).
- **Exponential / Recency-Weighted**: `w_i ∝ exp(λ * i)` or tuned linearly/by power law to favor newer checkpoints (closer to the latest learned features) while still smoothing noise from earlier ones.
- **FP32 accumulation**: Always accumulate `sum(w_i * θ_i)` in **FP32** before casting back to BF16/FP8—accumulating in BF16 loses precision rapidly when `K >= 8` or `w_i` is small!
- **MoE considerations**: Along a *single* trajectory, expert indices remain aligned throughout training, so naive elementwise merging works directly for MoE router + expert weights (unlike merging two *separately* initialized MoEs, which requires permutation matching).

```python
import torch

@torch.no_grad()
def merge_trajectory_checkpoints(
    state_dicts: list[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Clean-room FP32-accumulated linear checkpoint merge (dense or single-run MoE)."""
    k = len(state_dicts)
    assert k >= 2
    if weights is None:
        weights = [1.0 / k] * k
    total_w = float(sum(weights))
    weights = [w / total_w for w in weights]

    merged: dict[str, torch.Tensor] = {}
    for key in state_dicts[0].keys():
        ref = state_dicts[0][key]
        if ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float32)
            for sd, w in zip(state_dicts, weights):
                acc.add_(sd[key].float(), alpha=w)
            merged[key] = acc.to(ref.dtype)
        else:
            # Non-floating buffers (e.g., step counters/int indices) take latest checkpoint
            merged[key] = state_dicts[-1][key].clone()
    return merged
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Loss barriers across huge intervals**: Merging checkpoints separated by too much training progress (or spanning a major domain switch / abrupt LR jump) hits a quadratic **loss barrier** where the midpoint performs *worse* than the latest checkpoint. Always start with a rolling tail window (`K = 3–10`) before widening the span.
- **BF16 rounding kills small-weight merges**: Adding `0.05 * θ_old` into a BF16 accumulator truncates nearly every update (`< 1/256` ULP). Accumulate strictly in **FP32** on CPU/RAM or GPU streaming buffers!
- **MoE router scale drift**: Verify whether MoE router biases/aux-loss-free offsets (`aux-loss-free-moe-balancing`) should be averaged or copied directly from the latest checkpoint—averaging stale load-balancing biases can cause transient imbalance on the first few batches after resuming.
- **Offline eval merge vs live weight replacement**: Use `θ_merge` safely for **evaluation and final checkpoint export**, or initialize a *cooldown/annealing* branch from `θ_merge`; replacing live weights mid-training while keeping stale AdamW `m_t`/`v_t` buffers can cause temporary step shock unless optimizer states are warmed or reset gently.
- **Storage planning**: Saving periodic full-parameter BF16 snapshots (without optimizer states!) is cheap (~2 bytes/param vs ~16 bytes/param for full checkpoints)—separate **eval/merge weight snapshots** from heavy **fault-recovery checkpoints**.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `merge_window (K)` | `3–10` checkpoints | Wider windows smooth more noise but risk spanning a barrier |
| `weighting_scheme` | Uniform or recency-weighted (EMA) | Recency-weighted adapts faster when loss is still dropping steeply |
| `accum_dtype` | `float32` | Mandatory to avoid BF16 summation truncation |
| `snapshot_cadence` | Every `~1–5%` of plateau tokens | Store weights-only BF16 snapshots to minimize disk cost |

## 100-Step Smoke Test

- Check **Linear Mode Connectivity (LMC)** cheaply by evaluating validation loss at `α ∈ {0.0, 0.25, 0.5, 0.75, 1.0}` between two saved checkpoints `θ_a` and `θ_b`: if `L(0.5*θ_a + 0.5*θ_b) <= max(L(θ_a), L(θ_b))` (ideally strictly below *both*), merging is healthy and barrier-free.
- Confirm your `merge_trajectory_checkpoints` script produces **bit-identical** output when given `[θ, θ]` with weights `[0.5, 0.5]` (catches accidental dtype truncation or non-float buffer corruption).

## When NOT to Use

- Across **independently initialized** models (or unaligned MoEs trained from different random seeds)—severe permutation barriers ruin linear weight averaging.
- On the very early rapid-descent phase (first `~5–10%` of training), where checkpoints sit in rapidly shifting basins and averaging drags the model backward toward under-trained states.
