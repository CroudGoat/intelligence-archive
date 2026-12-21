---
id: plasticity-loss-in-extended-pretraining
name: "Sublinear Plasticity Loss in Extended & Stationary Multilingual Pre-Training"
category: scaling-laws
modalities:
  - text
  - modality-agnostic
era: 2026
summary: "Shows that modern decoder-only Transformers suffer measurable loss of plasticity during extended pre-training—even under stationary multilingual data with no abrupt task shifts—and that the onset horizon grows only sublinearly with parameter count (5M–314M non-embedding params). Scaling up delays, but does not eliminate, model stiffening."
optimizes:
  - sample-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Plasticity Loss in Pre-training
  - Sublinear Plasticity Scaling
  - Model Stiffening in Overtraining
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off:
  - compute-efficiency
blast_radius: config-only
symptoms_addressed:
  - late-stage-plateau
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - continual-pretraining-replay-and-scheduling
    - data-constrained-epoch-scaling
    - mid-training-annealing-cooldown
  conflicts_with: []
  evolved_from:
    - overtraining-inference-optimal-scaling
observations:
  - source_label: "Zyphra Research (Plasticity Loss in Pre-training)"
    date: "2026-06"
    scale:
      params_total: "5M-314M non-embedding params"
    outcome: negative
    metric: "plasticity_onset_vs_parameter_count"
    delta: "Measured clear loss of plasticity during extended pre-training whose onset scaled only sublinearly with parameter count, occurring even under stationary multilingual training without sharp task switches"
    notes: "Challenges the common assumption behind ultra-long overtraining and perpetual continual pre-training that larger models stay indefinitely malleable; independent frontier-scale (>10B) replication remains open."
    source_url: "https://arxiv.org/abs/2606.24752"
    locator: "Abstract & Scaling Analysis (5M-314M)"
assumptions:
  relies_on:
    - "Extended token horizons pushing models well past Chinchilla-optimal budgets (D/N >> 20)"
    - "Standard continual/extended pre-training optimization loops lacking explicit plasticity-preservation interventions"
  why_it_stalled: "Discovered recently (June 2026) at 5M-314M non-embedding scale; whether the exact sublinear exponent holds unchanged at 10B-1T+ scale with modern normalization, Muon/AdamW WD tuning, and WSD schedules remains an active open empirical question."
sources:
  - title: "Loss of Plasticity in Extended Pre-training (Zyphra Research)"
    url: "https://arxiv.org/abs/2606.24752"
    kind: paper
---

## Problem & Motivation

In reinforcement learning and continual learning, **loss of plasticity** (the progressive inability of a trained network to learn new targets as effectively as a freshly initialized network) is a well-documented phenomenon. In LLM pre-training, however, practitioners widely assumed that:
1. Pre-training on a diverse, **stationary** web/multilingual corpus prevents stiffening.
2. Scaling model size up eliminates the issue anyway.

Zyphra Research (June 2026, `arXiv:2606.24752`) tested this directly across `5M–314M` non-embedding decoder-only Transformers and found the opposite: **plasticity degrades measurably during extended pre-training**, appears **even under stationary multilingual streams**, and the token horizon before onset grows only **sublinearly** with parameter count `N`—meaning larger models delay the cliff, but never outrun it indefinitely!

## Mechanism & Clean-Room Architecture

To *diagnose* plasticity loss in your own extended pre-training or overtraining pipeline (distinct from mere learning-rate decay or data exhaustion), you must separate **current loss** from **adaptability to a fresh distribution/task**:

1. **Snapshot probing protocol**: Save periodic checkpoints `θ_t` along the main pre-training trajectory (e.g., at `10%, 25%, 50%, 75%, 100%` of total tokens).
2. **Identical probe branch**: From each checkpoint `θ_t`, fork a cheap, fixed-hyperparameter short adaptation run on a held-out **novel probe domain** (never seen in the main stream, e.g., an unseen language, synthetic grammar, or fresh domain slice), using the *same* probe LR schedule and batch size (optionally resetting optimizer states so stale `v_t`/momentum doesn't confound the comparison!).
3. **Compare adaptation speed & floor**: Measure both final probe loss and area-under-the-loss-curve relative to a fresh randomly initialized baseline (or early checkpoint `θ_0`). Rising probe loss (or slower descent slope) as main-run tokens `t` increase signals progressive **plasticity loss**, typically accompanied by internal diagnostics such as shrinking effective weight/feature rank, growing weight norms, or dead/saturated neurons.

```python
import copy
import torch

def measure_checkpoint_plasticity(
    model_fn,
    state_dict: dict,
    probe_loader,
    probe_steps: int = 200,
    lr: float = 3e-4,
    device: str = "cuda",
) -> dict:
    """Clean-room plasticity probe: measures adaptability of checkpoint θ_t on a novel domain."""
    model = model_fn().to(device)
    model.load_state_dict(copy.deepcopy(state_dict))
    model.train()
    # Fresh optimizer removes stale momentum/v_t as a confound
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    losses = []
    it = iter(probe_loader)
    for _ in range(probe_steps):
        x, y = next(it)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    return {
        "probe_start_loss": losses[0],
        "probe_end_loss": sum(losses[-20:]) / 20.0,
        "probe_auc": sum(losses) / len(losses),
    }
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Confusing LR schedule decay with true plasticity loss**: If you probe checkpoints using their *inherited* cosine-decayed LR (near `0` late in training), late checkpoints trivially look "rigid." Always evaluate plasticity using a **fixed standardized probe LR** (or small LR sweep) with **fresh optimizer states**.
- **In-domain loss can still creep down while plasticity collapses**: Main-stream validation loss improves slowly through memorization/refinement even as the network's ability to absorb a new language, modality, or mid-training reasoning corpus degrades sharply.
- **Scale extrapolation caution**: Zyphra's controlled curves span `5M–314M` non-embedding params. Do *not* blindly extrapolate a fitted sublinear onset formula directly to `70B–1T` frontier runs without checking checkpoint plasticity probes at intermediate `1B–8B` scales!
- **Interaction with weight decay & normalization**: Aggressive/stale LR–WD imbalances (`weight-decay-ema-timescale-scaling`) accelerate feature collapse and norm growth, mimicking or compounding plasticity loss.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `probe_cadence` | Every `5–10%` of run tokens | Cheap relative to main run (`~200–500` steps per fork) |
| `probe_domain` | Held-out unseen language / synthetic task | Avoid overlapping with main pre-training corpus |
| `probe_optimizer` | Fresh `AdamW` | Isolates weight-state plasticity from stale `v_t` buffers |
| `internal_proxies` | Effective feature rank, weight norm, dormant neuron % | Correlate early with plasticity drift at near-zero compute |

## 100-Step Smoke Test

- Run `measure_checkpoint_plasticity` on three early checkpoints (`step 0`, `step 20%`, `step 50%` of a short proxy run) plus a quick **effective rank / dormant-activation** log on FFN intermediates.
- Verify the probe setup gives sensible dynamic range (early checkpoints adapt cleanly faster than a degenerate/frozen baseline) and does not leak probe data into the main run.

## When NOT to Use

- As an excuse to halt or restart short Chinchilla-optimal runs (`D/N ≈ 20`), where plasticity degradation is minimal compared to under-training.
- Note that this entry is primarily a **scaling-law diagnostic & cautionary phenomenon** rather than a single drop-in architectural fix; if plasticity drop is confirmed mid-run, pair with continual-pretraining mitigations (e.g., replay mixing, LR re-warm/WD audit, or evaluating checkpoint resets / branching from earlier malleable WSD checkpoints).
