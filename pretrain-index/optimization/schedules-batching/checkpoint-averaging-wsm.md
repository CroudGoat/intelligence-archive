---
id: checkpoint-averaging-wsm
name: Checkpoint Averaging, Model Souping & WSM (Warmup-Stable-and-Merge)
category: schedules-batching
modalities:
  - modality-agnostic
era: 2024
summary: "Averages weights across trailing checkpoints of a single run (EMA / WSM) or across parallel annealing branches (OLMo 2 model souping), matching or beating expensive LR decay tails while enabling decay-free continual pre-training."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Model Souping
  - WSM
  - Tail Weight Averaging
  - LAWA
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
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - wsd-schedule
    - adamw-decoupled
    - muon-optimizer
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging (ICLR 2026)"
    date: "2025-07"
    scale:
      params_total: "1B-8B LLMs"
      precision: "bf16"
    outcome: positive
    metric: "downstream_benchmarks_and_val_loss"
    delta: "Matched or beat WSD decay on MATH, HumanEval, and MMLU-Pro without decaying LR by merging checkpoints across the trailing stable window; merge duration proved more critical than checkpoint spacing"
    notes: "Showed a formal equivalence between LR cooldown decay and weighted checkpoint averaging."
    source_url: "https://arxiv.org/abs/2507.17634"
    locator: "Section 3-5, Table 1-2"
  - source_label: "2 OLMo 2 Furious (AllenAI Cooldown Souping)"
    date: "2025-01"
    scale:
      params_total: "7B / 13B / 32B"
      tokens: "4T-6T"
      precision: "bf16"
    outcome: positive
    metric: "downstream_eval_average"
    delta: "Uniformly averaging 3 independent mid-training annealing branches consistently outperformed every individual annealed checkpoint across benchmarks"
    notes: "Zero extra inference cost and trivial post-hoc evaluation."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 4.3, Table 6"
  - source_label: "modded-nanogpt speedrun (Tail EMA + Raised LR Floor)"
    date: "2026-06"
    scale:
      params_total: "124M"
      tokens: "<350M"
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "Tail weight averaging (EMA) paired with a higher terminal LR floor beat decaying LR all the way to zero"
    notes: "Confirms weight averaging works across both 124M speedruns and 32B frontier runs."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging for LLM Pre-training"
    url: "https://arxiv.org/abs/2507.17634"
    kind: paper
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

During high-LR constant-phase training (or late-stage annealing), model weights bounce stochastically inside a wide low-loss basin. **Checkpoint averaging / WSM** exploits the linear mode connectivity of nearby checkpoints: averaging `K` checkpoints along the final training window (intra-run WSM/EMA) or averaging `M` parallel annealing runs branched from the same stable checkpoint (inter-run model souping) cancels gradient noise and lands in the flat center of the basin—delivering the loss drop of a learning-rate decay **without** killing the optimizer's plasticity!

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def merge_checkpoints_fp32(state_dicts: list[dict[str, torch.Tensor]], weights: list[float] | None = None):
    n = len(state_dicts)
    w = weights if weights is not None else [1.0 / n] * n
    merged = {}
    for key in state_dicts[0].keys():
        acc = torch.zeros_like(state_dicts[0][key], dtype=torch.float32)
        for sd, alpha in zip(state_dicts, w):
            acc.add_(sd[key].float(), alpha=alpha)
        merged[key] = acc.to(state_dicts[0][key].dtype)
    return merged
```

## Hyperparameter Knobs & Safe Defaults

- **Intra-run WSM window:** Merge duration (typically the last **5%–15% of steps** in the stable phase) matters much more than the exact number of checkpoints (`K = 8–20` evenly spaced checkpoints is plenty).
- **Inter-run OLMo-style souping:** Fork `3–5` annealing branches with different random seeds or slightly varied high-quality data mixes from a shared WSD checkpoint, then uniformly average them in FP32.
- **Always accumulate in FP32** before casting back to BF16 to avoid quantization drift across many checkpoints.

## 100-Step Smoke Test

- Save 5 checkpoints over the final 20% of a short proxy run and evaluate validation loss of the uniform FP32 average vs the single final checkpoint: the average should strictly beat or match the last checkpoint immediately (if it degrades badly, the window spans too large an LR/trajectory shift or checkpoints come from disconnected basins).

## Tradeoffs, Failure Modes & Scale Behavior

- Requires saving extra checkpoints on disk (cheap with async checkpointing) or maintaining one CPU/GPU EMA shadow copy.
- **Do not** average checkpoints separated by a major architectural/context-length jump or far-apart training stages without checking linear mode connectivity first.
