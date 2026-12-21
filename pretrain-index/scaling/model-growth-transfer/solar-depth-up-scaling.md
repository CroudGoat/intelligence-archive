---
id: solar-depth-up-scaling
name: "SOLAR Depth Up-Scaling (DUS) with Mid-Layer Overlap & Continued Pre-training"
category: model-growth-transfer
modalities:
  - text
  - multimodal
era: 2023
summary: "Scales a pre-trained dense Transformer into a deeper dense model (e.g., 7B -> 10.7B) by duplicating the checkpoint, removing m layers from the top of the first copy and m layers from the bottom of the second copy, concatenating them, and running continued pre-training. Avoids MoE routing/all-to-all overhead, though the splice boundary triggers a transient loss spike."
optimizes:
  - compute-efficiency
  - systems-throughput
evidence_tier: T3_production_adopted
aliases:
  - SOLAR DUS
  - Depth Up-Scaling
  - Mid-Layer Splice Growth
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: config-only
symptoms_addressed:
  - loss-spike
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - hypercloning-width-expansion
    - ligo-linear-growth-operator
    - continual-pretraining-replay-and-scheduling
  conflicts_with: []
  evolved_from:
    - progressive-depth-width-growth
observations:
  - source_label: "SOLAR 10.7B (Kim et al., Upstage)"
    date: "2023-12"
    scale:
      params_total: "7B -> 10.7B (32 -> 48 layers)"
    outcome: positive
    metric: "downstream_benchmark_performance_and_simplicity"
    delta: "Scaled a 32-layer 7B dense checkpoint to a 48-layer 10.7B dense model (dropping m=8 top/bottom layers at the splice boundary) followed by continued pre-training, achieving strong benchmark gains without MoE serving complexity"
    notes: "Key observation: naive splice creates a sharp initial loss spike, requiring sufficient continued pre-training tokens and careful LR warmup/re-annealing to heal and surpass the source model."
    source_url: "https://arxiv.org/abs/2312.15166"
    locator: "Abstract & Depth Up-Scaling Method"
assumptions:
  relies_on:
    - "A strong pre-trained dense Transformer checkpoint whose width/head_dim/tokenizer remain fixed"
    - "Continued pre-training token budget substantial enough to heal the spliced layer discontinuity"
  why_it_stalled: "Creating a hard splice between layer (L - m) and layer m triggers a large initial loss spike that demands significant continued pre-training tokens; compared to zero-initialized residual insertion or MoE upcycling, DUS increases dense per-token FLOPs linearly with total depth."
sources:
  - title: "SOLAR 10.7B: Scaling Large Language Models with Simple yet Effective Depth Up-Scaling"
    url: "https://arxiv.org/abs/2312.15166"
    kind: paper
---

## Problem & Motivation

Dense-to-MoE upcycling (`dense-to-moe-upcycling`) scales total parameters cheaply but introduces router collapse, load-balancing overhead, and multi-GPU all-to-all communication (`expert-parallelism-deepep`) during both training and serving. Conversely, training a slightly larger dense model (e.g., `10.7B` or `14B`) from scratch throws away the compute invested in a strong `7B` checkpoint.

**SOLAR Depth Up-Scaling (DUS)** takes the simplest possible engineering path: duplicate a pre-trained `L`-layer dense model into two copies, slice `m` layers off the **top** of Copy 1 and `m` layers off the **bottom** of Copy 2, stack them into a `2L - 2m` layer dense model, and heal the seam with continued pre-training.

## Mechanism & Clean-Room Architecture

Given a pre-trained `L`-layer model (preserving embeddings, final norm, and `lm_head` untouched):
1. **Copy 1 (lower half)**: keep layers `[0, 1, ..., L - m - 1]` (drops the top `m` specialized output-refining layers).
2. **Copy 2 (upper half)**: keep layers `[m, m + 1, ..., L - 1]` (drops the bottom `m` input-parsing layers).
3. **Concatenate**: form the `2L - 2m` layer stack `[0 .. L-m-1] + [m .. L-1]`.
   - For SOLAR 10.7B (`L = 32`, `m = 8`): `[0..23] + [8..31]` → **`48` layers**.
   - Keeping the earliest layers (`[0..m-1]`) once at the bottom and final layers (`[L-m..L-1]`) once at the top preserves the input embedding interface and `lm_head` interface intact!
4. **Continued Pre-training**: Run continued pre-training with a fresh optimizer warmup so the seam between layer `L - m - 1` and layer `m` adapts smoothly and the duplicated middle layers specialize into distinct depths.

```python
import copy
import torch.nn as nn

def solar_depth_upscale(layers: nn.ModuleList, drop_m: int) -> nn.ModuleList:
    """Clean-room SOLAR Depth Up-Scaling (DUS) layer splice.

    Example: L=32, drop_m=8 -> layers[0:24] + layers[8:32] (48 layers).
    """
    n_layers = len(layers)
    assert 0 < drop_m < n_layers, f"drop_m={drop_m} must be in (0, {n_layers})"

    lower = [copy.deepcopy(layers[i]) for i in range(n_layers - drop_m)]
    upper = [copy.deepcopy(layers[i]) for i in range(drop_m, n_layers)]
    return nn.ModuleList(lower + upper)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Expect a brutal step-0 loss spike**: Unlike exact identity-layer insertion (zero-init residual branches), splicing layer `L - m - 1` directly into layer `m` feeds high-depth hidden states into low-depth projections! Initial validation loss jumps sharply above the parent `7B` model—do not panic and abort at step 50, because loss drops rapidly once continued pre-training warms up.
- **Keep `m` balanced (`drop_m` ablation)**: Too small `m` (e.g., `m = 1` or `0`, pure doubling) produces the largest seam discontinuity and duplicates the very bottom/top interface layers unnecessarily; too large `m` yields almost no depth gain. SOLAR found `m = 8` for `L = 32` (25% dropped per copy, `1.5×` total layers) hits a clean sweet spot.
- **Alternative to soften the seam**: If your continued pre-training budget is tiny (`< 10B` tokens), zero-initializing the output projections (`W_O`, `W_down`) of duplicated inserted layers avoids the splice shock completely—whereas DUS relies on having *enough* continued pre-training tokens to let the duplicated middle layers break symmetry and reorganize.
- **Fresh optimizer states**: You *must* reset AdamW moments (and run a proper LR warmup + decay/cooldown) on the expanded stack; inheriting old source-model moments causes wild early gradient updates across the splice boundary.
- **Pipeline-parallel rank mapping**: Updating layer count (`32 -> 48`) shifts PP stage divisibility—re-verify `num_layers % pp_size == 0` before launching distributed CPT.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `drop_m` | `L // 4` (e.g., `m = 8` for `L = 32`) | Produces `1.5×` total depth; smaller `m` increases seam spike |
| `embedding / lm_head` | Kept verbatim from source | Unchanged width preserves exact tokenizer compatibility |
| `cpt_lr_schedule` | Warmup + decay (fresh AdamW) | Match typical CPT LR (`~0.2×–0.5×` original peak) |
| `cpt_token_budget` | Enough to recover + surpass source | Too few tokens leaves model worse than parent checkpoint |

## 100-Step Smoke Test

- Verify step-0 layer count, total param count, and forward/backward pass shapes (confirm zero NaNs at the splice boundary).
- Track validation loss and per-layer activation/gradient norms at steps `0, 10, 50, 200, 500`: confirm the high initial loss drops sharply and smoothly past the random-init regime and watch the gradient norm at layers `L - m - 1` and `L - m` settle back into alignment with neighboring layers.

## When NOT to Use

- If you have almost zero continued pre-training budget (e.g., `< 1–2%` of original tokens)—the splice shock won't finish healing, leaving the scaled model worse than the parent.
- If you want **constant active FLOPs** (lower inference cost per parameter)—use `dense-to-moe-upcycling` or `drop-upcycling-moe` instead of dense DUS.
- When expanding across **width** as well—consider `hypercloning-width-expansion` or `ligo-linear-growth-operator`.
