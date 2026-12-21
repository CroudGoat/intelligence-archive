---
id: progressive-depth-width-growth
name: Progressive Depth Stacking (Gstack) & Width Expansion
category: model-growth-transfer
modalities:
  - modality-agnostic
era: 2019
summary: "Pre-trains a shallower (or narrower) model during early high-FLOP-waste stages and then expands depth via block stacking (Gstack) before continuing training, cutting total pre-training compute by 15%-50% while matching from-scratch full-depth quality."
optimizes:
  - compute-efficiency
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Gstack
  - Progressive Stacking
  - StackBERT
  - Net2Net Model Growth
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - wsd-schedule
    - pre-ln-rmsnorm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "StackBERT: Efficient Training of BERT by Progressively Stacking (Gong et al., ICML 2019)"
    date: "2019-06"
    scale:
      params_total: "BERT-Base / Large"
      precision: "fp32/fp16"
    outcome: positive
    metric: "training_time_reduction"
    delta: "Progressively stacking shallower trained layers to target depth cut BERT pre-training time substantially while matching from-scratch GLUE performance"
    notes: "Motivated by the observation that early self-attention maps are largely local/shared across layers; foundational precursor to LLM Gstack."
    source_url: "https://proceedings.mlr.press/v97/gong19a.html"
    locator: "PMLR Vol. 97, pp. 2337-2346 (Section 3-4)"
  - source_label: "Stacking Your Transformers: Gstack (Du et al., NeurIPS 2024)"
    date: "2024-05"
    scale:
      params_total: "400M -> 7B (up to 750B tokens)"
      precision: "bf16"
    outcome: positive
    metric: "compute_savings_and_val_loss"
    delta: "Depth-wise block stacking (Gstack) beat width expansion, interpolation, and random-init stacking across 400M-7B, reaching identical loss in ~54% less early compute (~25%-50% total speedup)"
    notes: "Showed concatenating the entire L-layer block stack [1..L, 1..L] (cyclic stacking) beats interleaving [1,1,2,2..L,L] because layer-to-layer representation hierarchies stay intact!"
    source_url: "https://doi.org/10.52202/079017-0336"
    locator: "Section 3-5, Table 1-3, Figure 2"
sources:
  - title: "Efficient Training of BERT by Progressively Stacking (StackBERT, ICML 2019)"
    url: "https://proceedings.mlr.press/v97/gong19a.html"
    kind: paper
  - title: "Stacking Your Transformers: A Closer Look at Model Growth for Efficient LLM Pre-Training"
    url: "https://doi.org/10.52202/079017-0336"
    kind: paper
---

## Mechanism

During the first 20%–40% of pre-training, a deep model spends massive FLOPs learning basic token frequencies and local syntax that a half-depth model learns identically at 2× the speed. **Progressive Depth Stacking (`Gstack`)** exploits this:
1. Train an `L/2`-layer model for the first `~20%–35%` of compute (e.g., `16` layers → `32` layers).
2. Expand depth via **direct block stacking** `[block_0, ..., block_{L/2-1}, copy(block_0), ..., copy(block_{L/2-1})]` (preserving the trained bottom→top hierarchy rather than duplicating adjacent layers `[0, 0, 1, 1]`).
3. Reset (or warmly copy) optimizer states on the newly added blocks, run a brief LR re-warmup (`500–1,000` steps), and continue training to target horizon.

## Minimal Clean-Room Pseudocode

```python
import copy

def gstack_expand_depth(small_blocks: list, target_layers: int) -> list:
    # Cyclic/direct stacking preserves learned low->high representation transitions!
    expanded = []
    for i in range(target_layers):
        src = small_blocks[i % len(small_blocks)]
        expanded.append(src if i < len(small_blocks) else copy.deepcopy(src))
    return expanded
```

## Hyperparameter Knobs & Safe Defaults

- **Growth timing:** Grow around **`25%–40%`** of total training compute (too early saves little; too late leaves insufficient tokens for the deeper stack to specialize and catch up before cooldown).
- **Direct stacking beats interpolation:** Du et al. (2024) systematically ablated 4 growth operators (direct stacking, layer interpolation, zero-init insertion, width splitting) and found **direct cyclic stacking** consistently won across scales up to `7B`.
- **Warmup LR after expansion:** Always run a short `500–1,000`-step LR warmup after doubling depth so the momentary distribution shift at the seam (`layer L/2 - 1 -> layer L/2`) does not trigger a loss spike.

## 100-Step Smoke Test

- After expanding depth, verify loss drops back below the pre-expansion loss within `~1%–3%` of remaining steps; if loss stays elevated for thousands of steps, check that embeddings/`lm_head` were preserved intact and that LR was briefly re-warmed.

## Tradeoffs, Failure Modes & Scale Behavior

- Introduces operational complexity in distributed training (changing `PP` stage count or FSDP sharding topology mid-run requires checkpoint resharding).
- **Compositional bonus:** Works seamlessly with `wsd-schedule`—train the shallow model in a constant-LR stable phase, grow depth, continue stable phase, and decay once at full depth!
