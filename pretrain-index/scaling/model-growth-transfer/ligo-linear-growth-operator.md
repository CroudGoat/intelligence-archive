---
id: ligo-linear-growth-operator
name: "LiGO: Learned Linear Growth Operator (Kronecker Width & Depth Expansion)"
category: model-growth-transfer
modalities:
  - text
  - vision
era: 2023
summary: "Learns a compact Kronecker-factorized linear operator that maps weights of a smaller pre-trained Transformer simultaneously into wider and deeper target dimensions, replacing hand-crafted tiling/stacking heuristics and saving up to ~50% of pre-training compute. Requires a brief operator-fitting phase plus careful norm and optimizer resets at expansion."
optimizes:
  - compute-efficiency
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - LiGO
  - Learned Linear Growth Operator
  - Kronecker Model Growth
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - hypercloning-width-expansion
    - solar-depth-up-scaling
  conflicts_with: []
  evolved_from:
    - progressive-depth-width-growth
observations:
  - source_label: "LiGO (Wang et al., ICLR 2023)"
    date: "2023-03"
    scale:
      params_total: "BERT / GPT-2 class growth"
    outcome: positive
    metric: "pretraining_compute_savings_vs_scratch"
    delta: "Saved up to ~50% of pre-training compute compared to training target-sized Transformers from scratch, outperforming heuristic stacking and Net2Net/tiling growth operators"
    notes: "Factorizes the linear growth mapping into small width and depth Kronecker matrices optimized over ~100 steps on target-architecture training loss before full continued pre-training."
    source_url: "https://arxiv.org/abs/2303.00980"
    locator: "Abstract & Transformer Growth Experiments"
assumptions:
  relies_on:
    - "A pre-trained smaller source model sharing the exact same Transformer block structure and tokenizer as the target model"
    - "A brief (~100-step) optimization phase to fit the growth operator matrices on target-architecture gradients"
  why_it_stalled: "More complex to engineer into FSDP/TP/PP sharded frontier stacks than simple stacking (`solar-depth-up-scaling`) or exact cloning (`hypercloning-width-expansion`), and can introduce tricky coupling between learned growth matrices, LayerNorm/RMSNorm scales, and optimizer momentum resets at the expansion boundary."
sources:
  - title: "Learning to Grow Pretrained Models for Efficient Transformer Training"
    url: "https://arxiv.org/abs/2303.00980"
    kind: paper
---

## Problem & Motivation

Training a large Transformer from scratch wastes FLOPs learning basic syntax, token statistics, and low-rank attention structure inside high-dimensional matrices. Classic growth heuristics—stacking layers (`Gstack`), copying/averaging weights, or `Net2Net` tiling—avoid random re-initialization but rely on rigid, hand-crafted expansion rules that often produce suboptimal symmetry, variance shifts, or large loss spikes when growing **both width and depth simultaneously**.

**LiGO** (Wang et al., ICLR 2023) unifies heuristic expansion rules as special cases of a **linear map** from source weights `θ_s` to target weights `θ_t = M θ_s`, and **learns** that mapping directly by minimizing target-architecture training loss for a brief warm-start phase before normal continued pre-training!

## Mechanism & Clean-Room Architecture

A dense linear operator mapping every matrix `W_s ∈ R^{d1 × d2}` across `L_s` layers to `L_t` layers of size `D1 × D2` would be impossibly huge. LiGO factorizes it via **Kronecker / separable width-and-depth operators**:

1. **Width Expansion (`G_width`)**: For each linear layer type, define learnable small expansion matrices `A ∈ R^{D1 × d1}` and `B ∈ R^{D2 × d2}`, mapping a source weight matrix to a wider one via `W_wide = A @ W_s @ B^T` (generalizing `Net2Net` tiling, zero-padding, and random splitting simultaneously).
2. **Depth Expansion (`G_depth`)**: Combine the widened layers across depth via a small learnable mixing matrix `C ∈ R^{L_t × L_s}`: `W_t^{(l')} = sum_{l=1}^{L_s} C_{l', l} W_wide^{(l)}` (generalizing stacking, interpolation, and residual insertion).
3. **Two-phase execution**:
   - *Phase 1 (Learn operator, ~100 steps)*: Freeze source weights `θ_s`, optimize **only** the tiny growth matrices `{A, B, C}` on the target model's standard pre-training loss and data stream. (Because `{A, B, C}` can be initialized around classic stacking/identity-tiling, optimization starts smoothly.)
   - *Phase 2 (Materialize & train)*: Evaluate `θ_t = G(θ_s)` once to initialize the target model, discard the growth operator, reset/warm the optimizer, and run standard continued pre-training.

```python
import torch
import torch.nn as nn

class LiGOKroneckerExpander(nn.Module):
    """Clean-room width+depth linear growth operator for a stack of linear weights."""
    def __init__(self, l_src: int, l_tgt: int, out_src: int, out_tgt: int, in_src: int, in_tgt: int):
        super().__init__()
        # Width factors initialized near normalized repeat/identity tiling
        self.A = nn.Parameter(self._init_factor(out_tgt, out_src))
        self.B = nn.Parameter(self._init_factor(in_tgt, in_src))
        # Depth mixing matrix initialized near cyclic stacking (copy l % l_src)
        C = torch.zeros(l_tgt, l_src)
        for l_prime in range(l_tgt):
            C[l_prime, l_prime % l_src] = 1.0
        self.C = nn.Parameter(C)

    @staticmethod
    def _init_factor(tgt: int, src: int) -> torch.Tensor:
        mat = torch.zeros(tgt, src)
        for i in range(tgt):
            mat[i, i % src] = 1.0
        # Slight symmetry-breaking noise helps gradient flow in Phase 1
        return mat + 1e-3 * torch.randn_like(mat)

    def forward(self, src_weights: torch.Tensor) -> torch.Tensor:
        """src_weights: [l_src, out_src, in_src] -> returns [l_tgt, out_tgt, in_tgt]."""
        # Step 1: width expand each source layer via A @ W @ B^T
        widened = torch.einsum("oi,lij,kj->lok", self.A, src_weights, self.B)
        # Step 2: mix widened layers along depth via C
        return torch.einsum("ml,lok->mok", self.C, widened)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Width-expansion variance inflation**: In `W_wide = A @ W_s @ B^T`, summing over repeated/mixed columns inflates forward activation variance unless `B` (or output) is scaled by `d_src / d_tgt` (matching the input fan-in factor). Unscaled initialization causes immediate explosion when `d_tgt > 2 * d_src`.
- **Symmetry breaking vs initial loss**: Exact zero-noise cyclic tiling makes duplicated channels receive identical gradients in Phase 1; small noise (`~1e-3`) breaks symmetry, while initializing `C` near cyclic stacking or interpolation avoids a massive step-0 loss jump.
- **Hidden cost of Phase 1 memory**: Optimizing `{A, B, C}` requires running forward+backward through the **full target-size model** while keeping the source weights materialized to differentiate into `G(θ_s)`. On very large models (`> 10B`), Phase 1 needs careful activation checkpointing or small layer-group chunking.
- **Optimizer reset at Phase 2**: Do *not* reuse the source model's AdamW `m_t`/`v_t` states (shapes don't match anyway, and Phase 1's operator LR is much higher than Phase 2's backbone LR); re-warm LR cleanly at the start of Phase 2.
- **Compute-accounting check**: Measure compute savings **including** the FLOPs spent pre-training the small source model AND fitting LiGO—never count Phase 2 alone!

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `operator_fit_steps` | `~100` steps | Longer fitting gives diminishing returns vs starting Phase 2 |
| `width_init` | Normalized repeat/stack + tiny noise | Prevents variance blow-up and breaks exact symmetry |
| `depth_init` | Cyclic stack (`l % l_src`) or interpolation | Beats random depth initialization |
| `operator_lr` | Higher than backbone LR | Tune lightly on 50-step curve (Phase 1 only optimizes small factors) |
| `phase2_lr_warmup` | Short warmup from low LR | Heals boundary transition smoothly |

## 100-Step Smoke Test

- Verify step-0 loss of `G_init(θ_s)` before Phase 1 gradient updates is well below random-initialization loss (typically near or moderately above the source model's loss depending on growth factor).
- Run Phase 1 for `50–100` steps: confirm target validation loss drops steeply during operator fitting alone, then materialize `θ_t` and verify zero NaNs or norm blow-up during the first 100 steps of Phase 2.

## When NOT to Use

- If growing **width only** and you want strict exact function preservation at step 0 without running an operator-fitting phase—use `hypercloning-width-expansion`.
- If growing **depth only** on a production distributed stack where engineering simplicity matters most—use `solar-depth-up-scaling`.
- When you have no existing small model to grow from and are running a single-shot Frontier Chinchilla run (where simple from-scratch training avoids multi-stage checkpointing complexity).
