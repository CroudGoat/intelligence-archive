---
id: embedding-gradient-shrinking
name: "Embedding Gradient Shrinking (EGS, 0.1x Scaling)"
category: training-stability
modalities:
  - text
  - multimodal
era: 2022
summary: "Multiplies the backward gradient entering the input token embedding layer by a constant shrink factor (typically `alpha = 0.1`), stabilizing 100B+ scale FP16/BF16 pretraining against embedding-driven gradient-norm spikes without the downstream degradation caused by heavy embedding LayerNorm."
optimizes:
  - stability
evidence_tier: T3_production_adopted
aliases:
  - EGS
  - Embedding Gradient Shrink
  - GLM-130B Embedding Shrink
secondary_categories:
  - tokenization
scale_regimes:
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off:
  - sample-efficiency
blast_radius: local-module
symptoms_addressed:
  - loss-spike
  - grad-norm-explosion
edges:
  requires: []
  synergizes_with:
    - fp32-precision-islands-and-wd-masks
    - batch-skipping-and-checkpoint-rollback
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "GLM-130B: An Open Bilingual Pre-trained Model (Zeng et al., 2022)"
    date: "2022-10"
    scale:
      params_total: "130B"
      tokens: "400B"
      precision: "fp16"
    outcome: positive
    metric: "gradient_norm_spike_frequency_and_zero_shot"
    delta: "Setting `alpha = 0.1` eliminated almost all embedding-driven gradient-norm spikes and subsequent training collapses at 130B scale without sacrificing downstream zero-shot accuracy (unlike BLOOM-176B's embedding LayerNorm)"
    notes: "Originally adapted from CogView (multimodal Transformer). Diagnosed by observing input embedding grad norms were orders of magnitude larger than transformer block layers right before collapses."
    source_url: "https://arxiv.org/abs/2210.02414"
    locator: "Section 3.3 (Embedding Layer Gradient Shrink)"
assumptions:
  relies_on:
    - "Spikes originate in anomalously large input-embedding gradient norms during early/mid training (common in FP16 or ultra-large vocabularies without QK-Norm/no-decay embeddings)."
    - "Token embeddings are **not** completely frozen (as in ViT patch projections); `alpha > 0` lets vocabulary rows continue adapting smoothly."
  why_it_stalled: "BF16 mixed precision, `qk-norm`, `z-loss`, untied embeddings (`embedding-untie-and-sparse-row-updates`), and excluding embeddings from weight decay (`OLMo 2`) eliminated many of the original FP16 GLM-130B failure modes — so EGS is now typically kept as a targeted surgical fix rather than a mandatory default."
sources:
  - title: "GLM-130B: An Open Bilingual Pre-trained Model"
    url: "https://arxiv.org/abs/2210.02414"
    kind: paper
---

## Problem & Motivation

During 100B+ parameter pretraining (famously documented in GLM-130B), training collapses consistently lag a sudden **gradient-norm spike** by a handful of steps. Profiling layer-by-layer gradient norms reveals that the culprit is very often the **input token embedding layer**, whose gradient norm exceeds Transformer block gradients by **orders of magnitude** and swings wildly during early training.

In vision Transformers (MoCo v3), you can fix this by freezing the patch embedding projection completely — impossible in LLMs where tens of thousands of discrete vocabulary tokens must be learned from scratch! Meanwhile, adding a full LayerNorm directly after token embeddings (as in BLOOM-176B) stabilized spikes but harmed downstream zero-shot performance. **Embedding Gradient Shrinking (EGS)** offers a simple, clean fix: scale *only* the backward gradient flowing into the embedding table by $\alpha = 0.1$ while leaving the forward pass completely identical.

## Mechanism & Clean-Room Architecture

Using the straight-through detachment identity directly on the embedded tensor $x = E(\text{input\_ids})$:

$$
\tilde{x} = \alpha \cdot x + (1 - \alpha) \cdot \text{sg}(x)
$$

- **Forward pass:** $\tilde{x} = x$ (**bit-identical** values and activations!).
- **Backward pass:** $\frac{\partial \mathcal{L}}{\partial E} = \alpha \cdot \frac{\partial \mathcal{L}}{\partial x}$ (backward gradients flowing from deeper layers into $x$ are unaffected; only the gradient entering the embedding table $E$ is scaled by $\alpha$, e.g. `0.1`).

```python
import torch

def apply_embedding_gradient_shrink(word_embeds: torch.Tensor, alpha: float = 0.1) -> torch.Tensor:
    """Straight-through EGS trick from GLM-130B / CogView.
    Forward is exact identity; backward scales gradient into the embedding table by `alpha`.
    """
    if alpha >= 1.0:
        return word_embeds
    return word_embeds * alpha + word_embeds.detach() * (1.0 - alpha)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Tied weights (`wte == lm_head`) caveat:** If `lm_head` shares weight storage with `word_embeds`, EGS placed right after `wte(input_ids)` shrinks **only the input-embedding gradient branch** by `alpha`, while the **output `lm_head` gradient branch** stays at `1.0x`! That asymmetric gradient ratio is completely safe (even desirable to keep logits responsive!), though it can surprise engineers expecting total `wte.grad` to shrink strictly by `0.1x`.
- **Under-training rare tokens if `alpha` is too small:** Setting `alpha = 0.01` or `0.0` (freezing embeddings) starves rare vocabulary items and new multilingual/special tokens. Under **AdamW** (ignoring `eps`), scaling a tensor's gradient by a constant $\alpha = 0.1$ cancels out in $m_t / \sqrt{v_t}$! In practice, EGS still helps by **preventing the embedding gradient from hijacking global gradient-norm clipping** (`clip_grad_norm_(1.0)`) and suppressing sudden transient spike ratios relative to running $v_t$.
- **Interaction with global clipping:** Before EGS, a single embedding spike of norm `100` triggers global clipping that scales down *every* Transformer block's gradient by `0.01x`! EGS prevents embeddings from drowning out the rest of the model during clipping.
- **Scale check:** Because EGS shrinks rare-token signal slightly relative to AdamW `eps` and `wd`, re-check embedding norms after 500–2000 steps if using high `eps` (e.g., `1e-5`).

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `alpha` | `0.1` (GLM-130B) | `0.05 – 0.3` | Lower values dampen spikes harder; `1.0` disables EGS completely. |
| `layer_target` | Input `word_embeds` output only | Embedding lookup output | Never apply EGS inside Transformer residual streams — only right after `wte(input_ids)`. |
| `warmup_or_permanent` | Permanent or early-run (`0 – 20%`) | Permanent | Can relax toward `1.0` only after confirming embedding grad norms settle. |

## 100-Step Smoke Test

1. Compare **layerwise gradient norm** of `word_embeds.weight.grad` (with untied weights) at `alpha = 1.0` vs `alpha = 0.1` on the exact same step-0 batch: verify `grad_norm(0.1) ≈ 0.1 * grad_norm(1.0)` while all Transformer block gradients remain identical (`diff == 0`).
2. Confirm forward-pass logits are **bit-identical** with `alpha = 0.1` vs `alpha = 1.0` (`max_abs_diff == 0`).

## When NOT to Use

- Do **not** enable EGS reflexively on modern small/mid BF16 runs (`< 10B`) with `qk-norm`, `z-loss`, and `no_decay_embeddings` unless per-layer telemetry (`training-telemetry-rank-entropy-update-norm`) actually identifies embedding gradient spikes dominating global norm clipping.
- Remember that under **AdamW with tiny `eps` (`1e-8`)**, steady-state embedding step sizes remain mostly unchanged — EGS fixes *transient spikes and global-clip hijacking*, not sustained embedding LR mis-tuning (use a dedicated embedding LR param group if you want genuinely slower embedding learning!).
