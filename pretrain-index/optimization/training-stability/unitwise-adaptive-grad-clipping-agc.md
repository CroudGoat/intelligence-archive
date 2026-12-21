---
id: unitwise-adaptive-grad-clipping-agc
name: "Unit-Wise Adaptive Gradient Clipping (NFNet AGC)"
category: training-stability
modalities:
  - modality-agnostic
era: 2021
summary: "Clips each output neuron/unit's gradient independently whenever `||G_i|| / max(||W_i||, eps) > lambda`, bounding per-unit update-to-weight ratios so deep networks tolerate large learning rates and batch sizes even without BatchNorm/LayerNorm — distinct from global z-score ZClip."
optimizes:
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - AGC
  - NFNet AGC
  - Unit-Wise Gradient Clipping
secondary_categories:
  - optimizers
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: optimizer-loop
symptoms_addressed:
  - grad-norm-explosion
  - loss-spike
edges:
  requires: []
  synergizes_with:
    - dynamic-tanh-and-derf-norm-free
    - lars-and-lamb-layerwise-adaptive
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "High-Performance Large-Scale Image Recognition Without Normalization (NFNets, Brock et al., DeepMind, 2021)"
    date: "2021-02"
    scale:
      params_total: "NFNet-F0 to F6 (ImageNet)"
      batch_tokens: "1024-4096 images"
    outcome: positive
    metric: "imagenet_top1_and_training_stability"
    delta: "Enabled normalizer-free deep ResNets to train stably at large batch sizes and high LRs without BatchNorm, matching/exceeding EfficientNet accuracy at much higher throughput"
    notes: "Showed clipping threshold `lambda` must tighten as batch size grows; final classifier linear layer should typically be excluded."
    source_url: "https://arxiv.org/abs/2102.06171"
    locator: "Abstract, Section 3 (Adaptive Gradient Clipping)"
assumptions:
  relies_on:
    - "Parameters are organized into 2D+ tensors where each row/filter `i` corresponds to one output unit."
    - "Distinct from `adaptive-grad-clipping-zclip` (which clips the *global* gradient norm dynamically via an EMA z-score threshold); AGC clips *per-unit* relative to each unit's own weight norm."
  why_it_stalled: "Standard Pre-LN/RMSNorm Transformers with AdamW already normalize activation and gradient scales effectively, so global-norm clipping (`clip_grad_norm_(1.0)`) or ZClip usually suffices; AGC shines specifically in norm-free / weak-norm architectures and SGD-family optimizers."
sources:
  - title: "High-Performance Large-Scale Image Recognition Without Normalization (NFNets)"
    url: "https://arxiv.org/abs/2102.06171"
    kind: paper
---

## Problem & Motivation

Global gradient-norm clipping (`torch.nn.utils.clip_grad_norm_(params, 1.0)`) suffers from two flaws:
1. The right fixed clip threshold changes drastically with model depth, width, initialization scale, and batch size.
2. When **one** single neuron/filter explodes, global clipping crushes gradients across *every other healthy layer* in the network!

**Unit-Wise Adaptive Gradient Clipping (AGC, Brock et al. 2021)** bounds the **ratio of gradient norm to weight norm independently for every output unit** $i$ (row of a linear weight or output channel of a conv filter). A single rogue unit gets clamped precisely without stalling the rest of the network.

## Mechanism & Clean-Room Architecture

For each parameter matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and gradient $G$ of matching shape, let $W_i$ and $G_i$ denote the $i$-th output unit (row `dim=1..`):

$$
G_i \leftarrow \begin{cases} \lambda \cdot \dfrac{\max(\|W_i\|_2,\; \epsilon)}{\|G_i\|_2} \cdot G_i & \text{if } \dfrac{\|G_i\|_2}{\max(\|W_i\|_2,\; \epsilon)} > \lambda \\ G_i & \text{otherwise} \end{cases}
$$

*(Notice: if a weight row is freshly zero-initialized, `eps` ensures gradients aren't clamped to zero permanently!)*

```python
import torch

@torch.no_grad()
def unitwise_agc_(
    params: list[torch.Tensor],
    clip_factor: float = 0.01,     # lambda (typical: 0.01 - 0.16 depending on batch/opt)
    eps: float = 1e-3,             # prevents freezing zero-init units
    exclude_1d: bool = True,
):
    for p in params:
        if p.grad is None:
            continue
        if exclude_1d and p.ndim <= 1:
            continue
        g = p.grad
        # Unit-wise L2 norm along fan-in dims (keep output-unit dim 0)
        reduce_dims = tuple(range(1, p.ndim))
        w_norm = p.float().norm(2, dim=reduce_dims, keepdim=True).clamp_min(eps)
        g_norm = g.float().norm(2, dim=reduce_dims, keepdim=True)
        max_norm = w_norm * clip_factor
        trigger = g_norm > max_norm
        scale = torch.where(trigger, max_norm / g_norm.clamp_min(1e-12), torch.ones_like(g_norm))
        g.mul_(scale.to(g.dtype))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Do NOT confuse AGC with `adaptive-grad-clipping-zclip`:** ZClip monitors the *global* gradient norm over time and clips temporal spikes; AGC clips *per-row/per-neuron* ratios against weight norm statically every step. Both can even be combined if needed!
- **Never clip the final classifier / `lm_head` with tight `lambda`:** Brock et al. specifically noted that excluding the final output linear layer improved stability/accuracy, because its optimal gradient-to-weight ratio differs markedly from hidden layers.
- **Zero-initialized weights + tiny `eps`:** If you initialize output projections (`W_O`/`W_down`) to exact zero and use `eps = 1e-12`, AGC clamps their gradients to `lambda * 1e-12 ≈ 0` and freezes the layer forever! Always use a generous `eps` (`1e-3`) or skip zero-init layers.
- **Batch-size coupling:** Smaller `clip_factor` (`0.01–0.04`) is needed at large batch sizes; aggressive clipping on small noisy batches under-steps and slows convergence (`0.08–0.16` works better).
- **Vectorized/FSDP performance:** Row-wise norms add minor extra reduction bandwidth; fuse inside Triton/compiled step loops on large distributed models. Note under FSDP where row shards split along `dim=1`, you must `all_reduce` squared row norms across shard ranks first!

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `clip_factor` (`lambda`) | `0.01 – 0.04` (large batch) / `0.08 – 0.16` (small batch) | `0.01 – 0.20` | Tighter clipping required for norm-free networks & larger batches. |
| `eps` | `1e-3` | `1e-4 – 1e-2` | Prevents zero-init weights from freezing at step 0. |
| `exclude_layers` | 1D biases/norms + final `lm_head`/classifier | Mandatory check | Prevents over-clamping output logit layer. |

## 100-Step Smoke Test

1. Log the **fraction of clipped units** (`trigger.float().mean()`) per layer: healthy runs clip occasionally (`~1% – 25%` of units); if **`99%–100%`** of units are clipped continuously, `clip_factor` is far too small (silently acting like normalized SGD!).
2. Verify zero-initialized projections receive non-zero gradient after AGC (`grad.norm() > 0`).
3. Confirm per-unit norms are computed along fan-in dimensions (`reduce_dims = (1, ...)`), **not** across `dim=0`.

## When NOT to Use

- Do **not** blindly replace global-norm clipping with tight AGC on standard Pre-LN/RMSNorm + AdamW LLM training unless per-unit spikes or norm-free layers (`dynamic-tanh-and-derf-norm-free`) are actually present — AdamW already normalizes per-coordinate gradient magnitudes closely.
- Avoid naive shard-local AGC under FSDP/TP without cross-rank norm reduction, which clips differently depending on GPU world size!
