---
id: scalable-softmax-and-temp-scaling
name: "Scalable-Softmax (SSMax) & Length-Dependent Attention Temperature Scaling"
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2025
summary: "Combats long-context softmax 'attention fading' (where growing denominators flatten weights toward zero) by multiplying query logits by a logarithmic function of context position s * log(n) (SSMax) or chunked inference temperature scaling (Llama 4 iRoPE), keeping attention distributions sharp out to 100K-10M tokens."
optimizes:
  - downstream-inference
  - stability
evidence_tier: T2_single_ablation
aliases:
  - SSMax
  - Scalable Softmax
  - Attention Temperature Scaling
  - Log-N Scaling
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
  - logit-explosion
edges:
  requires: []
  synergizes_with:
    - nope-and-hybrid-irope
    - rope-and-context-extension
    - qk-norm
    - sliding-window-and-hybrid-local-global-attention
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Scalable-Softmax Is Superior for Attention (Nakanishi, 2025)"
    date: "2025-01"
    scale:
      params_total: "160M-class"
      seq_len: "1K-32K"
      precision: "bf16"
    outcome: positive
    metric: "loss_and_long_context_retrieval"
    delta: "Replacing standard softmax with SSMax (multiplying logits by s * log(n) with learnable scalar s) accelerated pre-training convergence and preserved sharp attention focus at extended context lengths"
    notes: "Showed mathematically that vanilla softmax maximum attention probability collapses as O(1/n) or flattens sharply with growing n, while SSMax restores position-invariant sharpness."
    source_url: "https://arxiv.org/abs/2501.19399"
    locator: "Section 2-4, Figure 1-6"
  - source_label: "Llama 4 Multimodal Intelligence Blog (Meta AI, 2025)"
    date: "2025-04"
    scale:
      params_total: "109B-400B MoE (Scout/Maverick)"
      seq_len: "1M-10M"
    outcome: positive
    metric: "frontier_long_context_production_adoption"
    delta: "Shipped inference-time temperature scaling on NoPE global layers in Llama 4's iRoPE architecture to prevent attention fading across 10M-token contexts"
    notes: "Distinct mechanism from trainable SSMax (s * log(n)): uses an inference-time chunked schedule (floor_scale=8192, attn_scale=0.1) rather than a learned pre-training slope, so the two observations should not be treated as direct replications of the same variant."
    source_url: "https://ai.meta.com/blog/llama-4-multimodal-intelligence/"
    locator: "Architecture / iRoPE section"
assumptions:
  relies_on:
    - "Pre-scaling query vectors q_t by the monotonic position factor avoids breaking FlashAttention kernels"
    - "Clamping or additive bias at very small position indices (t < 16) prevents degenerate zero/negative log scaling"
  why_it_stalled: "Over-aggressive scaling slope s causes early-token entropy collapse and interacts non-trivially with QK-Norm; at short context lengths (<= 4K) the difference from tuned constant temperature is modest."
sources:
  - title: "Scalable-Softmax Is Superior for Attention"
    url: "https://arxiv.org/abs/2501.19399"
    kind: paper
  - title: "The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation"
    url: "https://ai.meta.com/blog/llama-4-multimodal-intelligence/"
    kind: blog
---

## Problem & Motivation

In standard softmax attention `exp(z_j) / sum_{k=1}^n exp(z_k)`, the denominator grows linearly with the number of attended tokens `n`. As sequence length expands from 4K to 1M+ tokens, the probability mass assigned to the single most relevant key gradually **fades** toward zero (unless logit magnitudes grow as `log(n)`). In **NoPE** layers or length-extrapolated models, this fading flattens attention maps toward uniform averaging, destroying needle retrieval.

**Scalable-Softmax (SSMax)** and **length-dependent temperature scaling** solve this directly by scaling query logits as a logarithmic function of the number of causally visible keys `n_t = t + 1`, compensating for the growing denominator.

## Mechanism & Clean-Room Architecture

Instead of modifying the softmax kernel itself, scale each token's query vector `q_t` *before* calling FlashAttention:
- **Trainable SSMax (Nakanishi 2025):**
  `q_t' = q_t * (s * log(n_t))` (or with bias `s * log(n_t) + b` to stabilize small `n_t`), where `s` is a learnable scalar per layer or per head.
- **Inference-Time Chunked Temperature Scaling (Llama 4 `iRoPE`):**
  `scale(t) = log(floor(t / floor_scale) + 1.0) * attn_scale + 1.0`
  where `floor_scale` (e.g. `8192`) keeps short training-length tokens near `1.0` while gently sharpening logits in global NoPE layers across multi-million-token contexts.

Because the factor depends *only* on query index `t` (not key index `j`), multiplying `q_t` works identically inside stock FlashAttention-2/3/4 kernels with **zero kernel rewrite**.

```python
import torch
import torch.nn as nn

class SSMaxQueryScaler(nn.Module):
    """Applies FlashAttention-compatible per-position logarithmic query scaling."""
    def __init__(self, num_heads: int, mode: str = "ssmax", floor_scale: float = 8192.0, attn_scale: float = 0.1):
        super().__init__()
        self.mode = mode
        self.floor_scale = floor_scale
        self.attn_scale = attn_scale
        if mode == "ssmax":
            # Learnable slope s and intercept b per head (exempt from weight decay)
            self.s = nn.Parameter(torch.full((num_heads,), 0.43, dtype=torch.float32))
            self.b = nn.Parameter(torch.zeros((num_heads,), dtype=torch.float32))

    def forward(self, q: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        # q: [B, H, T, D], position_ids: [B, T] (0-indexed within each document!)
        pos = position_ids.float()
        if self.mode == "ssmax":
            # Clamp n >= 1 (log(n + 1) >= log(2)) so token 0 never multiplies by 0
            log_n = torch.log(pos + 2.0).unsqueeze(1).unsqueeze(-1)     # [B, 1, T, 1]
            scale = self.s.view(1, -1, 1, 1) * log_n + self.b.view(1, -1, 1, 1)
            scale = scale.clamp(min=0.05)
        else:
            # Llama 4-style chunked temperature scaling (NoPE global layers)
            scale = (torch.log(torch.floor(pos / self.floor_scale) + 1.0) * self.attn_scale + 1.0)
            scale = scale.unsqueeze(1).unsqueeze(-1)
        return (q.float() * scale).to(q.dtype)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Document-packing trap (`position_ids` vs raw sequence index):** When packing multiple short documents into one 32K batch, **never** index `n_t` by global batch offset! A second document starting at slot 20,000 has only 1–100 visible keys, so scaling its queries by `log(20000)` explodes its logits and collapses entropy. Always use **per-document reset `position_ids`**.
- **Position 0 (`log(1) = 0`) singularity:** Pure `s * log(n_t)` zeroes out query `t = 0` (and leaves `t = 1` tiny), creating dead early gradients. Either use `log(n_t + 1)` / `clamp_min` or add the learned bias `b`.
- **Order with `qk-norm` and RoPE:** Apply SSMax scaling **after** `qk-norm` (otherwise RMSNorm cancels the scalar multiplication completely!) and **after** RoPE (note: RoPE is norm-preserving so scaling commutes with RoPE, though applying after avoids BF16 rounding noise).
- **Entropy collapse if `s` grows too large:** High `s` sharpens attention to one-hot argmax, causing spiky gradients on long sequences. Monitor attention entropy and max logit norm alongside `s`, and exempt `s, b` from weight decay.
- **FP32 math for `log` and multiply:** Pre-compute `scale` in FP32 to avoid step artifacts in BF16.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| SSMax `s` init | `~0.43` (or `1 / log(L_train)`) | `0.1` to `1.0` | Setting `1/log(L_train)` aligns scale near `1.0` at train length |
| SSMax `b` init | `0.0` | `0.0` to `1.0` | Prevents tiny scales at positions `t < 16` |
| `floor_scale` (Llama 4) | `8192` | `2048` to `32768` | Matches or slightly exceeds training window |
| `attn_scale` (Llama 4) | `0.1` | `0.05` to `0.2` | Applied inference-time on NoPE global layers |
| Weight decay on `s, b` | `0.0` | Always `0.0` | Never decay scaling scalars |

## 100-Step Smoke Test

1. **No cancellation check:** Assert `torch.norm(q_scaled[..., -1, :]) / torch.norm(q_scaled[..., 16, :])` matches the expected `scale(T-1)/scale(16)` ratio right before FlashAttention (catches accidentally placing `qk-norm` *after* SSMax!).
2. **Packed-doc invariance:** Feed a packed pair of documents `[docA, docB]` and confirm `docB`'s token-0 query scale equals `docA`'s token-0 query scale.
3. **Max logit stability:** Verify attention max logit stays bounded (no monotonic jump past ~25–30) over 100 steps.

## When NOT to Use

- Short fixed-context models (`seq_len <= 4K`) with no long-context extrapolation target—constant `1/sqrt(d)` (optionally with tuned `qk-norm` gain) is simpler.
- Models using heavy `logit-softcapping` calibrated tightly to `1/sqrt(d)` unless you retune the softcap threshold jointly with `s`.
