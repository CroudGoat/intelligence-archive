---
id: alibi-linear-position-biases
name: "ALiBi (Attention with Linear Biases)"
category: positional-encoding
modalities:
  - text
  - audio
era: 2021
summary: "Eliminates positional embeddings completely by adding a static, head-specific negative linear distance penalty (-m_h * |i - j|) directly to pre-softmax attention logits, yielding strong zero-shot length extrapolation on short-to-long perplexity benchmarks (BLOOM, MPT, StarCoder variants)."
optimizes:
  - downstream-inference
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - ALiBi
  - Attention with Linear Biases
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - downstream-inference
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - flash-attention-training-backward
    - grouped-query-attention
  conflicts_with:
    - absolute-sinusoidal-and-learned-pe
    - rope-and-context-extension
    - t5-relative-position-bias
  evolved_from:
    - t5-relative-position-bias
observations:
  - source_label: "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (Press et al., ICLR 2022)"
    date: "2021-08"
    scale:
      params_total: "125M-1.3B"
      seq_len: "512-2048 train -> up to 20K+ eval"
    outcome: positive
    metric: "extrapolated_perplexity"
    delta: "1.3B model trained at 1024 tokens matched or beat a sinusoidal model trained at 2048 tokens when extrapolated to longer sequences, with zero extra parameters and faster training throughput"
    notes: "Adopted in major 2022-2023 models (BLOOM-176B, MPT-7B/30B); later superseded by RoPE + YaRN/ABF because static linear decay penalizes very distant needle retrieval."
    source_url: "https://arxiv.org/abs/2108.12409"
    locator: "Section 3-4, Figure 1-5"
  - source_label: "BLOOM: A 176B-Parameter Open-Access Multilingual Language Model (BigScience, 2022)"
    date: "2022-11"
    scale:
      params_total: "176B"
      seq_len: "2048 (trained)"
    outcome: positive
    metric: "production_adoption_and_multilingual_lm"
    delta: "Adopted ALiBi across all 176B parameters trained on the ROOTS multilingual corpus (46 natural and 13 programming languages), validating zero-parameter positional biases at frontier 2022 scale"
    source_url: "https://arxiv.org/abs/2211.05100"
    locator: "Section 2.2 (Architecture / ALiBi)"
assumptions:
  relies_on:
    - "Local recency prior is sufficient for target perplexity and downstream tasks"
    - "Native FlashAttention alibi_slopes kernel support to avoid materializing (B, H, T, T) bias matrices"
  why_it_stalled: "Strict monotonic linear decay (-m_h * d) suppresses long-range exact needle-in-a-haystack retrieval past training length even on the gentlest head slope, leading frontier labs (2023-2026) to standardize on RoPE (with YaRN/ABF/iRoPE) or hybrid local/NoPE architectures."
sources:
  - title: "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"
    url: "https://arxiv.org/abs/2108.12409"
    kind: paper
  - title: "BLOOM: A 176B-Parameter Open-Access Multilingual Language Model"
    url: "https://arxiv.org/abs/2211.05100"
    kind: paper
---

## Problem & Motivation

Early Transformers using absolute sinusoidal or learned positional embeddings suffered catastrophic perplexity explosion the moment evaluation sequence length exceeded training length `L_train`. Learned relative bias tables (`t5-relative-position-bias`) improved invariance but added parameters, slowed attention kernels, and clipped all far distances into one bucket.

**ALiBi (Attention with Linear Biases)** removes all positional embeddings from the network and introduces a simple, parameter-free linear distance penalty directly on pre-softmax attention scores, forcing attention to stay anchored near the current token regardless of absolute sequence length.

## Mechanism & Clean-Room Architecture

For each attention head `h in {1, ..., H}`, assign a fixed positive slope `m_h` from a geometric sequence:
- For power-of-two `H`: `m_h = 2^{-8h / H}` (e.g., for `H = 8`, slopes are `1/2, 1/4, ..., 1/256`).
- For non-power-of-two `H`: take the largest power-of-two `n = 2^{floor(log2(H))}` with ratio `2^{-8/n}`, then **append** the first `H - n` slopes taken from the even indices (`0::2`) of the `2n`-head schedule (starting at `2^{-4/n}` with effective ratio `2^{-8/n}`).

Add `-m_h * (i - j)` to pre-softmax logits `(q_i . k_j) / sqrt(d)` for all causal pairs `j <= i` (or `-m_h * |i - j|` in bidirectional encoders). Different slopes naturally specialize heads into local syntax trackers (steep slope) and long-range semantic aggregators (gentle slope).

```python
import math
import torch

def build_alibi_slopes(num_heads: int, device: torch.device | None = None) -> torch.Tensor:
    """Exact ALiBi geometric slope schedule handling both power-of-2 and general head counts."""
    def get_slopes_power_of_2(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3.0)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    if math.log2(num_heads).is_integer():
        slopes = get_slopes_power_of_2(num_heads)
    else:
        closest_pow2 = 2 ** math.floor(math.log2(num_heads))
        slopes = get_slopes_power_of_2(closest_pow2)
        extra = build_alibi_slopes(2 * closest_pow2).tolist()[0::2][: num_heads - closest_pow2]
        slopes.extend(extra)
    return torch.tensor(slopes, dtype=torch.float32, device=device)

def alibi_attention_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slopes: torch.Tensor):
    # q, k, v: [B, H, T, D], slopes: [H]
    # In production ALWAYS pass alibi_slopes directly into FlashAttention to avoid [H, T, T] HBM!
    B, H, T, D = q.shape
    logits = torch.matmul(q, k.transpose(-2, -1)).float() * (D ** -0.5)
    pos = torch.arange(T, device=q.device)
    rel_dist = pos.unsqueeze(0) - pos.unsqueeze(1)          # j - i (<= 0 for causal)
    bias = slopes.view(1, H, 1, 1) * rel_dist.view(1, 1, T, T).float()
    logits = logits + bias
    causal = pos.unsqueeze(1) < pos.unsqueeze(0)
    logits = logits.masked_fill(causal.view(1, 1, T, T), float("-inf"))
    probs = torch.softmax(logits, dim=-1).to(v.dtype)
    return torch.matmul(probs, v)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Tensor-Parallel (TP) sharding bug:** A notorious production bug computes `build_alibi_slopes(local_num_heads)` on every TP rank instead of `build_alibi_slopes(global_num_heads)[rank * local_h : (rank + 1) * local_h]`. Every rank then gets identical steep/gentle slopes instead of the global geometric progression, silently degrading performance!
- **Sign / offset convention in causal vs FlashAttention:** Because softmax is shift-invariant, adding `-m_h * (i - j)` vs `+m_h * j` yields identical *causal* probabilities mathematically—**but** adding `+m_h * j` blows up raw logit magnitude linearly with `j` in BF16/FP16! Always use the centered relative form `-m_h * (i - j)` (or FlashAttention's native `alibi_slopes` kernel).
- **Materializing `(H, T, T)` kills HBM:** Never pass a materialized ALiBi `attn_mask` tensor to PyTorch SDPA for long sequences; it drops out of the fast fused kernel and explodes memory as `O(H T^2)`.
- **Needle-in-a-haystack blind spot:** Even with `m_min = 1/256`, at distance `|i - j| = 65,536`, the penalty is `-256` logits—completely crushing exact retrieval beyond a few thousand tokens unless paired with un-biased (NoPE) global heads.
- **Document packing:** Under packed sequences (`cu_seqlens`), verify the FlashAttention kernel resets relative distances within each document cleanly (standard bias formulas work as long as cross-doc positions are masked out).

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| Max slope exponent | `8` (`2^{-8h/H}`) | `4` to `12` | Larger exponent decays faster (stronger recency bias) |
| Slope count | Global `H` | Slice per TP rank | Never compute slopes on `local_H`! |
| Precision | `fp32` slopes | `fp32` | Prevents rounding collapse on tiny slopes like `1/256` |
| Kernel backend | Native FlashAttn `alibi_slopes` | Required for `T >= 4K` | Avoids `O(T^2)` bias materialization |

## 100-Step Smoke Test

1. **TP-rank slope audit:** Print `slopes` on TP rank 0 and rank 1 (if TP > 1) and verify slopes are strictly decreasing globally with zero duplication.
2. **Shift-invariance parity:** Compare your FlashAttention `alibi_slopes` output against the FP32 reference above (`rel_dist = j - i <= 0`); max diff should stay `< 1e-3` (BF16).
3. **Long-context extrapolation check:** Evaluate a quick `2x * L_train` perplexity batch; unlike learned absolute PE, loss should stay finite and smooth rather than spiking.

## When NOT to Use

- Frontier LLMs requiring exact long-context needle retrieval, code repo reasoning, or multi-needle QA at 32K–1M+ tokens—use `rope-and-context-extension` (with ABF/YaRN) or `nope-and-hybrid-irope`.
- Any codebase lacking native fused `alibi_slopes` kernel support for your target GPU (especially Blackwell/Hopper FP8).
