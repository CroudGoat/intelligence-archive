---
id: longrope-non-uniform-extension
name: "LongRoPE & LongRoPE2 (Non-Uniform Evolutionary RoPE Scaling)"
category: positional-encoding
modalities:
  - text
  - multimodal
era: 2024
summary: "Replaces uniform NTK/YaRN RoPE scaling formulas with an evolutionary search over per-dimension non-uniform rescaling factors (preserving critical high-frequency dims while stretching others asymmetrically), with LongRoPE2 adding needle-driven perplexity search and mixed-window training to reach 128K-2M+ tokens with minimal short-context regression."
optimizes:
  - downstream-inference
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - LongRoPE
  - LongRoPE2
  - Non-Uniform RoPE Scaling
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: config-only
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
edges:
  requires:
    - rope-and-context-extension
  synergizes_with:
    - sequence-length-curriculum
    - mid-training-annealing-cooldown
    - scalable-softmax-and-temp-scaling
  conflicts_with: []
  evolved_from:
    - rope-and-context-extension
observations:
  - source_label: "LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens (Ding et al., Microsoft, ICML 2024)"
    date: "2024-02"
    scale:
      params_total: "7B (Mistral / LLaMA-2)"
      seq_len: "4K -> 2M tokens"
    outcome: positive
    metric: "extrapolated_perplexity_and_passkey"
    delta: "Extended context window up to 2048K tokens using evolutionary non-uniform RoPE rescaling with minimal fine-tuning tokens (~1K steps progressive extension) while preserving short-window performance via separate short-context factors"
    source_url: "https://arxiv.org/abs/2402.13753"
    locator: "Section 3-5, Table 1-4"
  - source_label: "LongRoPE2: Near-Lossless LLM Context Window Scaling (Shang et al., Microsoft, 2025)"
    date: "2025-02"
    scale:
      params_total: "7B-8B (LLaMA3-8B / Phi3)"
      seq_len: "8K -> 128K"
    outcome: positive
    metric: "short_and_long_context_retention"
    delta: "Retained >98.5% of original short-context benchmark performance while reaching strong 128K effective context using needle-driven perplexity evolutionary search and mixed-window training (far fewer tokens than naive long-context mid-training)"
    source_url: "https://arxiv.org/abs/2502.20082"
    locator: "Section 3-4, Table 1-3"
assumptions:
  relies_on:
    - "Target context length is known before running the evolutionary factor search"
    - "Exact serialization of custom per-dimension short_factor/long_factor vectors in model config & serving engines"
  why_it_stalled: "Many frontier labs training from scratch instead use simple ABF (increasing RoPE theta to 500K-10M) + multi-stage length curricula because ABF requires zero per-model evolutionary search and avoids maintaining dual short/long factor vectors in serving configs."
sources:
  - title: "LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens"
    url: "https://arxiv.org/abs/2402.13753"
    kind: paper
  - title: "LongRoPE2: Near-Lossless LLM Context Window Scaling"
    url: "https://arxiv.org/abs/2502.20082"
    kind: paper
---

## Problem & Motivation

Uniform RoPE extensions (Position Interpolation, basic NTK-aware scaling, and even hand-tuned 3-band YaRN ramps) assume all frequency dimensions fall cleanly into smooth parametric regimes. Empirically, individual pretrained heads specialize unevenly across frequency dimensions—meaning uniform rescaling either over-stretches critical local high-frequency dims (degrading short-context MMLU/coding) or under-trains low-frequency dims (leaving effective context much shorter than the nominal window, e.g. failing needles inside a 128K window).

**LongRoPE / LongRoPE2** recognize that RoPE rescaling factors are simply a tiny vector `lambda in R^{d/2}` (`d/2 = 64` floats for `d_head = 128`!) and optimize them directly via evolutionary search guided by long-context perplexity.

## Mechanism & Clean-Room Architecture

Instead of scalar `s`, scale each RoPE frequency pair `i in {0, ..., d/2 - 1}` by its own factor `lambda_i`:
`theta_i' = theta_i / lambda_i`, subject to two inductive constraints discovered empirically:
1. **Token-0 / Initial Preservation (`n_hat`):** Keep the first `n_hat` tokens (and/or high-frequency dims) uninterpolated where local positional precision matters most.
2. **Monotonicity constraint:** Enforce `1 <= lambda_0 <= lambda_1 <= ... <= lambda_{d/2 - 1} <= s` (high frequencies stretched least, low frequencies stretched most) to drastically shrink the search space and avoid destructive frequency inversions.

**LongRoPE2 improvements over LongRoPE:**
- **Needle-driven perplexity objective:** Evaluates candidate `lambda` vectors on perplexity computed *specifically over planted needle answer tokens* inside long contexts (avoiding misleading dilution from easy background prose tokens).
- **Mixed-window training:** Trains on both short-window (`L_short` using `short_factor = 1` or unscaled RoPE) and long-window (`L_long` using the discovered `long_factor`) batches simultaneously, eliminating the need for a separate fragile short-context recovery stage.
- **Attention temperature scaling (`mscale`):** Multiplies `cos/sin` embeddings by `sqrt(1 + log(s) / log(L_orig))` (as in YaRN) to stabilize attention logit entropy.

```python
import math
import torch

def build_longrope_cos_sin(
    positions: torch.Tensor,          # [B, T]
    d_head: int,
    base_theta: float,
    rescale_factors: torch.Tensor,    # [d_head // 2], monotonic >= 1.0
    original_max_pos: int,
    target_max_pos: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes FP32 cos/sin tables using per-dimension LongRoPE factors + YaRN-style mscale."""
    idx = torch.arange(0, d_head, 2, dtype=torch.float32, device=positions.device)
    inv_freq = 1.0 / (rescale_factors.float() * (base_theta ** (idx / d_head)))
    freqs = positions.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)  # [B, T, d/2]

    scale = target_max_pos / original_max_pos
    mscale = 1.0 if scale <= 1.0 else math.sqrt(1.0 + math.log(scale) / math.log(original_max_pos))
    return torch.cos(freqs) * mscale, torch.sin(freqs) * mscale
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Dual-factor serving mismatch (`short_factor` vs `long_factor`):** HuggingFace `rope_scaling={"type": "longrope", ...}` switches between `short_factor` (for `seq_len <= original_max_position_embeddings`) and `long_factor` (for `seq_len > original_max_position_embeddings`). If a serving engine ignores `short_factor` or switches dynamically mid-decode when crossing `original_max_pos` **without re-rotating cached keys**, cached keys and new queries become misaligned and outputs corrupt instantly! (LongRoPE2 avoids this pain when `short_factor` stays near `1.0` or uses unified mixed-window scaling.)
- **Search overfitting to plain perplexity:** Searching on generic Wikipedia/PG-19 perplexity rewards factors that cheat local fluency while hurting needle recall; use **needle-driven perplexity** (LongRoPE2) during search.
- **Forgetting `mscale`:** Applying stretched `rescale_factors` without the `mscale` multiplier slightly flattens attention entropy at 128K–2M lengths; make sure both training and serving apply the exact same `mscale` formula (note: `cos*mscale, sin*mscale` scales both `Q` and `K`, yielding `mscale^2` on dot products!).
- **Monotonicity violation:** Removing the `lambda_0 <= lambda_1 <= ...` constraint during evolutionary search lets mutation discover brittle non-monotonic vectors that overfit the search validation set and degrade out-of-distribution tasks.
- **Exact FP32 storage:** Store `long_factor` / `short_factor` in full JSON float precision and build `inv_freq` in FP32.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `scale = L_target / L_orig` | `16` to `256` | `4` to `512` | E.g. `8K -> 128K` (`16x`), `4K -> 2M` (`512x`) |
| `rescale_factors` count | `d_head // 2` (`64`) | `d_head // 2` | Enforce `1.0 <= f_0 <= ... <= f_{d/2-1} <= scale` |
| Search objective (v2) | Needle-driven PPL | Needle PPL | Avoids optimizing easy background prose |
| Mixed-window ratio | Short + Long batches | Mixed every step | Prevents short-context forgetting (LongRoPE2) |
| `mscale` | `sqrt(1 + log(s)/log(L_orig))` | Exact match train/serve | Applied identically to `cos` and `sin` |

## 100-Step Smoke Test

1. **Boundary switch test:** Verify output continuity across `seq_len = original_max_pos` vs `original_max_pos + 1` in your serving/eval code (catches catastrophic mid-decode cache misalignment).
2. **Short-context retention check:** Before starting long-context training, check zero-shot short-context loss (`4K`) and verify it stays close to baseline.
3. **Monotonicity & NaN check:** Assert `torch.all(factors >= 1.0)` and `torch.all(factors[1:] >= factors[:-1])`.

## When NOT to Use

- Pre-training from scratch with ample mid-training budget for ABF (`rope_theta` bump + progressive sequence-length curriculum), where one scalar `theta` is simpler to maintain across serving stacks.
- Very modest context extensions (`1.5x–2x`), where standard YaRN or basic ABF is fast and requires zero evolutionary search.
