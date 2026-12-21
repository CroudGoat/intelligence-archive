---
id: partial-rope-fractional-rotation
name: "Partial RoPE (Fractional Head-Dimension Rotation / rotary_pct)"
category: positional-encoding
modalities:
  - text
  - multimodal
  - video
era: 2021
summary: "Applies rotary position embeddings to only a fraction of each attention head's channels (e.g., rotary_pct=0.25 in GPT-NeoX/GPT-J or a decoupled 64-dim RoPE slice in DeepSeek-V2/V3), leaving the rest as unrotated content/NoPE dimensions to cut RoPE overhead, aid long-context stability, and preserve semantic capacity."
optimizes:
  - sample-efficiency
  - downstream-inference
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Partial RoPE
  - Fractional RoPE
  - rotary_pct
  - Decoupled RoPE
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
  - low-mfu
edges:
  requires:
    - rope-and-context-extension
  synergizes_with:
    - multi-head-latent-attention
    - partial-key-offset-1layer-induction
    - nope-and-hybrid-irope
  conflicts_with: []
  evolved_from:
    - rope-and-context-extension
observations:
  - source_label: "GPT-NeoX-20B (Black et al., EleutherAI, 2022)"
    date: "2022-04"
    scale:
      params_total: "20B"
      tokens: "400B (The Pile)"
    outcome: positive
    metric: "throughput_and_convergence"
    delta: "Applied rotary embeddings to only the first 25% of head dimensions (rotary_pct=0.25), cutting RoPE compute/memory overhead while matching or improving full-RoPE convergence"
    source_url: "https://arxiv.org/abs/2204.06745"
    locator: "Section 2.2 (Rotary Positional Embeddings)"
  - source_label: "DeepSeek-V2 (DeepSeek-AI, 2024)"
    date: "2024-05"
    scale:
      params_total: "236B MoE (21B active)"
      tokens: "8.1T"
    outcome: positive
    metric: "kv_compression_with_rope"
    delta: "Decoupled a compact 64-dim RoPE slice (qk_rope_head_dim) alongside unrotated content channels (qk_nope_head_dim=128) inside MLA, unlocking matrix-absorption decode with strong long-context quality"
    source_url: "https://arxiv.org/abs/2405.04434"
    locator: "Section 2.1.3 (Decoupled Rotary Position Embedding)"
  - source_label: "Fractional Rotation, Full Potential? Investigating Performance and Convergence of Partial RoPE (2026)"
    date: "2026-03"
    outcome: positive
    metric: "convergence_and_rope_memory_savings"
    delta: "Found that rotating ~10% of head dimensions matches full RoPE convergence while cutting RoPE memory overhead by ~10x, reframing partial rotation as a trade between local phase resolution and position-invariant semantic matching"
    source_url: "https://arxiv.org/abs/2603.11611"
    locator: "Abstract and experimental analysis"
assumptions:
  relies_on:
    - "Consistent rotated vs unrotated slice indexing across training, checkpoint conversion, and serving engines"
    - "Rotated slice stays wide enough (typically >= 16-64 dims) for position counting and exact local induction"
  why_it_stalled: "Never truly stalled—in fact it became standard in DeepSeek-V2/V3/R1 MLA and Qwen/GLM/speedrun models—but mismatched rotate_half vs interleaved conventions remain a top source of silent bugs."
sources:
  - title: "GPT-NeoX-20B: An Open-Source Autoregressive Language Model"
    url: "https://arxiv.org/abs/2204.06745"
    kind: paper
  - title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"
    url: "https://arxiv.org/abs/2405.04434"
    kind: paper
  - title: "Fractional Rotation, Full Potential? Investigating Performance and Convergence of Partial RoPE"
    url: "https://arxiv.org/abs/2603.11611"
    kind: paper
---

## Problem & Motivation

Applying Rotary Position Embeddings (RoPE) across 100% of every attention head's channels forces every feature dimension to undergo distance-dependent phase rotation—making it harder for a head to execute purely **content-based, position-invariant** retrieval (NoPE behavior) and multiplying the memory/compute cost of `cos`/`sin` caches. Moreover, in `multi-head-latent-attention` (MLA), rotating the compressed latent keys directly breaks matrix absorption during decode.

**Partial RoPE** splits each head dimension `D` into a rotated subspace of width `d_rot = rotary_pct * D` (must be even) and an unrotated "NoPE/content" subspace of width `D - d_rot`, capturing both precise relative position tracking and position-invariant semantic matching inside every single head.

## Mechanism & Clean-Room Architecture

Given `q, k` of shape `[B, T, H, D]`:
- Split `q = [q_rot, q_nope]` where `q_rot` has width `d_rot` (e.g., `0.25 * D` in GPT-NeoX, `0.5 * D` in `modded-nanogpt`, or a decoupled projection `qk_rope_head_dim = 64` paired with `qk_nope_head_dim = 128` in DeepSeek-V2/V3).
- Apply standard RoPE only to `(q_rot, k_rot)` in **FP32**, keeping `(q_nope, k_nope)` completely unrotated.
- Concatenate `[q_rot', q_nope]` back to width `D` before FlashAttention.

```python
import torch

def apply_partial_rope(
    x: torch.Tensor,            # [B, T, H, D]
    cos: torch.Tensor,          # [B, T, 1, d_rot // 2] (FP32 recommended)
    sin: torch.Tensor,          # [B, T, 1, d_rot // 2]
    d_rot: int,
    interleaved: bool = False,
) -> torch.Tensor:
    assert d_rot % 2 == 0 and d_rot <= x.shape[-1]
    x_rot = x[..., :d_rot].float()
    x_pass = x[..., d_rot:]

    if interleaved:
        # DeepSeek / GPT-J style: pairs (2i, 2i+1)
        x1, x2 = x_rot[..., 0::2], x_rot[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        rotated = torch.stack([out1, out2], dim=-1).flatten(-2)
    else:
        # HuggingFace Llama / GPT-NeoX rotate_half style: halves [0:d/2], [d/2:d]
        half = d_rot // 2
        x1, x2 = x_rot[..., :half], x_rot[..., half:]
        rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return torch.cat([rotated.to(x.dtype), x_pass], dim=-1)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Interleaved vs `rotate_half` silent weight-conversion bug:** DeepSeek MLA / GPT-J rotate adjacent pairs `(2i, 2i+1)` while HuggingFace Llama / GPT-NeoX rotate split halves `[0:d_rot/2]` and `[d_rot/2:d_rot]`. Loading a checkpoint with the wrong flag produces gibberish with zero shape errors!
- **Ordering with `qk-norm`:** Decide and document clearly whether `qk-norm` wraps the full `[q_rot, q_nope]` head (most common) or normalizes `q_rot` and `q_nope` separately. Note that `qk-norm` applied *before* vs *after* RoPE differs only up to BF16 rounding (RoPE is orthogonal and preserves L2 norm).
- **Frequency base (`theta`) scaling vs `d_rot`:** Frequencies are computed over `d_rot` (NOT full `D`!): `inv_freq = 1.0 / (theta ** (torch.arange(0, d_rot, 2) / d_rot))`. Accidentally passing full `D` in the denominator truncates the high-to-low frequency spectrum prematurely!
- **Very small `rotary_pct` (`<= 10%`):** While `arXiv:2603.11611` shows ~10% fractional rotation can match full RoPE convergence with ~10x RoPE memory savings on standard LM benchmarks, pushing `d_rot` below ~16–32 channels can still warrant testing on exact token counting, copy-offset tasks, and algorithmic state tracking.
- **FP32 RoPE math:** Compute `cos/sin` and the rotation multiply in FP32 to prevent long-context (`> 8K`) phase drift in BF16.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `rotary_pct` | `0.25` to `0.50` | `0.25` to `0.75` | `0.25` (GPT-NeoX), `0.33` (DeepSeek MLA 64/192), `0.50` (`modded-nanogpt`) |
| `d_rot` | `32` or `64` | `16` to `64` (even) | Always compute `inv_freq` using `d_rot`, NOT full `D` |
| Layout | `rotate_half` or `interleaved` | Explicit config flag | Must match serving engine (vLLM/SGLang) |
| Rotation precision | `fp32` | `fp32` | Cast rotated slice back to BF16 before FlashAttention |

## 100-Step Smoke Test

1. **Norm preservation check:** Verify `||apply_partial_rope(x)||_2 == ||x||_2` per head within `< 1e-4` (proves orthogonal rotation on `x_rot` and untouched `x_pass`).
2. **Exact pass-through check:** Assert `out[..., d_rot:]` is bit-identical to `x[..., d_rot:]`.
3. **Frequency span audit:** Print `inv_freq[0]` (`1.0`) and `inv_freq[-1]` (should be close to `1/theta`, NOT `1/theta^{rotary_pct}`).

## When NOT to Use

- Tiny heads (`D <= 32`) where `rotary_pct = 0.25` leaves only 8 rotated dims (4 frequency pairs), starving position resolution.
- When you specifically want *whole-layer* pure NoPE vs full-RoPE interleaving (`nope-and-hybrid-irope`) and prefer zero RoPE bookkeeping on NoPE layers.
