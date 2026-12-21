---
id: t5-relative-position-bias
name: "T5 Bucketed Relative Position Bias"
category: positional-encoding
modalities:
  - text
  - audio
  - multimodal
era: 2019
summary: "Adds a learned scalar bias per attention head indexed by logarithmically bucketed relative distances (j - i, i.e., key_pos - query_pos), using exact buckets for short offsets and log-spaced buckets capped at max_distance. Delivers strong translation-invariant inductive bias in encoder-decoder models, though largely replaced by RoPE for throughput."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - T5 Relative Bias
  - Relative Position Bias
  - Bucketed Relative Bias
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
  - downstream-inference
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - encoder-decoder-cross-attention
    - span-corruption-and-ul2-denoising
  conflicts_with:
    - absolute-sinusoidal-and-learned-pe
    - rope-and-context-extension
    - alibi-linear-position-biases
  evolved_from:
    - absolute-sinusoidal-and-learned-pe
observations:
  - source_label: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5, Raffel et al., 2020)"
    date: "2019-10"
    scale:
      params_total: "60M-11B"
      tokens: "34B-1T (C4)"
    outcome: positive
    metric: "downstream_transfer_vs_absolute_pe"
    delta: "Learned bucketed relative position biases consistently outperformed absolute sinusoidal positional embeddings across encoder-decoder benchmarks while sharing the bias table across layers"
    notes: "Later variants (T5 v1.1, Flan-T5, PaLM-era ablations) retained bucketed biases, though modern decoder-only LLMs migrated to RoPE to avoid materializing (H, L, L) bias tensors in FlashAttention."
    source_url: "https://arxiv.org/abs/1910.10683"
    locator: "Section 2.1, Section 3.2"
assumptions:
  relies_on:
    - "Most critical syntactic/semantic positional distinctions occur within max_distance (typically 128 tokens)"
    - "Tolerable memory-bandwidth overhead for reading/adding the (H, L, L) attention bias tensor"
  why_it_stalled: "Materializing and backpropagating gradients through an (H, L, L) learned bias tensor breaks FlashAttention's pure SRAM tiling assumptions and slows training wall-clock time vs RoPE; additionally, clipping all offsets >= max_distance into a single bucket limits fine-grained long-context discrimination."
sources:
  - title: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer"
    url: "https://arxiv.org/abs/1910.10683"
    kind: paper
---

## Problem & Motivation

Absolute positional embeddings (`absolute-sinusoidal-and-learned-pe`) couple content representations with fixed sequence coordinates, weakening shift invariance (`"cat sat"` at tokens 5–6 vs tokens 500–501) and failing past `max_position`. Adding a learned bias scalar keyed purely on **relative distance** `j - i` restores exact translation invariance—and logarithmic bucketing keeps the bias table tiny (e.g., 32 buckets per head instead of `L` distinct entries).

## Mechanism & Clean-Room Architecture

Map signed relative position `rel = key_pos - query_pos` into `num_buckets` (default `32`) discrete integer indices:
- For **causal (unidirectional)** attention, all buckets represent non-positive distances (`-min(rel, 0)`), using exact 1-token buckets for `[0, max_exact - 1]` where `max_exact = num_buckets // 2` (`16`), and logarithmically spaced buckets up to `max_distance` (`128`).
- For **bidirectional** encoders, split `num_buckets` in half for negative vs positive offsets (`max_exact = num_buckets // 4`).
- All distances beyond `max_distance` clip to the final bucket `num_buckets - 1`.

A single small embedding table `nn.Embedding(num_buckets, num_heads)` (typically **computed once at layer 0 and shared across all layers** in T5, though untied per-layer tables are also used) generates the `(1, H, Tq, Tk)` additive logit bias.

```python
import math
import torch
import torch.nn as nn

def t5_relative_position_bucket(
    relative_position: torch.Tensor,
    bidirectional: bool = True,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> torch.Tensor:
    """Clean-room T5 logarithmic distance bucketing (relative_position = key_pos - query_pos)."""
    buckets = torch.zeros_like(relative_position, dtype=torch.long)
    if bidirectional:
        half = num_buckets // 2
        buckets += (relative_position > 0).long() * half
        n = relative_position.abs()
    else:
        half = num_buckets
        # Causal: attend only to past keys (relative_position <= 0)
        n = -torch.min(relative_position, torch.zeros_like(relative_position))

    max_exact = half // 2
    is_small = n < max_exact

    # Log-spaced buckets covering [max_exact, max_distance]
    val_if_large = max_exact + (
        torch.log(n.float().clamp_min(1.0) / max_exact)
        / math.log(max_distance / max_exact)
        * (half - max_exact)
    ).long()
    val_if_large = torch.clamp(val_if_large, max=half - 1)

    buckets += torch.where(is_small, n, val_if_large)
    return buckets

class T5RelativePositionBias(nn.Module):
    def __init__(self, num_heads: int, num_buckets: int = 32, max_distance: int = 128, bidirectional: bool = False):
        super().__init__()
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.bidirectional = bidirectional
        self.bias = nn.Embedding(num_buckets, num_heads)

    def forward(self, q_len: int, k_len: int, device: torch.device) -> torch.Tensor:
        q_pos = torch.arange(q_len, device=device).unsqueeze(1)
        k_pos = torch.arange(k_len, device=device).unsqueeze(0)
        buckets = t5_relative_position_bucket(
            k_pos - q_pos, self.bidirectional, self.num_buckets, self.max_distance
        )
        # Returns [1, H, q_len, k_len]
        return self.bias(buckets).permute(2, 0, 1).unsqueeze(0)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Backward-pass wall-clock cliff:** Even though the embedding table is tiny (`32 * H` floats!), adding an arbitrary `(1, H, L, L)` float bias forces PyTorch SDPA to fall back from FlashAttention to the slower `math`/`mem_efficient` path, and scattering gradients back into `bias.weight` via `atomicAdd` over `L^2` pairs slows backward passes noticeably at `L >= 2048`. In modern stacks, either write a FlexAttention/Triton `score_mod` or prefer RoPE.
- **Weight decay on bias table:** Do not apply heavy weight decay to `bias.weight` if you want long-range heads to keep sharp learned relative offsets.
- **Shared across layers vs per-layer:** Standard T5 shares **one** `T5RelativePositionBias` module across all encoder layers (and a separate one across all decoder layers), saving memory and recomputation. Accidentally passing `layer_0_bias` with `detach()` freezes gradients incorrectly; make sure all layers share the live tensor.
- **Exact sign flip (`k_pos - q_pos` vs `q_pos - k_pos`):** In bidirectional mode, swapping the sign merely flips positive/negative bucket halves—but in **causal mode**, using `q_pos - k_pos` without inverting the clamp collapses **every single causal position** into bucket `0`, silently erasing all positional information!
- **Saturation past `max_distance`:** All keys more than `128` tokens away share the exact same scalar bias per head, so relative ordering beyond 128 tokens must be inferred purely via causal masking or depth composition.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `num_buckets` | `32` | `16` to `64` | Total buckets per head (split half/half if bidirectional) |
| `max_distance` | `128` | `64` to `512` | Distances `>= max_distance` saturate to last bucket |
| Layer sharing | Shared per stack | Shared vs per-layer | T5 shares across layers inside encoder and inside decoder |
| Weight decay | `0.0` | `0.0` | Exempt relative bias table |

## 100-Step Smoke Test

1. **Bucket range & sign test (causal):** Compute buckets for `q_len = 256, k_len = 256` with `bidirectional=False` and assert bucket indices span all values `0 .. num_buckets - 1` strictly along the lower triangle (never all zeros!).
2. **Shift invariance check:** Verify `bias[:, :, t, t - d] == bias[:, :, t + 10, t + 10 - d]` for all valid `t, d`.
3. **Kernel dispatch check:** Log which SDPA backend activates; confirm training throughput is acceptable at your target `seq_len` before launching long runs.

## When NOT to Use

- Long-context (`>= 8K`) decoder-only LLM pre-training where FlashAttention SRAM throughput and exact relative distance tracking beyond 128 tokens are mandatory—use `rope-and-context-extension`.
- Serving stacks requiring minimal latency without custom FlexAttention bias kernels.
