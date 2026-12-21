---
id: multimodal-rope-mrope
name: "Multimodal 2D/3D Rotary Position Embedding (M-RoPE)"
category: positional-encoding
modalities:
  - multimodal
  - vision
  - video
  - text
era: 2024
summary: "Decomposes each RoPE head dimension into three frequency slices for Temporal (T), Height (H), and Width (W) coordinates (pioneered in Qwen2-VL). Setting T=H=W collapses M-RoPE cleanly to standard 1D RoPE for text, while image and video patch tokens encode native 2D spatial and 3D spatiotemporal proximity."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T3_production_adopted
aliases:
  - M-RoPE
  - Multimodal RoPE
  - T/H/W RoPE
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
edges:
  requires:
    - rope-and-context-extension
  synergizes_with:
    - anyres-dynamic-tiling-vlm
    - vit-and-navit-native-resolution
    - 3d-full-attention-and-mrope-video
  conflicts_with: []
  evolved_from:
    - rope-and-context-extension
observations:
  - source_label: "Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution (Wang et al., Alibaba, 2024)"
    date: "2024-09"
    scale:
      params_total: "2B-72B VLM"
      seq_len: "Up to 32K+ multimodal tokens"
    outcome: positive
    metric: "image_video_document_understanding"
    delta: "Enabled native-resolution image and variable-length video processing inside a unified decoder LLM without flattening 2D/3D grids into brittle 1D positional indices, becoming widely adopted across 2024-2026 omni/VLMs"
    source_url: "https://arxiv.org/abs/2409.12191"
    locator: "Section 2.2 (Multimodal Rotary Position Embedding)"
assumptions:
  relies_on:
    - "Explicit 3-row position_ids tensor of shape [3, B, T] tracking (T, H, W) per token across mixed text/image/video batches"
    - "Exact FP32 phase arithmetic for high-frame-count video indices"
  why_it_stalled: "Main engineering friction is axis frequency allocation (contiguous vs interleaved T/H/W splits affect long-video extrapolation), KV-cache position bookkeeping in serving engines, and varlen packing heuristics mistaking 3D position_ids for malformed cu_seqlens."
sources:
  - title: "Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution"
    url: "https://arxiv.org/abs/2409.12191"
    kind: paper
---

## Problem & Motivation

Standard 1D RoPE flattens an image of `H × W` patches or a video of `F × H × W` tokens into a raster sequence, placing vertically adjacent pixels `(r, c)` and `(r+1, c)` `W` tokens apart—distance `W` varies wildly with image resolution! That forces VLMs to re-learn spatial adjacency separately for every resolution and breaks video temporal consistency.

**Multimodal RoPE (M-RoPE)** partitions the rotary frequency pairs across three coordinate axes—**Temporal (`T`)**, **Height (`H`)**, and **Width (`W`)**—so text stays mathematically identical to 1D RoPE while images encode true 2D `(H, W)` layout and videos encode true 3D `(T, H, W)` spacetime.

## Mechanism & Clean-Room Architecture

Given `d_head` with `P = d_head // 2` frequency pairs, partition `P` into `(p_t, p_h, p_w)` such that `p_t + p_h + p_w = P` (for example, Qwen2-VL uses `[16, 24, 24]` for `d_head = 128`, i.e., `P = 64` pairs).
Each token receives a 3-tuple of integer (or scaled real) position IDs `(pos_t, pos_h, pos_w)`:
- **Text token:** `pos_t = pos_h = pos_w = cursor` → identical rotation across all 3 slices, collapsing cleanly to **standard 1D RoPE** (preserving pretrained text LLM checkpoints!).
- **Image patch `(r, c)`:** `pos_t = cursor`, `pos_h = cursor + r`, `pos_w = cursor + c`.
- **Video patch `(f, r, c)`:** `pos_t = cursor + f` (optionally scaled to real seconds/timestamps), `pos_h = cursor + r`, `pos_w = cursor + c`.
- **Next text token after a visual block:** advance `cursor` to `max(pos_t, pos_h, pos_w) + 1` so subsequent text never collides with visual coordinates!

```python
import torch

def apply_mrope_cos_sin(
    position_ids: torch.Tensor,         # [3, B, T] for (T, H, W)
    d_head: int,
    mrope_section: tuple[int, int, int] = (16, 24, 24),  # sums to d_head // 2
    base_theta: float = 1_000_000.0,
    interleaved_axes: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes FP32 (cos, sin) of shape [B, T, d_head // 2] for 3D M-RoPE."""
    assert sum(mrope_section) == d_head // 2
    idx = torch.arange(0, d_head, 2, dtype=torch.float32, device=position_ids.device)
    inv_freq = 1.0 / (base_theta ** (idx / d_head))  # [d_head // 2]

    # freqs_3d: [3, B, T, d_head // 2]
    freqs_3d = position_ids.float().unsqueeze(-1) * inv_freq.view(1, 1, 1, -1)

    if not interleaved_axes:
        # Qwen2-VL contiguous-section convention: split [T_slice | H_slice | W_slice]
        p_t, p_h, p_w = mrope_section
        freqs = torch.cat([
            freqs_3d[0, ..., :p_t],
            freqs_3d[1, ..., p_t : p_t + p_h],
            freqs_3d[2, ..., p_t + p_h :],
        ], dim=-1)
    else:
        # Interleaved T/H/W frequency assignment respecting mrope_section counts (p_t, p_h, p_w)
        # Cycles across axes (0, 1, 2) while each axis has remaining quota so low & high freqs are spread evenly
        remaining = list(mrope_section)
        axis_order = []
        total_pairs = d_head // 2
        while len(axis_order) < total_pairs:
            for ax in range(3):
                if remaining[ax] > 0:
                    axis_order.append(ax)
                    remaining[ax] -= 1
        axis_idx = torch.tensor(axis_order, device=position_ids.device, dtype=torch.long)  # [d_head // 2]
        freqs = torch.gather(
            freqs_3d,
            dim=0,
            index=axis_idx.view(1, 1, 1, -1).expand(1, freqs_3d.shape[1], freqs_3d.shape[2], -1),
        ).squeeze(0)

    return torch.cos(freqs), torch.sin(freqs)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Contiguous vs interleaved frequency imbalance:** In the contiguous `[T | H | W]` split (`16, 24, 24`), Temporal (`T`) receives *all* the highest-frequency pairs while Width (`W`) gets *all* the lowest-frequency pairs! On very long videos or high-res ultra-wide documents, high-freq-only `T` aliases quickly. Interleaving `(T, H, W)` across the frequency spectrum gives all three axes balanced long- and short-range wavelengths.
- **Silent `_is_packed_sequence` crash:** Many training stacks (Transformers/Megatron/FlashAttn wrappers) check `position_ids.ndim > 2` or detect non-monotonic `position_ids` as a trigger for varlen packed-sequence mode, generating bogus `cu_seqlens` and crashing with `cudaErrorIllegalAddress` (or silently masking legitimate cross-modal tokens!). Always explicitly pass `cu_seqlens` / disable 1D packing heuristics for `[3, B, T]` M-RoPE tensors.
- **Text cursor collision:** After inserting an image/video of size `(F, H, W)`, failing to advance the text `cursor` to `max(cursor + F, cursor + H, cursor + W)` causes trailing text tokens to share identical 3D coordinates with visual patches!
- **KV-cache `rope_deltas` bookkeeping:** During autoregressive decoding with cached multimodal prompts, subsequent text tokens must advance from `max_pos + 1` (NOT `kv_seq_len`!). Serving engines must store a per-request `rope_delta = max_pos + 1 - prompt_len`.
- **FP32 phase precision:** Compute `position_ids.float() * inv_freq` strictly in FP32 to prevent jitter on long videos.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `mrope_section` (`d=128`) | `(16, 24, 24)` | Balanced `(22, 21, 21)` or `(16, 24, 24)` | Must sum to `d_head // 2` |
| Axis layout | Contiguous or interleaved | Explicit config flag | Interleaved gives better long-video frequency balance |
| `base_theta` | `1_000_000.0` | `500K` to `10M` | Larger base supports longer interleaved video/text |
| Post-visual `cursor` | `cursor + max(F, H, W)` | Mandatory | Avoids coordinate collision with trailing text |

## 100-Step Smoke Test

1. **1D RoPE collapse test:** Feed a text-only sequence with `position_ids = pos.unsqueeze(0).expand(3, -1, -1)` and assert `(cos, sin)` match standard 1D RoPE bit-for-bit! (Proves zero-shock initialization from a pretrained text LLM.)
2. **Spatial distance invariance:** Construct two identical objects shifted vertically inside an image and verify identical relative `(H, W)` deltas.
3. **Packed varlen audit:** Confirm FlashAttention sees the exact intended attention mask with zero bogus `cu_seqlens` triggered by the `[3, B, T]` tensor shape.

## When NOT to Use

- Pure text-only pre-training (zero gain over 1D RoPE, extra `[3, B, T]` index bookkeeping).
- Fixed-resolution image encoders where a simple 2D learned/sinusoidal table on a static grid is simpler and never varies aspect ratio.
