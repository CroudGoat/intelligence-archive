---
id: framepack-context-packing-long-video
name: "Fixed-Budget Frame Context Packing & Anti-Drifting Sampling (FramePack)"
category: video-world-models
modalities:
  - video
  - world-models
era: 2025
summary: "Decouples video generation length from Transformer context length (O(1) memory and compute per step) in next-frame-prediction Video DiTs by compressing historical context frames with geometrically decaying patchify budgets proportional to frame importance, paired with anti-drifting bidirectional/inverted sampling anchored to start and end frames."
optimizes:
  - downstream-inference
  - systems-throughput
  - stability
evidence_tier: T2_single_ablation
aliases:
  - FramePack
  - Frame Context Packing
  - Anti-Drifting Sampling
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - sample-efficiency
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
  - long-context-degradation
  - low-mfu
edges:
  requires:
    - causal-3d-spatiotemporal-vae
    - dit-and-mmdit-adaln-zero
  synergizes_with:
    - sparse-video-dit-attention-sta-svg-radial
    - camera-pose-and-spatial-memory-world-models
  conflicts_with: []
  evolved_from:
    - diffusion-forcing-and-causal-world-rollout
observations:
  - source_label: "FramePack (Zhang & Agrawala, Stanford, 2025)"
    date: "2025-04"
    scale:
      params_total: "Next-frame-section prediction Video DiT (13B-scale fine-tune)"
      precision: "bf16"
    outcome: positive
    metric: "constant_context_budget_and_drift_reduction"
    delta: "Compressed historical context frames with geometrically decaying patchify rates into a fixed-length Transformer context window, yielding length-invariant O(1) memory/compute per section while anti-drifting inverted/bidirectional sampling suppressed long-video quality decay"
    notes: "Allowed fine-tuning large pretrained Video DiTs for minute-scale generation on modest consumer-class GPU VRAM."
    source_url: "https://arxiv.org/abs/2504.12626"
    locator: "Section 2-4"
assumptions:
  relies_on:
    - "Multi-scale 3D patchify projection kernels (e.g., 1×2×2, 2×4×4, 4×8×8) mapping differently compressed historical frames into the exact same DiT hidden dimension"
    - "3D-RoPE indices scaled to preserve true physical spatiotemporal positions despite varying compression levels"
  why_it_stalled: "Aggressive geometric downsampling of older frames blurs fine background text, faces, and small props when the camera later revisits an earlier scene, and pure forward-only generation without endpoint/anchor frames still accumulates semantic drift over very long horizons."
sources:
  - title: "Frame Context Packing and Drift Prevention in Next-Frame-Prediction Video Diffusion Models (FramePack)"
    url: "https://arxiv.org/abs/2504.12626"
    kind: paper
---

## Problem & Motivation

Generating a 60-second video section-by-section with a naive autoregressive Video DiT hits two lethal bottlenecks:
1. **Context Explosion (or Amnesia):** Keeping all past frames at full latent resolution explodes VRAM and `O(N^2)` attention latency linearly/quadratically with duration; dropping old frames with a hard sliding window causes **catastrophic forgetting** of the initial character identity, scene layout, and prompt grounding.
2. **Error Drifting:** Even when VRAM permits, iterative forward-only next-frame prediction suffers **progressive quality decay**—small contrast shifts, softening textures, and drifting poses compound step after step until the video collapses.

**FramePack** solves both simultaneously: it packs an arbitrarily long history into a **fixed-length token budget (`O(1)` compute/memory per step)** via importance-weighted multi-scale patch compression, and introduces **anti-drifting sampling** that anchors generation order against high-quality boundary frames.

## Mechanism & Clean-Room Architecture

1. **Geometric Multi-Scale Context Packing:** Given a target frame section `S_target` to denoise at **full resolution** (`1×` patchify kernel, e.g., `(1, 2, 2)`), partition the entire preceding history into importance tiers moving backward in time:
   - **Immediate neighbors (`t - 1`):** Compressed lightly with a fine patchify conv (`kernel = (1, 2, 2)`).
   - **Recent history (`t - 2 .. t - 3`):** Compressed `2×` spatially/temporally (`kernel = (2, 4, 4)`).
   - **Older history (`t - 4 .. t - 19`):** Compressed aggressively (`kernel = (4, 8, 8)` or larger) so a huge span consumes only a tiny fixed number of tokens.
   - **Anchor Start Frame (`t = 0`):** *Always* preserved at high resolution so character identity and initial lighting never wash out!
   Because the geometric sum `Σ (1/4)^k` converges to a small finite constant, **context length stays strictly bounded (`O(1)`)** regardless of whether the video is 5 seconds or 5 minutes long.
2. **RoPE Alignment Across Scales:** Assign each packed token its true physical `(t, h, w)` coordinate center in 3D-RoPE so the DiT knows *when* and *where* each compressed memory lives.
3. **Anti-Drifting Inverted / Bidirectional Sampling:** Instead of strictly forward rollout (`0 → 1 → 2 → ... → T`, where errors grow monotonically at the tail), **FramePack-F1 / inverted sampling** generates sections **backward or bidirectionally** between anchored start/end frames so every generated section sits close to a pristine anchor—breaking compounding drift loops!

```python
import torch
import torch.nn as nn

class FramePackEncoder(nn.Module):
    """Packs variable-length video history into a fixed-budget token sequence using geometric patch scales."""
    def __init__(self, latent_ch: int, hidden_dim: int):
        super().__init__()
        # Multi-scale 3D conv patchifiers all mapping to identical DiT hidden_dim
        self.proj_1x = nn.Conv3d(latent_ch, hidden_dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.proj_2x = nn.Conv3d(latent_ch, hidden_dim, kernel_size=(2, 4, 4), stride=(2, 4, 4))
        self.proj_4x = nn.Conv3d(latent_ch, hidden_dim, kernel_size=(4, 8, 8), stride=(4, 8, 8))

    def pack_history(self, anchor_1f, recent_1x, mid_2x, old_4x):
        # Each input: [B, C, T_tier, H, W] -> flattened [B, N_tier, D]
        tokens = [
            self.proj_1x(anchor_1f).flatten(2).transpose(1, 2),
            self.proj_1x(recent_1x).flatten(2).transpose(1, 2),
            self.proj_2x(mid_2x).flatten(2).transpose(1, 2),
            self.proj_4x(old_4x).flatten(2).transpose(1, 2),
        ]
        # Total token count stays strictly bounded by the geometric budget!
        return torch.cat(tokens, dim=1)                                 # [B, N_fixed, D]
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Fine Detail Forgetting on Long Revisits:** Geometric compression discards high-frequency spatial detail in older frames. If a character turns away and back after 30 seconds, small logos, text signs, or facial accessories may drift subtly unless they were present in the high-res **anchor start frame** or recalled via an explicit retrieval bank (`camera-pose-and-spatial-memory-world-models`).
- **3D-RoPE Position Scaling Mismatch:** If you assign naive sequential indices `0, 1, 2, ...` to packed tokens instead of mapping each compressed `2×`/`4×` token back to its true latent `(t, h, w)` coordinate grid, attention fails to align motion velocities across tier boundaries.
- **Inverted Sampling Breaks Real-Time Interactive Input:** Backward/endpoint-anchored sampling crushes drift for **offline image-to-video generation**, but you obviously cannot condition on a future frame in live interactive gaming/robotics! For online streaming, pair fixed-budget packing with `self-forcing-and-causvid-rollout-distillation`.
- **Initialize Coarse Projections Carefully:** When adapting a pretrained Video DiT (`1×` patchifier only), initialize `proj_2x` and `proj_4x` by **averaging/downsampling weights** from `proj_1x` (or zero-gate warmup) rather than huge random weights so pretrained visual semantics aren't destroyed.

## Knobs & Hyperparameters

| Knob | Safe Default | Notes |
| --- | --- | --- |
| `patch_tiers` | `1×`, `2×`, `4×` (geometric) | Bounds total context length to `O(1)` regardless of total video seconds. |
| `anchor_resolution` | Always keep `t = 0` at `1×` | Preserves subject identity & lighting across minute-long clips. |
| `section_len` | Small chunk (e.g., `1–9` latent frames) | Sets the granularity of next-section prediction and VRAM ceiling. |
| `sampling_order` | Bidirectional/inverted (offline) | Use strictly forward + history noise / Self Forcing for live interactive rollouts. |
| `rope_coords` | Physical latent `(t, h, w)` centers | Essential so multi-scale packed tokens agree on spatial scale & motion speed. |

## 100-Step Smoke Test

1. **Constant-Memory Length Invariance:** Measure peak token count and GPU VRAM generating a 10-second context vs. a 60-second context—confirm total packed token count `N_fixed` stays flat!
2. **Tier-Boundary Seam Check:** Render 1 contiguous motion clip split across `recent_1x` and `target` and verify zero sudden brightness/flicker seam at the section boundary.
3. **RoPE Consistency:** Assert physical time coordinates of `old_4x`, `mid_2x`, `recent_1x`, and `target` are strictly monotonic in time and correctly scaled spatially.

## When NOT to Use

- **When generating short 3–5 second single-shot clips:** Fixed-budget multi-scale packing adds complexity over standard single-pass bidirectional Video DiTs (`3d-full-attention-and-mrope-video`).
- **When interactive 3D spatial revisits require pixel-exact recall of arbitrary past rooms:** Geometric compression irreversibly blurs old frames; add pose-indexed explicit memory retrieval (`camera-pose-and-spatial-memory-world-models`).
