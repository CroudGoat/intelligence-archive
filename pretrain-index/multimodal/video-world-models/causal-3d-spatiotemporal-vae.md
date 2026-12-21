---
id: causal-3d-spatiotemporal-vae
name: Causal 3D Spatiotemporal VAEs for Joint Image-Video Compression (MAGVIT-v2 / CogVideoX / Wan-VAE)
category: video-world-models
modalities:
  - video
  - vision
  - world-models
era: 2023
summary: "Compresses video clips jointly across time (4x) and space (8x8) using strictly causal 3D convolutions with cached temporal feature boundaries, letting a single 16-channel latent space encode both 1-frame still images and arbitrary-length streaming videos without temporal lookahead artifacts."
optimizes:
  - systems-throughput
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Causal 3D VAE
  - Wan-VAE
  - CogVideoX 3D VAE
  - MAGVIT-v2 Causal Tokenizer
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires:
    - latent-diffusion-and-vae-kl-bottleneck
  synergizes_with:
    - 3d-full-attention-and-mrope-video
    - progressive-resolution-fps-video-curriculum
    - diffusion-forcing-and-causal-world-rollout
  conflicts_with: []
  evolved_from:
    - latent-diffusion-and-vae-kl-bottleneck
observations:
  - source_label: "MAGVIT-v2 (Yu et al., Google, ICLR 2024)"
    date: "2023-10"
    scale:
      params_total: "Causal 3D Conv tokenizer (4x temporal x 8x8 spatial)"
      precision: "bf16"
    outcome: positive
    metric: "image_and_video_unified_reconstruction"
    delta: "Replacing symmetric 3D convolutions with strictly causal 3D convolutions (keeping frame 0 temporally isolated as 1+4k frames) unified image and video compression cleanly in one tokenizer"
    notes: "Also introduced Lookup-Free Quantization (LFQ) for discrete visual tokenizers."
    source_url: "https://arxiv.org/abs/2310.05737"
    locator: "Section 3.2, Figure 3"
  - source_label: "Wan 2.1 (Alibaba, 2025) & CogVideoX (Zhipu, 2024) & Cosmos (NVIDIA, 2025)"
    date: "2025-03"
    scale:
      params_total: "16ch Causal 3D KL-VAE (4x8x8 compression, chunk-cached)"
      precision: "bf16/fp32"
    outcome: positive
    metric: "arbitrary_length_video_psnr_and_memory"
    delta: "Feature-cached chunked causal 3D VAEs (e.g. Wan-VAE) encoded and decoded arbitrary-length 1080p videos at constant GPU memory with zero boundary seams and 256x raw voxel compression (4x8x8)"
    notes: "Key systems fix: replacing GroupNorm across time (which leaks future frame statistics!) with Causal RMSNorm over channels/space preserves strict frame-by-frame streaming causality!"
    source_url: "https://arxiv.org/abs/2503.20314"
    locator: "Section 3.1, Figure 2"
sources:
  - title: "Wan: Open and Advanced Large-Scale Video Generative Models"
    url: "https://arxiv.org/abs/2503.20314"
    kind: report
  - title: "Language Model Beats Diffusion -- Tokenizer is Key to Visual Generation (MAGVIT-v2)"
    url: "https://arxiv.org/abs/2310.05737"
    kind: paper
  - title: "CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer"
    url: "https://arxiv.org/abs/2408.06072"
    kind: paper
---

## Mechanism

Standard 2D image VAEs compress each video frame independently (`1 × 8 × 8`), leaving huge temporal redundancy (`4×` too many tokens for DiT attention!). Meanwhile, naive symmetric 3D convolutions fail on 1-frame still images (breaking joint image+video pre-training) AND leak future frames backward (breaking autoregressive `diffusion-forcing-and-causal-world-rollout`!).

**Causal 3D Spatiotemporal VAEs** solve both constraints cleanly:
1. **`1 + 4k` Frame Geometry:** Every temporal convolution pads strictly on the **left** (past), keeping frame `0` as a standalone single-image latent (`T = 1 → 1`) and compressing every subsequent 4 frames into 1 temporal latent (`T = 1 + 4k → 1 + k`).
2. **Causal Normalization Trap (CRITICAL Wan-VAE / Cosmos bugfix!):** Standard `nn.GroupNorm` averages mean/variance across the *entire temporal axis `T`*—silently violating causality and creating visible brightness flicker between decoded chunks! Replace `GroupNorm` with **spatial-only RMSNorm** (normalizing strictly over `(C, H, W)` per frame `t`).
3. **Feature-Cached Chunked Encoding/Decoding:** Cache the last `k_t - 1` input feature frames of every causal 3D conv layer between temporal chunks so encoding a 10-minute 1080p video uses constant HBM with exact bit-for-bit parity against full-clip encoding!

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalConv3d(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size=(3, 3, 3), stride=(1, 1, 1)):
        super().__init__()
        kt, kh, kw = kernel_size
        self.t_pad = kt - 1  # Strictly past-only temporal padding!
        self.s_pad = (kw // 2, kw // 2, kh // 2, kh // 2)
        self.conv = nn.Conv3d(c_in, c_out, kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T, H, W]; replicate first frame for left temporal padding (MAGVIT-v2 / Wan style)
        x = F.pad(x, (*self.s_pad, 0, 0), mode="constant", value=0.0)
        if self.t_pad > 0:
            first = x[:, :, :1].expand(-1, -1, self.t_pad, -1, -1)
            x = torch.cat([first, x], dim=2)
        return self.conv(x)
```

## Hyperparameter Knobs & Safe Defaults

- **Compression ratio:** `4 × 8 × 8` (`T/4, H/8, W/8`) with `16` latent channels (`Wan-VAE`, `CogVideoX`, `HunyuanVideo`, `Cosmos`)—balancing strong motion fidelity against manageable DiT token counts (`~30K–80K` tokens for a 5-second 720p clip).
- **Per-channel latent normalization:** Unlike 2D VAEs where a single scalar scale often suffices, 3D video VAEs exhibit distinct variance across temporal vs spatial latent channels; always normalize **per channel** `(z - mean_c) / std_c` before feeding into the Video DiT!

## 100-Step Smoke Test

- Feed a 9-frame clip `[f_0, ..., f_8]` vs `[f_0, ..., f_4, NOISE, NOISE, NOISE, NOISE]` through the Causal 3D VAE encoder and assert **exact `0.0` difference** on latent frames `0` and `1`! If they differ, a `GroupNorm` or non-causal `Conv3d` padding is silently leaking future frames!

## Tradeoffs, Failure Modes & Scale Behavior

- Temporal downsampling `4×` can blur ultra-fast motion (e.g., rapid hand gestures or falling droplets) if trained only on slow aesthetic clips; include high-motion sports/action clips and perceptual LPIPS + 3D PatchGAN loss during Stage 1 VAE training.
