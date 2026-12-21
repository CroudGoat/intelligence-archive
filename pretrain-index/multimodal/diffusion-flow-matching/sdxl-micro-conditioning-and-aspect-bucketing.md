---
id: sdxl-micro-conditioning-and-aspect-bucketing
name: "SDXL Micro-Conditioning (Crop & Original Size) & Multi-Aspect Ratio Bucketing"
category: diffusion-flow-matching
modalities:
  - vision
  - video
era: 2023
summary: "Prevents discarding low-resolution images and eliminates cropped-head/cutoff artifacts by grouping training data into aspect-ratio-matched buckets and injecting Fourier-embedded metadata—original size (h_orig, w_orig), crop offsets (c_top, c_left), and target resolution (h_tgt, w_tgt)—into the timestep conditioning pathway."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - SDXL Micro-Conditioning
  - Size Conditioning
  - Crop Conditioning
  - Aspect Ratio Bucketing
  - Multi-Aspect Training
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires:
    - latent-diffusion-and-vae-kl-bottleneck
  synergizes_with:
    - vlm-dense-recaptioning-and-ocr-data-curation
    - rectified-flow-and-logit-normal-sampling
    - dit-and-mmdit-adaln-zero
  conflicts_with: []
  evolved_from:
    - latent-diffusion-and-vae-kl-bottleneck
observations:
  - source_label: "SDXL (Podell et al., Stability AI, ICLR 2024)"
    date: "2023-07"
    scale:
      params_total: "2.6B UNet + dual CLIP/OpenCLIP text encoders (1024px multi-aspect)"
    outcome: positive
    metric: "dataset_retention_crop_artifacts_and_highres_sharpness"
    delta: "Conditioning on original image resolution retained ~39% of previously discarded sub-256px web images (for SDXL's 256×256 base stage) while enabling crisp high-res generation; crop-coordinate conditioning eliminated random cropped-head/cutoff defects; multi-aspect ratio bucketing unlocked native portrait/landscape synthesis across 1024px-equivalent pixel areas"
    notes: "Adopted nearly verbatim across PixArt, Kolors, SD3, Flux-style aspect bucket data loaders, and production T2I/video pipelines."
    source_url: "https://arxiv.org/abs/2307.01952"
    locator: "Section 2.2-2.4, Figure 2-7, Appendix"
assumptions:
  relies_on:
    - "Accurate preprocessing metadata capturing pre-resize (h_orig, w_orig) and exact random-crop top-left pixel offsets (c_top, c_left) per training sample."
    - "Aspect-ratio bucketing grouped into homogeneous-shape mini-batches (so tensors stack without padding waste) with balanced bucket sampling."
    - "At inference, setting c_top = c_left = 0 and (h_orig, w_orig) = (h_tgt, w_tgt) to request uncropped, crisp native-resolution synthesis."
  why_it_stalled: "Never actually stalled—multi-aspect ratio bucketing and resolution/crop micro-conditioning became universal T2I hygiene (though variable-resolution packed NaViT/MMDiT training increasingly handles mixed aspect ratios within the same batch rather than forcing uniform-shape buckets)."
sources:
  - title: "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis"
    url: "https://arxiv.org/abs/2307.01952"
    kind: paper
---

## Problem & Motivation

Web-scale image datasets contain wildly varying resolutions and aspect ratios. Legacy fixed-`512×512` diffusion training pipelines caused three silent disasters:
1. **Throwing away ~39% of training data:** Filtering out images below `256px` (for SDXL's `256×256` base stage; even more at `512px`) discarded huge amounts of rare objects, historical photos, and concepts—yet keeping them upscaled taught the model to generate blurry, JPEG-upsampled outputs!
2. **Severe cropped-head / cutoff framing artifacts:** Center- or random-cropping tall portraits into a square chopped off heads, feet, and edges—so the model faithfully learned to randomly cut off subjects at inference!
3. **Aspect-ratio bias:** Generating `16:9` landscapes or `9:16` phone wallpapers from a square-trained model tiled duplicate subjects (two heads, double horizons) or stretched proportions.

**SDXL Micro-Conditioning + Multi-Aspect Ratio Bucketing** fixes all three issues at near-zero compute cost using **just 6 metadata scalars** and a bucketed batch sampler!

## Mechanism & Clean-Room Architecture

1. **Multi-Aspect Ratio Bucketing:** Define a discrete table of pixel-area-matched buckets (e.g., all multiples of `64px` with `W * H ≈ 1024^2`, spanning `1:2.5` to `2.5:1`, such as `1024×1024`, `1152×896`, `1216×832`, `1344×768`, `768×1344`, etc.). Assign every image to its closest aspect-ratio bucket, resize so the shorter dimension covers the bucket cleanly, crop excess margin, and **group each mini-batch from a single bucket** (so `torch.stack` works with zero padding!).
2. **Six Micro-Conditioning Scalars (added to `time_embed`!):**
   - `orig_size = (h_orig, w_orig)` — teaches the model to associate blur/compression strictly with small `orig_size` values!
   - `crop_coords = (c_top, c_left)` — teaches the model *exactly* why an image edge slices through a head or sign!
   - `target_size = (h_tgt, w_tgt)` — bucket canvas size (prevents confusing aspect ratio with upscaling scale!).
   Embed each integer scalar independently via sinusoidal Fourier features, concatenate all 6 vectors, project through a tiny linear layer, and **add directly into the diffusion timestep embedding** (`c = t_embed + add_embed(meta)`).
3. **Inference Magic:** Set `crop_coords = (0, 0)` and `orig_size = target_size = (H_gen, W_gen)`. The model immediately generates **sharp, uncropped, perfectly framed** images matching the requested aspect ratio!

```python
import math
import torch
import torch.nn as nn

def build_aspect_buckets(target_area: int = 1024 * 1024, step: int = 64,
                         min_dim: int = 512, max_dim: int = 2048) -> list[tuple[int, int]]:
    """Generates clean (W, H) aspect buckets divisible by step matching ~target_area."""
    buckets = set()
    w = min_dim
    while w <= max_dim:
        h = round((target_area / w) / step) * step
        if min_dim <= h <= max_dim:
            ratio = max(w / h, h / w)
            if ratio <= 2.5:
                buckets.add((w, h))
        w += step
    return sorted(buckets, key=lambda bh: bh[0] / bh[1])

def assign_bucket_and_crop(img_w: int, img_h: int, buckets: list[tuple[int, int]]):
    """Returns (bucket_w, bucket_h, c_top, c_left) metadata for resize+crop."""
    ar = img_w / max(img_h, 1)
    bw, bh = min(buckets, key=lambda b: abs(math.log((b[0] / b[1]) / ar)))
    # Scale image so it strictly covers (bw, bh) preserving aspect ratio
    scale = max(bw / img_w, bh / img_h)
    resized_w, resized_h = round(img_w * scale), round(img_h * scale)
    # Random (or center) crop inside resized canvas; record exact top-left offset!
    max_top = max(0, resized_h - bh)
    max_left = max(0, resized_w - bw)
    c_top = max_top // 2   # replace with randint(0, max_top) during augmentation
    c_left = max_left // 2
    return bw, bh, c_top, c_left

class MicroCondEmbed(nn.Module):
    """Fourier sinusoidal micro-conditioning encoder for (h_orig, w_orig, c_top, c_left, h_tgt, w_tgt)."""
    def __init__(self, freq_dim: int = 256, out_dim: int = 1280):
        super().__init__()
        self.freq_dim = freq_dim
        self.proj = nn.Sequential(
            nn.Linear(6 * freq_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def _sinusoidal(self, vals: torch.Tensor) -> torch.Tensor:
        # vals: [B, 6] scalar pixel coordinates
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=vals.device) / half)
        args = vals.unsqueeze(-1).float() * freqs.view(1, 1, half)
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).flatten(1)

    def forward(self, meta_6: torch.Tensor) -> torch.Tensor:
        return self.proj(self._sinusoidal(meta_6))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Stale / wrong crop-offset metadata bug:** Computing `c_top, c_left` on the *original* image coordinates before resizing instead of the *resized* canvas coordinates (or leaving random flips/crops untracked!) breaks the entire conditioning signal. Always record `(c_top, c_left)` **right after resizing to cover the bucket**!
- **Bucket-order skew / batch overfitting:** Naively iterating through sorted aspect buckets (all portrait batches, then all square, then all landscape) induces severe cyclical gradient drift and mode oscillation. Always **shuffle bucket order every step** and avoid over-representing one niche bucket across DP ranks without balanced sampling.
- **Unconditional CFG drop & micro-conditioning:** During CFG prompt dropout (`10%`), drop text embeddings cleanly—*keep* valid `(orig_size, crop, target_size)` metadata in the unconditional branch unless you explicitly want to guide on resolution (rarely wanted).
- **Bucket divisibility constraint:** Every bucket `(W, H)` must be divisible by `VAE_downsample * DiT_patch_size * extra_stage_factor` (e.g., `64px` for SDXL U-Net, `16px` or `32px` for `f8` + `patch=2` DiT, `32px` for `f32` DC-AE!).
- **Extreme aspect ratios (`> 2.5:1`):** Unbounded panoramic buckets shrink one dimension so small that global positional embeddings and attention suffer poor generalization; cap aspect ratios (or handle extreme ratios in a late fine-tuning stage).
- **Low-res upscaling leak when `orig_size` is dropped:** Never set `orig_size = (1024, 1024)` uniformly in a dataset that mixes `256px` thumbnails—you immediately poison the sharpness prior!

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| Target pixel area | `1024^2` (images) / staged `256^2 -> 512^2 -> 1024^2` | Matches latent token budget uniformly across aspect ratios |
| Dimension step | `64px` (UNet/SDXL) or `32px` (DiT `f8p2` / `f32p1`) | Ensures clean integer latent spatial dimensions |
| Max aspect ratio | `2.5:1` (`min_dim >= 512` at `1024^2` area) | Avoids extreme degenerate strips |
| Micro-cond scalars | `(h_orig, w_orig, c_top, c_left, h_tgt, w_tgt)` | 6 scalars -> `6 * 256` Fourier features -> added to `time_embed` |
| Inference defaults | `c_top=0, c_left=0, orig_size=target_size` | Unlocks uncropped, crisp high-resolution synthesis |

## 100-Step Smoke Test

- **Metadata accuracy audit:** Pull 10 samples from the actual DataLoader across 3 different buckets; confirm `0 <= c_top`, `0 <= c_left`, `bucket_w % step == 0`, `bucket_h % step == 0`, and **every image within a single batch shares the exact same `(H, W)`**.
- **Bucket entropy check:** Print the bucket frequency histogram over 100 batches—verify portrait, square, and landscape buckets are shuffled uniformly (not clustered chronologically).
- **Sharpness & crop sanity (post-overfit):** Overfit a mix of blurry low-res (`orig=256`) and crisp high-res (`orig=1024`) images, then sample with `orig_size=256` vs `orig_size=1024`—the model should visibly shift sharpness between the two!

## When NOT to Use

- **Uniform curated square benchmarks (`ImageNet-256/512`, `CIFAR`):** When every image is uniform resolution and center-framed, bucketing adds dead loader complexity for zero gain.
- **Native-resolution sequence-packed DiTs (`NaViT`-style MMDiT):** When your attention kernel already packs variable-aspect latent sequences with 2D RoPE and `cu_seqlens` inside a single mixed-shape batch, you can drop rigid single-shape buckets (though keeping `orig_size` / `crop_coords` micro-conditioning is *still* valuable!).
