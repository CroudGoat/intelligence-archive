---
id: pixel-space-diffusion-transformers-jit-pixnerd
name: "Pixel-Space Diffusion Transformers (JiT x-Prediction, PixNerd, Simple Diffusion & RIN)"
category: diffusion-flow-matching
modalities:
  - vision
  - video
era: 2023
summary: "Eliminates pretrained VAEs entirely by training diffusion/flow models directly on raw pixels: Simple Diffusion scales high-res pixel schedules, RIN compresses spatial tokens via latent interface arrays, PixNerd replaces patch decoding with continuous neural fields, and JiT (2025) proves plain large-patch ViTs converge cleanly on raw pixels simply by using x-prediction rather than eps/v targets."
optimizes:
  - compute-efficiency
  - downstream-inference
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - JiT
  - Back to Basics JiT
  - PixNerd
  - Simple Diffusion
  - RIN
  - Pixel-Space DiT
  - x-prediction Manifold Hypothesis
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
  - late-stage-plateau
edges:
  requires:
    - dit-and-mmdit-adaln-zero
    - rectified-flow-and-logit-normal-sampling
  synergizes_with:
    - rope-and-context-extension
    - swiglu-and-gated-ffns
    - qk-norm
  conflicts_with:
    - latent-diffusion-and-vae-kl-bottleneck
  evolved_from:
    - dit-and-mmdit-adaln-zero
observations:
  - source_label: "RIN (Jabri et al., Google Research, ICML 2023)"
    date: "2022-12"
    scale:
      params_total: "ImageNet-256 / 512 / 1024 pixel-space diffusion"
    outcome: positive
    metric: "end_to_end_pixel_generation_compute"
    delta: "Decoupled pixel sequence size from Transformer compute by reading raw image patches into a compact latent token array, processing deeply in latent space, and writing back to pixels—demonstrating strong pure-pixel generation without VAEs or multi-stage cascades"
    notes: "Precursor to modern unified latent-interface pixel architectures."
    source_url: "https://arxiv.org/abs/2212.11972"
    locator: "Section 3-4, Table 1-4"
  - source_label: "Simple Diffusion (Hoogeboom et al., Google DeepMind, ICML 2023)"
    date: "2023-01"
    scale:
      params_total: "ImageNet-256 / 512 / 1024 single-stage pixel diffusion"
    outcome: positive
    metric: "high_res_single_stage_pixel_fid"
    delta: "Showed single-stage end-to-end pixel diffusion matches cascaded pipelines at high resolution by shifting the log-SNR noise schedule downward with resolution and concentrating Transformer/U-Net blocks at lower spatial resolutions"
    notes: "Introduced the resolution-SNR shift insight later adopted by SD3 Rectified Flow."
    source_url: "https://arxiv.org/abs/2301.11093"
    locator: "Section 2-4, Table 1-5"
  - source_label: "PixNerd (Wang et al., 2025)"
    date: "2025-07"
    scale:
      params_total: "Pixel-space Neural Field DiT (ImageNet-256/512 & T2I)"
    outcome: positive
    metric: "vae_free_high_res_pixel_fid_and_efficiency"
    delta: "Replaced dense linear pixel unpatchification with a lightweight patch-wise continuous neural field (MLP conditioned on DiT token + local 2D pixel coordinate), delivering crisp end-to-end pixel generation with natural resolution flexibility and zero VAE artifacts"
    notes: "Avoids blocky patch-boundary seams and removes the need to train or maintain a separate KL-VAE."
    source_url: "https://arxiv.org/abs/2507.23268"
    locator: "Section 3-4, Table 1-5"
  - source_label: "Back to Basics: Let Denoising Generative Models Denoise / JiT (Li & He, MIT, Nov 2025)"
    date: "2025-11"
    scale:
      params_total: "Plain ViT JiT-B/L/H/G with patch=16 (256px) and patch=32 (512px) on raw pixels"
    outcome: positive
    metric: "pixel_space_vit_convergence_and_imagenet_fid"
    delta: "Proved that predicting raw high-dimensional eps or v targets fails catastrophically in pixel-space ViTs whenever patch dimension exceeds hidden width (e.g., 32x32x3 = 3072 >> d_model), whereas simply switching the network output to clean data x-prediction (while keeping velocity-space MSE loss!) lets plain bottleneck ViTs converge cleanly to strong ImageNet-256/512 FID with zero VAE and zero extra decoders"
    notes: "Major theoretical insight: clean images lie on a low-dimensional manifold, while noise eps and velocity v fill the full ambient patch dimension."
    source_url: "https://arxiv.org/abs/2511.13720"
    locator: "Section 2-5, Table 1-6, Figure 1-4"
  - source_label: "Pixel MeanFlow / pMF (Lu et al., 2026)"
    date: "2026-01"
    scale:
      params_total: "ImageNet-256 and ImageNet-512 (1-NFE latent-free)"
    outcome: positive
    metric: "one_step_pixel_space_fid"
    delta: "Decouples x-prediction output space from MeanFlow average-velocity loss space to achieve 1-NFE latent-free pixel-space generation: ImageNet 256x256 FID 2.22 and 512x512 FID 2.48"
    notes: "See pixel-meanflow-one-step-generation for details and bridge transform."
    source_url: "https://arxiv.org/abs/2601.22158"
    locator: "Abstract, Sections 2-5"
assumptions:
  relies_on:
    - "Clean-data x-prediction (JiT) or continuous neural-field decoding (PixNerd) so network capacity models the low-dimensional natural-image manifold instead of wasting capacity regressing full-rank ambient noise."
    - "Resolution-adjusted noise schedule / log-normal shift so high-resolution pixels receive sufficient noise corruption."
    - "Modern ViT stabilizers (QK-Norm, SwiGLU, RMSNorm, 2D RoPE) and low-rank bottleneck patch projections for huge patches (p=16 or p=32)."
  why_it_stalled: "Historically, pixel-space diffusion stalled on two fronts: quadratic attention over fine pixel patches and catastrophic failure of eps/v regression at large patch sizes. JiT (2025) and PixNerd (2025) reopen end-to-end VAE-free scaling, though extreme 4K/video budgets still benefit from spatial compression (DC-AE / causal 3D VAEs)."
sources:
  - title: "Back to Basics: Let Denoising Generative Models Denoise (JiT)"
    url: "https://arxiv.org/abs/2511.13720"
    kind: paper
  - title: "PixNerd: Pixel Neural Field Diffusion"
    url: "https://arxiv.org/abs/2507.23268"
    kind: paper
  - title: "simple diffusion: End-to-end diffusion for high resolution images"
    url: "https://arxiv.org/abs/2301.11093"
    kind: paper
  - title: "Scalable Adaptive Computation for Iterative Generation (Recurrent Interface Networks / RIN)"
    url: "https://arxiv.org/abs/2212.11972"
    kind: paper
  - title: "One-step Latent-free Image Generation with Pixel Mean Flows"
    url: "https://arxiv.org/abs/2601.22158"
    kind: paper
---

## Problem & Motivation

Latent Diffusion (`latent-diffusion-and-vae-kl-bottleneck`) was born out of necessity: running DDPM on raw pixels was brutally slow and brittle. Yet pretrained VAEs come with serious hidden baggage:
- You have to curate, train, balance GAN/LPIPS losses, and maintain a separate tokenizer ecosystem.
- VAE bottlenecks cap fine rendered typography, tiny faces, scientific imagery, and seamless multimodal encoder sharing.
- Worse, naively dropping a standard **large-patch ViT** (`patch=16` on `256px`, dim `16×16×3 = 768`; or `patch=32` on `512px`, dim `32×32×3 = 3,072`!) directly onto raw pixels with **standard `eps`-prediction or `v`-prediction fails catastrophically**—loss stalls and samples collapse into garbled high-frequency noise!

**JiT ("Just image Transformers", Li & He 2025)** pinpoints the exact reason why—the **Manifold Assumption**:
- **Clean data `x_0`** lives on a **low-dimensional manifold** inside the `3,072`-dim patch space (easily represented through a `768`-dim Transformer bottleneck!).
- **Noise `eps` and velocity `v = (x_0 - z_t) / (1 - t)`** span **every single direction of the full `3,072`-dim ambient space**! A network whose bottleneck width `d_model < patch_dim` mathematically *cannot* regress full-rank noise without dropping critical off-manifold components—which then explode when integrated back to `x_0`!

## Mechanism & Clean-Room Architecture

1. **JiT (`x`-prediction with velocity-space `v`-loss!):**
   - Keep the exact Rectified Flow trajectory `z_t = t * x + (1 - t) * eps` (JiT convention: `t = 1` clean, `t = 0` noise).
   - **Predict clean data directly:** `x_pred = net(z_t, t, cond)`.
   - **Convert analytically to velocity for the MSE loss:**
     `v_pred = (x_pred - z_t) / (1 - t).clamp_min(0.05)`
     `v_true = (x - z_t) / (1 - t).clamp_min(0.05)` (equals `x - eps`!)
   - Compute `MSE(v_pred, v_true)`. The network *only ever needs to output valid clean patches on the low-dim manifold*, while the gradient weighting remains identical to well-behaved flow matching!
   - Optional **bottleneck patch embedding:** Factor `patch_dim -> r -> d_model` (e.g., `r = 128`) to prevent wasting params in the linear patch projection!
2. **PixNerd (Neural-Field Patch Decoder):** Instead of projecting each DiT token directly to `p^2 * 3` fixed pixels, decode each pixel `(dx, dy)` inside the patch using a tiny coordinate-conditioned MLP (`SwiGLU`/Fourier MLP modulated by the DiT token!)—eliminating rigid patch-boundary seams and supporting flexible output resolutions cleanly!
3. **Simple Diffusion / RIN:** Shift the noise schedule toward higher noise for higher resolutions (`logSNR_shift = log((base/res)^2)`), and optionally route raw pixels through a compact array of latent interface tokens (RIN).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def jit_x_pred_v_loss(
    model: nn.Module,
    x_clean: torch.Tensor,     # raw RGB patches normalized to [-1, 1]
    cond=None,
    P_mean: float = -0.8,
    P_std: float = 0.8,
    noise_scale: float = 1.0,  # scale eps upward at higher resolutions (e.g. 2.0 at 512px)
    t_clip: float = 0.05,      # avoids 1 / (1 - t) blowup when t -> 1 (clean!)
) -> torch.Tensor:
    """JiT clean-room objective (Li & He 2025): x-prediction, v-loss! t=1 clean, t=0 noise."""
    B = x_clean.size(0)
    t = torch.sigmoid(torch.randn(B, device=x_clean.device, dtype=torch.float32) * P_std + P_mean)
    t_v = t.view(B, *([1] * (x_clean.ndim - 1)))

    eps = torch.randn_like(x_clean, dtype=torch.float32) * noise_scale
    z_t = t_v * x_clean.float() + (1.0 - t_v) * eps
    # Exact target velocity: x - eps (clipped denom matches v_pred stability)
    denom = (1.0 - t_v).clamp_min(t_clip)
    v_true = (x_clean.float() - z_t) / denom

    # Network predicts CLEAN x directly (low-dim manifold!), NOT noise or velocity!
    x_pred = model(z_t.to(x_clean.dtype), t, cond).float()
    v_pred = (x_pred - z_t) / denom
    return F.mse_loss(v_pred, v_true)

class BottleneckPatchEmbed(nn.Module):
    """Factorized large-patch embedding (e.g., 32x32x3=3072 -> 128 -> d_model)."""
    def __init__(self, patch_size: int = 16, in_ch: int = 3, bottleneck: int = 128, embed_dim: int = 768):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, bottleneck, kernel_size=patch_size, stride=patch_size, bias=False),
            nn.Conv2d(bottleneck, embed_dim, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Mixing `eps`/`v` network outputs with huge patches (`p = 16` or `32`):** The headline JiT trap! Even at `256px` with `p = 16` (`patch_dim = 768`), `eps`/`v` prediction collapses on `JiT-B` (`d=768`); at `512px` (`p=32`, `3072` dims), *every* model width below 3072 breaks completely unless you switch to **`x`-prediction**!
- **Forgetting `t_clip = 0.05` in `(x_pred - z_t) / (1 - t)`:** Without clamping the denominator away from zero near clean data (`t -> 1` in JiT's convention!), rare logit-normal tail samples explode MSE by `10,000x` and NaN the run immediately!
- **Confusing `x`-prediction with unweighted `x`-loss:** Predicting `x` with plain unweighted `MSE(x_pred, x)` starves high-SNR detail—**converting `x_pred -> v_pred` inside the loss** preserves clean velocity gradient scaling while keeping the *output head* on the low-dim clean manifold!
- **In-context class/condition tokens & ViT stabilizers:** JiT finds modern LLM-style ViT upgrades (**2D RoPE + QK-Norm + SwiGLU + RMSNorm**) plus prepended **in-context class tokens** inserted mid-network noticeably boost pixel-space convergence and suppress patch-grid artifacts.
- **High-resolution noise scale:** Doubling image resolution from `256 -> 512px` without scaling noise / shifting `t` leaves high-res global structure under-corrupted (`noise_scale = 2.0` or SD3 shift `s = 2.0`!).
- **Sign convention hazard:** JiT sets `t = 1` = **clean**, `t = 0` = **noise** (`z_t = t x + (1-t) eps`); SD3/Flux sets `t = 0` = **clean**, `t = 1` = **noise**. Double-check your ODE sampler update sign (`+dt * v` vs `-dt * v`)!

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| Prediction head | **`x`-prediction** (`v`-space MSE loss!) | Critical whenever `patch_dim >= d_model` |
| Patch size | `16` (`256px`) / `32` (`512px`) | Keeps token sequence strictly `16x16 = 256` tokens! |
| `t_clip` | `0.05` | Prevents `1/(1-t)` explosion near clean images |
| Logit-normal `(P_mean, P_std)` | `(-0.8, 0.8)` (`t=1` clean convention) | Shifts slightly toward noisier regimes where `x`-prediction learns structure |
| Bottleneck embed dim | `128` (`JiT-B/L`) / `256` (`JiT-H/G`) | Regularizes & shrinks huge `3072 -> d_model` input matrix |
| Architecture upgrades | `RMSNorm + QK-Norm + SwiGLU + 2D RoPE` | Standard modern DiT/ViT stability package |

## 100-Step Smoke Test

- **Patch-grid boundary sanity:** Confirm `x_pred` ranges smoothly in `[-1, 1]` on a 1-batch overfit test within 100 steps, with no checkerboard seams or high-frequency pixel static.
- **Compare `x`-pred vs. `v`-pred ablation (100 steps):** On a toy `p=32` (`patch_dim=3072`, `d_model=256`) model, `x`-prediction should drop loss smoothly while `v`-prediction stalls near random noise—confirming your denominator and target wiring match JiT theory!
- **Endpoint division guard:** Pass `t = torch.tensor([0.9999])` through `jit_x_pred_v_loss` and assert zero `Inf`/`NaN` loss or grad.

## When NOT to Use

- **When ultra-fast video/4K token compression is required today:** Even with `p=32`, raw pixel patches at `1024px–4K` or `128`-frame HD video can lag aggressive continuous autoencoders (`dc-ae-deep-compression-autoencoder`, `causal-3d-spatiotemporal-vae`) in pure FLOPs-per-pixel until larger patch/neural-field decoders mature.
- **Reusing existing SD/Flux/ControlNet latent adapters:** All existing latent LoRAs, ControlNets, and pretrained weights expect `f8` VAE latents—not raw RGB pixel space.
