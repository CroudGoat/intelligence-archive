---
id: pixel-meanflow-one-step-generation
name: "Pixel MeanFlow (pMF): One-Step Latent-Free Image Generation"
category: diffusion-flow-matching
modalities:
  - vision
era: 2026
summary: "Achieves 1-NFE latent-free pixel-space image generation by decoupling network output space (low-dimensional clean image manifold via x-prediction) from loss space (MeanFlow average velocity via a manifold-to-velocity bridge), hitting 2.22 FID at 256x256 and 2.48 FID at 512x512 on ImageNet."
optimizes:
  - downstream-inference
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Pixel MeanFlow
  - pMF
  - One-Step Pixel Generation
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires:
    - meanflow-one-step-generation
    - pixel-space-diffusion-transformers-jit-pixnerd
  synergizes_with:
    - dit-and-mmdit-adaln-zero
    - rectified-flow-and-logit-normal-sampling
  conflicts_with: []
  evolved_from:
    - meanflow-one-step-generation
    - pixel-space-diffusion-transformers-jit-pixnerd
observations:
  - source_label: "One-step Latent-free Image Generation with Pixel Mean Flows (Lu et al., 2026)"
    date: "2026-01"
    scale:
      params_total: "Pixel-space DiT/ViT trained on ImageNet-256 and ImageNet-512 (1-NFE)"
    outcome: positive
    metric: "one_step_pixel_space_fid"
    delta: "ImageNet 256x256 FID 2.22 and 512x512 FID 2.48 with 1-NFE sampling directly in raw pixel space without a pretrained VAE"
    notes: "First strong demonstration combining both latent-free pixel generation and single-step MeanFlow sampling simultaneously."
    source_url: "https://arxiv.org/abs/2601.22158"
    locator: "Abstract, Sections 2-5"
assumptions:
  relies_on:
    - "Clean natural images lie on a low-dimensional manifold, making x-prediction tractable for large-patch ViTs whereas direct average-velocity regression in full ambient pixel space fails"
    - "Forward-mode autodiff (JVP) support through the backbone for the MeanFlow identity"
  why_it_stalled: "Prior to pMF, single-step MeanFlow required pretrained latent spaces while latent-free pixel DiTs (JiT/PixNerd) still required multi-step ODE integration."
sources:
  - title: "One-step Latent-free Image Generation with Pixel Mean Flows"
    url: "https://arxiv.org/abs/2601.22158"
    kind: paper
---

## Mechanism

Two 2025 lines of work attacked diffusion bottlenecks independently: `meanflow-one-step-generation` collapsed multi-step ODE sampling into 1-NFE average velocity regression inside a latent space, while `pixel-space-diffusion-transformers-jit-pixnerd` (`JiT`) eliminated VAEs by showing large-patch pixel ViTs must predict clean data `x` rather than full-rank ambient noise or velocity.

**Pixel MeanFlow (`pMF`)** unifies both by **explicitly decoupling the network output space from the loss space**:

1. **Output space (`x`-prediction):** The network predicts a clean pixel image `x_pred` residing on the low-dimensional natural-image manifold.
2. **Manifold-to-average-velocity transform:** A simple algebraic bridge converts `x_pred` (along with noisy state `z_t` and interval endpoints `(r, t)`) into the corresponding average velocity field `u(z_t, r, t)`.
3. **Loss space (MeanFlow):** Standard stop-gradient MeanFlow regression is computed in velocity space using forward-mode JVP, preserving 1-NFE generation without training or maintaining a separate VAE.

## Minimal Clean-Room Pseudocode

```python
import torch

def pmf_x_to_avg_velocity(
    x_pred: torch.Tensor,
    z_t: torch.Tensor,
    t: torch.Tensor,
    t_clip: float = 0.05,
) -> torch.Tensor:
    """Bridge pMF's manifold output x_pred = x_theta(z_t, r, t) to average velocity u(z_t, r, t).

    Convention (t=0 clean, t=1 noise): x(z_t, r, t) = z_t - t * u(z_t, r, t) for all r in [0, t],
    where interval endpoint r enters via network conditioning on x_pred.
    """
    denom = t.view(-1, *([1] * (z_t.ndim - 1))).float().clamp_min(t_clip)
    return (z_t.float() - x_pred.float()) / denom
```

## Hyperparameter Knobs & Safe Defaults

- **Separate `output` vs `loss` space:** Never switch the raw network head back to predicting pixel-space average velocity `u` directly when `patch_dim >= d_model`; always output `x_pred` and transform analytically inside the loss.
- **Interval denominator guard (`t_clip`):** Clamp the bridge denominator away from zero in `float32` to prevent exploding velocity gradients near the clean endpoint.
- **JVP kernel compatibility:** Use PyTorch math SDPA or a JVP-capable kernel for forward-mode differentiation through attention blocks (exact same constraint as `meanflow-one-step-generation`).

## 100-Step Smoke Test

- **Exact bridge identity check:** Set `x_pred = x_0`, `r = 0`, `z_t = (1 - t) * x_0 + t * eps`, and assert `pmf_x_to_avg_velocity(x_0, z_t, t)` equals `eps - x_0` to numerical tolerance (`< 1e-5` in `float32`).
- **1-NFE pixel overfit test:** Confirm a tiny batch overfits cleanly in `1` sampling step with finite JVP tangents and no patch-boundary checkerboard seams.

## Tradeoffs, Failure Modes & Scale Behavior

- **Training overhead:** Computing `torch.func.jvp` adds compute/memory overhead and restricts stock fused FlashAttention backward kernels that lack JVP support.
- **Ultra-high-resolution scaling:** Validated on ImageNet `256×256` and `512×512`; scaling 1-NFE latent-free pixel generation to `2K–4K` images or long video remains untested at frontier scale.
