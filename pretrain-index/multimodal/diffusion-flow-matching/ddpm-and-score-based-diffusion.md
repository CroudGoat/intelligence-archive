---
id: ddpm-and-score-based-diffusion
name: Denoising Diffusion Probabilistic Models (DDPM) & Score-Based SDEs
category: diffusion-flow-matching
modalities:
  - vision
  - video
  - audio
  - bio-scientific
  - robotics-action
era: 2020
summary: "Foundational continuous-generation objective that progressively corrupts data with Gaussian noise along a schedule and trains a denoiser via simplified epsilon/v-prediction MSE (equivalent to multi-scale denoising score matching), superseding unstable GAN training."
optimizes:
  - stability
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - DDPM
  - Score-Based Diffusion
  - Score-Based SDEs
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - checkpoint-averaging-wsm
    - classifier-free-guidance-and-conditioning-dropout
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Denoising Diffusion Probabilistic Models (Ho et al., NeurIPS 2020)"
    date: "2020-06"
    scale:
      params_total: "35M-114M U-Net (CIFAR-10 / LSUN / CelebA)"
      precision: "fp32/fp16"
    outcome: positive
    metric: "fid_and_training_stability"
    delta: "Matched state-of-the-art GANs (FID 3.17 on CIFAR-10) using a simple unweighted noise-prediction MSE loss without adversarial mode collapse"
    notes: "Showed predicting added noise epsilon rather than clean image x_0 (and dropping exact ELBO weights) dramatically improved perceptual quality."
    source_url: "https://arxiv.org/abs/2006.11239"
    locator: "Section 3-4, Table 1-2"
  - source_label: "Score-Based Generative Modeling through SDEs (Song et al., ICLR 2021 Best Paper)"
    date: "2020-11"
    scale:
      params_total: "NCSN++ / DDPM++ continuous-time SDEs"
      precision: "fp32"
    outcome: positive
    metric: "likelihood_and_ode_sampling"
    delta: "Unified DDPM and score matching into continuous-time forward/reverse SDEs and deterministic Probability Flow ODEs, unlocking fast ODE samplers and direct theoretical bridge to Flow Matching"
    notes: "The zero-terminal-SNR brightness leak bug in early discrete schedules was later exposed and fixed by Lin et al. (arXiv:2305.08891) via v-prediction + zero-terminal-SNR rescaling so models can generate pure black/white images."
    source_url: "https://arxiv.org/abs/2011.13456"
    locator: "Section 3-4"
sources:
  - title: "Denoising Diffusion Probabilistic Models"
    url: "https://arxiv.org/abs/2006.11239"
    kind: paper
  - title: "Score-Based Generative Modeling through Stochastic Differential Equations"
    url: "https://arxiv.org/abs/2011.13456"
    kind: paper
  - title: "Common Diffusion Noise Schedules and Sample Steps are Flawed"
    url: "https://arxiv.org/abs/2305.08891"
    kind: paper
---

## Mechanism

Forward diffusion adds Gaussian noise `x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps` (`eps ~ N(0, I)`). Rather than optimizing unstable min-max GAN discriminators, DDPM trains a neural network `f_θ(x_t, t)` with simple MSE to predict either:
- **Noise (`eps`-prediction):** `||f_θ(x_t, t) - eps||^2` (original DDPM; struggles at SNR = 0 where `x_T` has zero signal).
- **Velocity (`v`-prediction, Salimans & Ho 2022):** `v = sqrt(alpha_bar_t) * eps - sqrt(1 - alpha_bar_t) * x_0` (remains smoothly well-conditioned across all SNRs, including **Zero Terminal SNR** schedules!).

In 2024–2026 frontier models, curved variance-preserving DDPM schedules are largely superseded by straight-path `rectified-flow-and-logit-normal-sampling`.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def ddpm_v_prediction_loss(model, x0: torch.Tensor, alpha_bar: torch.Tensor, t: torch.Tensor, cond=None):
    # alpha_bar: [T] schedule (enforce alpha_bar[-1] == 0 for zero terminal SNR!)
    eps = torch.randn_like(x0)
    a = alpha_bar[t].view(-1, *([1] * (x0.ndim - 1)))
    xt = a.sqrt() * x0 + (1.0 - a).sqrt() * eps
    v_target = a.sqrt() * eps - (1.0 - a).sqrt() * x0
    return F.mse_loss(model(xt, t, cond).float(), v_target.float())
```

## Hyperparameter Knobs & Safe Defaults

- **EMA weights are NON-NEGOTIABLE for diffusion:** Always maintain an exponential moving average (`decay = 0.999–0.9999`) of denoiser weights; raw non-EMA diffusion checkpoints look visibly noisy and score far worse on FID!
- **Zero-Terminal-SNR trap:** Standard DDPM linear/cosine schedules leave `SNR(T) > 0` at the final step, leaking mean brightness into `x_T` during training so pure Gaussian `N(0, I)` sampling at inference can **never** generate dark night scenes or pure white backgrounds! Always enforce `SNR(T) = 0` or use `rectified-flow-and-logit-normal-sampling`.

## 100-Step Smoke Test

- Verify step-0 MSE on `eps` or `v` sits right near `1.0` (unit variance targets!), confirm EMA shadow weights are updating smoothly, and check sample brightness histogram at `t = T` covers the full `[0, 1]` luminance range.

## Tradeoffs, Failure Modes & Scale Behavior

- Direct pixel-space DDPM wastes huge compute modeling imperceptible high-frequency sensor noise; at high resolutions (`>= 512px` or video), pair with `latent-diffusion-and-vae-kl-bottleneck` and upgrade the transport path to `rectified-flow-and-logit-normal-sampling`.
