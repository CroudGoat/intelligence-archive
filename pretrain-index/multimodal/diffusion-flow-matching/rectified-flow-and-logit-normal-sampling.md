---
id: rectified-flow-and-logit-normal-sampling
name: Rectified Flow Matching, Logit-Normal Timestep Sampling & Resolution Shift
category: diffusion-flow-matching
modalities:
  - vision
  - video
  - audio
  - robotics-action
  - multimodal
era: 2022
summary: "Replaces curved diffusion noise schedules with linear straight-line interpolation x_t = (1-t)x_0 + t*eps trained via velocity regression (v = eps - x_0), paired with SD3's logit-normal mid-timestep focus and resolution-dependent timestep shifting for fast, high-res convergence."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Rectified Flow
  - Flow Matching
  - Logit-Normal Timestep Sampling
  - SD3 Resolution Shift
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - dit-and-mmdit-adaln-zero
    - latent-diffusion-and-vae-kl-bottleneck
    - repa-representation-alignment-diffusion
    - progressive-resolution-fps-video-curriculum
  conflicts_with:
    - min-snr-gamma-loss-weighting
    - zero-terminal-snr-and-v-prediction
  evolved_from:
    - ddpm-and-score-based-diffusion
observations:
  - source_label: "Flow Matching (Lipman et al., ICLR 2023) & Rectified Flow (Liu et al., ICLR 2023)"
    date: "2022-10"
    scale:
      params_total: "ImageNet / CIFAR generative benchmarks"
      precision: "fp32/bf16"
    outcome: positive
    metric: "sampling_steps_and_fid"
    delta: "Linear optimal-transport interpolation paths are straighter than variance-preserving diffusion paths, yielding faster convergence, exact zero-terminal SNR at t=1, and far fewer ODE sampling steps (20-30 vs 50-250)"
    notes: "Became the universal 2024-2026 continuous generative objective across SD3, Flux, Wan, HunyuanVideo, Movie Gen, and pi0 robotics!"
    source_url: "https://arxiv.org/abs/2210.02747"
    locator: "Section 3-5, Table 1-2"
  - source_label: "Scaling Rectified Flow Transformers / SD3 (Esser et al., ICML 2024)"
    date: "2024-03"
    scale:
      params_total: "600M -> 8B MMDiT (256px -> 1024px)"
      precision: "bf16"
    outcome: positive
    metric: "human_preference_and_highres_snr"
    delta: "Replacing uniform t ~ U(0,1) with Logit-Normal sampling (mean=0, std=1) concentrated compute on difficult intermediate noise levels and outperformed 61 diffusion/flow formulations; adding resolution-dependent shift s=sqrt(m/n) (e.g. s=3.0 at 1024px) prevented high-resolution noise under-corruption"
    notes: "Critical high-res insight: doubling image height & width quadruples redundant pixels, so the same noise level t carries 2x higher effective SNR at 1024px vs 512px unless shifted!"
    source_url: "https://arxiv.org/abs/2403.03206"
    locator: "Section 3.1, Section 5.1, Table 2-3"
sources:
  - title: "Flow Matching for Generative Modeling"
    url: "https://arxiv.org/abs/2210.02747"
    kind: paper
  - title: "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"
    url: "https://arxiv.org/abs/2209.03003"
    kind: paper
  - title: "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis"
    url: "https://arxiv.org/abs/2403.03206"
    kind: paper
---

## Mechanism

Rectified Flow connects clean data `x_0` and Gaussian noise `eps ~ N(0, I)` along a straight line `x_t = (1 - t) * x_0 + t * eps` (`t ∈ [0, 1]`), with exact constant velocity target `v = eps - x_0` and simple MSE loss `||v_θ(x_t, t) - (eps - x_0)||^2`. (Note: exact `x_1 = eps` guarantees **Zero Terminal SNR** by construction!)

Two SD3/Flux training details make an enormous empirical difference:
1. **Logit-Normal Timestep Sampling (`t = sigmoid(u), u ~ N(m, s^2)`):** Uniform `t ~ U(0, 1)` wastes compute at `t ≈ 0` (trivial tiny denoising) and `t ≈ 1` (pure noise average). Sampling `u ~ N(0, 1)` focuses training gradients on the hardest perceptual middle regime (`t ∈ [0.2, 0.8]`).
2. **Resolution-Dependent Timestep Shift (`t_shifted = s * t / (1 + (s - 1) * t)`):** Higher-resolution images and multi-frame videos have vastly more spatial/temporal pixel redundancy, so `t = 0.5` at `1024px` or `720p` video looks nearly clean! Shifting `t` upward with `s = sqrt(pixels_new / pixels_base)` (e.g., `s = 3.0` for 1024px images; `s = 5.0–12.0` for HD video in Wan/HunyuanVideo!) keeps effective SNR constant across scales!

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def rectified_flow_loss(model, x0: torch.Tensor, cond, shift: float = 3.0, logit_mean: float = 0.0, logit_std: float = 1.0):
    B = x0.size(0)
    # 1. Logit-normal timestep sampling + SD3/Flux resolution shift
    u = torch.randn(B, device=x0.device) * logit_std + logit_mean
    t = torch.sigmoid(u)
    t = (shift * t) / (1.0 + (shift - 1.0) * t)
    # 2. Straight-line interpolation & velocity regression (compute loss in FP32)
    eps = torch.randn_like(x0)
    t_view = t.view(B, *([1] * (x0.ndim - 1)))
    xt = (1.0 - t_view) * x0 + t_view * eps
    v_target = eps - x0
    v_pred = model(xt, t, cond)
    return F.mse_loss(v_pred.float(), v_target.float())
```

## Hyperparameter Knobs & Safe Defaults

- **Shift `s`:** `s = 1.0` for `256px` images, `s = 3.0` for `1024px` images (SD3/Flux), `s = 5.0–12.0` for `480p–1080p` multi-second video (`progressive-resolution-fps-video-curriculum`).
- **Sign convention consistency (notorious bug!):** Canonical SD3/Flux and SiT (`arXiv:2401.08740`) define `t = 0` as clean (`x_t = (1-t)x_0 + t*eps`, `v = eps - x_0`), whereas JiT (and certain SiT/REPA forks) define `t = 1` as clean (`x_t = t*x_0 + (1-t)*eps`, `v = x_0 - eps`). Never mix conventions between training loss and ODE sampler!

## 100-Step Smoke Test

- Verify your ODE integrator (`x <- x - dt * v_target` with exact oracle `v_target = eps - x_0`) reconstructs `x_0` from `eps` to `< 1e-6` in **1 single Euler step**, and confirm training loss decreases smoothly across stratified `t` buckets (`0.1, 0.3, 0.5, 0.7, 0.9`).

## Tradeoffs, Failure Modes & Scale Behavior

- **Un-shifted high-res failure:** Skipping the timestep shift `s` when scaling from `256px` to `1024px` or video causes models to learn crisp textures while producing broken global composition (objects with extra limbs or incoherent layouts) because global structure forms at high `t`!
