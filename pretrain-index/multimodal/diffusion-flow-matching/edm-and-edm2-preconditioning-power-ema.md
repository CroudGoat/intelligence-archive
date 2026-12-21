---
id: edm-and-edm2-preconditioning-power-ema
name: "EDM & EDM2 (Karras Preconditioning, Magnitude-Preserving Networks & Post-Hoc Power-EMA)"
category: diffusion-flow-matching
modalities:
  - vision
  - video
  - audio
era: 2022
summary: "Derives exact noise-level-dependent input/output/skip preconditioning scalars (c_in, c_out, c_skip, c_noise) and log-normal sigma sampling so inputs, targets, and loss weights stay unit-variance across all noise scales—extended in EDM2 with bias-free Magnitude-Preserving layers, uncertainty loss weighting, and post-hoc Power-EMA checkpoint synthesis."
optimizes:
  - stability
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - EDM
  - EDM2
  - Karras Preconditioning
  - Magnitude-Preserving Layers
  - MP-Conv
  - Post-Hoc Power-EMA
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
  - grad-norm-explosion
  - hp-transfer-failure
edges:
  requires:
    - ddpm-and-score-based-diffusion
  synergizes_with:
    - power-function-and-post-hoc-ema
    - autoguidance-and-diffusion-guidance-intervals
    - consistency-models-and-scm-trigflow
  conflicts_with: []
  evolved_from:
    - ddpm-and-score-based-diffusion
observations:
  - source_label: "EDM (Karras et al., NVIDIA, NeurIPS 2022)"
    date: "2022-06"
    scale:
      params_total: "CIFAR-10 / ImageNet-64 / FFHQ / AFHQv2"
    outcome: positive
    metric: "fid_and_nfe_efficiency"
    delta: "Decoupled diffusion design space (noise schedule, network preconditioning, loss weighting, and Heun 2nd-order ODE sampler), setting strong SOTA FID at far fewer NFE (18-35) while stabilizing training across four orders of magnitude of sigma"
    notes: "The exact (c_skip, c_out, c_in, c_noise) preconditioning equations became the default parameterization for EDM, Consistency Models, sCM, and many academic/industrial diffusion stacks."
    source_url: "https://arxiv.org/abs/2206.00364"
    locator: "Section 3-5, Table 1-4"
  - source_label: "EDM2 (Karras et al., NVIDIA, CVPR 2024)"
    date: "2023-12"
    scale:
      params_total: "ImageNet-512 latent diffusion (XS -> XXL, up to ~1.5B)"
    outcome: positive
    metric: "imagenet_512_fid_and_training_dynamics"
    delta: "Replacing GroupNorm/weight-decay entanglement with bias-free Magnitude-Preserving blocks (cosine weight norm, MP-SiLU, MP-Sum, MP-Concat), adaptive uncertainty loss weighting, and Post-Hoc Power-EMA profiles dropped ImageNet-512 FID dramatically (reaching ~1.81 FID at XXL without guidance and further improving with AutoGuidance)"
    notes: "Post-Hoc Power-EMA allows choosing optimal EMA smoothing width *after* training completes by linearly recombining ~10-50 saved power-EMA snapshots."
    source_url: "https://arxiv.org/abs/2312.02696"
    locator: "Section 2-5, Table 1-5, Figure 2-6"
assumptions:
  relies_on:
    - "Known data standard deviation sigma_data (typically 0.5 for [-1, 1]-scaled pixels; EDM2 also rescales SD-VAE latents to sigma_data = 0.5, whereas unscaled unit-std latents use 1.0)."
    - "Variance-exploding continuous noise sigma sampled from a log-normal distribution concentrated around medium noise levels."
    - "Forced weight normalization after each optimizer step when using EDM2 Magnitude-Preserving layers (replacing explicit weight decay)."
  why_it_stalled: "Many large-scale 2024-2026 T2I/video foundation models shifted to Rectified Flow + AdaLN-Zero MMDiT for simpler straight-line trajectories; however, EDM2's Post-Hoc Power-EMA, adaptive loss weighting, and magnitude preservation remain directly transferable to flow-matching Transformers."
sources:
  - title: "Elucidating the Design Space of Diffusion-Based Generative Models (EDM)"
    url: "https://arxiv.org/abs/2206.00364"
    kind: paper
  - title: "Analyzing and Improving the Training Dynamics of Diffusion Models (EDM2)"
    url: "https://arxiv.org/abs/2312.02696"
    kind: paper
---

## Problem & Motivation

Raw neural networks hate spanning four orders of magnitude of input noise (`sigma ∈ [0.002, 80]`):
- At tiny noise (`sigma << sigma_data`), predicting raw noise `eps` loses signal precision, whereas predicting `x_0` directly is trivial (identity).
- At massive noise (`sigma >> sigma_data`), predicting `x_0` explodes error norms, and raw noisy inputs have `~80×` the variance of clean inputs.
- Meanwhile, classic diffusion U-Nets rely on GroupNorm + weight decay + ad-hoc EMA decay (`0.9999`), causing uncontrolled activation magnitudes and forcing practitioners to *guess* EMA decay before launching a multi-week run.

**EDM** derives closed-form scaling scalars from first principles so the neural network `F_θ` *always* sees unit-variance inputs and *always* predicts unit-variance targets across every noise scale. **EDM2** cleans up the optimization dynamics completely using **Magnitude-Preserving layers**, **adaptive uncertainty loss weighting**, and **Post-Hoc Power-EMA**.

## Mechanism & Clean-Room Architecture

### 1. EDM Preconditioning (Variance-Exploding Formulation)
Given noisy sample `x = y + sigma * n` (where `std(y) = sigma_data`):

$$
D_\theta(x; \sigma) = c_\text{skip}(\sigma)\, x + c_\text{out}(\sigma)\, F_\theta\!\big(c_\text{in}(\sigma)\, x;\; c_\text{noise}(\sigma)\big)
$$

with:
- $c_\text{skip}(\sigma) = \frac{\sigma_\text{data}^2}{\sigma^2 + \sigma_\text{data}^2}$
- $c_\text{out}(\sigma) = \frac{\sigma \cdot \sigma_\text{data}}{\sqrt{\sigma^2 + \sigma_\text{data}^2}}$
- $c_\text{in}(\sigma) = \frac{1}{\sqrt{\sigma^2 + \sigma_\text{data}^2}}$
- $c_\text{noise}(\sigma) = \frac{1}{4}\ln(\sigma)$
- Weighting $\lambda(\sigma) = \frac{\sigma^2 + \sigma_\text{data}^2}{(\sigma \cdot \sigma_\text{data})^2}$ (so the effective network-space target variance equals `1.0` everywhere!).

### 2. EDM2 Key Upgrades
- **Magnitude-Preserving Primitives:** Strip *all* bias terms, use `MP-SiLU = SiLU(x) / 0.596`, normalize weights per output neuron to exact unit L2 norm (**forced weight normalization**, zero explicit weight decay!), and combine residual branches via `MP-Sum(a, b, t) = ((1-t)a + t*b) / sqrt((1-t)^2 + t^2)`.
- **Uncertainty-Based Adaptive Loss Weighting:** Attach a tiny scalar MLP `u(c_noise)` predicting log-variance per noise level and optimize `exp(-u) * loss + u` (weighted by `lambda(sigma)`), automatically balancing task difficulty across noise scales without manual tuning!
- **Post-Hoc Power-EMA:** Instead of fixed exponential decay `beta`, track 2–3 scale-invariant **power-function EMA** profiles `(t + 1)^(-gamma)` parameterized by relative width `sigma_rel ∈ {0.05, 0.10}`—letting you synthesize *any* arbitrary EMA decay curve *after* training ends via least-squares combination of saved checkpoints!

```python
import math
import torch
import torch.nn as nn

def edm_precond_loss(net: nn.Module, y: torch.Tensor, labels=None,
                     sigma_data: float = 0.5, P_mean: float = -1.2, P_std: float = 1.2,
                     uncertainty_head: nn.Module | None = None) -> torch.Tensor:
    B = y.size(0)
    # Log-normal noise sampling
    rnd = torch.randn(B, device=y.device, dtype=torch.float32)
    sigma = (rnd * P_std + P_mean).exp()
    s = sigma.view(B, *([1] * (y.ndim - 1)))
    eps = torch.randn_like(y, dtype=torch.float32)
    x = y.float() + s * eps

    # Exact unit-variance preconditioning scalars
    sd2 = sigma_data ** 2
    c_skip = sd2 / (s ** 2 + sd2)
    c_out = s * sigma_data / (s ** 2 + sd2).sqrt()
    c_in = 1.0 / (s ** 2 + sd2).sqrt()
    c_noise = 0.25 * sigma.log()

    F_x = net((c_in * x).to(y.dtype), c_noise.to(y.dtype), labels).float()
    D_x = c_skip * x + c_out * F_x
    weight = (s ** 2 + sd2) / ((s * sigma_data) ** 2)
    per_sample = (weight * (D_x - y.float()).pow(2)).mean(dim=tuple(range(1, y.ndim)))

    if uncertainty_head is not None:
        # EDM2 adaptive noise-level loss weighting: exp(-u) * loss + u
        log_var = uncertainty_head(c_noise.unsqueeze(-1)).squeeze(-1).float()
        per_sample = per_sample * (-log_var).exp() + log_var
    return per_sample.mean()

def mp_sum(a: torch.Tensor, b: torch.Tensor, t: float = 0.5) -> torch.Tensor:
    """EDM2 magnitude-preserving weighted sum assuming unit-variance inputs."""
    return ((1.0 - t) * a + t * b) / math.sqrt((1.0 - t) ** 2 + t ** 2)

@torch.no_grad()
def force_weight_norm_(weight: torch.Tensor, eps: float = 1e-4):
    """EDM2 forced unit-norm weight projection per output channel (replaces weight decay)."""
    w = weight.float().flatten(1)
    norm = w.norm(dim=1, keepdim=True).clamp_min(eps)
    weight.copy_((w / norm).view_as(weight).to(weight.dtype))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Wrong `sigma_data` silently wrecks unit variance:** `sigma_data = 0.5` is for `[-1, 1]` raw RGB images; EDM2 (`2312.02696`) also scales SD-VAE latents to `sigma_data = 0.5`. For unscaled standardized latents (`std ≈ 1.0`), set `sigma_data = 1.0` (or the exact empirical dataset std!).
- **Mixing `weight_decay > 0` with EDM2 forced weight norm:** Forced weight normalization already cancels radial weight growth; adding nonzero AdamW weight decay adds useless fighting drift and breaks LR invariance. Set `weight_decay = 0.0`!
- **Forgetting `c_noise` scaling / FP32 precision:** Computing `c_skip/c_out/c_in` and `weight` in BF16 overflows at `sigma = 80` (`6400`) and underflows at `sigma = 0.002` (`4e-6`). Always compute preconditioning math and MSE loss in **FP32**.
- **EDM2 LR schedule uses inverse sqrt (`1/sqrt(max(t/t_ref, 1))`) + Post-Hoc Power-EMA:** Using standard fixed cosine decay tied to a guessed horizon prevents flexibly extending runs and combining checkpoints post-hoc.
- **Uncertainty head collapse check:** The EDM2 log-variance `u(c_noise)` head only balances *relative* noise scales; monitor `u(c_noise)` across `sigma`—it should stay smooth and finite (no `±inf` divergence!).
- **Sampler mismatch (`rho = 7` schedule):** EDM's Heun 2nd-order deterministic sampler relies on its exact polynomial noise grid (`sigma_min=0.002`, `sigma_max=80`, `rho=7`). Plugging linear `t` spacing into an EDM model wastes steps at useless noise extremes.

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| `sigma_data` | `0.5` (RGB `[-1, 1]` / EDM2-scaled latents) / `1.0` (unit-std latents) | Must match true empirical data std across channels |
| Log-normal `(P_mean, P_std)` | `(-1.2, 1.2)` (EDM pixel) / `(-0.4, 1.0)` (EDM2 latent) | Adjust `P_mean` upward for higher resolution / higher latent std |
| `MP-SiLU` scale | `SiLU(x) / 0.596` | Preserves unit variance assuming standard normal inputs |
| Weight decay (EDM2) | `0.0` (replaced by forced unit weight norm) | Prevents radial magnitude drift without hyperparameter entanglement |
| Post-Hoc Power-EMA | Track `sigma_rel = 0.05` and `0.10` | Combine saved snapshots post-training to sweep optimal EMA decay for free |

## 100-Step Smoke Test

- **Unit-variance probe across noise extremes:** Sample synthetic unit-std inputs `y` and evaluate `c_in * x`, network target `(y - c_skip * x) / c_out`, and `F_x` at `sigma ∈ [0.002, 0.5, 5.0, 80.0]`. Assert both `std(c_in * x)` and `std(target)` stay in **`[0.95, 1.05]`** at *every single sigma*!
- **EDM2 activation-magnitude stability:** Track per-layer activation RMS across all blocks from step 1 to step 100; with forced weight norm + `MP-Sum` + `MP-SiLU`, RMS should stay tightly bounded around `~1.0` (no exponential depth blowup).
- **Exact skip boundary:** At `sigma -> 0`, verify `D_x(x, sigma)` approaches pure identity `x` regardless of random network weights.

## When NOT to Use

- **When using a standard Rectified Flow / SD3 / Flux codebase:** Linear flow matching `x_t = (1-t)x_0 + t*eps` already provides bounded unit-variance inputs, exact zero terminal SNR, and simple constant velocity targets (`rectified-flow-and-logit-normal-sampling`). (You can still borrow EDM2's **Post-Hoc Power-EMA** separately via `power-function-and-post-hoc-ema`!)
- **Direct pixel-space large-patch ViT (`JiT`):** In high-dimensional pixel-space Transformers, plain `x`-prediction (`pixel-space-diffusion-transformers-jit-pixnerd`) can be far simpler than tuning VE `sigma` ranges.
- **Tiny `bias`-required pretrained backbones:** Converting a pretrained DiT/SDXL checkpoint to bias-free Magnitude-Preserving layers requires retraining from scratch.
