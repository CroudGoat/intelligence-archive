---
id: min-snr-gamma-loss-weighting
name: "Min-SNR-gamma Timestep Loss Weighting"
category: diffusion-flow-matching
modalities:
  - vision
  - video
  - audio
era: 2023
summary: "Treats multi-timestep diffusion training as multi-task optimization with conflicting gradients across noise levels, weighting each timestep MSE by min(SNR(t), gamma) (or min(SNR(t), gamma) / (SNR(t) + 1) for v-prediction) to prevent near-clean high-SNR steps from starving hard structural noise levels—accelerating convergence ~3.4x at zero compute cost."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Min-SNR
  - Min-SNR-gamma
  - SNR Loss Weighting
  - Diffusers SNR Gamma
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - downstream-inference
blast_radius: config-only
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires:
    - ddpm-and-score-based-diffusion
  synergizes_with:
    - zero-terminal-snr-and-v-prediction
    - latent-diffusion-and-vae-kl-bottleneck
  conflicts_with:
    - rectified-flow-and-logit-normal-sampling
  evolved_from:
    - ddpm-and-score-based-diffusion
observations:
  - source_label: "Min-SNR-gamma (Hang et al., ICCV 2023)"
    date: "2023-03"
    scale:
      params_total: "ADM / DiT / U-Net on ImageNet-256 (eps, x0, v predictions)"
    outcome: positive
    metric: "convergence_iterations_and_imagenet_256_fid"
    delta: "Clamping timestep loss weights via min(SNR(t), gamma=5.0) achieved ~3.4x faster convergence than standard uniform-weighted diffusion training and lowered final ImageNet-256 FID across both ADM and DiT backbones at zero runtime overhead"
    notes: "Widely adopted in HuggingFace Diffusers (`snr_gamma=5.0`) and community SD/SDXL fine-tuning recipes."
    source_url: "https://arxiv.org/abs/2303.09556"
    locator: "Section 3-4, Table 1-5"
assumptions:
  relies_on:
    - "A variance-preserving (VP / DDPM / cosine) diffusion objective where SNR(t) = alpha_bar_t / (1 - alpha_bar_t) varies over orders of magnitude."
    - "Exact matching between the weighting formula and the prediction parameterization (x0, eps, or v)."
  why_it_stalled: "Largely superseded in 2024-2026 Rectified Flow models (SD3, Flux, Wan) by Logit-Normal timestep *sampling* (re-weighting the sampling distribution instead of multiplying loss gradients directly), though Min-SNR-gamma remains standard for VP/DDPM/SDXL training and fine-tuning."
sources:
  - title: "Efficient Diffusion Training via Min-SNR Weighting Strategy (Min-SNR-gamma)"
    url: "https://arxiv.org/abs/2303.09556"
    kind: paper
---

## Problem & Motivation

Standard DDPM trains one neural network to denoise every timestep `t ∈ [1, T]` simultaneously—making it a **multi-task learning problem**. Unweighted MSE on `eps`-prediction actually places *enormous implicit emphasis* on **low-noise / high-SNR timesteps** (`t ≈ 0`), where tiny imperceptible perturbations dominate gradient norms while hard high-noise structural steps (`t` large) struggle to converge. Worse, gradients across distant noise levels actively **conflict** (negative cosine similarity).

**Min-SNR-γ** fixes the Pareto balance across noise scales in **3 lines of code** with zero extra FLOPs: clamp the effective `x_0`-space loss weight at `gamma = 5.0` so no easy near-clean timestep ever overwhelms optimization.

## Mechanism & Clean-Room Architecture

First express every parameterization in the **common `x_0`-reconstruction basis** (since predicting `eps` scales `x_0` error by `SNR(t) = alpha_bar_t / (1 - alpha_bar_t)`, and predicting `v` scales `x_0` error by `SNR(t) + 1`):
- **`x_0`-prediction:** `w_x0(t) = min(SNR(t), γ)`
- **`eps`-prediction (standard DDPM / SD1.5 / SDXL):** `w_eps(t) = min(SNR(t), γ) / SNR(t)` (caps high-noise weight at `1.0`, gently downweights easy high-SNR steps where `SNR > γ`!)
- **`v`-prediction (SD 2.1 / Zero-SNR):** `w_v(t) = min(SNR(t), γ) / (SNR(t) + 1)`

Notice an important implementation subtlety (**Zero-SNR edge case**): for `v`-prediction, dividing by `(SNR + 1)` **never divides by zero** even when `SNR(T) = 0`! For `eps`-prediction, clamp `SNR` away from `0` (or compute `min(1, γ / SNR)` directly) to avoid `0/0 = NaN`!

```python
import torch

def compute_min_snr_weights(
    alpha_bar_t: torch.Tensor,
    prediction_type: str = "epsilon",
    gamma: float = 5.0,
) -> torch.Tensor:
    """Computes per-sample Min-SNR-gamma loss weights in FP32 (Hang et al. 2023)."""
    ab = alpha_bar_t.float()
    snr = ab / (1.0 - ab).clamp_min(1e-8)
    min_snr = torch.minimum(snr, torch.full_like(snr, gamma))

    if prediction_type == "sample":        # x0-prediction
        return min_snr
    if prediction_type == "epsilon":       # eps-prediction: equivalent to min(1.0, gamma / snr)
        return min_snr / snr.clamp_min(1e-8)
    if prediction_type == "v_prediction":  # v-prediction: safe even at exact SNR == 0!
        return min_snr / (snr + 1.0)
    raise ValueError(f"Unknown prediction_type: {prediction_type}")

def weighted_diffusion_mse(pred: torch.Tensor, target: torch.Tensor, alpha_bar_t: torch.Tensor,
                           prediction_type: str = "epsilon", gamma: float = 5.0) -> torch.Tensor:
    per_sample_mse = (pred.float() - target.float()).pow(2).mean(dim=tuple(range(1, pred.ndim)))
    w = compute_min_snr_weights(alpha_bar_t, prediction_type=prediction_type, gamma=gamma)
    return (per_sample_mse * w).mean()
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Wrong parameterization formula bug (most common Diffusers mistake!):** Copying `min(SNR, γ) / SNR` (`eps` formula) into a **`v`-prediction** run zeroes out weights near `SNR = 0` or explodes as `γ / SNR -> ∞` at Zero-Terminal-SNR! Always switch to `min(SNR, γ) / (SNR + 1)` for `v`-prediction!
- **Wait—notice the scaling difference vs. `v`-prediction with Zero-SNR:** At `SNR = 0`, `min(SNR, γ) / (SNR + 1) = 0`, which *drops* the very endpoint `t = T` gradient! Many Zero-SNR fine-tunes clamp `min(SNR, γ)` or use **`v_prediction` with `snr_gamma = 5.0` modified as `min(SNR, γ) / (SNR + 1)` while keeping `SNR > 0` or adding `+1` shift**—double-check whether your `t = T` loss weight accidentally collapses to `0.0`!
- **`γ` too small starves crisp fine textures:** Setting `γ = 1.0` over-focuses on coarse noisy shapes, slowing convergence of sharp skin/text details; `γ = 5.0` is the well-validated sweet spot across ImageNet and SD/SDXL.
- **Combining naively with importance / logit-normal sampling:** Min-SNR assumes *uniform* `t ~ U(0, T)`. If you *also* switch sampling to logit-normal (already downweighting high-SNR extremes!), applying Min-SNR double-penalizes the tails and biases the objective.
- **Batch reduction order:** Compute per-sample spatial mean MSE **first**, multiply by `w[b]`, then average over batch `B`—broadcasting `w` *after* averaging across batch silently removes the entire effect!

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| `gamma` (`γ`) | `5.0` | Sweet spot for ImageNet / SD / SDXL (`1.0` blurs details; `20+` approaches unweighted) |
| `prediction_type` | Exact match (`epsilon`, `v_prediction`, or `sample`) | Mixing formulas silently causes `NaN` or wrong gradient balance |
| Precision | `fp32` | Computing `alpha_bar / (1 - alpha_bar)` in BF16 overflows/NaNs near `t = 0` and `t = T` |
| Sampling distribution | Uniform `t ~ U(0, T)` | Do NOT stack blindly with non-uniform logit-normal sampling |

## 100-Step Smoke Test

- **Weight profile plot:** Print `compute_min_snr_weights` at `t ∈ {0, 0.1T, 0.25T, 0.5T, 0.75T, 0.9T, T-1}` for your exact `alpha_bar` schedule:
  - For `eps`-prediction: verify `w(t) <= 1.0` everywhere, smoothly dropping below `1.0` as `t -> 0` (high SNR), and finite (no `NaN`/`Inf`).
  - For `v`-prediction: check `w(T-1)` explicitly so Zero-SNR doesn't accidentally wipe out step `T` if unintended.
- **Per-bucket loss comparison:** Compare stratified MSE at `t ∈ [0.1T, 0.3T]` vs `[0.6T, 0.9T]` against an unweighted baseline over 100 steps—mid/high-noise buckets should drop markedly faster.

## When NOT to Use

- **Rectified Flow / Logit-Normal sampling models (SD3, Flux, SiT, Wan):** Straight-line velocity targets with logit-normal `t` sampling (`rectified-flow-and-logit-normal-sampling`) already focus compute cleanly on intermediate noise levels without VP SNR clamping.
- **EDM / EDM2 runs:** EDM preconditioning (`edm-and-edm2-preconditioning-power-ema`) already normalizes target variance analytically and uses adaptive uncertainty weighting in EDM2.
- **High-resolution fine-detail repair stages:** If you are specifically doing a final low-noise texture-polish stage, disabling aggressive `gamma` clamping lets the model allocate full gradient budget to fine edges.
