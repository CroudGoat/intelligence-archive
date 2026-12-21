---
id: zero-terminal-snr-and-v-prediction
name: "Zero-Terminal-SNR Noise Schedule Rescaling & v-Prediction"
category: diffusion-flow-matching
modalities:
  - vision
  - video
  - audio
era: 2022
summary: "Fixes the train-inference brightness mismatch in VP diffusion schedules where alpha_bar_T > 0 leaks mean training image luminance into pure noise, by rescaling sqrt(alpha_bar_t) so terminal SNR is strictly 0, pairing with v-prediction (v = alpha*eps - sigma*x_0), trailing timestep sampling, and CFG rescaling."
optimizes:
  - downstream-inference
  - stability
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Zero Terminal SNR
  - ZTSNR
  - v-prediction
  - Velocity Prediction
  - Trailing Timestep Sampling
  - CFG Rescale
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: config-only
symptoms_addressed:
  - val-downstream-mismatch
  - grad-norm-explosion
edges:
  requires:
    - ddpm-and-score-based-diffusion
  synergizes_with:
    - min-snr-gamma-loss-weighting
    - classifier-free-guidance-and-conditioning-dropout
  conflicts_with:
    - rectified-flow-and-logit-normal-sampling
  evolved_from:
    - ddpm-and-score-based-diffusion
observations:
  - source_label: "Progressive Distillation / v-prediction (Salimans & Ho, Google, ICLR 2022)"
    date: "2022-02"
    scale:
      params_total: "CIFAR-10 / ImageNet / LSUN diffusion models"
    outcome: positive
    metric: "low_snr_stability_and_few_step_distillation"
    delta: "Introduced angular velocity parameterization v = alpha_t * eps - sigma_t * x_0, avoiding the extreme 1/sigma target amplification of eps-prediction at high noise and dramatically stabilizing distillation and high-noise training"
    notes: "Became standard in SD 2.1, Imagen Video, SVD, and Zero-SNR fine-tunes before Rectified Flow adopted linear velocity."
    source_url: "https://arxiv.org/abs/2202.00512"
    locator: "Section 4, Appendix D"
  - source_label: "Common Diffusion Noise Schedules and Sample Steps are Flawed (Lin et al., ByteDance, WACV 2024)"
    date: "2023-05"
    scale:
      params_total: "Stable Diffusion 1.5 / 2.1 (v-pred, 512px-768px)"
    outcome: positive
    metric: "brightness_range_and_dark_bright_prompt_fidelity"
    delta: "Showed SD 1.5/2.1 had terminal SNR ~0.0047 (not 0), forcing all generated images toward average mid-gray brightness and preventing pure black/white scenes; enforcing Zero-Terminal-SNR + v-prediction + trailing steps + CFG rescaling unlocked full dynamic luminance range without brightness washout"
    notes: "Also introduced CFG rescaling (phi ~ 0.7) to prevent extreme contrast/saturation clipping under strong CFG guidance."
    source_url: "https://arxiv.org/abs/2305.08891"
    locator: "Section 3-5, Table 1-2, Figure 1-6"
assumptions:
  relies_on:
    - "A variance-preserving (VP / DDPM / scaled-linear) diffusion schedule parameterized by alpha_bar_t."
    - "Switching from eps-prediction to v-prediction (or x0-prediction) before enforcing SNR(T) = 0, because eps-prediction becomes meaningless/degenerate at exact zero signal."
    - "Trailing timestep discretization at inference so sampling actually starts at t = T (SNR = 0)."
  why_it_stalled: "Rectified Flow / Flow Matching (SD3, Flux, Wan, HunyuanVideo) enforces exact zero terminal SNR at t = 1 and linear velocity prediction by construction—making ZTSNR primarily essential for VP/DDPM/cosine schedules and legacy SD/SDXL v-pred fine-tunes."
sources:
  - title: "Progressive Distillation for Fast Sampling of Diffusion Models (v-prediction)"
    url: "https://arxiv.org/abs/2202.00512"
    kind: paper
  - title: "Common Diffusion Noise Schedules and Sample Steps are Flawed"
    url: "https://arxiv.org/abs/2305.08891"
    kind: paper
---

## Problem & Motivation

Classic Stable Diffusion 1.5 / 2.1 / SDXL linear-beta schedules stop at `alpha_bar_T ≈ 0.0047` (meaning `sqrt(alpha_bar_T) ≈ 0.068` of the clean image **leaks into the final "noisy" training step `t = T`**!). At inference, however, sampling starts from **pure Gaussian noise** (`0.0 * x_0 + 1.0 * eps`, zero mean!). Because the model *never saw pure zero-mean noise during training*, it reads the zero-mean starting noise as "the true image must have average mid-gray brightness"—making it structurally impossible to generate a deep pitch-black night scene or a pure white minimalist studio backdrop!

Three coupled fixes from Lin et al. (2024) solve this completely:
1. **Zero-Terminal-SNR Rescaling:** Rescale `sqrt(alpha_bar_t)` linearly so endpoints stay pinned at `sqrt(alpha_bar_0)` (unchanged) and **`sqrt(alpha_bar_T) = 0.0`** exactly.
2. **`v`-Prediction (Salimans & Ho 2022):** At `alpha_T = 0`, `x_T = eps` holds zero data signal; predicting `eps` collapses into trivial identity copying, while recovering `x_0` from `eps` divides by `alpha_T = 0` (`Inf`/`NaN`!). Parameterizing **`v = alpha_t * eps - sigma_t * x_0`** makes the model smoothly predict `eps` at `t=0` and **`-x_0`** at `t=T`—never blowing up!
3. **Trailing Timestep Sampling + CFG Rescale:** Ensure inference starts *strictly* at `t = T` (not `t = 980`!) and apply variance-preserving CFG rescaling (`phi = 0.7`) so strong CFG doesn't burn highlights.

## Mechanism & Clean-Room Architecture

Notice how cleanly `v`-prediction recovers both clean data `x_0` and noise `eps` even when `alpha_t = 0`:
- Forward: `x_t = alpha_t * x_0 + sigma_t * eps` (`alpha_t^2 + sigma_t^2 = 1`)
- Target: `v = alpha_t * eps - sigma_t * x_0`
- Exact inverse (stable everywhere, zero division by `alpha_t` or `sigma_t`!):
  - `x_0_hat = alpha_t * x_t - sigma_t * v_hat`
  - `eps_hat = sigma_t * x_t + alpha_t * v_hat`

```python
import torch

def enforce_zero_terminal_snr(betas: torch.Tensor) -> torch.Tensor:
    """Rescales a VP beta schedule so sqrt(alpha_bar[-1]) == 0.0 exactly (Lin et al. 2024)."""
    alphas = 1.0 - betas.double()
    alphas_bar = torch.cumprod(alphas, dim=0)
    ab_sqrt = alphas_bar.sqrt()

    # Record endpoints, shift & scale linearly so terminal value == 0.0 while keeping t=0 fixed
    ab_sqrt_0 = ab_sqrt[0].clone()
    ab_sqrt_T = ab_sqrt[-1].clone()
    ab_sqrt = ab_sqrt - ab_sqrt_T
    ab_sqrt = ab_sqrt * (ab_sqrt_0 / (ab_sqrt_0 - ab_sqrt_T))

    # Invert cumprod back to betas (note: betas[-1] == 1.0 exactly)
    alphas_bar_new = ab_sqrt ** 2
    alphas_new = alphas_bar_new / torch.cat([torch.ones(1, dtype=torch.float64, device=betas.device), alphas_bar_new[:-1]])
    return (1.0 - alphas_new).clamp(0.0, 1.0).to(betas.dtype)

def v_prediction_target(x0: torch.Tensor, eps: torch.Tensor, alpha_bar_t: torch.Tensor) -> torch.Tensor:
    ab = alpha_bar_t.float().view(-1, *([1] * (x0.ndim - 1)))
    alpha_t = ab.sqrt()
    sigma_t = (1.0 - ab).clamp_min(0.0).sqrt()
    return alpha_t * eps.float() - sigma_t * x0.float()

def rescale_cfg(pred_cond: torch.Tensor, pred_uncond: torch.Tensor,
                guidance_scale: float = 7.5, phi: float = 0.7) -> torch.Tensor:
    """CFG Rescale (Lin et al. 2024): prevents over-saturation & highlight clipping at high CFG."""
    x_cfg = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
    std_cond = pred_cond.float().std(dim=tuple(range(1, pred_cond.ndim)), keepdim=True).clamp_min(1e-6)
    std_cfg = x_cfg.float().std(dim=tuple(range(1, x_cfg.ndim)), keepdim=True).clamp_min(1e-6)
    x_rescaled = x_cfg.float() * (std_cond / std_cfg)
    return (phi * x_rescaled + (1.0 - phi) * x_cfg.float()).to(pred_cond.dtype)

def trailing_timesteps(num_train_steps: int = 1000, num_infer_steps: int = 25) -> list[int]:
    """Linspace trailing discretization guaranteed to include t = T-1 (exact SNR = 0)."""
    step_ratio = num_train_steps / num_infer_steps
    return [round(num_train_steps - 1 - i * step_ratio) for i in range(num_infer_steps)]
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Enabling ZTSNR on an `eps`-prediction model destroys inference:** At `alpha_T = 0`, `eps`-prediction loses all ability to reconstruct `x_0` (`(x_T - sigma_T * eps) / alpha_T` divides by `0`!). Always convert/fine-tune into **`v`-prediction** *first* (or simultaneously) before turning on ZTSNR.
- **Hidden `linspace` / `leading` sampler bug:** Standard Diffusers `"leading"` timestep spacing skips `t = 999` (starting at `t = 960` or `980`)! Even after perfectly training with ZTSNR, using `"leading"` spacing reintroduces the mid-gray bias—you **must** set `timestep_spacing="trailing"`.
- **FP64 for `enforce_zero_terminal_snr`:** Inverting `alphas_bar` across 1,000 steps in FP32 suffers cumulative rounding error that leaves `alpha_bar[-1] ≈ 1e-6` or causes negative betas near `t = 0`. Run the schedule conversion once in **FP64**.
- **Converting a pretrained `eps` checkpoint (e.g., SD 1.5 / SDXL) to `v`-pred:** Don't throw away the checkpoint—compute the `v` target cleanly and fine-tune with small LR for a few thousand steps; outputs temporarily look washed-out during the first ~500 steps until output head signs align to `-x_0` at `t = T`!
- **Forgetting CFG rescale at ZTSNR:** Under ZTSNR + `v`-pred, standard CFG `7.5` produces *much* stronger contrast and burned colors than on non-ZTSNR models—adding `rescale_cfg(..., phi=0.7)` recovers natural dynamic range.
- **Sign-convention trap across libraries:** `v = alpha_t * eps - sigma_t * x_0` (DDPM/Diffusers) vs. Rectified Flow `v = eps - x_0` (SD3/Flux) vs. SiT `v = x_0 - eps`! Never swap formulas blindly across repos.

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| Terminal `sqrt(alpha_bar_T)` | `0.0` (exact) | Eliminates mean brightness leak & mid-gray bias |
| Parameterization | `v_prediction` | Required when `SNR(T) = 0`; zero-safe inverse formulas |
| `timestep_spacing` | `"trailing"` | Forces step 0 of inference to land on `t = T - 1` (`SNR = 0`) |
| `guidance_rescale` (`phi`) | `0.7` (with CFG `~5.0–7.5`) | `phi = 0` disables; `phi = 1.0` can look slightly flat/under-saturated |
| Schedule precision | `fp64` setup, `fp32` training loss | Avoids `alphas_bar` underflow/NaN during conversion |

## 100-Step Smoke Test

- **Endpoint check:** Assert `alpha_bar[-1] == 0.0` (within `1e-12`), `betas.min() >= 0`, `betas[-1] == 1.0`, and `trailing_timesteps(1000, 20)[0] == 999`.
- **Exact inverse roundtrip:** Verify `x0_hat = alpha_t * xt - sigma_t * v_target` recovers `x0` to `< 1e-6` across **all** `t ∈ {0, 500, 999}` (including exact `alpha_999 = 0`!).
- **Dark/bright probe:** Overfit two synthetic solid images (pure black `-1.0` and pure white `+1.0`) for 100–200 steps and sample from pure Gaussian noise starting at `t = 999`; confirm decoded means reach `< -0.9` and `> +0.9` (baseline non-ZTSNR models get stuck near `0.0`!).

## When NOT to Use

- **Rectified Flow / Flow Matching models:** Linear interpolation `x_t = (1 - t) x_0 + t * eps` (`rectified-flow-and-logit-normal-sampling`) already has exact zero terminal SNR at `t = 1` and linear velocity targets—no VP beta rescaling needed!
- **EDM variance-exploding models:** EDM handles extreme noise scales via `sigma_max = 80 >> sigma_data` (`edm-and-edm2-preconditioning-power-ema`).
- **Frozen off-the-shelf `eps`-prediction LoRAs/checkpoints without retraining:** Never flip ZTSNR at inference on a model not trained with ZTSNR + `v`-pred—it yields severe artifacts.
