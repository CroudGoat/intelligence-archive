---
id: sit-scalable-interpolant-transformers
name: "SiT: Scalable Interpolant Transformers (Stochastic Interpolants)"
category: diffusion-flow-matching
modalities:
  - vision
  - video
era: 2024
summary: "Embeds the DiT Transformer architecture inside the Stochastic Interpolant framework, decoupling the choice of interpolation path (linear, GVP/trig, VP), prediction target (velocity vs score), and inference sampler (deterministic ODE vs stochastic SDE with tunable diffusion coefficient w(t))—establishing the standard SiT-XL/2 research backbone."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - SiT
  - Scalable Interpolant Transformers
  - Stochastic Interpolants
  - SiT-XL/2
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires:
    - dit-and-mmdit-adaln-zero
    - latent-diffusion-and-vae-kl-bottleneck
  synergizes_with:
    - repa-representation-alignment-diffusion
    - autoguidance-and-diffusion-guidance-intervals
    - rae-and-va-vae-semantic-diffusion-latents
  conflicts_with: []
  evolved_from:
    - dit-and-mmdit-adaln-zero
    - rectified-flow-and-logit-normal-sampling
observations:
  - source_label: "SiT (Ma et al., NYU / Meta, ECCV 2024)"
    date: "2024-01"
    scale:
      params_total: "DiT/SiT-S/B/L/XL-2 (up to 675M), ImageNet-256, SD-VAE f8c4"
    outcome: positive
    metric: "imagenet_256_fid_ode_vs_sde"
    delta: "Holding the exact DiT-XL/2 architecture and FLOPs fixed, switching from DDPM to Linear Stochastic Interpolant velocity prediction plus tuned SDE diffusion coefficient dropped ImageNet-256 FID from ~2.27 (DiT-XL/2) to ~2.06 (SiT-XL/2 with CFG) and accelerated convergence"
    notes: "Became the canonical controlled benchmark backbone for REPA, MeanFlow, RAE, VA-VAE, and Dispersive Loss ablations across 2024-2026."
    source_url: "https://arxiv.org/abs/2401.08740"
    locator: "Section 3-5, Table 1-4"
assumptions:
  relies_on:
    - "A continuous interpolant path x_t = alpha(t) x_* + sigma(t) eps with differentiable schedules satisfying alpha(0)=1, sigma(0)=0, alpha(1)=0, sigma(1)=1."
    - "Consistent time convention across training loss and ODE/SDE sampler (note: SiT uses t=0 clean / t=1 noise in equations, while some downstream forks flip t=0/1!)."
    - "Exact score recovery from velocity using the closed-form affine identity when running reverse-time SDE sampling."
  why_it_stalled: "Pure uniform-t SiT-XL/2 serves mainly as a standardized ImageNet academic testbed; production T2I/video models layer Logit-Normal timestep sampling, resolution shifting, and MMDiT text-image streams on top (`rectified-flow-and-logit-normal-sampling`)."
sources:
  - title: "SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers"
    url: "https://arxiv.org/abs/2401.08740"
    kind: paper
---

## Problem & Motivation

Original **DiT** (`dit-and-mmdit-adaln-zero`) showed Transformers scale beautifully on latent images—yet kept the legacy discrete-time DDPM variance-preserving schedule, fixed `eps`-prediction, and learned variance head (`2x` output channels!). Practitioners wondered: how much of modern generative quality comes from the **Transformer architecture**, vs. the **path (`alpha_t, sigma_t`)**, vs. the **sampling noise (ODE vs. SDE)**?

**SiT (Scalable Interpolant Transformers)** cleanly isolates all three axes inside the **Stochastic Interpolant** framework while holding the DiT architecture identical (and dropping DiT's awkward learned-`sigma` head completely!).

## Mechanism & Clean-Room Architecture

Define any smooth continuous path between clean latent `x_*` (`t = 0`) and Gaussian noise `eps ~ N(0, I)` (`t = 1`):

$$
x_t = \alpha_t x_* + \sigma_t \varepsilon
$$

SiT cleanly tests three canonical paths:
1. **Linear (Rectified Flow):** `alpha_t = 1 - t`, `sigma_t = t` (`dot_alpha = -1`, `dot_sigma = 1`) — straightest paths, lowest transport cost!
2. **GVP (Generalized Variance-Preserving / Trigonometric):** `alpha_t = cos(pi*t/2)`, `sigma_t = sin(pi*t/2)`.
3. **VP (Continuous DDPM):** exponential beta integral schedule.

Because **`v(x, t)`** and **`score s(x, t)`** are linked by an **exact closed-form linear identity** for every Gaussian interpolant:

$$
s(x, t) = \frac{\alpha_t v(x, t) - \dot{\alpha}_t x}{\sigma_t \big(\dot{\alpha}_t \sigma_t - \alpha_t \dot{\sigma}_t\big)}
$$

you train **one velocity network** `v_θ(x_t, t)` with simple MSE (`||v_θ - (dot_alpha * x_* + dot_sigma * eps)||^2`) and then freely swap between **deterministic ODE sampling** (`w(t) = 0`) and **stochastic SDE sampling** (`w(t) > 0`, adding Langevin score-correction noise) **at inference time without retraining**!

```python
import math
import torch
import torch.nn.functional as F

def interpolant_coeffs(t: torch.Tensor, path: str = "linear"):
    """Returns (alpha, sigma, d_alpha, d_sigma) for t=0 clean -> t=1 noise (SiT convention)."""
    if path == "linear":
        return 1.0 - t, t, -torch.ones_like(t), torch.ones_like(t)
    if path == "gvp":
        ang = 0.5 * math.pi * t
        return (
            torch.cos(ang),
            torch.sin(ang),
            -0.5 * math.pi * torch.sin(ang),
            0.5 * math.pi * torch.cos(ang),
        )
    raise ValueError(f"Unsupported path: {path}")

def sit_velocity_loss(model, x_star: torch.Tensor, cond, path: str = "linear") -> torch.Tensor:
    B = x_star.size(0)
    t = torch.rand(B, device=x_star.device, dtype=torch.float32)
    t_v = t.view(B, *([1] * (x_star.ndim - 1)))
    alpha, sigma, d_alpha, d_sigma = interpolant_coeffs(t_v, path=path)
    eps = torch.randn_like(x_star, dtype=torch.float32)
    xt = alpha * x_star.float() + sigma * eps
    v_target = d_alpha * x_star.float() + d_sigma * eps
    v_pred = model(xt.to(x_star.dtype), t, cond).float()
    return F.mse_loss(v_pred, v_target)

def velocity_to_score(v: torch.Tensor, x: torch.Tensor, t: torch.Tensor, path: str = "linear") -> torch.Tensor:
    """Closed-form velocity -> score conversion enabling SDE sampling from a velocity model."""
    t_f = t.float()
    if t_f.ndim == 1 and x.ndim > 1:
        t_f = t_f.view(t_f.size(0), *([1] * (x.ndim - 1)))
    alpha, sigma, d_alpha, d_sigma = interpolant_coeffs(t_f, path=path)
    denom = sigma * (d_alpha * sigma - alpha * d_sigma)
    safe_denom = torch.where(denom >= 0, denom.clamp_min(1e-6), denom.clamp_max(-1e-6))
    return (alpha * v.float() - d_alpha * x.float()) / safe_denom
```

*(Note the sign of `denom`! For `linear`, `d_alpha * sigma - alpha * d_sigma = -t - (1-t) = -1`, so `denom = -t < 0`! Plugging `v = eps - x_*` and `x = (1-t)x_* + t*eps` yields `s = -eps / t`—exact score of `N(alpha x_*, sigma^2 I)`!)*

## Practitioner Gotchas & Code-vs-Paper Divergences

- **`t = 0` vs `t = 1` sign trap in SiT forks:** The official SiT repository defines **`t = 0` as clean and `t = 1` as noise** in the transport equations (`x_t = (1-t)x_0 + t*eps`, `v = eps - x_0`), *except* wait: earlier paper drafts and REPA/SiT variants sometimes flip `t = 0` (noise) -> `t = 1` (data)! **Always** run the 1-step oracle velocity test (`x_0_hat = x_1 - v_target` or `x_1 = x_0 + v_target`) before training.
- **Score division blowup at `t = 0` (`sigma -> 0`) during SDE sampling:** Because `score = -eps / t`, plugging `t = 0` directly into SDE drift causes `Inf`/`NaN`! Always stop SDE integration at `t_end ≈ 0.04` (or switch to a deterministic `last_step` Euler/ODE projection at `t = 0`).
- **Tuned SDE diffusion coefficient `w(t)` beats pure ODE on ImageNet-256:** SiT showed that adding modest stochasticity (`Euler-Maruyama` with `w(t) = sigma(t)`) beats deterministic Heun/Dopri5 ODE on FID when evaluating at high step counts (`250` steps)—yet ODE wins dramatically at low NFE (`10–30` steps)!
- **Output channel count vs. original DiT:** Original DiT outputs `2 * C` channels (mean + learned variance); SiT drops the learned variance head and outputs strictly `C` channels!

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| Interpolant path | `"linear"` (Rectified Flow) | Simplest, straightest trajectories; `"gvp"` performs closely |
| Prediction target | Velocity `v` (`C` output channels) | Drops DiT's legacy `2*C` learned-variance head |
| Sampling mode | ODE (`dopri5`/`heun`, 20–50 steps) or SDE (`w(t)=sigma(t)`, 250 steps) | SDE peaks slightly better FID at high NFE; ODE wins speed |
| `last_step` cutoff (SDE) | `t_min = 0.04` -> deterministic final step | Prevents `1/sigma` score explosion at `t = 0` |
| Time embedding | Continuous sinusoidal on `t ∈ [0, 1]` | Unlike discrete 1000-step DDPM integer tables |

## 100-Step Smoke Test

- **Score identity verification:** Compute `velocity_to_score(v_target, xt, t, path="linear")` for synthetic `(x_star, eps)` at `t = 0.5`; assert exact match to `-eps / 0.5` to `< 1e-6`!
- **1-step oracle ODE integration:** Verify `xt - t * v_target == x_star` identically for `"linear"` path across any `t ∈ (0, 1]`.
- **No-NaN endpoint test:** Run 10 steps of the SDE integrator ending near `t = 0` and verify zero `Inf`/`NaN` values from the final deterministic step.

## When NOT to Use

- **Production high-resolution T2I/video without logit-normal shifting:** Plain uniform `t ~ U(0, 1)` SiT wastes compute at endpoints; upgrade to `rectified-flow-and-logit-normal-sampling` (logit-normal + SD3 resolution shift `s`).
- **1-2 step real-time generation:** SiT requires `20–250` NFEs; pair with `meanflow-one-step-generation` or `consistency-models-and-scm-trigflow`.
- **Raw high-dim pixel spaces without VAE:** Plain velocity regression fails on high-dim pixels—see `pixel-space-diffusion-transformers-jit-pixnerd` (`x`-prediction).
