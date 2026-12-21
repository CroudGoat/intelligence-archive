---
id: consistency-models-and-scm-trigflow
name: "Consistency Models & Continuous-Time sCM (TrigFlow)"
category: diffusion-flow-matching
modalities:
  - vision
  - video
  - audio
era: 2023
summary: "Trains a single network f_theta(x_t, t) to map every point along a probability-flow ODE trajectory straight back to its clean origin x_0 for 1-2 step generation. Continuous-time sCM (TrigFlow) eliminates discrete-time discretization bias via analytical tangent normalization, adaptive weighting, and JVP stability fixes—scaling cleanly to 1.5B parameters in 2 steps."
optimizes:
  - downstream-inference
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Consistency Models
  - Consistency Training
  - Consistency Distillation
  - sCM
  - TrigFlow
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - stability
  - systems-throughput
blast_radius: optimizer-loop
symptoms_addressed:
  - val-downstream-mismatch
  - grad-norm-explosion
edges:
  requires: []
  synergizes_with:
    - edm-and-edm2-preconditioning-power-ema
    - rectified-flow-and-logit-normal-sampling
  conflicts_with: []
  evolved_from:
    - edm-and-edm2-preconditioning-power-ema
observations:
  - source_label: "Consistency Models (Song et al., OpenAI, ICML 2023)"
    date: "2023-03"
    scale:
      params_total: "CIFAR-10 / ImageNet-64 / LSUN-256"
    outcome: positive
    metric: "one_step_and_two_step_fid"
    delta: "Enabled direct 1-step and 2-step image synthesis via both Consistency Distillation (from a pretrained EDM score model) and standalone Consistency Training without requiring adversarial GAN discriminators"
    notes: "Discrete-time Consistency Training suffered delicate timestep-discretization schedule tuning and high variance/instability at larger resolutions."
    source_url: "https://arxiv.org/abs/2303.01469"
    locator: "Section 3-5, Table 1-3"
  - source_label: "Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models / sCM (Lu & Song, OpenAI, ICLR 2025)"
    date: "2024-10"
    scale:
      params_total: "up to 1.5B DiT on ImageNet-512"
    outcome: positive
    metric: "two_step_fid_at_1_5b_scale"
    delta: "Unified diffusion and consistency models under TrigFlow (x_t = cos(t) x_0 + sin(t) sigma_data z) and stabilized continuous-time consistency training with analytical tangent normalization, tangent warmup, and QK-Norm—scaling sCM to 1.5B params at 2-step ImageNet-512 quality rivaling multi-step diffusion baselines"
    notes: "Requires Jacobian-vector products (JVP), which require JVP-compatible attention implementations (cannot drop in default FlashAttention backward kernels unmodified)."
    source_url: "https://arxiv.org/abs/2410.11081"
    locator: "Section 3-5, Table 1-5"
assumptions:
  relies_on:
    - "A valid PF-ODE trajectory parameterization (EDM for discrete CD/CT; TrigFlow trigonometric path x_t = cos(t) x_0 + sin(t) sigma_data z for continuous sCM)."
    - "Boundary condition enforced by skip-connection preconditioning so f_theta(x_0, 0) == x_0 identically."
    - "Forward-mode autodiff (torch.func.jvp) compatibility across every layer inside the denoiser for continuous-time sCM."
  why_it_stalled: "Main engineering friction is JVP incompatibility with standard fused FlashAttention kernels and higher training memory/variance early on; MeanFlow (2025) and Shortcut Models (2024) offer alternative few-step formulations (though MeanFlow also uses JVP)."
sources:
  - title: "Consistency Models"
    url: "https://arxiv.org/abs/2303.01469"
    kind: paper
  - title: "Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models (sCM)"
    url: "https://arxiv.org/abs/2410.11081"
    kind: paper
---

## Problem & Motivation

Multi-step diffusion and flow-matching models deliver stunning sample quality, yet require `20–50+` sequential network evaluations (NFEs) per generated image or video frame. **Consistency Models (CM)** enforce *self-consistency along the PF-ODE trajectory*: every point `x_t` on the same ODE curve maps straight to its single clean origin `x_0` (`f_θ(x_t, t) = f_θ(x_{t'}, t') = x_0`), unlocking **1-step and 2-step generation** without a GAN discriminator.

Early discrete-time Consistency Training required fragile step-discretization curricula (`N(k)` ramping from `10 -> 1280`!) that still drifted and became unstable at scale. **sCM (Lu & Song 2024)** replaces discrete adjacent-step matching with the **exact continuous-time derivative limit** `df_θ/dt = 0` inside **TrigFlow**—eliminating discretization bias entirely and scaling smoothly to **1.5B-parameter** DiTs!

## Mechanism & Clean-Room Architecture

### TrigFlow Parameterization (sCM)
Define `t ∈ [0, π/2]` and noise `z ~ N(0, sigma_data^2 I)`:
- `x_t = cos(t) * x_0 + sin(t) * z`
- Marginal velocity along trajectory: **`dx_t/dt = cos(t) * z - sin(t) * x_0`**
- Consistency model parameterized via skip-connection satisfying `f_θ(x_0, 0) = x_0` automatically: $f_\theta(x_t, t) = \cos(t)\, x_t - \sin(t)\, \sigma_\text{data}\, F_\theta\!\left(\frac{x_t}{\sigma_\text{data}},\, t\right)$.

- **Continuous-Time sCM Gradient (Stop-Gradient Tangent):**
  Take the exact forward-mode **JVP** `dF/dt = jvp(F_θ, (x_t/sigma_data, t), (dx_t/dt / sigma_data, 1))`, compute the total trajectory tangent `g = df_θ/dt` (using analytical TrigFlow preconditioning terms), apply **tangent normalization** (`g / (||g|| + c)`) + **warmup**, and regress `F_θ` against `stop_grad(F_θ - g)` with an adaptive weighting head!

```python
import torch
import torch.nn as nn

def scm_trigflow_loss(
    F_net: nn.Module,
    x0: torch.Tensor,
    cond=None,
    sigma_data: float = 0.5,
    P_mean: float = -1.1,
    P_std: float = 2.0,
    tangent_c: float = 0.1,
    warmup_r: float = 1.0,  # ramp linearly 0 -> 1 over first ~10K steps!
    logvar_head: nn.Module | None = None,
) -> torch.Tensor:
    """Clean-room sCM / TrigFlow continuous-time consistency loss (Lu & Song 2024)."""
    B = x0.size(0)
    # Sample continuous t in (0, pi/2) via log-normal -> atan(sigma / sigma_data)
    sigma = (torch.randn(B, device=x0.device, dtype=torch.float32) * P_std + P_mean).exp()
    t = torch.atan(sigma / sigma_data)
    t_view = t.view(B, *([1] * (x0.ndim - 1)))
    cos_t, sin_t = torch.cos(t_view), torch.sin(t_view)

    z = torch.randn_like(x0, dtype=torch.float32) * sigma_data
    xt = cos_t * x0.float() + sin_t * z
    # True diffusion drift estimate for Consistency Training (replace with teacher F_teacher for sCD!)
    v_t = cos_t * z - sin_t * x0.float()

    def fn(x_in, t_in):
        return F_net(x_in, t_in, cond).float()

    # Exact forward-mode JVP along (xt / sigma_data, t) with tangent (v_t / sigma_data, 1.0)
    F_val, dF_dt = torch.func.jvp(
        fn,
        (xt / sigma_data, t),
        (v_t / sigma_data, torch.ones_like(t)),
    )
    # Exact analytical TrigFlow tangent (-df/dt / sigma_data); warmup_r ramps JVP derivative term from 0 -> 1.
    # At warmup_r = 0, reduces to exact TrigFlow diffusion matching cos(t) * (F_val - v_t / sigma_data).
    g = cos_t * (F_val - v_t / sigma_data) + warmup_r * sin_t * (xt / sigma_data + dF_dt)
    # Tangent normalization prevents extreme gradient explosion near small t
    g_norm = g.flatten(1).norm(dim=1, keepdim=True).view(B, *([1] * (x0.ndim - 1)))
    g = g / (g_norm + tangent_c)

    # Pseudo-MSE regression: gradient matches F_val * stop_grad(g)
    loss_per = (F_val - (F_val - g).detach()).pow(2).mean(dim=tuple(range(1, x0.ndim)))
    if logvar_head is not None:
        w = logvar_head(t.unsqueeze(-1)).squeeze(-1).float()
        loss_per = (-w).exp() * loss_per + w
    return loss_per.mean()
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **FlashAttention crashes `torch.func.jvp`!** Standard fused CUDA FlashAttention lacks forward-mode JVP rules in PyTorch (`NotImplementedError: jvp not implemented`). You must use PyTorch `math` SDPA backend, a custom Triton JVP attention kernel, or fall back to discrete-time CD if you cannot swap attention kernels.
- **Forgetting tangent warmup (`r: 0 -> 1`):** Turning on full `dF/dt` JVP tangents at step 0 amplifies random-init Jacobian noise and explodes gradients instantly! Ramp `warmup_r` linearly from `0.0 -> 1.0` over the first `5K–10K` steps (at `r = 0`, the objective cleanly behaves like stable TrigFlow diffusion!).
- **Adaptive **QK-Norm** + **BF16/FP32** sensitivity:** sCM relies on **QK-Norm** and **positional/norm stability** inside DiT blocks so intermediate derivatives `dF/dt` don't blow up across deep layers. Compute `cos/sin`, `v_t`, and tangent normalization strictly in **FP32**.
- **Tangent normalization constant `c`:** Unlike classic L2 clipping, normalizing `g / (||g|| + c)` bounds tangent magnitude per sample across all noise levels; too small `c` (`< 1e-3`) amplifies pure noise direction, while `c ≈ 0.1` cleanly stabilizes 1.5B runs.
- **Consistency Distillation (sCD) vs. Training from scratch (sCT):** Replacing `v_t` with a pretrained teacher model's `sigma_data * F_teacher(xt / sigma_data, t)` gives dramatically lower variance and much stronger 2-step quality than standalone training from scratch.
- **Missing `cos/sin` boundary precision at `t = 0`:** In 2-step sampling (`t = pi/2 -> t_mid -> 0`), passing `t = 0` directly asserts `f_θ(x_0, 0) = x_0`; verify the skip branch executes without dropping precision.

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| `sigma_data` | `0.5` (`[-1, 1]` pixels) / `1.0` (latents) | Matches data standard deviation in TrigFlow |
| Log-normal `(P_mean, P_std)` | `(-1.1, 2.0)` (mapped via `atan(sigma / sigma_data)`) | Covers both endpoints while concentrating near intermediate `t` |
| Tangent norm `c` | `0.1` | Stabilizes high-variance continuous JVP tangents |
| Tangent warmup `r` | Linear `0 -> 1` over `10K` steps | Prevents random-init Jacobian explosion |
| Distillation vs Training | `sCD` (teacher `v_t`) preferred for frontier quality | `sCT` needs larger batches & longer runs to match `sCD` |

## 100-Step Smoke Test

- **JVP functional check:** Run 1 forward+backward step through your actual Transformer/UNet with `torch.func.jvp` enabled; verify zero unsupported-op errors, finite `dF_dt`, and finite parameter grads.
- **Boundary condition assertion:** Feed `t = torch.zeros(B)` and verify `f_θ(x_0, 0) == x_0` to `< 1e-6` regardless of network weights.
- **Exact analytical zero-tangent test:** Plug the analytical solution `x_0 = 1, z = 0` (`x_t = cos(t)`, `v_t = -sin(t)`, `F_val = -sin(t) / sigma_data`, `dF_dt = -cos(t) / sigma_data`) into `g` and verify `g == 0` (`|g| < 1e-6` in FP32) for all `t ∈ (0, pi/2)` and all `warmup_r ∈ [0, 1]`.
- **Tangent norm histogram:** Track `||g||` before normalization every 10 steps across `warmup_r = 0.0 -> 0.1`; spikes above `1e3` usually indicate a missing `QK-Norm`, LayerNorm epsilon bug, or wrong `sigma_data`.
- **Two-step sampling check:** After 100 steps on an 8-image overfit split, run 2-step sampling (`t = pi/2 -> 1.0 -> 0`) and confirm recognizable structure forms cleanly.

## When NOT to Use

- **When you cannot modify attention kernels for JVP:** If your production cluster stack is locked to closed fused FlashAttention/FP8 kernels without JVP support, prefer **Shortcut Models** (`shortcut-models-flow-matching`, JVP-free!) or discrete consistency distillation.
- **Standard 20–30 step multi-step generation:** If `~20` NFE meets your latency budget, standard Rectified Flow (`rectified-flow-and-logit-normal-sampling`) is dramatically easier to train, debug, and scale.
- **Training 1-step from scratch on Rectified Flow codebases:** Compare against **MeanFlow** (`meanflow-one-step-generation`), which natively models linear average velocity `(r, t)` without TrigFlow reparameterization.
