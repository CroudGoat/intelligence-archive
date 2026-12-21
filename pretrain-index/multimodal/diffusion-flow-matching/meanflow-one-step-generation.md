---
id: meanflow-one-step-generation
name: "MeanFlow: One-Step Generative Modeling via Average Velocity"
category: diffusion-flow-matching
modalities:
  - vision
  - video
  - audio
  - robotics-action
era: 2025
summary: "Trains a 1-NFE generative model directly from scratch inside standard DiT backbones—without distillation, curriculum schedules, or auxiliary losses—by regressing average velocity u(z_t, r, t) over finite intervals [r, t] using the exact MeanFlow Identity u = v - (t - r) du/dt via stop-gradient JVP."
optimizes:
  - downstream-inference
  - compute-efficiency
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - MeanFlow
  - Average Velocity Flow
  - One-Step Flow Matching
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires:
    - rectified-flow-and-logit-normal-sampling
    - dit-and-mmdit-adaln-zero
  synergizes_with:
    - classifier-free-guidance-and-conditioning-dropout
  conflicts_with: []
  evolved_from:
    - rectified-flow-and-logit-normal-sampling
    - consistency-models-and-scm-trigflow
observations:
  - source_label: "Mean Flows for One-step Generative Modeling (Geng et al., CMU / MIT, NeurIPS 2025)"
    date: "2025-05"
    scale:
      params_total: "DiT-B/2 -> DiT-XL/2 (675M) on ImageNet-256 (from scratch, 1-NFE)"
    outcome: positive
    metric: "one_step_imagenet_256_fid"
    delta: "Trained cleanly from scratch in a single stage with zero teacher distillation, reaching ~3.43 1-NFE FID on ImageNet-256 with DiT-XL/2—dramatically outperforming prior standalone 1-step diffusion/consistency/shortcut baselines"
    notes: "Also natively supports CFG inside the training target (by mixing conditional and unconditional instantaneous velocity v_cfg) so 1-NFE inference executes CFG in a single forward pass!"
    source_url: "https://arxiv.org/abs/2505.13447"
    locator: "Section 3-5, Table 1-6"
  - source_label: "Pixel MeanFlow / pMF (Lu et al., 2026)"
    date: "2026-01"
    scale:
      params_total: "ImageNet-256 and ImageNet-512 (1-NFE latent-free)"
    outcome: positive
    metric: "one_step_pixel_space_fid"
    delta: "Extends MeanFlow directly to raw pixel space by predicting clean image x on the low-dimensional manifold and bridging to MeanFlow average velocity in loss space (2.22 FID at 256px, 2.48 FID at 512px)"
    notes: "See pixel-meanflow-one-step-generation."
    source_url: "https://arxiv.org/abs/2601.22158"
    locator: "Abstract, Sections 2-5"
assumptions:
  relies_on:
    - "A standard flow-matching / linear interpolant backbone conditioned on BOTH interval endpoints (t and r, or t and t - r)."
    - "Forward-mode autodiff (torch.func.jvp) support through the network to evaluate the total time derivative du/dt = (du/dz_t) * v + du/dt."
    - "Sampling a fraction of diagonal pairs r == t (e.g., 25%-75%) so the average velocity anchors cleanly to instantaneous velocity v(z_t, t) at zero interval width."
  why_it_stalled: "Like sCM, exact MeanFlow training relies on JVP forward-mode differentiation (limiting off-the-shelf FlashAttention drop-in without custom JVP kernels) and trades peak multi-step quality slightly when forced exclusively to 1-NFE."
sources:
  - title: "Mean Flows for One-step Generative Modeling (MeanFlow)"
    url: "https://arxiv.org/abs/2505.13447"
    kind: paper
  - title: "One-step Latent-free Image Generation with Pixel Mean Flows"
    url: "https://arxiv.org/abs/2601.22158"
    kind: paper
---

## Problem & Motivation

Standard Flow Matching models the **instantaneous velocity** `v(z_t, t)`—the tangent direction at a single point `t`. Integrating along curved paths from pure noise (`t = 1`) to clean data (`t = 0`) therefore requires `20–50` small ODE steps. Prior 1-step solutions either relied on multi-stage teacher distillation, adversarial GAN losses, or delicate discrete schedules.

**MeanFlow** introduces a remarkably clean mathematical object: the **average velocity** over an arbitrary finite interval `[r, t]`:

$$
u(z_t, r, t) := \frac{1}{t - r} \int_r^t v(z_\tau, \tau)\, d\tau
$$

If you know `u(z_1, 0, 1)`, **1-step generation is exact in one subtraction**: `z_0 = z_1 - u(z_1, 0, 1)`!

## Mechanism & Clean-Room Architecture

Differentiating $(t - r)\, u(z_t, r, t) = \int_r^t v(z_\tau, \tau)\, d\tau$ with respect to `t` yields the exact **MeanFlow Identity**:

$$
u(z_t, r, t) = v(z_t, t) - (t - r)\, \frac{d}{dt} u(z_t, r, t)
$$

where the total derivative along the flow trajectory `(z_t, r, t)` is a single forward-mode **Jacobian-Vector Product (JVP)**:

$$
\frac{d}{dt} u(z_t, r, t) = v(z_t, t)\, \partial_z u + 0 \cdot \partial_r u + 1 \cdot \partial_t u
$$

**Training objective (from scratch, zero teacher!):**
1. Sample `(r, t)` with `r <= t` (using logit-normal sampling, enforcing a configurable fraction `r == t` via `flow_ratio`!).
2. Construct `z_t = (1 - t) * x_0 + t * eps` and instantaneous conditional velocity `v = eps - x_0` (optionally replacing `v` with CFG-guided velocity `omega * v + (1 - omega) * u_uncond` so **CFG gets baked straight into 1-NFE inference!**).
3. Compute `(u, dudt) = torch.func.jvp(model, (z_t, r, t), (v, 0, 1))`.
4. Regress `u` toward the **stop-gradient target** `u_tgt = (v - (t - r) * dudt).detach()` with adaptive L2 weighting `1 / (||e||^2 + c)^p`!

```python
import torch
import torch.nn as nn

def sample_rt_meanflow(B: int, device, flow_ratio: float = 0.25,
                       P_mean: float = -0.4, P_std: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples interval endpoints r <= t; flow_ratio fraction set strictly to r == t."""
    u1 = torch.sigmoid(torch.randn(B, device=device) * P_std + P_mean)
    u2 = torch.sigmoid(torch.randn(B, device=device) * P_std + P_mean)
    t = torch.maximum(u1, u2)
    r = torch.minimum(u1, u2)
    # Force exact flow-matching diagonal (r == t) for flow_ratio of the batch
    diag_mask = torch.rand(B, device=device) < flow_ratio
    r = torch.where(diag_mask, t, r)
    return r, t

def meanflow_loss(
    model: nn.Module,
    x0: torch.Tensor,
    cond=None,
    flow_ratio: float = 0.25,
    adapt_p: float = 1.0,
    adapt_c: float = 1e-3,
) -> torch.Tensor:
    """Clean-room MeanFlow 1-NFE training loss (Geng et al. 2025), t=0 clean / t=1 noise."""
    B = x0.size(0)
    r, t = sample_rt_meanflow(B, x0.device, flow_ratio=flow_ratio)
    r_v = r.view(B, *([1] * (x0.ndim - 1)))
    t_v = t.view(B, *([1] * (x0.ndim - 1)))

    eps = torch.randn_like(x0, dtype=torch.float32)
    z_t = (1.0 - t_v) * x0.float() + t_v * eps
    v = eps - x0.float()

    # Model takes (z_t, r, t, cond) — commonly embedding (t, t - r) inside AdaLN!
    def fn(z_in, r_in, t_in):
        return model(z_in, r_in, t_in, cond).float()

    u, dudt = torch.func.jvp(
        fn,
        (z_t.to(x0.dtype), r, t),
        (v.to(x0.dtype), torch.zeros_like(r), torch.ones_like(t)),
    )
    # Exact MeanFlow Identity target (always stop-gradient!)
    u_tgt = (v - (t_v - r_v) * dudt.float()).detach()
    err = u.float() - u_tgt
    sq_err = err.pow(2).sum(dim=tuple(range(1, err.ndim)))
    # Adaptive L2 weighting (Geng et al. 2025: 1 / (||err||^2 + c)^p)
    weight = 1.0 / (sq_err.detach() + adapt_c).pow(adapt_p)
    return (weight * sq_err).mean()

@torch.no_grad()
def sample_meanflow_1nfe(model: nn.Module, z1: torch.Tensor, cond=None) -> torch.Tensor:
    """Single-step (1-NFE) generation: x_0 = z_1 - u(z_1, r=0, t=1)."""
    B = z1.size(0)
    r = torch.zeros(B, device=z1.device, dtype=torch.float32)
    t = torch.ones(B, device=z1.device, dtype=torch.float32)
    return z1 - model(z1, r, t, cond)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Embed `(t, t - r)` instead of raw `(t, r)`:** Conditioning AdaLN on `t_embed(t) + dt_embed(t - r)` generalizes dramatically better than raw `(t, r)` because step width `h = t - r` directly governs how strongly the prediction shifts from instantaneous (`h = 0`) to global average (`h = 1`).
- **Missing stop-gradient on `u_tgt`:** Omitting `.detach()` turns the loss into a second-order PDE residual that explodes both memory and gradient variance immediately!
- **JVP vs. FlashAttention compatibility:** Just like `sCM`, `torch.func.jvp` fails with standard CUDA FlashAttention backward ops. Use PyTorch `math` SDPA (`with torch.nn.attention.sdpa_kernel(SDPBackend.MATH):`) or a JVP-enabled Triton kernel.
- **Wrong `t` direction sign bug:** If you adopt `t = 0` as *noise* and `t = 1` as *clean* (`z_t = t x_0 + (1-t) eps`), the derivative tangent signs and `z_0 = z_1 - u` flip! Verify `z_1 - (eps - x_0) == x_0` by hand before launching.
- **`flow_ratio` too low (`0.0`):** Pure `(r < t)` without diagonal anchors (`r == t`) can drift early in training; keeping `flow_ratio ∈ [0.25, 0.75]` stabilizes instantaneous velocity estimation right away.
- **1-NFE CFG trick:** Naively running two passes (`u_cond` and `u_uncond`) at inference doubles NFE and breaks the MeanFlow integral identity slightly; baking CFG directly into the instantaneous training target `v_cfg = omega * v + (1 - omega) * u(z_t, t, t, null)` gives true **1-NFE CFG**!

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| `flow_ratio` (`r == t` fraction) | `0.25` (to `0.5`) | Anchors `u(z_t, t, t) = v(z_t, t)` cleanly |
| Logit-normal `(P_mean, P_std)` | `(-0.4, 1.0)` | Concentrates interval endpoints over informative noise levels |
| Adaptive weight `(p, c)` | `p = 1.0`, `c = 1e-3` | Equalizes loss gradients across easy small intervals & hard large intervals |
| Time conditioning | `embed(t) + embed(t - r)` | Explicitly separates position from interval span |
| JVP tangent on `r` | Strictly `0.0` | Only `z_t` (`v`) and `t` (`1.0`) differentiate in the identity |

## 100-Step Smoke Test

- **Exact diagonal identity check:** On `r == t` samples, verify `u_tgt == eps - x_0` identically (to `0.0` error) because `(t - r) * dudt == 0`.
- **Single-batch JVP throughput & finite check:** Confirm `torch.func.jvp` passes cleanly through your DiT blocks, `dudt` contains zero `NaN`/`Inf`, and memory usage stays within expected `~1.5x–2x` of standard flow matching.
- **1-NFE overfit sanity:** Overfit 8 class-conditioned latent images for 200 steps and run `sample_meanflow_1nfe` (`r=0, t=1`)—outputs should sharpen rapidly toward crisp recognizable reconstructions in **1 single step**!

## When NOT to Use

- **When JVP is blocked by closed fused kernels:** If your training pipeline requires stock FlashAttention-3 / Hopper FP8 kernels without JVP support, use **Shortcut Models** (`shortcut-models-flow-matching`, JVP-free!).
- **Highest-possible multi-step quality at `20–50` NFE:** Standard Rectified Flow (`rectified-flow-and-logit-normal-sampling`) skips the extra JVP overhead and optimizes purely for accurate instantaneous velocity fields.
- **Tiny datasets / rapid prototyping without tuning:** Standard flow matching has half the debugging surface area; switch to MeanFlow once your DiT architecture and latent normalization are verified.
