---
id: hessian-spectrum-edge-of-stability
name: "Hessian Spectrum, Sharpness & Edge of Stability (EoS) Diagnostics"
category: eval-and-diagnostics
modalities:
  - modality-agnostic
era: 2021
summary: "Periodically estimates the top eigenvalue λ_max(H) (sharpness) of the loss Hessian via matrix-free power iteration or Lanczos over Hessian-vector products and compares it against the quadratic stability threshold 2/η, revealing progressive sharpening and Edge of Stability dynamics before LR-induced divergence strikes."
optimizes:
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Edge of Stability
  - EoS
  - Hessian Sharpness
  - Top Eigenvalue Diagnostic
  - Matrix-Free Power Iteration
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - compute-efficiency
blast_radius: local-module
symptoms_addressed:
  - loss-spike
  - grad-norm-explosion
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - training-telemetry-rank-entropy-update-norm
    - small-scale-instability-proxies-and-spike-forensics
    - adaptive-grad-clipping-zclip
    - sophia-second-order-hessian
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Cohen et al. — Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability (ICLR 2021)"
    date: "2021-03"
    scale:
      params_total: "MLPs, ResNets, VGG, Transformers (full-batch GD)"
      precision: "fp32"
    outcome: positive
    metric: "sharpness_threshold_dynamics"
    delta: "Showed gradient descent consistently undergoes progressive sharpening until top Hessian eigenvalue λ_max(H) hovers right at 2/η ('Edge of Stability'), where loss decreases non-monotonically rather than diverging smoothly"
    notes: "For momentum and adaptive optimizers (AdamW), the effective stability boundary shifts higher and couples to beta1/beta2 and preconditioning."
    source_url: "https://arxiv.org/abs/2103.00065"
    locator: "Section 2-5, Figure 1-6"
assumptions:
  relies_on:
    - "Fixed clean diagnostic probe subset (identical tokens every measurement) in FP32 to avoid HVP numerical noise"
    - "Periodic sparse sampling (every 200-1,000+ steps) because each power-iteration step requires a double backward pass"
    - "Awareness that adaptive optimizers (AdamW/Muon) alter the effective quadratic boundary relative to plain SGD's 2/η"
  why_it_stalled: "Computing exact full-model Hessian-vector products requires Pearlmutter double-backward (unsupported cleanly on some fused FlashAttention CUDA kernels without math-backend fallback), and plain sharpness λ_max(H) alone misses preconditioned AdamW sharpness H_eff = P^{-1/2} H P^{-1/2}."
sources:
  - title: "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability (ICLR 2021)"
    url: "https://arxiv.org/abs/2103.00065"
    kind: paper
---

## Problem & Motivation

First-order diagnostics (`loss`, `grad_norm`, `update/weight` ratio) only report what happened *after* a step lands. When a training run sits right on the knife-edge of curvature instability—climbing steadily steeper walls until one bad batch triggers a catastrophic spike—first-order logs often look completely calm until the exact step of explosion!

**Hessian Sharpness (`λ_max(H)`) & Edge of Stability (EoS)** directly measure local loss-landscape curvature via matrix-free Hessian-vector products (`HVPs`), diagnosing whether your LR is too hot, too cold, or driving progressive sharpening toward imminent collapse.

## Mechanism & Clean-Room Architecture

Never materialize the `P × P` Hessian matrix! Instead, use **Pearlmutter's trick** (`double backward` via `torch.autograd.grad`) inside **power iteration** (or `m`-step Lanczos for spectral density):

1. Compute gradient vector `g = ∇L(θ)` on a **fixed clean probe batch** with `create_graph=True`.
2. For random unit vector `v`, the exact Hessian-vector product is:
   `H @ v = ∇_θ (g · v)` — costing only ~`2×–3×` a single backward pass!
3. Repeat `v <- (H @ v) / ||H @ v||` for `15–25` iterations (warm-starting `v` across logging checkpoints shrinks convergence to `5–10` iterations!).
4. Report the Rayleigh quotient **`λ_max ≈ v^T H v`** alongside **`η * λ_max`**!
   - Under plain SGD: **`η * λ_max ≈ 2.0`** marks the **Edge of Stability**; `> 2.0` predicts oscillations / spikes!
   - Under **AdamW**: measure the **preconditioned Hessian** `P^{-1/2} H P^{-1/2}` (where `P = diag(sqrt(v_t) + eps)`), because raw `λ_max(H)` ignores Adam's coordinatewise rescaling!

```python
import torch

def estimate_top_hessian_eig(model, loss_fn, params, num_iters: int = 15, init_vec=None, preconditioner_inv_sqrt=None):
    """Matrix-free power iteration for top Hessian eigenvalue λ_max (plain or Adam-preconditioned).
    Run ONLY periodically on a fixed small probe batch in FP32 with math SDPA backend!
    """
    if init_vec is None:
        v = [torch.randn_like(p, dtype=torch.float32) for p in params]
    else:
        v = [t.detach().float().clone() for t in init_vec]

    def normalize(vecs):
        norm = torch.sqrt(sum((t * t).sum() for t in vecs)).clamp_min(1e-12)
        return [t / norm for t in vecs]

    v = normalize(v)
    eig = 0.0

    for _ in range(num_iters):
        model.zero_grad(set_to_none=True)
        loss = loss_fn()
        grads = torch.autograd.grad(loss, params, create_graph=True)

        # Optional AdamW preconditioning: apply P^{-1/2} before & after HVP
        pv = [vi * pi for vi, pi in zip(v, preconditioner_inv_sqrt)] if preconditioner_inv_sqrt else v
        gv = sum((g.float() * pvi).sum() for g, pvi in zip(grads, pv))
        hvp = torch.autograd.grad(gv, params, retain_graph=False)
        hvp_f = [h.detach().float() for h in hvp]
        if preconditioner_inv_sqrt:
            hvp_f = [h * pi for h, pi in zip(hvp_f, preconditioner_inv_sqrt)]

        eig = sum((vi * hi).sum() for vi, hi in zip(v, hvp_f)).item()
        v = normalize(hvp_f)

    return eig, v
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **FlashAttention Double-Backward Crash:** Calling `create_graph=True` through fused `FlashAttention` CUDA kernels throws `NotImplementedError: FlashAttention backward does not support double backward`! Wrap your probe evaluation inside `with torch.nn.attention.sdpa_kernel(SDPBackend.MATH):` (or eager reference attention) so double backward executes cleanly.
- **BF16 HVP Garbage / Zero Cancellation:** Computing `H @ v` in BF16 wipes out tiny curvature signal through mantissa truncation (frequently returning `0`, negative noise, or `NaN`). Run probe HVPs strictly in **FP32** (casting the model copy or probe forward temporarily).
- **Measuring *Raw* `H` on AdamW Runs:** Raw `λ_max(H)` can jump 10× solely because parameter scale shrinks under weight decay (`θ -> αθ`) or Adam increases `sqrt(v_t)`! Always track **preconditioned sharpness** `P^{-1/2} H P^{-1/2}` (or dimensionless `lr * λ_max`) when diagnosing AdamW/Muon runs!
- **Dropout & Stochastic Layers Break HVPs:** Always call `model.eval()` and keep the probe batch tokens **identical** across logging steps—otherwise different dropout masks produce noisy unrelated curvature numbers!
- **Compute Cost Blow-Up:** Running 20 power iterations on a large global batch every 10 steps doubles your training bill. Run `5–10` warm-started iterations on a tiny fixed probe batch (`1–4` sequences) every `500–2,000` steps—costing **`< 0.5%`** total wall clock.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `probe_interval_steps` | `500 – 2,000` | Captures gradual progressive sharpening trends well ahead of sudden spikes. |
| `power_iter_steps` | `5 – 10` (warm-started) / `20` (cold) | Warm-starting `v` from prior checkpoint converges cleanly in `< 10` steps. |
| `probe_tokens` | `1,024 – 4,096` fixed tokens | Must stay fixed across entire run for apples-to-apples curvature trajectory. |
| `use_preconditioner` | `True` (AdamW) / `False` (SGD) | Essential for meaningful EoS threshold comparisons under adaptive optimizers. |
| `disable_fused_sdpa` | `True` (during probe only) | Use `SDPBackend.MATH` strictly inside the diagnostic context manager. |

## 100-Step Smoke Test

1. Sanity-check `estimate_top_hessian_eig` on a synthetic quadratic `L(θ) = 0.5 * θ^T A θ` with known max eigenvalue `λ* = 42.0`; assert estimated `eig` matches `42.0` to `< 1e-3`.
2. Run a tiny 2-layer Transformer with constant SGD LR `η` and confirm `λ_max(H)` climbs until hitting `~2 / η` (`η * λ_max ≈ 2.0`), confirming the classic EoS signature!
3. Confirm total probe runtime consumes `< 1%` of wall clock over 500 normal steps and leaves training RNG/grad buffers untouched (`model.zero_grad(set_to_none=True)` + `model.train()` restored).

## When NOT to Use

- Do **not** run full-cluster distributed HVPs during production frontier training at 10K+ GPUs—use small-scale instability proxy models (`small-scale-instability-proxies-and-spike-forensics`) to study sharpness/EoS cheaply, and rely on cheap first-order telemetry (`training-telemetry-rank-entropy-update-norm`) on the main frontier run!
- Do **not** interpret raw SGD `2/η` thresholds literally for `Muon`, `Shampoo`, or `Schedule-Free` optimizers without applying their exact preconditioner metric.
