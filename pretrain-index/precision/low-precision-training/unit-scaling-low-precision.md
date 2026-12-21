---
id: unit-scaling-low-precision
name: "Unit Scaling: Out-of-the-Box Variance-1 Low-Precision Graph Design"
category: low-precision-training
modalities:
  - text
  - vision
  - multimodal
era: 2023
summary: "Inserts analytic constant scale factors across weights, activations, residuals, and operations in the compute graph so tensors and gradients naturally stay near unit variance (~1 std) at initialization. Enables FP16 and FP8 training out of the box without manual loss scaling or tuning dynamic scaling margins."
optimizes:
  - stability
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - Unit Scaling
  - Graphcore Unit Scaling
  - Out-of-the-Box FP8
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - compute-efficiency
blast_radius: local-module
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - loss-spike
  - hp-transfer-failure
edges:
  requires: []
  synergizes_with:
    - fp8-delayed-vs-current-scaling-recipes
    - u-mup-unit-scaled-parametrization
    - mup-and-completep
  conflicts_with: []
  evolved_from:
    - xavier-kaiming-gpt2-residual-init
observations:
  - source_label: "Blake et al. (Unit Scaling, Graphcore)"
    date: "2023-03"
    scale:
      precision: "FP16 / FP8"
    outcome: positive
    metric: "out_of_the_box_low_precision_convergence"
    delta: "Enabled stable FP16 and FP8 training (including BERT/GPT-class models) without loss scaling by maintaining ~unit variance for tensors and gradients across graph ops"
    notes: "Derives local forward/backward scaling factors analytically assuming independent unit-variance inputs, keeping values centered inside FP8/FP16 dynamic range at step 0."
    source_url: "https://arxiv.org/abs/2303.11257"
    locator: "Abstract & Transformer Experiments"
  - source_label: "graphcore-research/unit-scaling PyTorch Library"
    date: "2023"
    scale:
      precision: "FP8 / FP16"
    outcome: positive
    metric: "library_usability"
    delta: "Provides drop-in unit-scaled PyTorch ops and functional transforms (unit_scaling.functional) with constraint mechanisms for long-run scale drift"
    notes: "Also serves as the conceptual foundation for u-μP (combining unit-scaled low-precision dynamics with μP hyperparameter transfer)."
    source_url: "https://github.com/graphcore-research/unit-scaling"
    locator: "Repository README"
assumptions:
  relies_on:
    - "Standard Transformer/MLP operators whose forward and backward variance propagation can be analyzed in closed form"
    - "Approximately independent unit-variance operands at initialization (requires tracking/constraints if scales drift later in training)"
  why_it_stalled: "Analytic variance-1 assumptions gradually break over long training horizons as weights become correlated and activation outliers grow, so production FP8 pipelines still pair or replace static unit scaling with dynamic per-tensor/blockwise scaling (`fp8-delayed-vs-current-scaling-recipes`, `mxfp8-microscaling-pretraining`)."
sources:
  - title: "Unit Scaling: Out-of-the-Box Low-Precision Training"
    url: "https://arxiv.org/abs/2303.11257"
    kind: paper
  - title: "graphcore-research/unit-scaling"
    url: "https://github.com/graphcore-research/unit-scaling"
    kind: repository
---

## Problem & Motivation

In narrow floating-point formats like `FP16` (5 exponent bits) and `FP8` (`E4M3` / `E5M2`), activations, weights, and gradients routinely sit many orders of magnitude away from the format's "sweet spot" around `1.0`. Standard remedies patch this retroactively: global **loss scaling** shifts gradients in `FP16`, while **per-tensor / blockwise scaling** tracks `amax` metadata buffers and adds scaling kernels at runtime.

**Unit Scaling** flips the problem around: instead of dynamically chasing arbitrary tensor magnitudes after the fact, redesign the *initialization and operator scaling factors* analytically so every activation, weight, and gradient starts with `std ≈ 1` (unit variance) directly inside the sweet spot of `FP8`/`FP16`.

## Mechanism & Clean-Room Architecture

Assuming independent inputs of variance `1` (`Var(x) = 1`, `Var(g) = 1`), apply exact closed-form scaling constants to each primitive op so both its forward output and backward input gradients keep variance `1`:
- **Linear layer** (`y = x @ W^T`, `x` dim `fan_in`, `y` dim `fan_out`):
  - Initialize `W ~ N(0, 1)` (unit variance!).
  - Scale forward output by `1 / sqrt(fan_in)`.
  - Scale backward `dX` by `1 / sqrt(fan_out)` and `dW` by `1 / sqrt(batch_tokens)`.
  - Notice that in naive autodiff, forward and backward share the same scaling factor—Unit Scaling decouples them via a lightweight constraint/autograd wrapper using a geometric-mean or directional `constraint` factor.
- **Residual add** (`y = x + f(x)` with residual weight `τ`, e.g., `τ = 1/sqrt(2)` or depth-scaled `τ = 1/sqrt(L)`):
  - Forward: `y = sqrt(1 - τ^2) * x + τ * f(x)`.
  - Backward balances gradient variance identically without allowing residual stream magnitude to explode with depth `L`.
- **Scaled activations / softmax / LayerNorm**: multiply each non-linear op by the analytically computed scalar ensuring `E[f(z)^2] ≈ 1` for `z ~ N(0, 1)` (e.g., `SiLU(z)` second moment / mean-square `E[SiLU(z)^2]` is `~0.356`, so RMS-normalize by `1 / sqrt(0.356) ≈ 1.68`; note that centered variance `Var(SiLU(z))` is `~0.313` because `E[SiLU(z)] ≈ 0.207`).

```python
import math
import torch
import torch.nn.functional as F

class _UnitScaleConstraint(torch.autograd.Function):
    """Decouples forward scale from backward gradient scale analytically."""
    @staticmethod
    def forward(ctx, x: torch.Tensor, fwd_scale: float, bwd_scale: float):
        ctx.bwd_scale = bwd_scale
        return x * fwd_scale

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out * ctx.bwd_scale, None, None

def unit_scaled_linear(x: torch.Tensor, w: torch.Tensor, constraint: str = "mean") -> torch.Tensor:
    """Clean-room unit-scaled linear: w initialized ~ N(0, 1) (not Kaiming)."""
    # x: [M, K], w: [N, K]
    M = x.numel() // x.shape[-1]
    N, K = w.shape
    # Analytic factors: fwd ~ 1/sqrt(K), dX ~ 1/sqrt(N), dW ~ 1/sqrt(M)
    s_fwd = 1.0 / math.sqrt(K)
    s_dx = 1.0 / math.sqrt(N)
    s_dw = 1.0 / math.sqrt(M)
    # Apply asymmetric scale in x / w / output paths (simplified illustration)
    x_s = _UnitScaleConstraint.apply(x, 1.0, s_dx / s_fwd)
    w_s = _UnitScaleConstraint.apply(w, 1.0, s_dw / s_fwd)
    out = F.linear(x_s, w_s) * s_fwd
    return out
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Decoupled `fwd`/`bwd` scale constraints affect optimization dynamics**: Scaling `dW` differently from `dX` alters the effective gradient ratio across layers (and interacts with weight decay and optimizer momentum); with adaptive optimizers like AdamW, gradient-scale invariance absorbs constant multipliers, whereas **SGD/Muon** requires strict accounting of effective learning rates.
- **Residual scale drift over long runs**: Unit Scaling guarantees `std ≈ 1` *at initialization*, not at step `100,000`. As weights correlate during pre-training, residual activations and outlier channels can still drift far from `1.0`. Pair with `u-mup-unit-scaled-parametrization` or dynamic FP8 scaling (`mxfp8-microscaling-pretraining` / `fp8-delayed-vs-current-scaling-recipes`) on long horizons.
- **Weight initialization mismatch**: Do *not* drop `unit_scaled_linear` on top of standard PyTorch Kaiming/Xavier initialized weights—that double-scales by `1/K` and collapses outputs to zero immediately! Weights must be initialized at unit variance `std = 1.0` (with careful handling of `lm_head` and loss scale).
- **Custom ops silently break variance chains**: Any unscaled op (e.g., custom attention bias, unscaled SwiGLU, ad-hoc dropout) breaks the downstream variance-1 assumption without raising an error.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `weight_init_std` | `1.0` | Mandatory unit variance when using `unit_scaled_linear` |
| `residual_alpha` (`τ`) | `1 / sqrt(L)` or tuned | Balances branch vs skip variance across depth `L` |
| `constraint_mode` | `gmean` / `fwd` / `bwd` | Choose how to compromise when `fwd`, `dX`, and `dW` optimal scales disagree |
| `loss_scale` | `1.0` (none needed) | Eliminates manual FP16 GradScaler heuristics |
| `silu_scale` | `~1.68` | Analytic inverse RMS for `N(0,1)` input |

## 100-Step Smoke Test

- At **step 0** (before any optimizer update), print the `std()` of every major tensor (`x`, `q/k/v`, `attn_out`, `mlp_out`, `logits`) and their gradients (`dL/dx`, `dL/dw`). Every non-embedding tensor should fall cleanly within `[0.3, 3.0]`—zero tensors near `1e-5` or `1e3`.
- Track those same `std()` values at step 100 and step 1,000 to verify whether drift stays bounded inside your target low-precision format.

## When NOT to Use

- If you are retrofitting an existing production codebase with pretrained checkpoints—changing graph scale constants invalidates standard weight checkpoints unless carefully folded in.
- As a *sole* replacement for dynamic scaling on multi-trillion-token FP8/FP4 runs (still pair with current/blockwise/MXFP8 scaling to handle learned outliers).
- If using `torch.compile` with aggressive custom autograd hooks without verifying Triton fusion doesn't insert extra elementwise scale launches.
