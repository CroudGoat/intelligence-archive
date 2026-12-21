---
id: broken-neural-scaling-laws
name: "Broken Neural Scaling Laws (BNSL) for Inflections & Double Descent"
category: scaling-laws
modalities:
  - modality-agnostic
  - text
  - vision
era: 2022
summary: "Replaces rigid monotonic unbroken power laws with a smoothly broken power-law functional form containing transition locations and sharpness parameters. Accurately fits and extrapolates non-monotonic curves including double descent, sharp arithmetic/algorithmic inflections, and zero-shot or fine-tuning regime shifts."
optimizes:
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - BNSL
  - Broken Power-Law Scaling
  - Smoothly Broken Power Law
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: config-only
symptoms_addressed:
  - val-downstream-mismatch
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - chinchilla-isoflop-scaling
    - observational-and-downstream-scaling-laws
    - bpb-and-scaling-ladder-evals
  conflicts_with: []
  evolved_from:
    - chinchilla-isoflop-scaling
observations:
  - source_label: "Caballero et al. (Broken Neural Scaling Laws)"
    date: "2022-10"
    scale:
      params_total: "cross-domain scaling ladders"
    outcome: positive
    metric: "extrapolation_accuracy_across_inflections"
    delta: "Smoothly broken power laws accurately capture and extrapolate non-monotonic scaling behaviors (double descent, sharp capability inflections, and plateaus) where unbroken power laws fail"
    notes: "Validated across diverse benchmarks spanning vision, language, arithmetic, and reinforcement learning."
    source_url: "https://arxiv.org/abs/2210.14891"
    locator: "Abstract & Functional Form / Experiments"
  - source_label: "ethancaballero/broken_neural_scaling_laws"
    date: "2022"
    scale:
      params_total: "fitting library"
    outcome: positive
    metric: "open_source_implementation"
    delta: "Provides reference fitting code for single- and multi-break BNSL curves"
    source_url: "https://github.com/ethancaballero/broken_neural_scaling_laws"
    locator: "Repository README"
assumptions:
  relies_on:
    - "Dense scaling ladder observations spanning at least one side of each modeled inflection/break point"
    - "Careful parameter initialization and regularization to avoid overfitting sparse noisy measurements"
  why_it_stalled: "Extra free parameters (break locations d_i, slopes c_i, sharpness f_i) make nonlinear least-squares fits highly sensitive to initialization; on sparse ladders with only 4-6 points, unconstrained BNSL can hallucinate fake inflections or produce wild extrapolations compared to simpler unbroken power laws."
sources:
  - title: "Broken Neural Scaling Laws"
    url: "https://arxiv.org/abs/2210.14891"
    kind: paper
  - title: "ethancaballero/broken_neural_scaling_laws"
    url: "https://github.com/ethancaballero/broken_neural_scaling_laws"
    kind: repository
---

## Problem & Motivation

Standard neural scaling laws fit an unbroken power law `y(x) = a + b x^{-c}` against compute, model size, or tokens. While remarkably accurate for aggregate next-token cross-entropy loss across mid-range scales, unbroken power laws break down whenever the evaluation curve bends, flattens, jumps, or reverses:
- **Double descent** (loss rises temporarily near the interpolation threshold before falling again).
- **Sharp emergent-looking inflections** on algorithmic, arithmetic, or multi-step reasoning tasks where error stays flat near random guessing and then drops steeply.
- **Saturating plateaus** approaching irreducible entropy or benchmark ceilings.

**Broken Neural Scaling Laws (BNSL)** generalize power-law fitting using a smoothly broken functional form borrowed from astrophysics, enabling one unified equation to represent straight power laws, single bends, double descent, and multi-stage inflections.

## Mechanism & Clean-Room Architecture

Given a scaling resource variable `x` (compute `C`, parameters `N`, or tokens `D`) and metric `y(x)` (error/loss), a BNSL with `n` breaks is:

$$
y(x) = a + \left(b x^{-c_0}\right) \prod_{i=1}^{n} \left(1 + \left(\frac{x}{d_i}\right)^{1/f_i}\right)^{-c_i \cdot f_i}
$$

- `a`: asymptotic irreducible offset (floor as `x -> ∞`).
- `b, c_0`: amplitude and initial log-log slope before the first break.
- `d_i`: break location (scale `x` where the `i`-th transition occurs).
- `c_i`: slope change across break `i` (can be negative to model temporary rises such as double descent!).
- `f_i`: transition sharpness (`f_i -> 0` yields a sharp piecewise-linear hinge on a log-log plot; larger `f_i` yields a smooth bend).

When `n = 0`, BNSL collapses identically to a classic unbroken power law. Fitting is performed in **log-space** (`log y` vs `log x`) via multi-start nonlinear least squares (e.g., `scipy.optimize.curve_fit` or L-BFGS / Adam with Huber loss), validating break count `n` strictly on held-out largest-scale points.

```python
import numpy as np

def bnsl_eval(x: np.ndarray, a: float, b: float, c0: float, breaks: list[tuple[float, float, float]]) -> np.ndarray:
    """Clean-room Broken Neural Scaling Law (BNSL) evaluation.

    Args:
        x: Positive resource values (compute, params, or tokens).
        a: Asymptotic floor/offset.
        b: Amplitude multiplier.
        c0: Initial power-law decay exponent.
        breaks: List of (d_i, c_i, f_i) tuples for break location, slope delta, sharpness.
    """
    y = b * np.power(x, -c0)
    for d_i, c_i, f_i in breaks:
        # Compute in log-space for numerical stability across wide x/d_i ratios
        ratio_log = np.log(np.maximum(x, 1e-30) / d_i) / max(f_i, 1e-4)
        log_term = -c_i * f_i * np.logaddexp(0.0, ratio_log)
        y = y * np.exp(log_term)
    return a + y
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Cannot predict an unseen break before entering it**: BNSL fits bends *once data begins entering the transition region*—it cannot foresee an abrupt future inflection from points solely on the flat pre-transition plateau!
- **Overfitting sparse ladders**: Fitting `n = 2` breaks (`9` free parameters!) to `6–8` data points achieves near-zero training error while exploding wildly at `10×` extrapolated scale. Always enforce **leave-largest-scale-out** cross-validation and penalize unnecessary breaks via BIC/AIC.
- **Overflow in `(x / d_i)^(1/f_i)`**: Naive power computation overflows `float64` when `f_i` is small (sharp break) and `x >> d_i`. Always evaluate `(1 + (x/d_i)^(1/f_i))` using `logaddexp(0, log(x/d_i)/f_i)` as shown above.
- **Initialization sensitivity**: Multi-start fitting (`100+` random seeds in log-parameter space) is mandatory; gradient-based fitting from a single initial guess routinely collapses onto bad local minima where `d_i` drifts outside the data range.
- **Connect to downstream reliability**: Remember `observational-and-downstream-scaling-laws`—even smooth broken fits on noisy downstream benchmarks can mislead resource allocation if underlying benchmark variance is high.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `n_breaks` | `0` or `1` | Prefer `n = 1` over `n >= 2` unless ladder has `> 12–15` clean points |
| `fit_space` | `log(y)` with Huber/MSE loss | Prevents tiny-loss large-scale points from being ignored |
| `f_i` (sharpness) | Bounded positive (e.g., `[0.05, 2.0]`) | Tiny `f_i` overfits noise into fake step functions |
| `num_restarts` | `100–500` random starts | Essential for non-convex break location `d_i` |
| `cv_scheme` | Leave-largest-scale-out | Never select `n_breaks` solely by in-sample `R^2` |

## 100-Step Smoke Test

- Verify synthetic recovery: generate noisy points from a known 1-break curve, confirm your fitter recovers `(a, b, c0, d_1, c_1, f_1)` and beats an unbroken power law on held-out right-tail points.
- On your real scaling ladder, compare `n = 0`, `n = 1`, and `n = 2` using **held-out prediction error on the largest 20–30% of runs** (never in-sample residual alone).

## When NOT to Use

- When your scaling ladder has fewer than `~8` data points—stick to a constrained unbroken power law or Chinchilla fit.
- For smooth next-token validation cross-entropy well inside the log-linear power-law regime where adding `3+` extra free parameters only inflates extrapolation variance.
- To justify speculative extrapolations past an inflection that has zero observed points past the bend.
