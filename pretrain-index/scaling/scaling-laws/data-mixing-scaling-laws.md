---
id: data-mixing-scaling-laws
name: "Data Mixing Laws for Domain Proportion Prediction"
category: scaling-laws
modalities:
  - text
  - multimodal
era: 2024
summary: "Fits an offline parametric law mapping domain-mixture weights (web, code, books, math, etc.) to validation loss across small proxy runs, nested jointly with (N, D) scaling laws. Enables predicting and optimizing pre-training data diets before committing frontier compute, complementing iterative online reweighting methods."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Data Mixing Laws
  - Domain Mixture Scaling Law
  - Offline Mixture Optimization
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires:
    - chinchilla-isoflop-scaling
  synergizes_with:
    - automated-domain-mixing-doremi-regmix
    - online-dynamic-data-mixing
    - continual-pretraining-replay-and-scheduling
  conflicts_with: []
  evolved_from:
    - automated-domain-mixing-doremi-regmix
observations:
  - source_label: "Ye et al. (Data Mixing Laws)"
    date: "2024-03"
    scale:
      params_total: "proxy-to-1B+ validation"
    outcome: positive
    metric: "loss_prediction_across_domain_mixtures"
    delta: "Accurately predicted validation loss of unseen domain mixture ratios across multiple domains using an offline parametric law fitted on a small grid of proxy runs, nested inside (N, D) scaling laws"
    notes: "Showed optimal domain ratios can be derived directly by optimizing the fitted loss predictor offline rather than running costly brute-force grid searches or modifying the training loop with online reweighting."
    source_url: "https://arxiv.org/abs/2403.16952"
    locator: "Abstract & Data Mixing Law Formulation / Experiments"
assumptions:
  relies_on:
    - "Cleanly separated, stationary corpus domains with consistent filtering and deduplication across the proxy grid and full run"
    - "Smooth cross-domain loss response over the simplex of mixture proportions r (with sum r_i = 1)"
  why_it_stalled: "Optimal mixtures discovered at tiny proxy scale and low token budgets can drift at larger scale, heavier overtraining (data repetition), or after changing tokenizers; cross-domain transfer/synergy terms also scale poorly if the number of domains K grows very large without sparse/low-rank regularization."
sources:
  - title: "Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance"
    url: "https://arxiv.org/abs/2403.16952"
    kind: paper
---

## Problem & Motivation

Choosing domain proportions `r = (r_1, ..., r_K)` (`sum r_i = 1`) across web crawl, code, Wikipedia, books, academic papers, and math is one of the highest-leverage levers in LLM pre-training. Brute-force grid searches explode exponentially with the number of domains `K`, while online reweighting methods (`automated-domain-mixing-doremi-regmix`, `online-dynamic-data-mixing`) alter training-loop dynamics and can over-allocate tokens to noisy/unlearnable domains.

**Data Mixing Laws** (Ye et al., 2024) solve mixture selection *offline*: train a small, diverse set of proxy models covering the mixture simplex, fit a smooth predictive equation mapping mixture proportions `r` (plus `N` and `D`) to per-domain or aggregate validation loss, and optimize `r*` mathematically before launching the main run.

## Mechanism & Clean-Room Architecture

For a mixture weight vector `r` over `K` domains (`r_i >= 0, sum(r_i) = 1`), model each target domain `j`'s validation loss as an exponential-plus-constant function of the linear mixture interactions (reflecting both self-domain data volume and cross-domain transfer):

$$
L_j(r) = c_j + k_j \exp\left(\sum_{i=1}^{K} t_{j,i} \, r_i\right)
$$

where:
- `c_j`: irreducible loss floor for domain `j`.
- `k_j > 0`: reducible loss scale.
- `t_{j,i}`: fitted transfer affinity from training domain `i` to validation domain `j` (typically negative for helpful domains, near zero for unrelated ones).

Because the law nests naturally with standard `(N, D)` scaling laws (fitting `L(N, D, r)` jointly or verifying rank preservation across 2–3 scales), you can:
1. Sample `M` diverse mixtures (e.g., Dirichlet/Latin-hypercube designs, including corner-heavy mixtures so every domain gets wide leverage).
2. Train cheap proxy runs (e.g., `100M–1B` params) on each mixture and record final per-domain validation losses `L_j`.
3. Fit `(c_j, k_j, t_{j,:})` via constrained regression with held-out cross-validation.
4. Solve `min_{r in simplex} sum_j w_j L_j(r)` (subject to optional repetition caps `r_i * D <= epoch_cap * |D_i|` from `data-constrained-epoch-scaling`!) to obtain `r*`.

```python
import numpy as np
from scipy.optimize import minimize

def fit_domain_mixing_law(R: np.ndarray, losses: np.ndarray, l2_reg: float = 1e-4):
    """Clean-room fit of L_j(r) = c + k * exp(r @ t) for a single target domain.

    Args:
        R: [M, K] mixture proportion matrix (rows sum to 1).
        losses: [M] observed validation losses for target domain j.
    """
    M, K = R.shape
    c0 = float(losses.min() * 0.8)
    k0 = float(max(losses.mean() - c0, 0.1))
    theta0 = np.concatenate(([c0, k0], np.zeros(K)))

    def objective(theta):
        c, k, t = theta[0], theta[1], theta[2:]
        pred = c + k * np.exp(np.clip(R @ t, -10.0, 10.0))
        mse = np.mean((pred - losses) ** 2)
        return mse + l2_reg * np.sum(t ** 2)

    bounds = [(0.0, losses.min() * 0.999), (1e-6, None)] + [(-10.0, 10.0)] * K
    res = minimize(objective, theta0, method="L-BFGS-B", bounds=bounds)
    return res.x[0], res.x[1], res.x[2:]

def optimize_mixture(models_params: list[tuple[float, float, np.ndarray]], target_weights: np.ndarray):
    """Optimize simplex mixture r* given fitted (c_j, k_j, t_j) per target domain."""
    K = models_params[0][2].shape[0]
    r0 = np.ones(K) / K

    def loss_fn(r):
        total = 0.0
        for w_j, (c, k, t) in zip(target_weights, models_params):
            total += w_j * (c + k * np.exp(np.clip(r @ t, -10.0, 10.0)))
        return total

    cons = {"type": "eq", "fun": lambda r: np.sum(r) - 1.0}
    bounds = [(0.0, 1.0)] * K
    return minimize(loss_fn, r0, method="SLSQP", bounds=bounds, constraints=cons).x
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Forgetting the data-repetition constraint**: An unconstrained simplex optimizer happily assigns `r_math = 0.25` on a `10T`-token run when your math corpus only has `50B` unique tokens (`50×` repetition!), destroying real generalization. Always add hard upper bounds `r_i <= max_epochs_i * |D_i| / D_total` informed by `data-constrained-epoch-scaling`.
- **Uniform proxy sampling lacks corner leverage**: Randomly sampling near the center of the simplex fails to identify cross-domain transfer coefficients `t_{j,i}` cleanly; include sparse/extreme mixtures (high single-domain weight) in your proxy set.
- **Target weights `w_j` encode your real objective**: Optimizing unweighted average validation loss treats web noise equally with code and reasoning; set `w_j` deliberately or optimize against a curated evaluation suite (`domain-stratified-perplexity-paloma`).
- **Two-stage drift (main run vs annealing)**: Mixtures optimal for *loss at the end of a short proxy run* may differ from the best *base-phase* mixture when you plan an aggressive high-quality cooldown (`mid-training-annealing-cooldown`). Test sensitivity on at least 2 scales before locking a frontier diet.
- **Tokenizer & dedup coupling**: Changing deduplication thresholds or tokenizer fertility changes bytes-per-token across domains—always refit (or report target losses in **BPB**, not raw token CE!).

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `num_proxy_mixtures (M)` | `~20–50` runs | Rule of thumb: `>= 3×–5×` the number of domains `K` |
| `l2_reg` on `t_{j,i}` | `1e-4 – 1e-2` | Prevents wild negative/positive cancellation on correlated domains |
| `epoch_cap` | `<= 4` epochs per domain | Hard upper bound on `r_i` to prevent overfitting small high-quality pools |
| `eval_metric` | Per-domain BPB / val loss | Keep tokenizer-invariant when mixing multilingual/code corpora |

## 100-Step Smoke Test

- Verify **leave-one-mixture-out cross-validation** across your proxy runs: predicted loss ordering should achieve high Spearman rank correlation (`> 0.9`) with actual held-out proxy runs.
- Run one **confirmation proxy** at the predicted optimum `r*` (not just relying on the curve!) and confirm it actually beats the best mixture in your original grid.

## When NOT to Use

- When your dataset is only `1–2` homogeneous domains (a simple 1D sweep is faster and cleaner).
- When domain proportions change dynamically during training (e.g., staged curriculum or online bandit mixing—use `online-dynamic-data-mixing` instead).
- When optimizing directly for brittle downstream QA metrics that don't correlate tightly with per-domain validation loss (see `observational-and-downstream-scaling-laws`).
