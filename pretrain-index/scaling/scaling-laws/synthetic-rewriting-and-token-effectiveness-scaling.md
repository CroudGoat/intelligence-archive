---
id: synthetic-rewriting-and-token-effectiveness-scaling
name: "Compute-Data (CD) & Synthetic Rewriting Scaling Laws"
category: scaling-laws
modalities:
  - text
  - modality-agnostic
era: 2026
summary: "Unifies compute-optimal and data-optimal scaling laws via a non-constant token-effectiveness function eta (CD scaling) and models optimal synthetic rewrite fractions while explicitly charging rewrite-generation FLOPs, showing a 22B model trained with 32% rewrites predicts loss within 1.1% and surpasses its rewriter on web domains at 1/10th the rewriter's compute."
optimizes:
  - compute-efficiency
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Compute-Data Scaling Laws
  - CD Scaling Laws
  - Synthetic Rewriting Scaling Laws
  - Token Effectiveness Scaling
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - compute-efficiency
blast_radius: config-only
symptoms_addressed:
  - late-stage-plateau
  - hp-transfer-failure
edges:
  requires:
    - chinchilla-isoflop-scaling
  synergizes_with:
    - data-constrained-epoch-scaling
    - synthetic-textbook-rephrasing
    - overtraining-inference-optimal-scaling
  conflicts_with: []
  evolved_from:
    - data-constrained-epoch-scaling
observations:
  - source_label: "Bridging Compute- and Data-Optimal Pretraining (Qin et al., 2026)"
    date: "2026-07"
    scale:
      params_total: "14M - 600M (Dolma-3)"
    outcome: positive
    metric: "token_effectiveness_eta_fit"
    delta: "Fitted non-constant token-effectiveness eta for multi-epoch repetition and paraphrasing across 14M-600M models; eta depends jointly on model size, tokens-per-parameter ratio, and derived-data volume and saturates as corpus expands"
    notes: "Partitions pre-training into compute-bound, data-bound, and model-bound regimes."
    source_url: "https://arxiv.org/abs/2607.25271"
    locator: "Abstract, Sections 2-5"
  - source_label: "Rewriting Scaling Laws for Synthetic Data (Roberts et al., 2026)"
    date: "2026-10"
    scale:
      params_total: "Fitted smaller ladder, extrapolated 33x FLOPs to 22B"
      precision: "bf16"
    outcome: positive
    metric: "loss_forecast_and_optimal_rewrite_fraction"
    delta: "Optimal compute-charged rewrite fraction rises from <10% at 3e18 FLOPs to 32% at 1e22 FLOPs; 22B extrapolation landed within 1.1% of predicted loss and beat its rewriter in BPB on several web domains at 1/10th the rewriter's training compute"
    notes: "In the data-limited regime, same-size self-rewrites beat natural-data-only runs at every model size up to 3B."
    source_url: "https://arxiv.org/abs/2610.31867"
    locator: "Abstract, Sections 2-6"
assumptions:
  relies_on:
    - "Grounded rewriting of real source documents rather than ungrounded prompt-only synthetic generation"
    - "Explicit FLOP accounting that charges rewrite-generation inference compute against the total budget"
  why_it_stalled: "Classical Chinchilla and early data-constrained laws treated repeated or synthetic tokens as either identical to fresh tokens or governed by a single constant decay factor, ignoring how rewriter compute shifts optimal ratios with scale."
sources:
  - title: "Bridging Compute- and Data-Optimal Pretraining"
    url: "https://arxiv.org/abs/2607.25271"
    kind: paper
  - title: "Rewriting Scaling Laws for Synthetic Data with Compute and Data Constraints"
    url: "https://arxiv.org/abs/2610.31867"
    kind: paper
---

## Mechanism

Classical `chinchilla-isoflop-scaling` assumes unlimited fresh data, while `data-constrained-epoch-scaling` introduces static epoch-decay factors for repeated natural tokens. Two 2026 scaling-law frameworks generalize this to modern **derived data** (multi-epoch repetition and LLM-grounded synthetic rewrites):

1. **Compute-Data (CD) Scaling Laws:** Defines a **token-effectiveness function** $\eta \in [0, 1]$ converting derived tokens $D_{\text{derived}}$ into equivalent fresh tokens $D_{\text{eff}}$:

$$
D_{\text{eff}} = D_{\text{fresh}} + \eta(N, D/N, D_{\text{derived}}) \cdot D_{\text{derived}}
$$

Empirical fits on Dolma-3 (`14M–600M`) show $\eta$ is non-constant: it varies jointly with model size $N$, tokens-per-parameter ratio $D/N$, and derived-data volume, saturating as corpus size grows.

2. **Compute-Charged Rewriting Scaling Laws:** Predicts final loss from model size, total tokens, rewrite fraction $r$, and natural-data epochs **while explicitly charging the FLOPs spent generating rewrites** against total compute $C$. Even after paying generation compute, the optimal rewrite fraction increases with scale (`<10%` at $3 \times 10^{18}$ FLOPs to `32%` at $10^{22}$ FLOPs).

## Minimal Clean-Room Pseudocode

```python
def effective_unique_tokens(n_fresh: float, n_derived: float, eta: float) -> float:
    """CD-scaling effective token count: eta in [0, 1] discounts derived/repeated tokens."""
    eta = max(0.0, min(1.0, eta))
    return n_fresh + eta * n_derived

def compute_charged_rewrite_tokens(
    compute_budget: float,
    n_params: float,
    rewrite_frac: float,
    rewrite_flops_per_tok: float,
) -> tuple[float, float]:
    """Allocates total FLOPs C between training tokens (6*N*D) and generating r*D rewrite tokens."""
    train_flops_per_tok = 6.0 * n_params
    eff_flops_per_tok = train_flops_per_tok + rewrite_frac * rewrite_flops_per_tok
    d_total = compute_budget / eff_flops_per_tok
    return d_total * (1.0 - rewrite_frac), d_total * rewrite_frac
```

## Hyperparameter Knobs & Safe Defaults

- **Compute-limited rewrite fraction:** Budget `<10%` at tiny proxy runs (`~3e18` FLOPs) and scale upward toward `~30%` as total run compute approaches `1e22` FLOPs (always deducting rewriter inference FLOPs unless amortized across multiple downstream student runs).
- **Data-limited self-rewriting:** When unique natural tokens are exhausted and no stronger external rewriter exists, rewriting seed documents with a same-size model pretrained on that seed set can outperform repeated natural-data epochs alone (validated up to `3B`).
- **Evaluate per domain:** Measure validation BPB on held-out natural web domains separately from synthetic-style evals to verify the student genuinely improves over the rewriter rather than overfitting to rewrite style.

## 100-Step Smoke Test

- Verify exact FLOP accounting on paper and in your budget script: `6 * N * (D_nat + D_rw) + D_rw * FLOPs_per_gen_tok <= C_budget`, and confirm `D_rw` is non-zero only after a clean deduplicated natural seed shard is locked.
- Run a small ladder comparing `r = 0.0`, `0.15`, and `0.30` at equal *total* FLOPs (including rewrite inference) before extrapolating to multi-node scale.

## Tradeoffs, Failure Modes & Scale Behavior

- **Ignoring rewriter amortization:** A one-off small training run rarely pays back the inference cost of a huge external rewriter, whereas frontier labs amortizing one rewritten corpus across dozens of runs shift the optimal rewrite fraction strongly upward.
- **Unbounded multi-generation collapse:** Both papers test single-generation grounded rewriting of real corpora; recursive rewriting of synthetic-on-synthetic data remains risky outside grounded anchors.
