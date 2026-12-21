---
id: automated-domain-mixing-doremi-regmix
name: Automated Data Mixture Optimization (DoReMi & RegMix)
category: data-mixing-curriculum
modalities:
  - text
  - multimodal
era: 2023
summary: "Replaces hand-tuned domain sampling weights with proxy-scale optimization—either minimax Group-DRO excess-loss reweighting (DoReMi) or fitting a regression surrogate across hundreds of tiny 1M-parameter runs (RegMix)—lifting downstream performance across 1000x larger target runs."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - DoReMi
  - RegMix
  - Proxy-Scale Data Mixing
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - model-based-quality-filtering
    - mid-training-annealing-cooldown
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "DoReMi: Optimizing Data Mixtures (Xie et al., Stanford, NeurIPS 2023)"
    date: "2023-05"
    scale:
      params_total: "280M proxy -> 8B target (Pile 22 domains)"
      precision: "bf16"
    outcome: positive
    metric: "downstream_accuracy_and_speedup"
    delta: "Reached baseline 8B accuracy with 2.6x fewer training steps and +6.5% average few-shot downstream lift over uniform/default Pile weights"
    notes: "Downweights overly noisy or already-saturated domains via excess loss over a reference model; sensitive to reference model quality."
    source_url: "https://doi.org/10.52202/075280-3059"
    locator: "Section 3-5, Table 1-2"
  - source_label: "RegMix: Data Mixture as Regression (Liu et al., ICLR 2025)"
    date: "2024-07"
    scale:
      params_total: "512x 1M proxies (1B tok) -> 1B-7B target (25B-100B tok)"
      precision: "bf16"
    outcome: positive
    metric: "downstream_eval_and_tuning_cost"
    delta: "Matched or outperformed DoReMi and human-tuned mixtures while using ~10% of DoReMi's proxy compute; revealed cleaned web text carries higher marginal synergy with downstream tasks than intuition predicts"
    notes: "Fits LightGBM regression over random Dirichlet-sampled domain mixes and evaluates predicted optimum on target validation domains."
    source_url: "https://arxiv.org/abs/2407.01492"
    locator: "Section 3-5, Table 1-3"
sources:
  - title: "DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining"
    url: "https://doi.org/10.52202/075280-3059"
    kind: paper
  - title: "RegMix: Data Mixture as Regression for Language Model Pre-training"
    url: "https://arxiv.org/abs/2407.01492"
    kind: paper
---

## Mechanism

Choosing what fraction of tokens to sample from web crawl, code, math, books, Wikipedia, papers, and Q&A is non-linear: adding too much code or Wikipedia starves broad world knowledge, while too little harms reasoning.
- **DoReMi (2023):** Trains a small reference model on initial weights `α_0`, then trains a proxy model with Group DRO that dynamically upweights whichever domain `k` currently has the highest **excess loss** (`L_proxy(k) - L_ref(k)`), then averages the domain weights across steps for the large run.
- **RegMix (2024/2025 — simpler & cheaper!):** Samples `~512` random mixture vectors `w` from a Dirichlet distribution, trains tiny `1M–10M` parameter proxy models for `~1B` tokens each (dirt cheap in parallel!), fits a **LightGBM regression model** mapping `w -> target_validation_loss`, and searches the surrogate over `100K` candidate mixtures to pick the optimal `w*`!

## Minimal Clean-Room Pseudocode

```python
import numpy as np

def sample_dirichlet_mixtures(num_domains: int, num_runs: int = 256, alpha: float = 1.0, seed: int = 42):
    # RegMix Stage 1: generate diverse candidate domain weight vectors on the simplex
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(num_domains, alpha), size=num_runs)
```

## Hyperparameter Knobs & Safe Defaults

- **Use `RegMix` over `DoReMi` for fast agentic workflows:** RegMix has zero adversarial minimax instability, trivially parallelizes across tiny 1M–30M proxy runs, and explicitly optimizes your chosen validation target (e.g., Pile-CC + Math + Code + Reasoning BPB).
- **Rank correlation sanity check:** Before trusting a `1M` proxy mix for a `7B+` run, verify Spearman rank correlation (`rho > 0.85`) across 5 candidate mixes at `1M` vs `150M`!

## 100-Step Smoke Test

- Verify the dataloader's empirical token mix over the first 1,000 steps matches your target weight vector `w*` within `±1%` (a common bug is weighting by *document count* instead of *token count*, which massively over-samples short tweets/FAQs and starves long books/code!).

## Tradeoffs, Failure Modes & Scale Behavior

- Static mixtures found by DoReMi/RegMix are still suboptimal compared to **two-stage / dynamic curricula**: use RegMix to set the main broad-pretraining stage, then shift aggressively toward high-signal domains during `mid-training-annealing-cooldown`.
- **Epoch-cap constraint:** Never let RegMix assign a huge weight (`e.g. 20%`) to a tiny domain (`e.g. 10B` tokens) on a `10T` run without capping repetition via `data-constrained-epoch-scaling` (`<= 4 epochs`)!
