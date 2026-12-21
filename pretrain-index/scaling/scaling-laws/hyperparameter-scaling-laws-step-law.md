---
id: hyperparameter-scaling-laws-step-law
name: Empirical Hyperparameter Scaling Laws (Step Law & DeepSeek LR/BS Power Laws)
category: scaling-laws
modalities:
  - text
  - multimodal
era: 2024
summary: "Predicts optimal AdamW peak learning rate eta(N, D) and global batch size B(D) directly as closed-form power laws from small-scale sweeps—validated across 3,700+ models in Step Law to within ~0.09% of exhaustive grid search without requiring full μP code rewrites."
optimizes:
  - compute-efficiency
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - Step Law
  - Predictable Scale
  - DeepSeek HP Scaling Law
  - LR/BS Power Law
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: config-only
symptoms_addressed:
  - hp-transfer-failure
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - chinchilla-isoflop-scaling
    - adamw-decoupled
    - critical-batch-size-and-batch-warmup
  conflicts_with: []
  evolved_from:
    - chinchilla-isoflop-scaling
observations:
  - source_label: "DeepSeek LLM Scaling Laws (Bi et al., DeepSeek-AI)"
    date: "2024-01"
    scale:
      params_total: "Small sweeps -> 7B / 67B"
      precision: "bf16"
    outcome: positive
    metric: "optimal_lr_and_batch_size"
    delta: "Fitted closed-form compute power laws eta_opt = 0.3118 * C^(-0.1250) and B_opt = 0.2920 * C^(0.3271), showing a wide near-optimal basin around predicted HPs"
    notes: "Showed optimal batch size grows steadily with compute while optimal LR decays slowly as C^(-0.125)."
    source_url: "https://arxiv.org/abs/2401.02954"
    locator: "Section 3.1, Figure 1-2"
  - source_label: "Predictable Scale: Part I, Step Law (Li et al., StepFun)"
    date: "2025-03"
    scale:
      params_total: "3,700+ LLMs across 100T total tokens (dense + MoE)"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_gap_vs_grid_search"
    delta: "Predicted optimal LR(N, D) and BS(D) to within ~0.09% of exhaustive grid-search loss across both dense and MoE models; proved optimal batch size depends primarily on dataset size D (nearly invariant to model size N!)"
    notes: "Also confirmed the HP loss landscape is smoothly convex, explaining why modest +/-30% LR deviations barely move final loss when weight decay and batch size are well-scaled."
    source_url: "https://arxiv.org/abs/2503.04715"
    locator: "Section 3-5, Figure 1-4"
sources:
  - title: "Predictable Scale: Part I, Step Law -- Optimal Hyperparameter Scaling Law in Large Language Model Pretraining"
    url: "https://arxiv.org/abs/2503.04715"
    kind: paper
  - title: "DeepSeek LLM: Scaling Open-Source Language Models with Longtermism"
    url: "https://arxiv.org/abs/2401.02954"
    kind: paper
---

## Mechanism

When scaling from a `300M / 10B` proxy run to a `32B / 6T` target run under Standard Parametrization, guessing peak LR and global batch size wastes millions of dollars. Empirical hyperparameter scaling laws fit explicit power laws directly to the convex `(LR, BS)` basin:
- **Optimal Batch Size `B_opt(D)` (Step Law key discovery):** Driven overwhelmingly by **token horizon `D`** (nearly independent of model size `N`!), scaling roughly as `B_opt ∝ D^0.38` (e.g., `~0.5M` tokens at `10B`, `~2M–4M` tokens at `1T`, `~8M–16M` tokens at `15T`).
- **Optimal Learning Rate `η_opt(N, D)`:** Decays smoothly with **both** model size `N` and token horizon `D` (`η_opt ∝ N^(-a) * D^(-b)` under SP; note even under `mup-and-completep`, optimal LR still decays mildly with `D`!).

## Minimal Clean-Room Pseudocode

```python
# DeepSeek LLM (2024) compute-indexed HP estimator (C in FLOPs = 6 * N * D)
def deepseek_hp_estimate(params_N: float, tokens_D: float) -> dict[str, float]:
    C = 6.0 * params_N * tokens_D
    lr_opt = 0.3118 * (C ** -0.1250)
    bs_tokens_opt = 0.2920 * (C ** 0.3271)
    return {"peak_lr": lr_opt, "global_batch_tokens": bs_tokens_opt}
```

## Hyperparameter Knobs & Safe Defaults

- **Square-root LR scaling with batch size:** When forced to deviate from `B_opt` (e.g., fixed cluster size), scale AdamW LR roughly as `sqrt(B / B_opt)` inside the linear-noise regime (`B <= B_crit`), **not** linearly (`B / B_opt`), which overshoots and spikes!
- **Complements μP (`mup-and-completep`):** Use μP to eliminate the `N` dependence of LR, and Step Law / DeepSeek power laws to set the `D`-dependent global batch size and horizon LR adjustment!

## 100-Step Smoke Test

- Run a tiny 3-point LR sweep (`0.5×, 1.0×, 2.0×` predicted `peak_lr`) at a `150M` proxy matching your target `D/N` ratio: confirm `1.0×` lands cleanly inside the flat bottom of the convex U-curve before launching the full cluster run.

## Tradeoffs, Failure Modes & Scale Behavior

- Fitted constants (`0.3118`, etc.) shift slightly across optimizers (`muon-optimizer` vs `adamw-decoupled`), architectures (dense vs MoE), and tokenizers—re-fit the prefactor on 2 small scales (`150M` and `500M`) while keeping the universal exponents!
