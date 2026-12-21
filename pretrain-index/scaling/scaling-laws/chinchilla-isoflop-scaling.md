---
id: chinchilla-isoflop-scaling
name: Chinchilla Compute-Optimal Scaling Laws (IsoFLOP Curves & D ≈ 20N)
category: scaling-laws
modalities:
  - modality-agnostic
era: 2022
summary: "Establishes that for a fixed training FLOP budget C ≈ 6ND, optimal dense model parameters N and training tokens D should scale nearly equally (N ∝ C^0.5, D ∝ C^0.5, roughly 20 tokens per parameter), correcting Kaplan's under-trained 2020 scaling exponents."
optimizes:
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Chinchilla Scaling
  - IsoFLOP Scaling Law
  - Kaplan vs Chinchilla
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - downstream-inference
blast_radius: config-only
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - hyperparameter-scaling-laws-step-law
    - bpb-and-scaling-ladder-evals
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Training Compute-Optimal LLMs / Chinchilla (Hoffmann et al., DeepMind, NeurIPS 2022)"
    date: "2022-03"
    scale:
      params_total: "70M -> 70B (Chinchilla 70B @ 1.4T tokens vs Gopher 280B @ 300B)"
      tokens: "5B -> 1.4T"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_and_mmlu"
    delta: "Chinchilla 70B trained on 4.67x more data (1.4T vs 300B) at equal training FLOPs beat 4x larger Gopher 280B across MMLU (+7% avg) and every downstream benchmark"
    notes: "Showed Kaplan et al. (2020) under-estimated optimal token scaling because Kaplan did not match LR cosine decay horizon to each run's token budget and excluded embedding params!"
    source_url: "https://doi.org/10.52202/068431-2176"
    locator: "Section 3-4, Table 1-3, Figure 2"
  - source_label: "Chinchilla Scaling: A Replication Attempt (Besiroglu et al., Epoch AI)"
    date: "2024-04"
    scale:
      params_total: "Re-fit of Chinchilla Approach 3 parametric data"
      precision: "analysis"
    outcome: mixed
    metric: "fitted_exponents"
    delta: "Confirmed the core ~20 tokens/param rule but corrected Hoffmann Approach 3's confidence intervals and exact parametric constants (A, B, alpha, beta)"
    notes: "Important caveat: exact optimal D/N ratio shifts with data quality (higher quality favors slightly larger N; DeepSeek LLM found 0.52/0.48), vocab size, and architecture."
    source_url: "https://arxiv.org/abs/2404.10102"
    locator: "Section 2-3, Table 1"
sources:
  - title: "Training Compute-Optimal Large Language Models"
    url: "https://doi.org/10.52202/068431-2176"
    kind: paper
  - title: "Scaling Laws for Neural Language Models (Kaplan et al.)"
    url: "https://arxiv.org/abs/2001.08361"
    kind: paper
  - title: "Chinchilla Scaling: A replication attempt"
    url: "https://arxiv.org/abs/2404.10102"
    kind: paper
---

## Mechanism

Loss as a function of non-embedding parameters `N` and training tokens `D` follows a predictable irreducible-plus-power-law frontier:

```
L(N, D) = E + A / N^alpha + B / D^beta
```

With `C ≈ 6 N D` training FLOPs, minimizing `L(N, D)` subject to fixed `C` yields `N_opt ∝ C^a` and `D_opt ∝ C^b` with `a ≈ b ≈ 0.50` (`D_opt ≈ 20 * N_opt`). The cleanest empirical way to measure your own stack's `(a, b)`—without trusting generic constants—is **Approach 2 (IsoFLOP Curves)**: pick 4–5 fixed FLOP budgets (`e.g. 1e18, 3e18, 1e19, 3e19`), sweep 5–7 model sizes `N` at each budget (always decaying LR cleanly to the end of each run via `wsd-schedule` or matched cosine!), fit a parabola `L(log N)` at each `C`, and regress `log N_min(C)` against `log C`.

## Minimal Clean-Room Pseudocode

```python
import numpy as np

def fit_isoflop_parabola(log_N: np.ndarray, val_loss: np.ndarray) -> float:
    # Fit L = c2 * (log N)^2 + c1 * (log N) + c0 -> optimal log N = -c1 / (2 * c2)
    c2, c1, _ = np.polyfit(log_N, val_loss, deg=2)
    if c2 <= 0:
        raise ValueError("Non-convex IsoFLOP slice; widen N sweep range or check HP tuning")
    return float(np.exp(-c1 / (2.0 * c2)))
```

## Hyperparameter Knobs & Safe Defaults

- **Why Kaplan (2020) got it wrong (classic methodology trap!):** Never extract IsoFLOP points from intermediate checkpoints along a *single* cosine run! Every point `(N, D)` on an IsoFLOP curve MUST be evaluated **after a complete cooldown** matched to `D` (or branched off `wsd-schedule`), and MUST use properly scaled LR/BS (`hyperparameter-scaling-laws-step-law` or `mup-and-completep`).
- **Count ALL active FLOPs (including embeddings and `O(S^2)` attention):** For short-context large models `6ND` is accurate; for small models (`<500M`) with large vocab (`128K`) or long contexts (`>= 32K`), use exact FLOP accounting `6 * N_non_emb * D + 6 * V * d * D + 6 * L * d * S * D` with causal masking (`0.5×` of the unmasked `12 * L * d * S * D` bidirectional attention term; DeepSeek LLM showed `6ND` skews small-scale IsoFLOP fits!).

## 100-Step Smoke Test

- Plot your 5-point IsoFLOP slice at a cheap compute budget (`1e18` FLOPs): it MUST form a smooth U-shaped parabola with a clear interior minimum `N_min`; if the curve is monotonically tilted to one edge, either your `N` sweep is off-center or LR wasn't tuned across `N`.

## Tradeoffs, Failure Modes & Scale Behavior

- Chinchilla (`20N`) minimizes **training FLOPs only**—it ignores inference cost! When a model will serve billions of queries, you almost always want `overtraining-inference-optimal-scaling` (`100N–2000N` tokens).
