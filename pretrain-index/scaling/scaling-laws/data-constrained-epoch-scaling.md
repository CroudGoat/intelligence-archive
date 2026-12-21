---
id: data-constrained-epoch-scaling
name: Data-Constrained Scaling Laws (The 4-Epoch Soft Ceiling)
category: scaling-laws
modalities:
  - text
  - vision
  - multimodal
era: 2023
summary: "Quantifies the diminishing value of repeating unique pre-training tokens across multiple epochs, showing that repeating data up to ~4 epochs yields nearly the same loss reduction as fresh data, while further repetition decays exponentially toward zero marginal return."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Muennighoff Scaling Law
  - Multi-Epoch Pre-training
  - 4-Epoch Rule
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - late-stage-plateau
  - val-downstream-mismatch
edges:
  requires:
    - minhash-and-exact-deduplication
  synergizes_with:
    - synthetic-textbook-rephrasing
    - automated-domain-mixing-doremi-regmix
    - overtraining-inference-optimal-scaling
  conflicts_with: []
  evolved_from:
    - chinchilla-isoflop-scaling
observations:
  - source_label: "Scaling Data-Constrained Language Models (Muennighoff et al., HuggingFace, NeurIPS 2023)"
    date: "2023-05"
    scale:
      params_total: "25M -> 8.7B (400+ models)"
      tokens: "Up to 900B (1 to 100 epochs)"
      precision: "bf16"
    outcome: positive
    metric: "effective_tokens_per_epoch"
    delta: "Repeating unique data for up to 4 epochs yielded almost identical validation loss to 4x fresh unique data; beyond 4 epochs, effective data saturates exponentially (R_D* ≈ 15.1 e-folding/decay constant, half-life ≈ 10.47), making >16 epochs nearly worthless vs adding code/synthetic diversity"
    notes: "Also proved that for a fixed unique token budget U, allocating compute to LARGER parameters N (excess params also have diminishing returns R_N* ≈ 5.3) + up to 4 epochs beats blindly running 20 epochs on a tiny model."
    source_url: "https://doi.org/10.52202/075280-2191"
    locator: "Section 3-5, Figure 1-5, Equation 3"
sources:
  - title: "Scaling Data-Constrained Language Models"
    url: "https://doi.org/10.52202/075280-2191"
    kind: paper
---

## Mechanism

Standard Chinchilla scaling assumes infinite fresh tokens (`1 epoch`). When high-quality unique tokens `U` are finite (e.g., pristine math, code, books, or top-tier filtered web), repeating tokens for `R_D` extra epochs yields **diminishing effective token count**:

```
D_eff(U, R_D) = U + U * R_D_star * (1 - exp(-R_D / R_D_star))
```

With empirical e-folding (decay) constant `R_D_star ≈ 15.1` (corresponding half-life `15.1 * ln(2) ≈ 10.47`, and symmetric diminishing returns for over-parameterization `N_eff` when `N` exceeds the Chinchilla optimum for `U`), the first `1 → 4` epochs deliver `~85%–95%` of the value of fresh tokens (`~93%` retention at 4 epochs)—after which overfitting accelerates sharply and validation loss stalls or even rises!

## Minimal Clean-Room Pseudocode

```python
import math

def effective_tokens(unique_tokens: float, total_epochs: float, r_d_star: float = 15.1) -> float:
    # Muennighoff et al. (2023) Eq. 3: total_epochs = 1 + R_D
    if total_epochs <= 1.0:
        return unique_tokens * total_epochs
    r_d = total_epochs - 1.0
    return unique_tokens * (1.0 + r_d_star * (1.0 - math.exp(-r_d / r_d_star)))
```

## Hyperparameter Knobs & Safe Defaults

- **Domain-level epoch cap (practical rule!):** Cap high-quality domains (`Wikipedia`, `Books`, `ArXiv`, `FineMath`) at **`<= 4–6 epochs`** across the entire run (including `mid-training-annealing-cooldown`!), and shuffle document order freshly with a distinct seed at every epoch boundary so the model never memorizes exact cross-document sequences!
- **Regularization past 4 epochs:** If forced into `>4` epochs (e.g., niche domain/modality), enabling modest dropout (`0.05–0.1`) or `synthetic-textbook-rephrasing` mitigates memorization far better than repeating verbatim strings.

## 100-Step Smoke Test

- Audit your data-mixing config (`domain_weight * total_tokens / domain_unique_tokens`) *before* launching training and assert `epochs <= 4.0` for general domains (and `<= 8.0` even for scarce textbook/math pools); log per-domain epoch counters live!

## Tradeoffs, Failure Modes & Scale Behavior

- Larger models memorize repeated passages *faster* than tiny models: `10 epochs` that looks harmless at `124M` can cause sharp verbatim overfitting and benchmark degradation at `32B–70B`!
- **Positive side of the 4-epoch rule:** Upweighting ultra-high-quality deduplicated data (e.g. top-tier `model-based-quality-filtering` or clean textbooks) by `3×–4×` strictly beats diluting your mix with 4× more garbage web text!
