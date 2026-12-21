---
id: precision-aware-scaling-laws
name: "Precision-Aware Scaling Laws (Effective Parameter Count & Low-Bit Pre-training)"
category: scaling-laws
modalities:
  - text
  - modality-agnostic
era: 2024
summary: "Extends Chinchilla-style scaling laws to jointly model training precision and post-training quantization precision, showing lower-bit training shrinks a model's 'effective parameter count' while aggressive overtraining amplifies PTQ degradation. Guides unified compute-optimal allocation across pre-training bit-width, model size, tokens, and deployment precision."
optimizes:
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Scaling Laws for Precision
  - Effective Parameter Count Law
  - Overtraining PTQ Penalty
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - sample-efficiency
blast_radius: config-only
symptoms_addressed:
  - val-downstream-mismatch
  - fp8-fp4-underflow-nan
edges:
  requires:
    - chinchilla-isoflop-scaling
  synergizes_with:
    - overtraining-inference-optimal-scaling
    - late-stage-qat-paretoq-cooldown
    - quest-and-quartet-unbiased-low-bit-training
  conflicts_with: []
  evolved_from:
    - chinchilla-isoflop-scaling
    - overtraining-inference-optimal-scaling
observations:
  - source_label: "Kumar et al. (Scaling Laws for Precision, ICLR 2025 Oral)"
    date: "2024-11"
    scale:
      params_total: "small-to-large scaling ladder"
      precision: "INT/FP low-bit training & PTQ"
    outcome: positive
    metric: "effective_param_count_and_ptq_degradation"
    delta: "Demonstrated that low-bit training reduces effective parameter count N_eff(N, P_train) and that overtraining (high D/N ratio) sharply worsens post-training quantization (PTQ) loss"
    notes: "Key practitioner implication: heavily overtrained small models suffer steeper PTQ penalties than Chinchilla-optimal peers, making low-bit training of larger models preferable under fixed pre-training + inference precision budgets."
    source_url: "https://arxiv.org/abs/2411.04330"
    locator: "Abstract, Effective Parameter Formulation & PTQ Degradation Sections"
assumptions:
  relies_on:
    - "Standard dense Transformer pre-training scaling ladder spanning multiple parameter counts, token horizons, and bit-widths"
    - "Consistent quantization granularity across the precision ladder (changing block size or Hadamard rotation shifts fitted constants)"
  why_it_stalled: "Classic Chinchilla fits assumed infinite/BF16 precision; production teams often forget that quantization error grows with D/N (overtraining), leading to unexpected quality drops when PTQ-quantizing ultra-overtrained small models."
sources:
  - title: "Scaling Laws for Precision"
    url: "https://arxiv.org/abs/2411.04330"
    kind: paper
---

## Problem & Motivation

Standard Chinchilla scaling laws (`chinchilla-isoflop-scaling`) treat parameter count `N`, token count `D`, and compute `C` as precision-agnostic scalars, while inference-optimal laws (`overtraining-inference-optimal-scaling`) aggressively push `D/N` to `100×–1,000×` to shrink serving checkpoints. Both omit two coupled real-world facts uncovered by Kumar et al. (ICLR 2025 Oral):
1. **Training in low precision** (`P_train` bits) wastes capacity relative to full precision—reducing a model's *effective parameter count* `N_eff(N, P_train)`.
2. **Overtraining breaks PTQ**: as `D/N` climbs, models pack more information per parameter and become significantly **more sensitive** to post-training quantization (`P_ptq`), causing an ultra-overtrained small model to lose far more accuracy under INT4/FP4 PTQ than a larger, less-overtrained model!

## Mechanism & Clean-Room Architecture

Precision-aware scaling laws augment the Chinchilla loss surface `L(N, D) = E + A / N^α + B / D^β` with two precision terms:
1. **Effective parameter count during low-bit training** (`P_train`):
   Each parameter trained at `P_train` bits contributes fewer effective parameters than a BF16/FP32 parameter: `N_eff = N * (1 - exp(-P_train / γ))` (saturating smoothly toward `N` as `P_train` increases, with fitted scale constant `γ` depending on format/granularity and whether weights, activations, or KV are quantized).
2. **Post-training quantization loss penalty** (`δ_PTQ`):
   When quantizing a converged model down to `P_ptq` bits, the additive degradation increases monotonically with the **tokens-per-parameter ratio** `D / N` (and decreases with `P_ptq`), capturing the empirically observed "overtraining vulnerability" where more tokens trained on the same weights sharpen weight sensitivity.

Consequently, when optimizing for a fixed total deployment budget (or training FLOP budget scaled by hardware low-bit speedup), practitioners must solve jointly over `(N, D, P_train, P_ptq)`—often shifting the optimum toward **larger models trained at lower precision** or adding a **late-stage QAT phase** (`late-stage-qat-paretoq-cooldown`) rather than relying on aggressive PTQ of a tiny overtrained model.

```python
import math

def predict_precision_aware_loss(
    N: float,
    D: float,
    p_train: float,
    p_ptq: float | None = None,
    # Illustrative Hoffmann et al. (2022) Approach 3 constants + precision terms
    # (note Besiroglu et al., arXiv:2404.10102 replication revision — always refit on your own ladder!)
    E: float = 1.69,
    A: float = 406.4,
    B: float = 410.7,
    alpha: float = 0.34,
    beta: float = 0.28,
    gamma_train: float = 3.0,
    ptq_c: float = 0.05,
    ptq_d_exp: float = 0.3,
    ptq_p_exp: float = 1.5,
) -> float:
    """Conceptual precision-aware scaling law surface (fit constants empirically)."""
    # Effective parameter count shrinks smoothly at low training bit-widths
    n_eff = N * (1.0 - math.exp(-p_train / gamma_train))
    loss = E + A / (n_eff ** alpha) + B / (D ** beta)

    if p_ptq is not None and p_ptq < p_train:
        # Overtraining (large D / N) magnifies post-training quantization degradation
        overtrain_ratio = D / N
        delta_ptq = ptq_c * (overtrain_ratio ** ptq_d_exp) / (2.0 ** (ptq_p_exp * p_ptq))
        loss += delta_ptq
    return loss
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Do not plug illustrative constants into production budgets**: The exact precision constants depend strongly on quantization scheme (per-tensor vs `1×128` vs `MXFP8` vs `NVFP4` with Hadamard rotation), optimizer (`AdamW` vs `Muon`), and dataset quality. Always fit your precision penalty on a small `3–4` point scaling ladder across your *exact* kernel/format.
- **Hidden cost of "bit-adjusted" FLOPs vs real wall-clock**: Lowering precision increases theoretical peak FLOPs (e.g., `2×` FP8, `4×` FP4), but real throughput gains are bounded by memory bandwidth, attention kernels, and communication collectives (`TP`/`PP`/`EP`). Use *measured step time*, not naive `1/P`, when solving the compute-optimal allocation.
- **High-D/N PTQ cliff**: Teams targeting `1B–8B` models trained on `10T–30T` tokens (`D/N > 1,000`) frequently get blindsided when `INT4` PTQ collapses reasoning/math accuracy far more than it did on `D/N = 20` models—plan for **QAT cooldown** (`late-stage-qat-paretoq-cooldown`) from the start if serving `<= 4`-bit.
- **Separate weight precision vs activation precision**: Quantizing activations (especially without outliers mitigated) incurs a steeper effective-parameter penalty than quantizing weights alone.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `P_train` | `BF16` or `FP8` (fine-grained) | Moving to `FP4` shifts optimal `(N, D)` toward larger `N` |
| `P_ptq` | `INT4`/`FP4` or `FP8` | Account for `D/N` penalty before choosing final model size |
| `overtrain_ratio (D/N)` | Target-dependent | Higher `D/N` demands QAT rather than naive PTQ at `<= 4`-bit |
| `ladder_points` | `>= 3` model sizes × `2–3` precisions | Required to fit `gamma_train` and PTQ slope reliably |

## 100-Step Smoke Test

- Run a tiny `3-size` proxy ladder (e.g., `50M`, `150M`, `400M`) at your target `D/N` ratios in `BF16` and your target low-bit format; verify both the *training* gap and the *post-training quantized* validation loss gap grow cleanly and monotonically with `D/N`.
- Fit the effective-parameter-count curve on the first 2 sizes and verify it predicts the largest size's low-bit loss within `< 0.01` nats before extrapolating to production scale.

## When NOT to Use

- If both pre-training and serving run comfortably in BF16 (or lossless `FP8`/`MXFP8` with minimal degradation)—standard Chinchilla or inference-optimal laws suffice.
- When evaluating extreme ternary/1-bit recipes without checking whether QAT cooldown (`late-stage-qat-paretoq-cooldown`) shifts the fitted law dramatically compared to naive PTQ.
