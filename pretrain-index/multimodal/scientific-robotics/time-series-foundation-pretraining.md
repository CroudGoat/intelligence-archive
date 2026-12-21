---
id: time-series-foundation-pretraining
name: "Universal Zero-Shot Time-Series Foundation Models (Chronos / Chronos-2 / TimesFM / Moirai / Moirai 2.0)"
category: scientific-robotics
modalities:
  - bio-scientific
  - modality-agnostic
era: 2023
summary: "Enables zero-shot probabilistic forecasting across heterogeneous frequencies and domains via three converged pre-training recipes: value scaling plus discrete bin tokenization inside LLM/T5 decoders with group-attention covariates (Chronos / Chronos-2), patched decoder-only Transformers trained on massive real+synthetic points (TimesFM), and multi-patch universal Transformers evolving into decoder-only multi-token quantile prediction (Moirai / Moirai 2.0)."
optimizes:
  - downstream-inference
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Chronos
  - Chronos-2
  - TimesFM
  - Moirai
  - Moirai 2.0
  - Time-Series Foundation Models
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - tabular-prior-fitted-networks-tabpfn
    - bpe-and-vocab-scaling
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Chronos (Ansari et al., Amazon Science, 2024) & Chronos-2 (2025)"
    date: "2024-03"
    scale:
      params_total: "T5-style discrete-bin LM (20M–710M) -> Chronos-2 multivariate/covariate model"
      precision: "bf16"
    outcome: positive
    metric: "zero_shot_probabilistic_forecasting"
    delta: "Per-window mean-abs scaling + uniform bin quantization turned standard cross-entropy LMs into strong zero-shot probabilistic forecasters; Chronos-2 extended this natively to multivariate series and exogenous covariates via group attention"
    notes: "Showed extreme outlier spikes must be carefully normalized to avoid crushing quantization bin resolution."
    source_url: "https://arxiv.org/abs/2403.07815"
    locator: "Section 2-4"
  - source_label: "TimesFM (Das et al., Google Research, ICML 2024)"
    date: "2023-10"
    scale:
      params_total: "200M patched decoder-only Transformer (100B+ real + synthetic time points)"
      precision: "bf16"
    outcome: positive
    metric: "zero_shot_point_and_horizon_forecasting"
    delta: "Patched decoder-only pre-training with input-patch/output-patch residual blocks across massive real and synthetic series matched or beat per-dataset supervised statistical/DL baselines zero-shot"
    notes: "Longer output patches than input patches dramatically cut autoregressive decoding steps and error accumulation."
    source_url: "https://arxiv.org/abs/2310.10688"
    locator: "Section 2-4"
  - source_label: "Moirai (Woo et al., Salesforce AI, ICML 2024) & Moirai 2.0 (2025)"
    date: "2024-02"
    scale:
      params_total: "Any-variate multi-patch universal Transformer -> decoder-only multi-token quantile model"
      precision: "bf16"
    outcome: positive
    metric: "any_variate_frequency_generalization"
    delta: "Unified arbitrary frequencies and multivariate covariates via multi-patch projections and any-variate attention (Moirai), later converging toward faster decoder-only multi-token quantile forecasting (Moirai 2.0)"
    notes: "Demonstrated industry convergence away from univariate-only forecasting toward covariate-aware quantile/probabilistic heads."
    source_url: "https://arxiv.org/abs/2402.02592"
    locator: "Section 2-4"
assumptions:
  relies_on:
    - "Strict per-context-window reversible normalization (mean/std or mean-abs scaling) mapping wildly different physical units into a common dynamic range"
    - "Rich synthetic data mixing (Gaussian-process/TSMixup/seasonal-trend generators) to prevent overfitting limited public time-series corpora"
  why_it_stalled: "Extreme outlier spikes crush fixed quantization bin resolution in Chronos without robust clipping/scaling, and strict univariate pre-training ignores cross-channel exogenous covariates (promotions, weather, prices)—the exact gap closed by 2025 models (Chronos-2, Moirai 2.0)."
sources:
  - title: "Chronos: Learning the Language of Time Series"
    url: "https://arxiv.org/abs/2403.07815"
    kind: paper
  - title: "Chronos-2: From Univariate to Universal Forecasting"
    url: "https://arxiv.org/abs/2510.15821"
    kind: paper
  - title: "A decoder-only foundation model for time-series forecasting (TimesFM)"
    url: "https://arxiv.org/abs/2310.10688"
    kind: paper
  - title: "Unified Training of Universal Time Series Forecasting Transformers (Moirai)"
    url: "https://arxiv.org/abs/2402.02592"
    kind: paper
  - title: "Moirai 2.0: When Less Is More for Time Series Forecasting"
    url: "https://arxiv.org/abs/2511.11698"
    kind: paper
---

## Problem & Motivation

Time series break standard LLM pre-training on three axes:
1. **Unbounded Arbitrary Magnitudes:** One series measures CPU utilization `[0.0, 1.0]`, another measures daily national electricity load in tens of thousands of megawatts, and a third measures noisy retail sales with zero-inflated days.
2. **Heterogeneous Sampling Frequencies:** Second-level IoT sensors, hourly weather, daily retail, and quarterly GDP exhibit completely different seasonal periods (`24`, `7`, `52`, `4`).
3. **Exogenous Covariates & Uncertainty:** Point forecasts alone fail inventory, energy, and finance decisions; real-world deployments need **calibrated quantile intervals** and **known-future covariates** (holidays, prices, temperature).

Three converged foundation-model recipes solve this: **Chronos / Chronos-2** (value scaling + discrete/group-attention LMs), **TimesFM** (asymmetric-patch decoder-only Transformers), and **Moirai / Moirai 2.0** (any-variate multi-patch → decoder-only multi-token quantile prediction).

## Mechanism & Clean-Room Architecture

1. **Reversible Per-Window Instance Normalization (Universal Core):** For each input context window `x_{1:L}`, compute causal scale `s = mean(|x_{1:L}|)` (Chronos) or `(μ, σ)` (TimesFM/Moirai) strictly from the **historical context** (never peeking at the future horizon!). Transform `x̃ = (x - μ) / (σ + ε)` and invert at inference.
2. **Tokenization / Output Head Variants:**
   - **Chronos (Discrete Binning):** Quantize `x̃` onto `B = 4,096` uniform bins spanning `[-15, 15]` (with `<PAD>/<EOS>`), training standard cross-entropy to emit exact multimodal Monte Carlo trajectories (`Chronos-2` adds **group attention** across related series & covariates!).
   - **TimesFM (Asymmetric Continuous Patching):** Group context into **input patches `p_in`** (e.g., 32 steps) and predict longer **output patches `p_out`** (e.g., 128 steps!) per forward pass—slashing AR decode calls by 4× and dramatically suppressing multi-step drift.
   - **Moirai 2.0 (Multi-Token Quantile Pinball Loss):** Predict a vector of quantiles `Q = {0.1, 0.2, ..., 0.9}` directly across future patch tokens in one forward pass via **pinball loss**—combining probabilistic calibration with single-pass speed (no slow Monte Carlo sampling loop!).
3. **Synthetic Pre-training Augmentation (`TSMixup` / KernelSynth):** Combine real corpora with convex combinations of random real series (`TSMixup`) and Gaussian-process compositions of periodic/trend/noise kernels to cure domain overfitting.

```python
import torch
import torch.nn.functional as F

def chronos_scale_and_tokenize(x_ctx: torch.Tensor, x_fut: torch.Tensor,
                               num_bins: int = 4096, low: float = -15.0, high: float = 15.0):
    """Per-window causal mean-abs scaling + uniform bin quantization (zero future leakage!)."""
    # x_ctx: [B, L_ctx], x_fut: [B, L_fut]
    scale = x_ctx.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)      # computed strictly on history!
    ctx_s = (x_ctx / scale).clamp(low, high)
    fut_s = (x_fut / scale).clamp(low, high)
    # Map [low, high] uniformly to integer bins [0, num_bins - 1]
    edges = torch.linspace(low, high, num_bins + 1, device=x_ctx.device)
    ctx_tok = torch.bucketize(ctx_s, edges[1:-1]).long()
    fut_tok = torch.bucketize(fut_s, edges[1:-1]).long()
    return ctx_tok, fut_tok, scale

def quantile_pinball_loss(pred_q: torch.Tensor, target: torch.Tensor, quantiles: torch.Tensor):
    """Moirai 2.0 / TimesFM probabilistic multi-quantile pinball loss.
    pred_q:    [B, H, Q]
    target:    [B, H]
    quantiles: [Q] values in (0, 1)
    """
    diff = target.unsqueeze(-1).float() - pred_q.float()
    q = quantiles.view(1, 1, -1).float()
    return torch.maximum(q * diff, (q - 1.0) * diff).mean()
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Strict Causal Normalization (Zero Future Leakage!):** Computing `μ, σ` or `mean(|x|)` across `concat(x_ctx, x_fut)` leaks the future scale straight into the encoder during training and explodes error during zero-shot eval! Always normalize *strictly* from `x_ctx`.
- **Outlier Spikes Crush Fixed Quantization Bins:** A single `1000×` sensor spike inside `x_ctx` inflates `scale` so violently that every normal observation collapses into **1 single bin** (`0`) in Chronos! Use robust scaling/clipping, `arcsinh` transforms, or mean-absolute/median scaling (and remember to exclude `NaN` missing values from the scale denominator!).
- **Missing-Value Masking Must Propagate:** Real telemetry is riddled with gaps (`NaN`). Never fill missing timestamps blindly with `0.0` before computing `scale`—track an explicit binary `observed_mask` fed into patch embeddings and loss masks.
- **Univariate Blind Spots:** Pure univariate foundation models miss sharp external regime shifts (e.g., Black Friday sales spikes, planned maintenance outages, heatwaves). For production forecasting with known future schedules/covariates, pick covariate-aware architectures (`Chronos-2` group attention, `Moirai 2.0`).

## Knobs & Hyperparameters

| Knob | Safe Default | Notes |
| --- | --- | --- |
| `normalization` | Strictly causal per-window | Zero future leakage; handle `NaN` masks & constant-zero series (`min=1e-5`). |
| `quantiles` / `bins` | `4096` bins (Chronos) or multi-quantile head | Pinball quantile heads eliminate expensive Monte Carlo trajectory sampling. |
| `patch_ratio` (TimesFM) | `p_out > p_in` (e.g., `128 / 32`) | Fewer autoregressive rollout steps dramatically reduces drift. |
| `synthetic_mix` | KernelSynth / TSMixup | Essential diversity for unseen zero-shot frequencies/shapes. |
| `covariate_attention` | Group / any-variate (2025) | Closes the univariate gap when exogenous signals exist. |

## 100-Step Smoke Test

1. **Constant-Zero & Outlier Resilience:** Pass a batch containing an all-zero series and a series with a `1e6` outlier spike + `NaN` gap; confirm zero `NaN/Inf` outputs or gradients.
2. **Causal Scale Invariance Check:** Multiply `x_ctx` and `x_fut` by `1000.0`; verify tokenized IDs (Chronos) or normalized predictions remain **identical**!
3. **Quantile Ordering Check:** After warmup on a simple sine wave, confirm predicted `q_0.1 < q_0.5 < q_0.9` monotonically across the forecast horizon.

## When NOT to Use

- **On non-sequential i.i.d. structured feature tables (credit scoring, medical records):** Tabular prior-fitted models (`tabular-prior-fitted-networks-tabpfn`) or GBDTs outperform time-series models dramatically.
- **When forecasting spatially coupled 3D planetary physics fields:** Use spherical-mesh atmospheric foundation models (`weather-climate-mesh-and-diffusion-fms`).
