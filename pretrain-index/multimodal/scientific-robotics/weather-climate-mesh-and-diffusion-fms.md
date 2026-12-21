---
id: weather-climate-mesh-and-diffusion-fms
name: "Global Weather & Earth-System Foundation Models (GraphCast / Aurora / GenCast)"
category: scientific-robotics
modalities:
  - bio-scientific
  - world-models
era: 2022
summary: "Pre-trains planetary-scale atmospheric simulators on multi-decade reanalysis corpora (ERA5) using multi-resolution icosahedral mesh GNNs (GraphCast), heterogeneous 3D Swin Transformers across surface weather, air pollution, and trace gases (Aurora), and probabilistic spherical-mesh ensemble diffusion (GenCast) to capture sharp extreme-event distributions instead of blurred deterministic means."
optimizes:
  - downstream-inference
  - compute-efficiency
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - GraphCast
  - Aurora
  - GenCast
  - Earth-System Foundation Models
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - ddpm-and-score-based-diffusion
    - sliding-window-and-hybrid-local-global-attention
  conflicts_with: []
  evolved_from:
    - ddpm-and-score-based-diffusion
observations:
  - source_label: "GraphCast (Lam et al., Google DeepMind, Science 2023)"
    date: "2022-12"
    scale:
      params_total: "Multi-mesh icosahedral GNN (0.25° global ERA5 grid)"
      precision: "fp32/bf16"
    outcome: positive
    metric: "10_day_global_weather_skill_vs_nwp"
    delta: "Surpassed operational deterministic numerical weather prediction (HRES) across the vast majority of 10-day global forecast variables at a fraction of supercomputer runtime using multi-step AR curriculum fine-tuning"
    notes: "Showed multi-resolution icosahedral meshes eliminate polar distortion intrinsic to lat-lon grids."
    source_url: "https://arxiv.org/abs/2212.12794"
    locator: "Section 2-4"
  - source_label: "Aurora (Bodnar et al., Microsoft Research, 2024)"
    date: "2024-05"
    scale:
      params_total: "1.3B 3D Swin Transformer Earth-system foundation model"
      precision: "bf16"
    outcome: positive
    metric: "multi_domain_earth_system_transfer"
    delta: "Pre-trained a heterogeneous 3D Perceiver + Swin Transformer over diverse atmospheric/reanalysis corpora and transferred cleanly to air pollution, ocean waves, tropical cyclones, and high-resolution weather"
    notes: "Generalizes far beyond fixed ERA5 variable schemas via Perceiver-style variable encoding."
    source_url: "https://arxiv.org/abs/2405.13063"
    locator: "Section 2-4"
  - source_label: "GenCast (Price et al., Google DeepMind, Nature 2024)"
    date: "2023-12"
    scale:
      params_total: "Probabilistic spherical-mesh ensemble diffusion model (0.25° global)"
      precision: "bf16/fp32"
    outcome: positive
    metric: "probabilistic_15_day_ensemble_skill_and_extremes"
    delta: "Replaced deterministic MSE regression with conditional diffusion on a refined icosahedral mesh, producing sharper extreme-event trajectories and outperforming leading operational physics ensembles (ENS) at 15-day lead times"
    notes: "Solved the 'double penalty' high-frequency blurring intrinsic to deterministic MSE weather models."
    source_url: "https://arxiv.org/abs/2312.15796"
    locator: "Section 2-4"
assumptions:
  relies_on:
    - "Spherical/icosahedral mesh projections (or latitude-area weighting) so polar latitudes don't receive drastically skewed spatial density"
    - "Multi-step autoregressive curriculum fine-tuning or probabilistic ensemble diffusion to counteract 5–10+ day spectral blurring"
  why_it_stalled: "Deterministic MSE-trained atmospheric models inevitably smooth sharp storm fronts, hurricanes, and precipitation peaks into blurry low-amplitude means at 5–10+ day lead times ('double penalty' effect)—motivating stochastic diffusion ensembles like GenCast."
sources:
  - title: "GraphCast: Learning skillful medium-range global weather forecasting"
    url: "https://arxiv.org/abs/2212.12794"
    kind: paper
  - title: "A Foundation Model for the Earth System (Aurora)"
    url: "https://arxiv.org/abs/2405.13063"
    kind: paper
  - title: "GenCast: Diffusion-based ensemble forecasting for medium-range weather"
    url: "https://arxiv.org/abs/2312.15796"
    kind: paper
---

## Problem & Motivation

Classical Numerical Weather Prediction (NWP) solves coupled fluid/thermodynamic PDEs on CPU supercomputers over hours per forecast. Naively swapping NWP for an off-the-shelf 2D image CNN/ViT trained on equirectangular `(lat, lon)` grids fails on **three planetary-physics quirks**:
1. **Polar Distortion & Seam Wrap:** A `1° × 1°` grid cell shrinks toward **zero physical area** at the North/South Poles while the `±180°` longitude boundary must wrap seamlessly around the sphere!
2. **Heterogeneous Multi-Level Variables:** Surface winds, sea-level pressure, 37 pressure levels of temperature/humidity, and trace gases have wildly different physical units and variance scales.
3. **The "Double Penalty" Blurring Problem:** Under deterministic MSE loss, shifting a sharp hurricane track by even 100 km gets penalized *twice* (missing the true track AND falsely predicting the shifted one). So MSE models hedge by **blurring storms into featureless smeared averages** past 5 days!

**GraphCast**, **Aurora**, and **GenCast** define the modern planetary-scale foundation model stack that conquers all three.

## Mechanism & Clean-Room Architecture

1. **Encode-Process-Decode on Multi-Mesh Sphere (`GraphCast`):**
   - **Grid → Mesh:** Map the irregular-area `(lat, lon)` input grid `(x_{t-1}, x_t)` onto a **quasi-uniform multi-resolution icosahedral mesh** (overlaying coarse global edges + fine local edges for simultaneous long-range planetary waves and sharp local fronts!).
   - **Processor:** Run message-passing GNN layers on the sphere mesh (`0` polar distortion, exact wrap-around topology!).
   - **Mesh → Grid:** Decode predicted **residual tendencies `Δx_{t+1}`** back to `(lat, lon)`.
   - **Latitude-Weighted + AR Curriculum Loss:** Weight every grid cell by `cos(lat)` (proportional to true spherical surface area!), normalize per variable/pressure level by climatological **residual std**, and fine-tune autoregressively through `1 → 2 → ... → 12` unrolled rollout steps!
2. **Heterogeneous 3D Earth-System Transformer (`Aurora`):** Encode variable sets of surface & atmospheric pressure-level channels through a **Perceiver-based encoder** into a unified 3D latent cube, process with a **3D Swin Transformer** honoring spherical wrapping across longitude seams, and decode back to arbitrary target variable schemas (weather, aerosols, ocean waves!).
3. **Probabilistic Spherical Diffusion (`GenCast`):** Predict the **distribution `p(x_{t+1} | x_t, x_{t-1})`** via conditional diffusion on a spherical graph Transformer—generating sharp, physically coherent **50-member stochastic ensembles** preserving realistic storm intensity and extreme tails!

```python
import math
import torch

def latitude_weighted_residual_mse(pred_delta: torch.Tensor, target_delta: torch.Tensor,
                                   lat_deg: torch.Tensor, var_std: torch.Tensor) -> torch.Tensor:
    """GraphCast-style area-weighted, residual-std-normalized spherical loss.
    pred_delta, target_delta: [B, C_vars, H_lat, W_lon]
    lat_deg: [H_lat] latitude coordinates in [-90, 90]
    var_std: [1, C_vars, 1, 1] std of 6-hour temporal tendencies (x_{t+1} - x_t)
    """
    # Weight proportional to true spherical cell area cos(lat), normalized to mean 1.0
    w_lat = torch.cos(torch.deg2rad(lat_deg.float())).clamp(min=0.0)
    w_lat = (w_lat / w_lat.mean()).view(1, 1, -1, 1)                    # [1, 1, H_lat, 1]
    err_norm = (pred_delta.float() - target_delta.float()) / (var_std.float() + 1e-8)
    return (w_lat * (err_norm ** 2)).mean()
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Normalize *Residuals* (`x_{t+1} - x_t`), Not Just Raw Variables:** High-altitude geopotential height varies smoothly by massive margins across seasons while changing only tiny fractions in 6 hours; normalizing raw states ignores short-term synoptic evolution. Divide errors by the **per-variable temporal difference std**!
- **Equirectangular Convolutions Break At Poles & Dateline:** Forgetting circular padding across longitude `±180°` splits Pacific storms artificially in half; forgetting `cos(lat)` weighting lets tiny frozen polar pixels hijack >30% of your global gradient budget.
- **Unrolled AR Fine-Tuning Memory Wall:** Backpropagating through 12 full `0.25°` global rollout steps (`721 × 1440` cells!) explodes GPU memory instantly—**gradient checkpointing per rollout step** is mandatory.
- **Single Deterministic Rollout ≠ Extreme Weather Risk:** Never quote deterministic RMSE improvements alone for cyclone intensity or extreme rainfall; evaluate **spectral kinetic energy** (checking high-frequency dropoff!) and probabilistic **CRPS / ensemble spread-skill** (`GenCast`).

## Knobs & Hyperparameters

| Knob | Safe Default | Notes |
| --- | --- | --- |
| `mesh_topology` | Multi-res icosahedral (6 levels) | Eliminates polar distortion & longitude seam discontinuities. |
| `loss_area_weight` | `cos(lat)` normalized | Matches true spherical Earth surface area per cell. |
| `target_param` | Residual tendency `Δx` | Standardized by per-variable/level 6-hour difference std. |
| `ar_curriculum` | Ramp `1 → 2 → ... → 12` steps | Stabilizes medium-range rollouts (at cost of some blurring). |
| `probabilistic_mode` | Spherical diffusion (`GenCast`) | Essential for calibrated extreme-event tails & sharp storm peaks. |

## 100-Step Smoke Test

1. **Dateline Seam & Pole Check:** Verify longitudinal wrapping connects `lon_idx = 0` directly to `lon_idx = W - 1` in your graph edges or circular Swin window shifts.
2. **Spherical Weight Sanity:** Assert `latitude_weighted_residual_mse` assigns `≈ 0` weight at `lat = ±90°` and max weight at `lat = 0°` with mean weight `1.0`.
3. **High-Frequency Energy Check (Eval):** Roll out 10 days (40 steps @ 6 hr) and inspect spatial variance/spectrum of surface winds—verify it hasn't collapsed into a smooth flat global mean.

## When NOT to Use

- **On non-spherical flat localized domains (<500 km regional microclimates):** Use planar regional meshes/Transformers with explicit topography boundaries rather than full-Earth icosahedral meshes.
- **When you need exact strict physical mass/energy conservation for century-scale climate projections:** Pure data-driven ML weather models excel at 1–15 day forecasting but still drift over multi-decade climate equilibria without physics-coupled hybrid constraints.
