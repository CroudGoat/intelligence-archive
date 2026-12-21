---
id: ufp4-uniform-fp4-shrinkage-bias
name: "UFP4 (Uniform FP4 Recipe Eliminating E2M1 Shrinkage Bias)"
category: low-precision-training
modalities:
  - text
era: 2026
summary: "Identifies Shrinkage Bias—a systematic negative rounding error caused by non-uniform E2M1 bin asymmetry that compounds across layers and is amplified by RHT—and proposes UFP4 using uniform 4-bit grids (E1M2/INT4), RHT on all three training GEMMs, and stochastic rounding restricted to dY only."
optimizes:
  - stability
  - compute-efficiency
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - UFP4
  - Shrinkage Bias
  - Uniform FP4 Training
  - E1M2 FP4
secondary_categories: []
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - loss-spike
edges:
  requires: []
  synergizes_with:
    - nvfp4-fp4-pretraining
    - qk-norm
  conflicts_with: []
  evolved_from:
    - nvfp4-fp4-pretraining
observations:
  - source_label: "Rethinking Shrinkage Bias in LLM FP4 Pretraining (Zhao et al., 2026)"
    date: "2026-06"
    scale:
      params_total: "Dense 1.5B, MoE 7.9B, and MoE 124B"
      precision: "ufp4 (uniform E1M2/INT4) vs E2M1 baselines"
    outcome: positive
    metric: "bf16_relative_loss_degradation"
    delta: "Consistently lower BF16-relative loss degradation than strong E2M1-based baselines across Dense 1.5B, MoE 7.9B, and MoE 124B long-run pretraining"
    notes: "Applies RHT to all three training GEMMs (Fprop, Dgrad, Wgrad) and restricts stochastic rounding strictly to dY; hardware paths on current Blackwell/Rubin/MI350 systems remain centered on E2M1, motivating uniform E1M2/INT4 hardware support."
    source_url: "https://arxiv.org/abs/2606.20381"
    locator: "Abstract, submitted 2026-06-18"
assumptions:
  relies_on:
    - "Uniformly spaced 4-bit representable grids (E1M2 or symmetric INT4) eliminate geometric bin-asymmetry rounding bias."
    - "RHT smears outliers so uniform grids achieve high bucket utilization without relying on exponential spacing."
  why_it_stalled: "Current shipping FP4 Tensor Cores (Blackwell, Rubin-class, AMD MI350-series) standardize on non-uniform E2M1 rather than uniform E1M2/INT4 primitives."
sources:
  - title: "Rethinking Shrinkage Bias in LLM FP4 Pretraining: Geometric Origin, Systemic Impact, and UFP4 Recipe"
    url: "https://arxiv.org/abs/2606.20381"
    kind: paper
---

## Mechanism

Standard 4-bit floating-point training formats such as `E2M1` (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) use **non-uniform bin spacing** that widens exponentially toward large magnitudes. For any symmetric unimodal distribution with decreasing density away from zero, round-to-nearest onto geometrically expanding bins systematically pulls values **toward zero**—a phenomenon termed **Shrinkage Bias**:

- For a value $x$ between consecutive grid points $g_i < g_{i+1}$, non-uniform rounding midpoints combined with decaying PDF $p(x)$ yield $\mathbb{E}[Q_{\text{E2M1}}(x) - x] \cdot \text{sign}(x) < 0$.
- **Multiplicative compounding:** Across $L$ Transformer layers, slight negative shrinkage bias accumulates multiplicatively, shifting activation and gradient norms downward.
- **RHT amplification:** Applying a Random Hadamard Transform (RHT) transforms heavy-tailed outliers into near-Gaussian vectors, concentrating mass into intermediate bins where `E2M1` asymmetry is severe—actually *amplifying* cumulative shrinkage bias even as clipping drops!

**UFP4** resolves the geometric root cause with three targeted changes:

1. **Uniform 4-bit grids (`E1M2` / `INT4`):** Replaces `E2M1` with evenly spaced bins so symmetric rounding error cancels on smooth unimodal distributions, turning RHT's Gaussianization into pure quantization-SNR improvement.
2. **RHT on all three training GEMMs:** Applies fast orthogonal Hadamard rotation to `Fprop`, `Dgrad`, and `Wgrad` rather than restricting RHT to `Wgrad` alone.
3. **Stochastic rounding on `dY` only:** With uniform grids and full-GEMM RHT eliminating geometric bias, unbiased stochastic rounding is needed only on the upstream activation gradient `dY`, cutting SR hardware/RNG overhead.

## Minimal Clean-Room Pseudocode

```python
import torch

def measure_shrinkage_bias(x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Measure directional shrinkage bias E[(Q(x) - x) * sign(x)] for a 4-bit grid."""
    # Round-to-nearest onto sorted grid normalized to match x's absmax
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / grid.abs().amax()
    x_norm = x / scale
    idx = torch.searchsorted(grid, x_norm).clamp(1, grid.numel() - 1)
    lo, hi = grid[idx - 1], grid[idx]
    q_norm = torch.where((x_norm - lo) <= (hi - x_norm), lo, hi)
    q = q_norm * scale
    err = (q - x) * torch.sign(x)
    return err.mean()

def ufp4_quant_dequant_sim(x: torch.Tensor, block_size: int = 32, stochastic: bool = False) -> torch.Tensor:
    """Uniform signed 4-bit grid simulation (levels -7..7, uniform spacing)."""
    orig_shape = x.shape
    xb = x.float().reshape(-1, block_size)
    scale = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    xs = (xb / scale).clamp(-7.0, 7.0)
    if stochastic:
        lo = torch.floor(xs)
        q = lo + (torch.rand_like(xs) < (xs - lo)).float()
    else:
        q = torch.round(xs)
    return (q.clamp(-7.0, 7.0) * scale).reshape(orig_shape).to(x.dtype)
```

## Hyperparameter Knobs & Safe Defaults

- **Grid choice:** Uniform signed levels (e.g., `INT4` `-7..7` or `E1M2` uniform-like spacing) scaled per micro-block (`16` or `32` elements).
- **RHT coverage:** Enable RHT on all three GEMMs (`Fprop`, `Dgrad`, `Wgrad`) when using a uniform grid.
- **Stochastic rounding placement:** Apply SR only to `dY`; use deterministic round-to-nearest on weights and forward activations.

## 100-Step Smoke Test

- Compare `measure_shrinkage_bias` and slope shrinkage (`(q * x).sum() / x.pow(2).sum() - 1`) on a standard normal tensor (`N(0, 1)`, block size `32`) quantized with `E2M1` vs uniform `INT4` (`-7..7`): note that `E[(Q(x) - x) * sign(x)]` is slightly negative for *both* formats on any decaying PDF (more negative for `E2M1`, roughly `-0.0067` vs `-0.0037`), while **relative slope shrinkage** `(q * x).sum() / x.pow(2).sum() - 1` drops by ~10× from negative (`≈ -0.0057` for `E2M1`) to near zero (`≈ +0.0005` for uniform `INT4`).
- Track mean layer-wise RMS norms across 100 steps on a toy MLP/Transformer; confirm no monotonic downward norm shrinkage across depth.

## Tradeoffs, Failure Modes & Scale Behavior

- **Hardware availability gap:** Current Blackwell/Rubin-class and AMD MI350-series native FP4 Tensor Cores execute `E2M1` directly; `UFP4` requires either software emulation today, INT4 Tensor Core paths where supported, or next-generation accelerator support for uniform `E1M2`/`INT4` training primitives.
- **Outlier vulnerability without RHT:** Uniform grids sacrifice dynamic range relative to logarithmic formats, so removing RHT harms uniform grids more severely than `E2M1` when raw activation outliers are present.
- **Verified scaling behavior:** Improvements over strong `E2M1` baselines hold consistently from Dense `1.5B` through MoE `7.9B` and `124B` long-run pre-training.
