---
id: kahan-summation-bf16-training
name: "Kahan Summation Compensated Updates for Master-Weight-Free BF16 Training"
category: low-precision-training
modalities:
  - modality-agnostic
  - text
  - vision
era: 2020
summary: "Eliminates FP32 master weights during pure BF16 training by storing a deterministic low-order BF16 compensation buffer that accumulates rounding error whenever small optimizer updates would otherwise be swallowed by BF16's 7-bit mantissa. Matches FP32-master-weight convergence with no stochastic-rounding PRNG overhead."
optimizes:
  - systems-throughput
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - Kahan Summation Pure BF16
  - Compensated BF16 Updates
  - Master-Weight-Free BF16
  - optimi Kahan Summation
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - compute-efficiency
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - bf16-master-weights-stochastic-rounding
  conflicts_with: []
  evolved_from:
    - bf16-master-weights-stochastic-rounding
observations:
  - source_label: "Zamirai et al. (Revisiting BFloat16 Training)"
    date: "2020-10"
    scale:
      precision: "BF16 + Kahan compensation"
    outcome: positive
    metric: "convergence_parity_vs_fp32_master_weights"
    delta: "Recovered FP32-master-weight accuracy in pure BF16 training without stochastic rounding by deterministically accumulating discarded update precision"
    notes: "Showed round-to-nearest BF16 stalls when update magnitude drops below half-ULP of the weight; Kahan summation preserves small updates deterministically."
    source_url: "https://arxiv.org/abs/2010.06192"
    locator: "Abstract & Kahan Summation Experiments"
  - source_label: "optimi Kahan Summation Docs & Library"
    date: "2024"
    scale:
      precision: "pure BF16 + BF16 comp buffer"
    outcome: positive
    metric: "non_activation_memory_savings"
    delta: "~37-46% non-activation memory reduction versus standard mixed-precision FP32 master weights + FP32 optimizer states while preserving convergence"
    notes: "Pure BF16 parameters, BF16 gradients, BF16 moments, and BF16 Kahan compensation buffer (with intermediate update math in FP32 inside the step)."
    source_url: "https://optimi.benjaminwarner.dev/kahan_summation/"
    locator: "Kahan Summation Documentation"
  - source_label: "pytorch/ao Toolkit"
    date: "2024"
    scale:
      precision: "BF16 / low-precision"
    outcome: positive
    metric: "ecosystem_adoption"
    delta: "Standardized low-precision optimizer & training utilities including pure-BF16 patterns"
    source_url: "https://github.com/pytorch/ao"
    locator: "Repository README"
assumptions:
  relies_on:
    - "BF16 (7-bit mantissa) model weights trained directly without a separate FP32 master-weight copy"
    - "Intermediate optimizer step arithmetic (momentum, variance, update delta) computed in FP32 registers before committing back to BF16"
    - "Per-parameter BF16 compensation tensor stored alongside optimizer state"
  why_it_stalled: "A BF16 weight (2 bytes) plus BF16 compensation buffer (2 bytes) equals the 4 bytes/param footprint of an FP32 master weight unless optimizer states are also dropped to BF16 or the model avoids extra BF16-to-FP32 shadow copies during forward/backward all-gathers."
sources:
  - title: "Revisiting BFloat16 Training"
    url: "https://arxiv.org/abs/2010.06192"
    kind: paper
  - title: "optimi: Kahan Summation"
    url: "https://optimi.benjaminwarner.dev/kahan_summation/"
    kind: docs
  - title: "warner-benjamin/optimi"
    url: "https://github.com/warner-benjamin/optimi"
    kind: repository
  - title: "pytorch/ao"
    url: "https://github.com/pytorch/ao"
    kind: repository
---

## Problem & Motivation

BF16 has an 8-bit exponent matching FP32 (preventing overflow/underflow) but only a **7-bit mantissa** (relative spacing `~1/128`, rounding threshold `~|w|/256`). Under standard round-to-nearest-even, whenever an optimizer update `Δw` satisfies `|Δw| < |w| / 256`—which happens constantly in late-stage LR cooldown, small weight-decay steps, and large-magnitude weights—the addition `w + Δw` silently rounds right back to `w` ("weight sticking").

The conventional fix keeps a full **FP32 master weight copy** (`4 bytes/param`) plus a BF16 forward copy (`2 bytes/param`, total `6 bytes/param` before optimizer states). Stochastic rounding (`bf16-master-weights-stochastic-rounding`) removes the master copy but introduces PRNG overhead and nondeterministic gradient-accumulation variance. **Kahan summation** removes the FP32 master copy *deterministically* by banking the discarded rounding residual in a BF16 compensation buffer `c`.

## Mechanism & Clean-Room Architecture

For each parameter tensor `w` stored natively in BF16, allocate a zero-initialized BF16 compensation buffer `c` (same shape as `w`). During each optimizer step:
1. Compute the intended parameter delta `u` (including decoupled weight decay) in **FP32**.
2. Add the banked residual: `y = u + c.float()` (in FP32).
3. Compute the new BF16-rounded parameter: `t_fp32 = w.float() + y`, `w_new = t_fp32.to(torch.bfloat16)`.
4. Capture the exact rounding error discarded by the cast into the compensation buffer: `c_new = (t_fp32 - w_new.float()).to(torch.bfloat16)`.

Over multiple steps where individual updates `u` are smaller than BF16's ULP, `c` steadily accumulates the missing sub-ULP increments until `y` crosses the rounding threshold and flips `w` by 1 ULP—recovering effective ~15-bit mantissa precision across the `(w, c)` pair with zero RNG and zero drift in the stored weight format.

```python
import torch

@torch.no_grad()
def kahan_bf16_apply_update(
    w_bf16: torch.Tensor,
    comp_bf16: torch.Tensor,
    update_fp32: torch.Tensor,
) -> None:
    """Deterministic Kahan-compensated update for pure BF16 parameters.

    Args:
        w_bf16: Model parameter stored in bfloat16 (updated in-place).
        comp_bf16: Zero-initialized compensation buffer in bfloat16 (updated in-place).
        update_fp32: Intended signed delta (e.g., -lr * step - lr * wd * w) in float32.
    """
    # Accumulate pending rounding error into the new update in FP32
    total_delta = update_fp32 + comp_bf16.float()
    w_fp32 = w_bf16.float()
    w_next_fp32 = w_fp32 + total_delta
    w_next_bf16 = w_next_fp32.to(torch.bfloat16)

    # Save exact rounding residual (note sign: target minus rounded value)
    comp_next = (w_next_fp32 - w_next_bf16.float()).to(torch.bfloat16)

    w_bf16.copy_(w_next_bf16)
    comp_bf16.copy_(comp_next)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Memory math confusion**: Do *not* expect `w_bf16 + comp_bf16` (`4 bytes/param`) to beat an FP32 master weight (`4 bytes/param`) *by itself*! The real memory saving (`~37–46%` non-activation memory in `optimi`) comes from **two** combined changes: (a) eliminating the *duplicate* `2 bytes/param` BF16 shadow copy kept beside FP32 master weights, and (b) storing optimizer moments (`m_t`, `v_t`) in BF16 instead of FP32 while running the step arithmetic in FP32.
- **Sign-convention bug in compensation**: Confusing `comp = (t - w) - y` (classic negated Kahan) vs `comp = w_next_fp32 - w_next_bf16` (positive residual to add next step) flips the sign of the rounding-residual compensation `c` (subtracting accumulated rounding error instead of adding it back) and stalls or destabilizes training! Always unit-test against FP64 accumulation over 10,000 tiny `1e-5` steps.
- **Checkpoint serialization requirement**: If you drop `comp_bf16` when saving/resuming a checkpoint during LR cooldown, you silently lose the banked sub-ULP increments (minor at high LR, noticeable near end of cosine decay). Persist `comp_bf16` inside the optimizer state dict.
- **Do not apply decoupled weight decay before FP32 promotion**: Computing `w.mul_(1 - lr * wd)` directly in BF16 swallows weight decay completely on every step where `lr * wd < 1/256`; fold weight decay into `update_fp32` *before* the Kahan step.
- **Forward/backward weight precision unchanged**: Kahan summation fixes optimizer update loss only—it does not change gradient precision during `Fprop`/`Bprop`.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `param_dtype` | `bfloat16` | Native model weights; no separate FP32 master copy |
| `comp_dtype` | `bfloat16` | Matches `param_dtype`; combined `(w, c)` spans ~15 bits of mantissa precision |
| `moment_dtype` | `bfloat16` (in `optimi`) or `float32` | Keep `v_t` in `float32` if seeing small-`eps` instability |
| `step_compute_dtype` | `float32` | Mandatory for `m_t`/`v_t` updates, WD, and `comp` addition |
| `kahan_sum` | `True` (when `lr` small or BF16 params) | Safe to enable throughout training; zero extra tuning |

## 100-Step Smoke Test

- **Micro unit test (mandatory):** Initialize `w = torch.ones(1024, dtype=torch.bfloat16)`, apply `10_000` steps of `update = -1e-4`. Naive BF16 stays stuck at `1.0000`; Kahan-compensated BF16 should end at `~0.0000` (within 1 BF16 ULP).
- **Training smoke test:** Compare 200 steps of pure-BF16 + Kahan against mixed-precision FP32 master weights on identical seeds; confirm loss delta `< 0.1%`, weight-decay norm trajectory matches, and step-time overhead stays `< 2%` when fused.

## When NOT to Use

- If you already store FP32 master weights on disk/HBM for compatibility with frameworks expecting FP32 parameter states (e.g., standard Megatron/FSDP FP32-master pipelines).
- For `fp8`/`fp4` weight updates or parameters with massive dynamic range shifts where `comp_bf16` could represent >128× stale offset after a sudden large update (reset/clamp isn't needed for normal `w_next_fp32 - w_next_bf16`, which is bounded by 0.5 ULP of `w_next`).
- If stochastic rounding is already fused natively in hardware (e.g., specialized accelerators) and determinism isn't required.
