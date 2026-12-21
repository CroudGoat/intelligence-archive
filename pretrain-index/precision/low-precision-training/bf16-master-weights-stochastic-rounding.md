---
id: bf16-master-weights-stochastic-rounding
name: Mixed-Precision Lineage (FP16 Loss Scaling → BF16 + FP32 Master Weights → BF16 Stochastic Rounding)
category: low-precision-training
modalities:
  - modality-agnostic
era: 2017
summary: "Traces how mixed-precision pre-training evolved from FP16 dynamic loss scaling (2017) to BF16 Tensor Core compute with FP32 master weights (2019-2024 default), and shows how stochastic rounding removes the FP32 master-weight memory tax completely."
optimizes:
  - systems-throughput
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - Mixed Precision Training
  - FP16 Dynamic Loss Scaling
  - BF16 Master Weights
  - Pure BF16 Stochastic Rounding
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: optimizer-loop
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - oom-activation-memory
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - fp32-precision-islands-and-wd-masks
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Mixed Precision Training (Micikevicius et al., NVIDIA/Baidu, ICLR 2018)"
    date: "2017-10"
    scale:
      params_total: "CNNs / RNNs / Transformers (Volta V100)"
      precision: "fp16 + fp32 master"
    outcome: positive
    metric: "throughput_and_convergence"
    delta: "Unlocked 2x-3x Volta Tensor Core speedup with zero accuracy loss by keeping FP32 master weights and scaling loss by 2^k so tiny gradients stay inside FP16's narrow 5-bit exponent range"
    notes: "FP16 max value is only 65,504 and subnormal floor is ~6e-8, making large LLM runs chronically prone to overflow/underflow spikes."
    source_url: "https://arxiv.org/abs/1710.03740"
    locator: "Section 3-4, Table 1-3"
  - source_label: "Revisiting BFloat16 Training (Zamirai et al., Microsoft)"
    date: "2020-10"
    scale:
      params_total: "BERT / ResNet / Transformers"
      precision: "pure bf16 + stochastic rounding"
    outcome: positive
    metric: "accuracy_without_fp32_master"
    delta: "Showed naive pure-BF16 round-to-nearest stalls completely when lr * update < 0.5 * BF16_ULP (~3.9e-3 * |w|), while adding unbiased stochastic rounding to BF16 weight updates recovers full FP32-master accuracy and saves 4 bytes/param"
    notes: "Explains why pure BF16 without FP32 master weights OR stochastic rounding silently plateaus mid-training once LR decays!"
    source_url: "https://arxiv.org/abs/2010.06192"
    locator: "Section 3-4, Figure 1-4"
sources:
  - title: "Mixed Precision Training"
    url: "https://arxiv.org/abs/1710.03740"
    kind: paper
  - title: "Revisiting BFloat16 Training"
    url: "https://arxiv.org/abs/2010.06192"
    kind: paper
---

## Mechanism

BF16 (`1 sign, 8 exponent, 7 mantissa`) shares FP32's full `1e-38` to `3e+38` dynamic range, completely eliminating FP16's brittle loss-scaling overflow dance—**but its 7-bit mantissa has coarse resolution (`1 ULP ≈ 0.78%` of `|w|`)!**

Because a single optimizer step typically moves weights by `||Δw|| / ||w|| ≈ 1e-4` to `1e-3` (which is **smaller than half a BF16 ULP `~3.9e-3`**!), applying `w_bf16 = bf16(w_bf16 - lr * update)` with standard round-to-nearest rounds **nearly 100% of late-stage updates straight back to `w_bf16`**, causing a silent **late-stage training freeze**!

There are exactly two valid fixes:
1. **FP32 Master Weights (Universal Safe Default):** Keep an FP32 copy of weights (`4 bytes/param`) inside the optimizer, apply updates in FP32, and cast down to BF16 for forward/backward GEMMs.
2. **Pure BF16 + Stochastic Rounding (Memory-Saving Alternative):** Store weights *only* in BF16 (saving 4 bytes/param), compute `w_new_fp32 = w.float() - lr * update.float()`, and **stochastically round** `w_new_fp32` back to BF16 (adding 16 uniform random bits to the truncated lower 16 mantissa bits before truncation!).

## Minimal Clean-Room Pseudocode

```python
import torch

def fp32_to_bf16_stochastic(x_fp32: torch.Tensor) -> torch.Tensor:
    # Fast bitwise unbiased stochastic rounding from IEEE-754 FP32 -> BF16
    bits = x_fp32.view(torch.int32)
    rand_16 = torch.randint(0, 1 << 16, bits.shape, device=bits.device, dtype=torch.int32)
    # Add random 16-bit noise to the lower 16 mantissa bits, then truncate to upper 16 bits (BF16)
    rounded = (bits + rand_16) & ~0xFFFF
    return rounded.view(torch.float32).to(torch.bfloat16)
```

## Hyperparameter Knobs & Safe Defaults

- **Default for `1B–1T` runs:** Use **BF16 compute + FP32 master weights + FP32 gradient reduction** (`zero-fsdp-sharding` `reduce_dtype=fp32`) unless severely HBM-bound.
- **When using pure BF16 weights** (e.g., `modded-nanogpt` or memory-tight single-GPU runs): **NEVER** use plain round-to-nearest—always apply `fp32_to_bf16_stochastic` on the optimizer step!

## 100-Step Smoke Test

- Log fraction of weights that actually changed value after an optimizer step at `lr = 1e-5` (late cooldown simulation): with FP32 master weights or BF16 stochastic rounding, updates continue reducing loss smoothly; with buggy pure-BF16 round-to-nearest, `>95%` of weights freeze to `Δw == 0`!

## Tradeoffs, Failure Modes & Scale Behavior

- Historical note: FP16 + dynamic loss scaling (`GradScaler`) is obsolete on Ampere/Hopper/Blackwell (BF16/FP8/FP4), remaining relevant only on legacy Turing/Volta (`V100`, `T4`) GPUs that lack native BF16 Tensor Cores.
