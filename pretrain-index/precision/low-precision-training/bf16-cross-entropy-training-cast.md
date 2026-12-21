---
id: bf16-cross-entropy-training-cast
name: "BF16 Cross-Entropy During Training (with FP32 Validation Only)"
category: low-precision-training
modalities:
  - text
  - multimodal
era: 2025
summary: "Drops the explicit .float() cast of logits before F.cross_entropy during training while preserving FP32 for validation CE reporting. Eliminates a large [B*T, V] FP32 materialization and HBM bandwidth bottleneck in speedrun settings, though it remains untested at large vocabulary sizes (V >= 128K) and frontier horizons where BF16 logsumexp can bias rare-token gradients."
optimizes:
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - BF16 Cross-Entropy
  - Skip FP32 Logit Cast
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off:
  - stability
blast_radius: config-only
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - fused-chunked-cross-entropy
  conflicts_with:
    - fp32-precision-islands-and-wd-masks
  evolved_from: []
observations:
  - source_label: "modded-nanogpt PR #133 (Record #37)"
    date: "2025"
    scale:
      params_total: "124M"
      seq_len: "variable speedrun window"
      precision: "BF16 CE (train) / FP32 CE (val)"
      hardware: "8xH100"
    outcome: positive
    metric: "wall_clock_time_to_target_val_loss"
    delta: "Reached target validation loss in 148.98s (2.483 min) by removing the .float() cast before F.cross_entropy during training while keeping FP32 validation CE"
    notes: "Practitioner speedrun finding on ~50K vocab size; removes a full [B*T, V] FP32 logit tensor allocation and bandwidth pass. Untested at V >= 128K + 100B+ frontier scale."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/133"
    locator: "PR #133 (Record #37, modded-nanogpt)"
assumptions:
  relies_on:
    - "Moderate vocabulary size (e.g., V ~ 50K) and well-bounded logit magnitudes (e.g., via logit softcapping or QK-Norm)"
    - "FP32 precision retained strictly during evaluation/validation reporting so benchmarks remain exact and comparable"
  why_it_stalled: "At large vocabulary sizes (V >= 128K) or late in trillion-token runs, BF16's 7-bit mantissa inside logsumexp/softmax can round away small rare-token probabilities and subtly bias cross-entropy gradients; fused chunked FP32 cross-entropy kernels (`fused-chunked-cross-entropy`) achieve even larger memory savings with full FP32 math."
sources:
  - title: "modded-nanogpt PR #133"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/133"
    kind: pull_request
---

## Problem & Motivation

Standard LLM training recipes treat casting `lm_head` logits from `BF16` to `FP32` right before `F.cross_entropy` as an inviolable rule. For large batch-sequence products `B*T` and vocabularies `V = 50K–256K`, that single `.float()` cast allocates and reads/writes an enormous `[B*T, V]` tensor (e.g., `65,536 × 128,256 × 4 bytes ≈ 33.6 GB` in FP32 vs `16.8 GB` in BF16—doubling both peak HBM footprint and memory traffic right at the end of the network).

In `modded-nanogpt` PR #133, dropping `.float()` **strictly on the training path** (keeping FP32 for validation loss reporting) saved significant HBM bandwidth and helped push the 8×H100 speedrun record down to `148.98s` (`2.483 min`) without hurting speedrun convergence.

## Mechanism & Clean-Room Architecture

The implementation is minimal: compute `lm_head(x)` in `BF16` and pass logits directly to `F.cross_entropy` during training, while casting logits to `FP32` inside the `@torch.no_grad()` validation loop.

Because `BF16` retains the exact same 8-bit exponent range as `FP32`, `exp(logit - max_logit)` does not overflow more readily than `FP32`. The actual hazard is **mantissa rounding (7-bit)**: summing `V` small probabilities in `logsumexp` inside `BF16` (if the underlying kernel does not accumulate in FP32 registers) can lose precision on low-probability tail tokens and distort the exact `p_i - y_i` gradient.

```python
import torch
import torch.nn.functional as F

def compute_ce_loss(
    logits_bf16: torch.Tensor,
    targets: torch.Tensor,
    is_val: bool = False,
) -> torch.Tensor:
    """Skip FP32 cast on train path; preserve FP32 strictly for validation."""
    if is_val:
        logits = logits_bf16.float()
    else:
        logits = logits_bf16
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-100,
    )
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Kernel-dependent behavior (`PyTorch` vs `Triton` vs `CUTLASS`)**: Some fused CUDA/PyTorch `cross_entropy_loss` implementations silently accumulate `logsumexp` in FP32 registers even when given `BF16` inputs—meaning the speedup comes purely from halving `[B*T, V]` HBM reads/writes. Other custom kernels accumulate in BF16 and suffer severe gradient bias! Always inspect or unit-test the exact kernel backing `F.cross_entropy`.
- **Untested at `V >= 128K` and frontier horizons**: With `V = 128K–256K` and long overtraining runs, rare tail tokens contribute tiny gradients that sit near BF16's `2^-8 = 1/256` half-ULP round-to-nearest threshold (full ULP `2^-7 = 1/128`) relative to `sum(exp)`. Do not assume a 124M `V = 50K` speedrun win generalizes blindly to a 70B `V = 152K` run.
- **Keep validation CE in FP32**: Never compare BF16 training/val CE directly against FP32 runs—rounding differences in the reported scalar loss can mimic fake `0.002–0.01` regressions or improvements.
- **Logit explosion risk**: If logits aren't bounded (no `logit-softcapping` or `z-loss`), extreme logit magnitudes combined with BF16 rounding amplify softmax saturation.
- **Superior alternative if memory-bound**: For large `V`, `fused-chunked-cross-entropy` (e.g., Liger / Cut Cross-Entropy) keeps internal `logsumexp` in **FP32** while never even materializing the `[B*T, V]` matrix in HBM at all—beating BF16 CE on *both* memory and numerical accuracy.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `train_logit_dtype` | `bfloat16` | Safe to test when `V <= 64K` and logits are bounded |
| `val_logit_dtype` | `float32` | Always keep FP32 for apples-to-apples benchmark reporting |
| `z_loss_weight` | `1e-4` (optional) | Bounds max logit magnitude if spikes appear |
| `prefer_chunked_ce` | Recommended for `V >= 128K` | Gives FP32 accuracy without materializing `[B*T, V]` |

## 100-Step Smoke Test

- Compare `BF16` vs `FP32` cross-entropy on the exact same batch: check scalar loss delta (`< 1e-3`), max per-token gradient diff (`dL/dlogits`), and rare-token (`p < 1e-4`) gradient bias.
- Run a 200-step A/B on identical seeds and confirm validation loss (always measured in FP32) and `grad_norm` match the FP32-CE baseline while step time decreases measurably.

## When NOT to Use

- At `V >= 128K` or `100B+` frontier runs without first running a controlled long-horizon A/B—especially when `fused-chunked-cross-entropy` eliminates the entire logit buffer in FP32 anyway.
- If your run uses auxiliary **z-loss** (`logsumexp^2`) or distillation KL losses sensitive to exact tail probability normalization without FP32 accumulation inside the fused kernel.
- Never cast logits to **FP16** (5-bit exponent overflows easily when `logit > 11`, since `exp(11.09) ≈ 65,513 > 65,504`).
