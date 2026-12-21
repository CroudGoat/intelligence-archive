---
id: late-stage-qat-paretoq-cooldown
name: "Late-Stage QAT & Optimal Full-Precision-to-QAT Budget Allocation (ParetoQ / Gemma 3)"
category: low-precision-training
modalities:
  - text
  - multimodal
era: 2025
summary: "Allocates the bulk of pre-training compute to full-precision pre-training (FPT) followed by a targeted Quantization-Aware Training (QAT) cooldown phase—optionally distilled against the unquantized model's logits (as in Gemma 3). ParetoQ unifies 1-bit to 4-bit regimes, showing FPT+QAT splits dominate both pure PTQ and full from-scratch ternary QAT on the accuracy-vs-bits frontier."
optimizes:
  - downstream-inference
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - ParetoQ
  - Late-Stage QAT
  - Gemma 3 QAT
  - FPT+QAT Compute Allocation
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - sample-efficiency
blast_radius: optimizer-loop
symptoms_addressed:
  - val-downstream-mismatch
  - late-stage-plateau
  - fp8-fp4-underflow-nan
edges:
  requires:
    - mid-training-annealing-cooldown
  synergizes_with:
    - pretraining-logit-distillation
    - precision-aware-scaling-laws
    - bitnet-158-qat-from-scratch
  conflicts_with: []
  evolved_from:
    - bitnet-158-qat-from-scratch
observations:
  - source_label: "ParetoQ (Meta AI, 2025)"
    date: "2025-02"
    scale:
      precision: "1-bit, 1.58-bit, 2-bit, 3-bit, 4-bit"
    outcome: positive
    metric: "accuracy_vs_bitwidth_pareto_frontier"
    delta: "Unified 1-bit to 4-bit QAT scaling laws showing optimal full-precision-to-QAT compute splits and improved quantization schemes dominate prior low-bit recipes"
    notes: "Showed 2-bit quantization can sit on a stronger accuracy-per-bit Pareto point than extreme 1-bit/1.58-bit setups when paired with proper scaling and late-stage QAT compute allocation."
    source_url: "https://arxiv.org/abs/2502.02631"
    locator: "Abstract & Scaling Law / FPT-QAT Allocation Analysis"
  - source_label: "Gemma 3 Technical Report"
    date: "2025-03"
    scale:
      params_total: "1B-27B"
      precision: "INT4 QAT (distilled from BF16)"
    outcome: positive
    metric: "serving_memory_and_quality_retention"
    delta: "Production QAT checkpoints ship dramatically smaller memory footprints while closely preserving full-precision BF16 benchmark quality via logit-probability distillation during short QAT post-training"
    notes: "Uses non-quantized model output probabilities as targets during QAT rather than only hard next-token cross-entropy labels."
    source_url: "https://arxiv.org/abs/2503.19786"
    locator: "Quantization-Aware Training Section"
  - source_label: "facebookresearch/ParetoQ Official Code"
    date: "2025"
    scale:
      precision: "1-4 bit QAT"
    outcome: positive
    metric: "open_source_implementation"
    delta: "Reference PyTorch implementation of ParetoQ fake-quantization modules and training recipes"
    source_url: "https://github.com/facebookresearch/ParetoQ"
    locator: "Repository README"
assumptions:
  relies_on:
    - "A strong full-precision (BF16/FP8) pre-trained checkpoint or late-stage cooldown budget to run QAT"
    - "Teacher logits/probabilities (for distillation-stabilized QAT like Gemma 3) or carefully tuned LR warmup/decay for phase transition"
  why_it_stalled: "Extreme low-bit QAT (< 2-bit) still lags without massive token budgets or dedicated custom inference kernels; abrupt bit-width switches late in cooldown trigger phase-transition loss spikes if LR and step-size scales aren't warmed cleanly."
sources:
  - title: "ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization"
    url: "https://arxiv.org/abs/2502.02631"
    kind: paper
  - title: "facebookresearch/ParetoQ"
    url: "https://github.com/facebookresearch/ParetoQ"
    kind: repository
  - title: "Gemma 3 Technical Report"
    url: "https://arxiv.org/abs/2503.19786"
    kind: report
---

## Problem & Motivation

Teams targeting low-bit serving (`INT4`, `FP4`, `2-bit`, or `1.58-bit` ternary weights) historically faced a rigid binary choice:
1. **Post-Training Quantization (PTQ)**: Cheap, zero retraining, but suffers painful quality degradation at `<= 4` bits—especially on heavily overtrained small models (see `precision-aware-scaling-laws`).
2. **From-scratch QAT** (`bitnet-158-qat-from-scratch`): Learns quantization-friendly weights from step 0, but forces every training step to pay fake-quantization overhead, blocks standard BF16/FP8 pre-training flexibility, and permanently locks the run to a single bit-width.

**Late-Stage QAT** (and the compute-optimal split characterized by **ParetoQ** and shipped in **Gemma 3**) resolves this dilemma: run the vast majority of FLOPs in fast full-precision (`BF16`/`FP8`), then branch into a targeted **QAT phase** (often during or just after cooldown/annealing), optionally guided by KL distillation from the unquantized teacher checkpoint.

## Mechanism & Clean-Room Architecture

1. **Compute split**: Train for `~85–95%+` of tokens in full precision (`FPT`), producing a high-quality reusable master checkpoint.
2. **Quantization-Aware Fake-Quant Wrapper**: Insert differentiable Straight-Through Estimator (STE) fake-quantization on linear weights (and optionally activations/KV cache) using target serving format (e.g., per-group symmetric `INT4`, `2-bit` stretched-elastic, or `1.58-bit` ternary). Maintain FP32/BF16 shadow weights for smooth gradient accumulation.
3. **Transition & Distillation**: Rather than switching abruptly to hard CE loss only, **distill** against the frozen unquantized parent model's output probability distribution (`KL(p_teacher || p_qat)` or combined `CE + KL`). This preserves dark knowledge across rare/non-argmax tokens and prevents catastrophic forgetting during the discrete quantization shock.
4. **LR Schedule**: Re-warm briefly (or run a gentle constant-to-decay cooldown) specifically tuned for QAT step sizes, while keeping learnable clipping thresholds/scales initialized directly from the parent checkpoint's statistics.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def ste_round(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x

def fake_quant_per_group(w: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    """Clean-room symmetric per-group fake quantization with STE."""
    orig_shape = w.shape
    qmax = (1 << (bits - 1)) - 1  # e.g., 7 for INT4, 1 for 2-bit ternary-like
    wg = w.reshape(-1, group_size)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    w_q = ste_round(wg / scale).clamp(-qmax, qmax) * scale
    return w_q.reshape(orig_shape)

def qat_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    kl_weight: float = 1.0,
    ce_weight: float = 0.0,
    temp: float = 1.0,
) -> torch.Tensor:
    """Gemma-3-style logit probability distillation during late-stage QAT."""
    loss = 0.0
    if kl_weight > 0:
        # Flatten [B, T, V] -> [B*T, V] so reduction="batchmean" divides by B*T (matching F.cross_entropy)
        vocab = student_logits.size(-1)
        p_t = F.softmax(teacher_logits.detach().view(-1, vocab).float() / temp, dim=-1)
        log_p_s = F.log_softmax(student_logits.view(-1, vocab).float() / temp, dim=-1)
        kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temp ** 2)
        loss = loss + kl_weight * kl
    if ce_weight > 0:
        loss = loss + ce_weight * F.cross_entropy(student_logits.view(-1, student_logits.size(-1)), targets.view(-1))
    return loss
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Phase-transition shock when turning on fake-quant cold**: Jumping directly from BF16 into low-bit fake-quant (`<= 3`-bit) with a high LR or stale Adam momentum destroys pretrained representations. Re-initialize/warm optimizer moments gently and initialize quantization scales from live weight statistics *before* step 1 of QAT.
- **Serving-kernel alignment**: QAT *only* delivers inference speedup if the exact fake-quant scheme (group size, symmetric vs asymmetric, zero-point, activation clipping, KV-cache precision) matches the target serving kernel bit-for-bit. A mismatch between QAT group size `128` and serving group size `32` or per-channel throws away much of the QAT gain.
- **Don't forget embeddings / `lm_head` / norms**: Quantizing the unembedding projection (`lm_head`) or norms too aggressively at `<= 4` bits creates disproportionate logit drift compared to MLP/attention projections.
- **ParetoQ insight on extreme bit-widths**: Below 3 bits, naive uniform INT quantization stalls—ternary/stretched grids and properly tuned `FPT` vs `QAT` fraction matter more than simply running QAT longer.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `fpt_qat_split` | `85%–95% FPT / 5%–15% QAT` | Ultra-low-bit (`1–2` bit) needs larger QAT fraction than `INT4` |
| `bits` / `group_size` | `4-bit`, `g=128` (or match serving kernel) | `2-bit` sits strongly on ParetoQ frontier if kernels support it |
| `distill_loss` | Soft teacher KL (Gemma 3 style) | Pure KL or `KL + CE` suppresses quantization degradation |
| `qat_peak_lr` | Lower than main pre-training peak LR | Usually `0.1×–0.3×` of pre-training peak with short warmup + decay |
| `optimizer_reset` | Reset or soft-warm Adam `m_t`/`v_t` | Prevents huge initial steps from stale pre-QAT gradients |

## 100-Step Smoke Test

- Verify step-0 fake-quantized validation loss right after loading the parent checkpoint (before any gradient step) matches your PTQ baseline—catching group-size/axis reshape bugs immediately.
- Run 100–200 QAT steps and confirm loss drops steeply below the PTQ baseline and smoothly converges toward the BF16 teacher CE without NaN gradients from zero-scale groups.

## When NOT to Use

- If your target deployment is pure BF16 or FP8 serving where PTQ already has zero measurable loss drop.
- If you want *pre-training* speedups from low-bit Tensor Cores (QAT uses fake-quant simulation and is slightly *slower* per step than BF16; use `mxfp8-microscaling-pretraining` or `nvfp4-fp4-pretraining` for training-time acceleration).
- When maintaining teacher logits in GPU memory is prohibitive and you lack pre-cached top-K teacher logits or fast online teacher sharding (pure CE fallback still works for `>= 4`-bit with slightly higher recovery cost).
