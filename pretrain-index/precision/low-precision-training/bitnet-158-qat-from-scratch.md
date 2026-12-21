---
id: bitnet-158-qat-from-scratch
name: Native 1.58-Bit Ternary Pre-training (BitNet b1.58 QAT-from-Scratch)
category: low-precision-training
modalities:
  - text
  - multimodal
era: 2024
summary: "Pre-trains every linear weight natively in ternary {-1, 0, +1} (absmean scaling + Straight-Through Estimator over FP32/BF16 shadow weights) with 8-bit activations, ReLU^2, and SubLN—matching full-precision 2B peers on 4T tokens at ~0.4 GB serving weight footprint."
optimizes:
  - downstream-inference
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - BitNet b1.58
  - Ternary LLM Pre-training
  - 1.58-Bit QAT
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off:
  - compute-efficiency
  - stability
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - relu-squared-activation
    - post-ln-and-deepnorm
    - wsd-schedule
  conflicts_with: []
  evolved_from:
    - bf16-master-weights-stochastic-rounding
observations:
  - source_label: "The Era of 1-bit LLMs: BitNet b1.58 (Ma et al., Microsoft Research)"
    date: "2024-02"
    scale:
      params_total: "700M -> 3.9B"
      tokens: "100B"
      precision: "1.58-bit weights / INT8 activations"
    outcome: positive
    metric: "perplexity_and_inference_energy"
    delta: "Matched FP16 Llama perplexity starting around 3B scale while replacing floating-point multiplies with additions at inference (cutting weight memory ~10x)"
    notes: "Requires higher peak learning rates (~2x-4x FP16 baseline) so shadow weights cross ternary rounding boundaries."
    source_url: "https://arxiv.org/abs/2402.17764"
    locator: "Section 2-3, Table 1-2"
  - source_label: "BitNet b1.58 2B4T Technical Report (Ma et al., Microsoft Research)"
    date: "2025-04"
    scale:
      params_total: "2.4B"
      tokens: "4T"
      precision: "1.58-bit weights / INT8 activations"
    outcome: positive
    metric: "downstream_benchmarks_and_memory"
    delta: "Matched leading open 1.5B-2B full-precision models (Qwen2.5-1.5B, Gemma-2-2B) across reasoning/math/code at ~0.4 GB non-embedding weight footprint"
    notes: "Used ReLU^2 FFNs, SubLN normalization before output projections, and a two-stage learning rate + weight decay schedule (zeroing WD in Stage 2!)."
    source_url: "https://arxiv.org/abs/2504.12285"
    locator: "Section 2-3, Table 1-2"
sources:
  - title: "BitNet b1.58 2B4T Technical Report"
    url: "https://arxiv.org/abs/2504.12285"
    kind: report
  - title: "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits"
    url: "https://arxiv.org/abs/2402.17764"
    kind: paper
---

## Mechanism

Post-training quantization (PTQ) collapses severely below 4 bits, especially for overtrained small models (`overtraining-inference-optimal-scaling`). **BitNet b1.58** trains directly with ternary weights `{-1, 0, +1}` from step 0 via Quantization-Aware Training (QAT):
1. **Absmean Ternary Weight Quantization:** Scale each weight matrix by its mean absolute value `gamma = mean(|W|)` and round to `{-1, 0, +1}`: `W_q = clip(round(W / (gamma + eps)), -1, 1)`.
2. **Per-Token Absmax INT8 Activations:** Quantize activations to `[-127, 127]` (`W1.58A8`).
3. **Straight-Through Estimator (STE):** Forward pass uses `W_q * gamma` (quantized); backward pass passes gradients straight through `round` into full-precision **FP32/BF16 shadow weights**!
4. **SubLN + ReLU²:** Inserts an extra `RMSNorm` right before `W_O` and `W_down` (`SubLN`) to bound activation variance before INT8 quantization, and uses `relu-squared-activation` for sparsity.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BitLinear158(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.norm = nn.RMSNorm(in_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        # Per-token absmax INT8 activation quantization with STE
        x_scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        x_q = x + ((x * x_scale).round().clamp(-127, 127) / x_scale - x).detach()
        # Absmean ternary weight quantization {-1, 0, +1} with STE
        w_scale = 1.0 / self.weight.abs().mean().clamp(min=1e-5)
        w_q = self.weight + ((self.weight * w_scale).round().clamp(-1, 1) / w_scale - self.weight).detach()
        return F.linear(x_q, w_q)
```

## Hyperparameter Knobs & Safe Defaults

- **Much higher peak LR (`2×–4×` BF16 baseline):** Ternary thresholds create dead zones for tiny updates; BitNet requires a higher peak LR early so shadow weights actually flip sign across `{-1, 0, +1}`.
- **Two-stage weight decay (BitNet 2B4T trick!):** Apply `wd = 0.1` in Stage 1, then drop **`wd = 0.0`** during Stage 2 cooldown so ternary flips stabilize cleanly!
- Keep embeddings and `lm_head` in BF16 (do NOT ternarize embeddings/head).

## 100-Step Smoke Test

- Log **weight flip rate** (fraction of weights changing ternary state `{-1, 0, +1}` per step) and the zero-weight fraction (healthy runs stabilize around `~30–40%` zeros): if flip rate is `0.0` at step 100, peak LR is too low!

## Tradeoffs, Failure Modes & Scale Behavior

- **Training is NOT faster than BF16/FP8 on current GPUs!** Because shadow weights and STE backward run in BF16/FP32 with extra fake-quant ops, BitNet trades **extra training time** for **massive CPU/edge inference speedups and `~10×` smaller serving weights**.
- Not yet publicly demonstrated at `70B–671B` frontier scale (`untested-at-scale`) where `nvfp4-fp4-pretraining` already delivers native Blackwell training *and* inference speedups.
