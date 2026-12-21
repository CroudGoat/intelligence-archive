---
id: quantized-optimizer-states-8bit
name: Block-Wise 8-Bit (and 4-Bit) Quantized Optimizer States
category: memory-activation-kernels
modalities:
  - modality-agnostic
era: 2021
summary: "Compresses AdamW's FP32 first and second moment buffers (8 bytes/param) into 8-bit dynamic-exponent or quantile blocks (2 bytes/param) via block-wise normalization, cutting optimizer HBM by 75% with negligible loss impact at small-to-mid scale."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - 8-bit AdamW
  - bitsandbytes Adam8bit
  - Block-wise Quantized Optimizer
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - oom-activation-memory
edges:
  requires:
    - adamw-decoupled
  synergizes_with:
    - zero-fsdp-sharding
  conflicts_with:
    - coat-fp8-optimizer-activation-compression
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "8-bit Optimizers via Block-wise Quantization (Dettmers et al., ICLR 2022)"
    date: "2021-10"
    scale:
      params_total: "up to 1.5B GPT-2 / RoBERTa / ViT"
      precision: "fp16/bf16 + 8-bit moments"
    outcome: positive
    metric: "memory_and_perplexity"
    delta: "Cut optimizer state memory by 75% (from 8 bytes/param to 2 bytes/param) while matching 32-bit AdamW perplexity and speeding up memory-bound optimizer steps"
    notes: "Uses dynamic tree quantization (for signed first moment m) and block-wise (2048-element) scaling + stable embedding layer exclusion."
    source_url: "https://arxiv.org/abs/2110.02861"
    locator: "Section 3-5, Table 1-2"
  - source_label: "DeepSeek-V3 Technical Report (BF16 Optimizer Moments)"
    date: "2024-12"
    scale:
      params_total: "671B MoE"
      tokens: "14.8T"
      precision: "fp8 weights + bf16 moments + fp32 master"
    outcome: positive
    metric: "optimizer_memory_at_frontier"
    delta: "Stored AdamW first and second moments in BF16 (4 bytes/param) instead of FP32 across 14.8T tokens with zero loss degradation, while keeping FP32 master weights"
    notes: "Frontier labs at 100B+ often prefer BF16 moments (2x savings, native hardware) or Muon (eliminating 2nd moment on 2D weights) over 8-bit quantile lookup tables."
    source_url: "https://arxiv.org/abs/2412.19437"
    locator: "Section 3.3.3"
sources:
  - title: "8-bit Optimizers via Block-wise Quantization"
    url: "https://arxiv.org/abs/2110.02861"
    kind: paper
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
---

## Mechanism

In mixed-precision `adamw-decoupled`, the two FP32 momentum tensors `m` and `v` consume `8 bytes/param` (half of the total `16 bytes/param` static state). Quantizing `m` and `v` naively to INT8 fails because a single huge outlier gradient stretches the scale and crushes small moments to zero. **Block-wise 8-bit Adam** partitions each state tensor into small independent blocks (e.g., `2048` elements) each with its own FP32 `absmax` scale, and uses **non-linear dynamic-exponent quantization** (higher precision near zero, wide dynamic range for outliers) so `m` and `v` compress to `1 byte` each.

## Minimal Clean-Room Pseudocode

```python
# Conceptual block-wise absmax scaling for optimizer state compression (2048-element blocks)
import torch

def blockwise_normalize(state: torch.Tensor, block_size: int = 2048):
    flat = state.view(-1)
    pad = (block_size - flat.numel() % block_size) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    scales = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    return blocks / scales, scales, pad
```

## Hyperparameter Knobs & Safe Defaults

- **Embedding exclusion (mandatory!):** Always keep token embedding optimizer states in **FP32** (`min_8bit_size` / `StableEmbedding`) because sparse, non-uniform token frequency gradients suffer severe quantization distortion in 8-bit.
- **Alternative at `100B+` frontier:** Storing Adam moments in **BF16** (DeepSeek-V3) or switching 2D matrices to `muon-optimizer` (which has no second moment at all) avoids custom quantization lookup tables and scales cleanly over 10T+ tokens.

## 100-Step Smoke Test

- Compare 1,000-step loss curve against FP32 AdamW on the exact same seed: curves should overlap within `0.002` nats; if a gap opens early, check whether embeddings or 1D LayerNorm/RMSNorm parameters were accidentally quantized.

## Tradeoffs, Failure Modes & Scale Behavior

- Huge win on **single-node / memory-constrained** `1B–13B` runs (where FSDP across 8 GPUs isn't enough).
- At `100B+` multi-trillion scale, `v_t` (squared gradients spanning `1e-12` to `1e-2`) can underflow in coarse 8-bit blocks; BF16 moments + FP32 master weights (or Muon) is the safer frontier choice.
