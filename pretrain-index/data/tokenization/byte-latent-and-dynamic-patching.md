---
id: byte-latent-and-dynamic-patching
name: Tokenizer-Free Byte Latent Transformers (BLT) & Dynamic Chunking (H-Net)
category: tokenization
modalities:
  - text
  - bio-scientific
  - multimodal
era: 2024
summary: "Eliminates static BPE vocabularies by operating directly on raw byte streams grouped into variable-length patches via next-byte entropy thresholds (Meta BLT) or end-to-end learned routing (H-Net), allocating more compute to high-entropy transitions and boosting robustness on code, typos, and DNA."
optimizes:
  - compute-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - BLT
  - Byte Latent Transformer
  - H-Net
  - Dynamic Chunking
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - bpb-and-scaling-ladder-evals
    - pre-ln-rmsnorm
  conflicts_with:
    - bpe-and-vocab-scaling
  evolved_from:
    - bpe-and-vocab-scaling
observations:
  - source_label: "Byte Latent Transformer: Patches Scale Better Than Tokens (Pagnoni et al., Meta, ACL 2025)"
    date: "2024-12"
    scale:
      params_total: "1B -> 8B"
      tokens: "4T bytes"
      precision: "bf16"
    outcome: positive
    metric: "inference_flops_and_robustness"
    delta: "Matched Llama 3 8B quality at up to 50% fewer inference FLOPs while achieving vastly superior character-level, noisy-text, and low-resource robustness by dynamically sizing patches via a lightweight 100M byte-entropy model"
    notes: "Fixed-size byte patching degraded sharply vs entropy-based dynamic patching."
    source_url: "https://doi.org/10.18653/v1/2025.acl-long.453"
    locator: "Section 3-5, Figure 1-4"
  - source_label: "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling: H-Net (Hwang et al., ICLR 2026)"
    date: "2025-07"
    scale:
      params_total: "350M-1.3B (Text, Code, Chinese, DNA)"
      precision: "bf16"
    outcome: positive
    metric: "data_efficiency_and_bpb"
    delta: "Learned chunk boundaries end-to-end (~4.5-5 bytes/chunk without an external entropy model), outperforming BPE Transformers on morphologically rich languages and achieving up to 4x data efficiency on DNA/code"
    notes: "Uses a cosine-similarity boundary router + straight-through smoothing + load-balancing ratio loss."
    source_url: "https://arxiv.org/abs/2507.07955"
    locator: "Section 3-5, Table 1-3"
  - source_label: "Fast Byte Latent Transformer / Fast BLT (2026)"
    date: "2026-05"
    scale:
      params_total: "BLT-D, BLT-S, and BLT-DV byte-level variants"
    outcome: positive
    metric: "generation_memory_bandwidth_cost"
    delta: "Adds auxiliary block-wise diffusion (BLT-D), local-decoder self-speculation past patch boundaries (BLT-S), and diffusion+AR verification (BLT-DV), cutting estimated generation memory-bandwidth cost by >50% vs. vanilla BLT"
    notes: "Directly targets slow byte-by-byte autoregressive decoding in patch-based byte LMs."
    source_url: "https://arxiv.org/abs/2605.08044"
    locator: "Abstract"
  - source_label: "Byte Language Models: Scaling, Emergent Abstractions, and Information Allocation (Wang et al., 2026)"
    date: "2026-10"
    scale:
      params_total: "Standard byte Transformers (no specialized patch architecture)"
    outcome: positive
    metric: "scaling_vs_subword_and_speculative_decoding"
    delta: "With token-superposition training and hash embeddings, plain byte Transformers consistently outperform subword Transformers as scale increases; up to 25% of intermediate layers can be restricted to emergent local segmentation positions; speculative decoding achieves 3.4x more accepted tokens than subword Transformers"
    notes: "Shows Transformers learn subword-like local abstractions emergently without explicit dynamic patchers."
    source_url: "https://arxiv.org/abs/2610.05978"
    locator: "Abstract"
sources:
  - title: "Byte Latent Transformer: Patches Scale Better Than Tokens"
    url: "https://doi.org/10.18653/v1/2025.acl-long.453"
    kind: paper
  - title: "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"
    url: "https://arxiv.org/abs/2507.07955"
    kind: paper
  - title: "Fast Byte Latent Transformer"
    url: "https://arxiv.org/abs/2605.08044"
    kind: paper
  - title: "Byte Language Models: Scaling, Emergent Abstractions, and Information Allocation"
    url: "https://arxiv.org/abs/2610.05978"
    kind: paper
---

## Mechanism

Static BPE (`bpe-and-vocab-scaling`) fragments rare languages, breaks on character/spelling edits, and wastes equal FLOPs on trivial predictable suffixes as on high-entropy word starts. **Tokenizer-free hierarchical architectures** replace fixed subwords with three stages:
1. **Local Byte Encoder (lightweight):** Encodes raw UTF-8 bytes (augmented with hash n-gram byte embeddings in BLT) and pools bytes into variable-length **latent patches**.
   - **BLT:** Uses a small frozen 100M byte-level LM to place patch boundaries wherever next-byte entropy spikes above a threshold `theta`.
   - **H-Net:** Learns boundary probability `p_t = 0.5 * (1 - cos(q_t, k_{t-1}))` **end-to-end** via a differentiable routing module + target compression-ratio loss!
2. **Global Latent Transformer (heavy):** Runs standard deep Transformer layers over the compressed patch sequence (matching or beating BPE sequence compression, e.g., `~4.5–6 bytes/patch`).
3. **Local Byte Decoder (lightweight):** Cross-attends (BLT) or upsamples (H-Net) patch representations back to per-byte predictions (`V = 256`!).

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def hnet_boundary_probs(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    # Predicts a chunk boundary whenever consecutive byte representations diverge sharply
    q_n = F.normalize(q, dim=-1)
    k_prev = F.normalize(F.pad(k[:, :-1], (0, 0, 1, 0)), dim=-1)
    p_boundary = 0.5 * (1.0 - (q_n * k_prev).sum(dim=-1))  # in [0, 1]
    p_boundary[:, 0] = 1.0  # First byte always opens a chunk
    return p_boundary
```

## Hyperparameter Knobs & Safe Defaults

- **Target patch/chunk ratio:** Target `~4.5–6.0 bytes/patch` to match BPE throughput; pushing compression too high (`>8 bytes/patch`) overloads the tiny local decoder and hurts perplexity.
- **Byte n-gram hash embeddings (BLT critical detail):** Adding lightweight local hashed byte 3–8-gram embeddings to the byte encoder gave a major BPB boost at almost zero FLOP cost (closely related to `engram-and-hashed-ngram-memory`).

## 100-Step Smoke Test

- Log mean bytes-per-patch (`target ~4.5–6.0`) and patch-length variance: if the router collapses to `1 byte/patch` (no compression) or `max_len` (constant chunks), retune the H-Net ratio balance loss or BLT entropy threshold before scaling.

## Tradeoffs, Failure Modes & Scale Behavior

- **Systems irregularity:** Variable-length patches per sequence require ragged/varlen attention packing across batches (`flash-attention-training-backward`) and add serving complexity compared to fixed-vocab BPE.
- Not yet proven at `100B+` frontier scale (`untested-at-scale`), though uniquely strong on **non-linguistic byte modalities** (DNA/genomics, raw binary/code, morphologically rich scripts).
