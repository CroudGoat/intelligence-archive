---
id: parallel-transformer-blocks
name: Parallel Attention + FFN Transformer Blocks (PaLM / GPT-J)
category: ffn-activations
modalities:
  - text
  - vision
era: 2022
summary: "Runs Self-Attention and FFN sub-layers in parallel from the same normalized input (y = x + Attn(Norm(x)) + FFN(Norm(x))) so QKV and FFN projections fuse into one large GEMM and Tensor Parallelism cuts All-Reduces in half—with a documented quality tradeoff at small-to-mid scales."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Parallel Attention-MLP
  - PaLM Block
  - GPT-J Block
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off:
  - sample-efficiency
blast_radius: local-module
symptoms_addressed:
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - tensor-sequence-parallelism
    - pre-ln-rmsnorm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "PaLM: Scaling Language Modeling with Pathways (Chowdhery et al., Google)"
    date: "2022-04"
    scale:
      params_total: "8B vs 62B -> 540B"
      precision: "bf16"
    outcome: mixed
    metric: "wall_clock_speed_vs_perplexity"
    delta: "~15% faster training step time via fused QKV+FFN matmuls and half the TP All-Reduces; showed small quality regression at 8B that largely disappeared by 62B"
    notes: "Used in GPT-J, PaLM, Cohere Command-R, and ViT-22B; notably NOT adopted by Llama 3, DeepSeek-V3, Qwen3, or OLMo 2, which kept sequential blocks for higher per-parameter quality."
    source_url: "https://arxiv.org/abs/2204.02311"
    locator: "Section 2"
sources:
  - title: "PaLM: Scaling Language Modeling with Pathways"
    url: "https://arxiv.org/abs/2204.02311"
    kind: paper
  - title: "Scaling Vision Transformers to 22 Billion Parameters"
    url: "https://arxiv.org/abs/2302.05442"
    kind: paper
---

## Mechanism

A standard sequential Transformer block applies `h = x + Attn(Norm_1(x))` and then `y = h + FFN(Norm_2(h))` (two serial dependencies, two separate input projections, and **two** Tensor Parallel All-Reduces per layer). A **Parallel Block** removes the serial dependency:

```
x_norm = RMSNorm(x)
y = x + Attn(x_norm) + FFN(x_norm)
```

This lets the kernel fuse `[W_Q, W_K, W_V, W_gate, W_up]` into a single wide input GEMM, fuse `[W_O, W_down]` into one output projection, and execute **one** Tensor Parallel All-Reduce per layer instead of two (~15% higher wall-clock step throughput).

## Minimal Clean-Room Pseudocode

```python
def parallel_block_forward(x, norm, attn, ffn):
    h = norm(x)
    # In production, fuse QKV + FFN_in GEMMs and W_O + W_down TP All-Reduce
    return x + attn(h) + ffn(h)
```

## Hyperparameter Knobs & Safe Defaults

- Only fuse the TP collective when `TP >= 4` (that's where cutting 2 collectives to 1 pays off most).
- If using `qk-norm` inside a parallel block (like ViT-22B), keep `qk-norm` independent of the shared input norm.

## 100-Step Smoke Test

- Verify **both** step throughput (`+10–15%` at `TP = 8`) AND iso-token validation loss at your target scale: if running `< 30B` dense models with modern Async-TP overlap (which already hides TP latency on sequential blocks), sequential blocks usually win on IsoFLOP quality!

## Tradeoffs, Failure Modes & Scale Behavior

- **Why 2024–2026 frontier models mostly reverted to sequential blocks:** Parallel blocks halve the effective sequential compositional depth of a model (`L` serial steps instead of `2L`), hurting reasoning/perplexity at `<= 10B`. Meanwhile, **Async-TP GEMM-collective overlap** and **FSDP2** removed most of the TP communication penalty that originally motivated parallel blocks in 2022.
