---
id: grouped-query-attention
name: Grouped-Query Attention (GQA)
category: attention-mechanisms
modalities:
  - text
  - vision
  - multimodal
era: 2023
summary: "Shares each Key/Value head across a group of G Query heads (interpolating between MHA and MQA), cutting inference KV-cache footprint and training KV projection memory by Gx while matching MHA pre-training quality at scale."
optimizes:
  - downstream-inference
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - GQA
  - Multi-Query Attention
  - MQA
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - sample-efficiency
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - qk-norm
    - rope-and-context-extension
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "GQA: Training Generalized Multi-Query Transformer Models (Ainslie et al.)"
    date: "2023-05"
    scale:
      params_total: "T5-Large / XXL (up to 11B)"
      precision: "bf16"
    outcome: positive
    metric: "downstream_quality_and_latency"
    delta: "GQA-8 matched full MHA quality across summarization/QA benchmarks at nearly MQA decode speed; uptraining from MHA converged within 5% of original pre-training compute"
    notes: "Showed MQA (1 KV head) suffered measurable quality loss and training instability that GQA-8 eliminated."
    source_url: "https://arxiv.org/abs/2305.13245"
    locator: "Section 3, Table 1, Figure 3"
  - source_label: "The Llama 3 Herd of Models (Meta)"
    date: "2024-07"
    scale:
      params_total: "8B / 70B / 405B"
      tokens: "15.6T"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "production_kv_reduction"
    delta: "8 KV heads across 8B (32Q, 4:1), 70B (64Q, 8:1), and 405B (128Q, 16:1) scaled cleanly to 128K context with 4x-16x KV cache reduction"
    notes: "Parameters saved from shrinking W_k and W_v are typically reallocated into a wider SwiGLU FFN intermediate dimension to keep total FLOPs and param count constant."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.2, Table 3"
sources:
  - title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
    url: "https://arxiv.org/abs/2305.13245"
    kind: paper
  - title: "Fast Transformer Decoding: One Write-Head is All You Need (MQA)"
    url: "https://arxiv.org/abs/1911.02150"
    kind: paper
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
---

## Mechanism

Multi-Head Attention (MHA) assigns `n_kv = n_q` key/value heads; Multi-Query Attention (MQA, Shazeer 2019) collapses all KV heads to `n_kv = 1`, which drastically shrinks KV cache bandwidth but degrades pre-training stability and long-context retrieval. GQA partitions the `n_q` query heads into `n_kv` groups of size `G = n_q / n_kv`, sharing one K head and one V head per group. Crucially, pre-training recipes almost always **reinvest the saved K/V parameter budget into FFN hidden width**, yielding iso-parameter parity or slight wins over dense MHA while delivering `G×` smaller KV caches at inference.

## Minimal Clean-Room Pseudocode

```python
import torch.nn.functional as F

def gqa_attention(q, k, v, is_causal: bool = True):
    # q: [B, n_q, S, d_head], k/v: [B, n_kv, S, d_head]
    # PyTorch >= 2.5 SDPA supports native enable_gqa without materializing repeated KV in HBM
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
```

## Hyperparameter Knobs & Safe Defaults

- **Group ratio `G = n_q / n_kv`**: `4:1` or `8:1` is the universal sweet spot for `1B–70B`; `16:1` works at `400B+` when paired with `8` KV heads (which also divides cleanly across Tensor Parallel degree `TP=8` without replicating KV heads!).
- **TP sharding rule (critical systems detail):** Always choose `n_kv` to be a multiple of your Tensor Parallelism degree `TP` (typically `n_kv = 8` for 8-GPU nodes) so each TP rank owns whole KV heads with zero redundant KV replication.

## 100-Step Smoke Test

- Verify `enable_gqa=True` (or FlashAttention native GQA) is active rather than `k.repeat_interleave(G)` before attention, which silently wastes activation HBM during training. Confirm backward gradient norm on `W_k`/`W_v` scales cleanly (each KV head accumulates gradients from `G` query heads).

## Tradeoffs, Failure Modes & Scale Behavior

- At `tiny-speedrun` scale (`<500M`) when optimizing pure pre-training loss per step without serving constraints, full MHA can slightly edge out aggressive GQA (`8:1`) unless FFN width is widened to compensate.
- For extreme KV compression (`>90%` reduction vs MHA) without losing head diversity, `multi-head-latent-attention` (MLA) supersedes GQA at the cost of higher implementation complexity.
