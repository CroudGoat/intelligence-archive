---
id: sequence-length-curriculum
name: Staged Sequence-Length Curriculum & Long-Context Data Engineering (4K → 32K → 128K)
category: data-mixing-curriculum
modalities:
  - text
  - video
  - multimodal
era: 2024
summary: "Runs 85%-95% of pre-training tokens at short context (4K-8K) where O(S^2) attention FLOPs stay minimal, then progressively extends to 32K-128K+ over the final 5%-15% of tokens using length-upsampled coherent documents, RoPE base scaling/YaRN, and intra-document masking."
optimizes:
  - compute-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Long-Context Curriculum
  - Staged Context Extension
  - Progressive Sequence Length Warmup
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - long-context-degradation
  - low-mfu
  - oom-activation-memory
edges:
  requires:
    - rope-and-context-extension
    - document-packing-intra-doc-masking
  synergizes_with:
    - context-parallelism-ring-ulysses
    - mid-training-annealing-cooldown
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Data Engineering for Scaling LLMs to 128K Context (Fu et al., ICML 2024)"
    date: "2024-02"
    scale:
      params_total: "7B / 13B"
      tokens: "1B-5B continual long-context tokens"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "long_context_niah_and_short_eval"
    delta: "Upsampling naturally long documents WHILE preserving the original domain mix (books, repo-level code, papers) unlocked near-100% 128K retrieval in <5B tokens without hurting short-context MMLU"
    notes: "Key negative result: naively filtering strictly for >64K documents skews heavily toward books and collapses code/general short-context performance unless per-domain balance is preserved!"
    source_url: "https://arxiv.org/abs/2402.10171"
    locator: "Section 3-4, Figure 2-4"
  - source_label: "The Llama 3 Herd of Models (Meta — 6-Stage 8K -> 128K)"
    date: "2024-07"
    scale:
      params_total: "8B / 70B / 405B"
      tokens: "~800B long-context stage out of 15.6T"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "compute_savings_and_128k_retrieval"
    delta: "Training 95% of tokens at 8K and extending gradually across 6 stages from 8K to 128K over ~800B tokens saved enormous quadratic attention FLOPs while achieving strong 128K retrieval"
    notes: "Similarly, DeepSeek-V3 trained 14.8T at 4K then ran two short YaRN stages (32K for 1000 steps, 128K for 1000 steps) to reach 128K context!"
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.4.2"
sources:
  - title: "Data Engineering for Scaling Language Models to 128K Context"
    url: "https://arxiv.org/abs/2402.10171"
    kind: paper
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
---

## Mechanism

Attention FLOPs scale as `O(S^2)` while MLP FLOPs scale as `O(S)`. Pre-training all 15T tokens at `128K` context wastes the vast majority of cluster FLOPs on attention scores across short 1K–2K web documents packed together!

**Staged Sequence-Length Curriculum** runs the bulk of pre-training (`85%–95%` of tokens) at `4K` or `8K` (where attention is `<15%` of total FLOPs and `CP = 1`), then steps up sequence length in stages (`4K → 32K → 128K` or `8K → 16K → 32K → 64K → 128K`):
1. **RoPE adjustment:** Raise RoPE `base` (`10K → 500K → 1M+`) or enable `YaRN` (`rope-and-context-extension`) at each context transition.
2. **Per-domain length upsampling (Fu et al. 2024):** Upsample naturally coherent long documents **within every domain** (multi-file GitHub repositories sorted by import graph, full books, long papers, multi-turn transcripts) while maintaining the overall domain balance (`web`, `code`, `math`, `books`).
3. **Keep `batch_size_tokens` constant:** When doubling sequence length `S`, halve micro-batch sequence count `B` and turn on `context-parallelism-ring-ulysses` so global tokens-per-step stays unchanged!

## Minimal Clean-Room Pseudocode

```python
# Staging rule: keep global tokens/step invariant across sequence-length transitions
def stage_batch_config(target_global_tokens: int, seq_len: int, dp_size: int, micro_seqs_per_gpu: int = 1):
    tokens_per_micro = seq_len * micro_seqs_per_gpu * dp_size
    grad_accum = max(1, target_global_tokens // tokens_per_micro)
    return {"seq_len": seq_len, "grad_accum": grad_accum, "actual_global_tokens": grad_accum * tokens_per_micro}
```

## Hyperparameter Knobs & Safe Defaults

- **Short-context warmup even inside speedruns:** Even `modded-nanogpt` starts at shorter sequence/window lengths early in training (when local n-gram statistics dominate) and warms up to full window size—saving early attention FLOPs!
- **Never concatenate random unrelated short docs to fake 128K:** True long-range dependency learning requires genuinely long, coherent documents (repository-level code concatenated by directory/dependency order is one of the highest-signal 128K sources!).

## 100-Step Smoke Test

- Right after stepping from `4K → 32K` or `32K → 128K`, run a 10-minute **Needle-in-a-Haystack / RULER** depth-by-length heatmap check AND a short-context `4K` validation BPB check: retrieval at the new length should jump sharply within `200–1,000` steps while `4K` BPB stays flat (if `4K` BPB spikes, RoPE base/YaRN scaling or LR is misaligned!).

## Tradeoffs, Failure Modes & Scale Behavior

- Requires enabling `context-parallelism-ring-ulysses` at `>= 32K–64K` to prevent HBM OOMs.
- Jumping straight from `4K` to `128K` in one step with too high an LR can destabilize attention gradients; 2–3 intermediate stages (or lower LR during extension) converge far more cleanly.
