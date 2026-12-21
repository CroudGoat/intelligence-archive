---
id: sliding-window-and-hybrid-local-global-attention
name: Sliding Window Attention (SWA) & Interleaved Local-Global Attention (5:1 / 1:1)
category: attention-mechanisms
modalities:
  - text
  - vision
  - multimodal
era: 2020
summary: "Restricts most Transformer layers to a fixed-size local sliding attention window W (e.g. 512-4096 tokens, O(1) KV cache) while interleaving periodic full global attention layers (e.g. 5:1 in Gemma 3, 1:1 in Gemma 2), slashing KV cache and long-context training FLOPs with minimal quality loss."
optimizes:
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Sliding Window Attention
  - SWA
  - Local-Global Hybrid Attention
  - Gemma 3 5:1 Attention
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - downstream-inference
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - flash-attention-training-backward
    - grouped-query-attention
    - nope-and-hybrid-irope
    - rope-and-context-extension
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Longformer (Beltagy et al.) & Mistral 7B (Jiang et al.)"
    date: "2023-10"
    scale:
      params_total: "7B (W=4096)"
      precision: "bf16"
    outcome: mixed
    metric: "long_context_retrieval_vs_throughput"
    delta: "Pure SWA (every layer windowed at W=4096) doubled 16K speed and capped KV cache, but subsequent Mistral releases quietly dropped pure SWA because pure-local receptive fields degrade exact long-distance needle retrieval"
    notes: "Major lesson: pure SWA struggles with sharp long-range recall; interleaving explicit FULL global attention layers fixes it completely!"
    source_url: "https://arxiv.org/abs/2310.06825"
    locator: "Section 2"
  - source_label: "Gemma 3 Technical Report (Google DeepMind — 5:1 Local:Global)"
    date: "2025-03"
    scale:
      params_total: "1B / 4B / 12B / 27B"
      tokens: "2T-14T"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "kv_cache_and_128k_perplexity"
    delta: "Using 5 local SWA layers (W=1024, RoPE base 10K) per 1 global full-attention layer (RoPE base 1M) cut 128K KV cache overhead by ~5x vs Gemma 2's 1:1 ratio with virtually zero perplexity regression"
    notes: "Different RoPE bases on local (10K) vs global (1M) layers is a clean, high-leverage design detail!"
    source_url: "https://arxiv.org/abs/2503.19786"
    locator: "Section 2, Figure 2"
sources:
  - title: "Gemma 3 Technical Report"
    url: "https://arxiv.org/abs/2503.19786"
    kind: report
  - title: "Mistral 7B"
    url: "https://arxiv.org/abs/2310.06825"
    kind: report
  - title: "Longformer: The Long-Document Transformer"
    url: "https://arxiv.org/abs/2004.05150"
    kind: paper
---

## Mechanism

Pure Sliding Window Attention (SWA) caps every layer's receptive field to `[t - W, t]`, theoretically propagating information `L × W` tokens across `L` layers—but empirically information smears out over multi-hop local propagation, hurting exact 64K–128K copy/retrieval.

**Interleaved Local-Global Attention** pairs cheap local SWA layers with periodic full-context global attention layers:
- **Gemma 2 (`1:1`):** Alternating 1 local (`W = 4096`) and 1 global layer (`~50%` KV reduction).
- **Gemma 3 (`5:1`):** 5 local layers (`W = 1024`, RoPE base `10K`) for every 1 global layer (full `128K`, RoPE base `1M`) — cutting KV cache at 128K by **~83%** while preserving full 128K needle-in-a-haystack retrieval!
- **`modded-nanogpt` speedrun:** Uses a long-short sliding window pattern with progressive window warmup (small `W` early in training → larger `W` late) directly inside FlashAttention-3!

## Minimal Clean-Room Pseudocode

```python
# FlashAttention native sliding window (zero extra mask memory, true O(S * W) compute!)
# from flash_attn import flash_attn_func
def local_or_global_attn(q, k, v, is_global: bool, window: int = 1024):
    window_size = (-1, -1) if is_global else (window - 1, 0)
    return flash_attn_func(q, k, v, causal=True, window_size=window_size)
```

## Hyperparameter Knobs & Safe Defaults

- **Sweet-spot ratio:** `3:1` to `5:1` local:global layers with `W = 1024` or `4096` (Gemma 3 ablated `1:1`, `3:1`, `5:1`, `7:1` and found `5:1` with `W = 1024` hit the Pareto knee!).
- **Dual RoPE bases (Gemma 3 detail):** Keep a tight local RoPE `base = 10,000` on SWA layers (sharper local position resolution) and a wide `base = 1,000,000` (or `nope-and-hybrid-irope`!) on global layers!
- **Always use native FlashAttention `window_size` or `flex_attention`:** Never materialize a banded `[S, S]` boolean mask tensor, which destroys the `O(S * W)` speedup.

## 100-Step Smoke Test

- Verify step time at `S = 32K` drops substantially compared to all-global attention (proving FlashAttention is skipping out-of-window tiles!) and verify that a `128K` synthetic retrieval probe still passes via the global layers.

## Tradeoffs, Failure Modes & Scale Behavior

- Far simpler to implement and serve than `native-sparse-attention-nsa` or `hybrid-ssm-transformer-interleaving`, making `3:1`–`5:1` Local-Global SWA + GQA one of the highest ROI low-blast-radius recipes for 128K+ pre-training.
