---
id: cross-layer-kv-sharing-yoco-cla
name: Cross-Layer KV Cache Sharing (CLA & YOCO)
category: memory-and-scaling
modalities:
  - text
  - multimodal
era: 2024
summary: "Reuses Key and Value projections computed by earlier Transformer layers across subsequent layers—either in adjacent groups (Cross-Layer Attention) or by caching only one midpoint KV pair for the entire upper half of the network (YOCO)—cutting KV memory by 2x-20x."
optimizes:
  - downstream-inference
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - YOCO
  - You Only Cache Once
  - CLA
  - Cross-Layer Attention
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - sample-efficiency
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - grouped-query-attention
    - sliding-window-and-hybrid-local-global-attention
  conflicts_with: []
  evolved_from:
    - grouped-query-attention
observations:
  - source_label: "Reducing Transformer KV Cache Size with Cross-Layer Attention (Brandon et al., MIT, NeurIPS 2024)"
    date: "2024-05"
    scale:
      params_total: "1B-3B"
      tokens: "30B-100B"
      precision: "bf16"
    outcome: positive
    metric: "kv_cache_and_val_loss"
    delta: "CLA2 (sharing KV across pairs of adjacent layers) cut KV cache by an additional 2x on top of MQA/GQA at near-identical perplexity Pareto frontier"
    notes: "Sharing across >4 layers caused noticeable perplexity degradation."
    source_url: "https://doi.org/10.52202/079017-2758"
    locator: "Section 3-4, Figure 2-3"
  - source_label: "You Only Cache Once: YOCO (Sun et al., Microsoft, NeurIPS 2024)"
    date: "2024-05"
    scale:
      params_total: "3B-13B"
      tokens: "1.6T"
      seq_len: 1048576
      precision: "bf16"
    outcome: positive
    metric: "kv_cache_and_1m_context"
    delta: "Split decoder into a lower O(1)-memory self-decoder (retention/sliding-window) plus an upper cross-decoder reusing a single global KV pair, cutting KV memory by ~L/2x and scaling cleanly to 1M context"
    notes: "Also allows O(1) prefill-skipping / early-exit synergies, though requires careful design when sharding across Pipeline Parallel stages."
    source_url: "https://doi.org/10.52202/079017-0235"
    locator: "Section 2-4, Table 1-2"
sources:
  - title: "Reducing Transformer Key-Value Cache Size with Cross-Layer Attention"
    url: "https://doi.org/10.52202/079017-2758"
    kind: paper
  - title: "You Only Cache Once: Decoder-Decoder Architectures for Language Models"
    url: "https://doi.org/10.52202/079017-0235"
    kind: paper
---

## Mechanism

`grouped-query-attention` and `multi-head-latent-attention` compress KV caches *within* a single layer (head dimension). **Cross-Layer KV Sharing** compresses KV caches along the orthogonal **depth (`L`) dimension**:
- **CLA (Cross-Layer Attention):** Partition layers into groups of `k` (typically `k = 2`). Layer `0` computes `K, V`; layer `1` computes its own fresh `Q` and attends directly over layer `0`'s cached `K, V` (reinvesting saved `W_K, W_V` parameters into FFN width).
- **YOCO (You Only Cache Once):** Splits the model in half: the bottom `L/2` layers use efficient sliding-window or linear attention (no global KV cache) to produce a single midpoint `K_mid, V_mid`, and all top `L/2` layers perform cross-attention against that **one** shared global KV pair!

## Minimal Clean-Room Pseudocode

```python
# CLA-2: odd layers reuse the immediately preceding even layer's (K, V)
shared_kv = None
for layer_idx, block in enumerate(layers):
    if layer_idx % 2 == 0:
        x, shared_kv = block(x, external_kv=None)      # computes fresh K, V
    else:
        x, _ = block(x, external_kv=shared_kv)         # computes fresh Q, reuses shared_kv
```

## Hyperparameter Knobs & Safe Defaults

- **CLA group size:** `k = 2` (sharing across adjacent pairs) is almost free in perplexity and avoids multi-stage PP headaches if each PP stage contains an even number of layers. `k >= 4` starts hurting long-context retrieval.
- **Combining with GQA:** CLA composes multiplicatively with GQA (`GQA-8 + CLA-2 = 16×` KV compression).

## 100-Step Smoke Test

- Verify gradients flow back from every consumer layer (`layer 2i+1`) into the producer layer's `W_K, W_V` (`layer 2i`) and verify exact KV-cache memory reduction (`50%` for CLA-2) during a dummy decode pass.

## Tradeoffs, Failure Modes & Scale Behavior

- **Pipeline Parallelism warning:** YOCO broadcasts `K_mid, V_mid` from layer `L/2` to every layer `L/2 + 1 ... L`, creating heavy inter-stage activation forwarding if `PP` cuts across the upper half. CLA-2 avoids this as long as PP boundaries fall between pairs.
- At frontier `100B+` scale, `multi-head-latent-attention` (MLA) and `hybrid-ssm-transformer-interleaving` have seen wider production adoption than YOCO, while CLA-2/KV-sharing has been adopted selectively in edge/small models (e.g., Gemma 3n / mobile LLMs).
