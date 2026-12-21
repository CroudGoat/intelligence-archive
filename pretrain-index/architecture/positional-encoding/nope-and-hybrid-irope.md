---
id: nope-and-hybrid-irope
name: NoPE (No Positional Encoding) & Interleaved RoPE/NoPE (iRoPE)
category: positional-encoding
modalities:
  - text
  - multimodal
era: 2023
summary: "Relies on causal attention's implicit positional ordering by omitting explicit positional embeddings on global attention layers (NoPE) while keeping RoPE strictly on local/chunked layers (iRoPE), improving ultra-long-context extrapolation without RoPE frequency drift."
optimizes:
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - NoPE
  - iRoPE
  - Interleaved RoPE NoPE
  - SmolLM3 NoPE
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - sliding-window-and-hybrid-local-global-attention
    - hybrid-ssm-transformer-interleaving
    - rope-and-context-extension
  conflicts_with: []
  evolved_from:
    - rope-and-context-extension
observations:
  - source_label: "The Impact of Positional Encoding on Length Generalization (Kazemnejad et al., NeurIPS 2023)"
    date: "2023-05"
    scale:
      params_total: "Small-scale length generalization suite"
      precision: "bf16"
    outcome: positive
    metric: "out_of_distribution_length_extrapolation"
    delta: "Proved theoretically and empirically that causal masking alone implicitly encodes absolute & relative position, allowing pure NoPE Transformers to extrapolate cleanly past training length where RoPE/sinusoidal fail"
    notes: "Later production models (SmolLM3 3B, Llama 4 Scout/Maverick, Nemotron-H) adopted hybrid RoPE/NoPE (iRoPE) because pure NoPE can slightly trail RoPE on short-context retrieval unless paired with local RoPE or SSM layers."
    source_url: "https://doi.org/10.52202/075280-1082"
    locator: "Section 3-5, Table 1-2"
  - source_label: "Llama 4 Multimodal Intelligence Blog (Meta AI, 2025)"
    date: "2025-04"
    scale:
      params_total: "109B-400B MoE (Scout/Maverick)"
      seq_len: "1M-10M"
    outcome: positive
    metric: "frontier_long_context_production_adoption"
    delta: "Adopted interleaved RoPE/NoPE (iRoPE) with chunked attention and inference-time temperature scaling on NoPE global layers to support 1M-10M contexts"
    source_url: "https://ai.meta.com/blog/llama-4-multimodal-intelligence/"
    locator: "Architecture / iRoPE section"
sources:
  - title: "The Impact of Positional Encoding on Length Generalization in Transformers"
    url: "https://doi.org/10.52202/075280-1082"
    kind: paper
  - title: "The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation"
    url: "https://ai.meta.com/blog/llama-4-multimodal-intelligence/"
    kind: blog
---

## Mechanism

Causal attention masking (`j <= i`) breaks permutation invariance all by itself—early layers can trivially count token positions using attention weights over BOS/earlier tokens. When extending context from `8K` to `1M–10M` tokens, RoPE's sinusoidal angles eventually hit unseen phase combinations.

**Hybrid RoPE / NoPE (`iRoPE` — adopted in SmolLM3 and Llama 4):**
- Apply standard **RoPE** on **3 out of every 4 layers** (often combined with chunked/local sliding window attention) to give sharp local positional indexing and fast convergence.
- Drop positional embeddings completely (**NoPE**) on **every 4th global full-attention layer** (often paired with inference-time **attention temperature scaling** `s = 1 + beta * log(1 + floor(pos / s_scale))` to keep long-range softmax entropy sharp at `1M+` tokens!).
- Similarly, in `hybrid-ssm-transformer-interleaving` (like `Nemotron-H`), Mamba-2's sequential recurrence already supplies rich positional ordering, letting all sparse attention layers run pure **NoPE**!

## Minimal Clean-Room Pseudocode

```python
# Clean 3:1 iRoPE layer schedule (SmolLM3 / Llama 4 pattern)
def use_rope_on_layer(layer_idx: int, nope_every: int = 4) -> bool:
    return ((layer_idx + 1) % nope_every) != 0
```

## Hyperparameter Knobs & Safe Defaults

- **Ratio:** `3:1` RoPE:NoPE (`nope_every = 4`) preserves full short-context perplexity while dramatically smoothing long-context extension (`64K → 1M+`).
- **Temperature scaling at ultra-long context (`>128K`):** On NoPE global layers, softmax attention spreads thin over `1M` tokens; scaling `Q` mildly by `1 + beta * log(pos / floor)` during inference/long-context tuning sharpens needle retrieval.

## 100-Step Smoke Test

- Compare `3:1` iRoPE vs `100%` RoPE on a `300M` proxy run trained at `2K` context and evaluated zero-shot at `8K` and `16K`: iRoPE should match `2K` BPB identically while showing much lower perplexity blowup at `8K–16K`!

## Tradeoffs, Failure Modes & Scale Behavior

- **Pure 100% NoPE caveat:** Dropping RoPE from *every* layer can slow early convergence and slightly trail RoPE on exact short-context positional syntax at `<3B`; `3:1` hybrid `iRoPE` captures the best of both worlds at zero extra cost.
