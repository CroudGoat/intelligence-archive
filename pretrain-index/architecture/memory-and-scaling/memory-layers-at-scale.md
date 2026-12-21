---
id: memory-layers-at-scale
name: "Memory Layers at Scale (Sparse Key-Value Parametric Memory)"
category: memory-and-scaling
modalities:
  - text
era: 2024
summary: "Meta FAIR's 1T-token scaling study inserting trainable parallel product-key value lookup tables up to 128B memory parameters inside 1B-8B dense Transformers, matching or beating 2x-compute dense baselines and MoEs especially on factual QA."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - Memory Layers at Scale
  - Meta Memory Layers
  - Memory+
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - val-downstream-mismatch
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - swiglu-and-gated-ffns
  conflicts_with: []
  evolved_from:
    - peer-product-key-million-experts
observations:
  - source_label: "Memory Layers at Scale (Berges et al., Meta FAIR, 2024)"
    date: "2024-12"
    scale:
      params_total: "1B-8B dense backbone + up to 128B memory params"
      tokens: "1T"
      precision: "bf16"
    outcome: positive
    metric: "downstream_factual_qa_and_compute"
    delta: "Outperformed dense baselines trained with >2x the compute budget and matched or beat matched-compute MoEs, with largest margins on factual knowledge benchmarks (e.g. NaturalQuestions/TriviaQA)"
    notes: "Used parallel product-key lookup tables with custom distributed EmbeddingBag kernels; gains concentrate on factual recall rather than pure reasoning."
    source_url: "https://arxiv.org/abs/2412.09764"
    locator: "Sections 3-5"
assumptions:
  relies_on:
    - "A large fraction of LLM capacity is spent memorizing associative key-value world facts, which sparse lookup tables store far more cheaply per FLOP than dense FFNs."
    - "Sharded parallel lookup kernels across GPUs keep 128B-scale embedding reads fast during 1T-token training."
  why_it_stalled: "Pure lookup tables excel at rote factual recall but offer smaller gains on multi-step mathematical/coding reasoning, and demand custom multi-node sharded sparse embedding infrastructure distinct from standard dense/MoE stacks."
sources:
  - title: "Memory Layers at Scale"
    url: "https://arxiv.org/abs/2412.09764"
    kind: paper
---

## Problem & Motivation

Dense LLMs scale factual storage by scaling **every** matrix weight—meaning doubling world knowledge roughly doubles training FLOPs and inference compute! Meta FAIR's **Memory Layers at Scale** tests a clean hypothesis across **1 trillion tokens** and up to **128B memory parameters**: *what if you keep a compact 1B–8B dense Transformer backbone for reasoning, and bolt trainable product-key key-value lookup tables directly inside a few layers to hold the world's facts?*

## Mechanism & Clean-Room Architecture

Building on `peer-product-key-million-experts` (PKM), Memory Layers at Scale makes the layer **truly practical at 100B+ memory scale**:

1. Replace the FFN (or insert in parallel alongside it) at 1–3 evenly spaced layers (e.g., middle layers of a 1B–8B backbone).
2. Normalize the input `x` via `RMSNorm`, project to a query `q`, and run **product-key nearest-neighbor retrieval** over `N = C^2` learnable keys to obtain the `top-k` slot indices and softmax weights `w_1..k`.
3. Look up the `k` corresponding value vectors `v_i` from a **huge sharded embedding table** `[N, d_val]` using a fused `EmbeddingBag`-style weighted-sum kernel.
4. Apply a **SiLU input gate** (a key upgrade over vanilla PKM!): `out = (SiLU(W_g x) * sum_i w_i v_i) @ W_o`. This multiplicative gating lets the model suppress memory retrieval when tokens need pure syntax/reasoning rather than factual recall.
5. **Distributed scaling:** Shard the `[N, d_val]` value table across GPUs using custom model-parallel EmbeddingBag collectives (so each rank holds `1/P` of the 128B memory rows and returns only the reduced `[B, T, d_val]` sum—zero `[B, T, k, d_val]` blowup!).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedMemoryLayerRef(nn.Module):
    """Minimal single-GPU reference for Meta's gated product-key Memory Layer.

    Production 128B-scale training shards `values` across ranks with a custom
    fused distributed EmbeddingBag / lookup-sum kernel.
    """

    def __init__(self, d_model: int, n_sub: int = 512, top_k: int = 32, d_key: int = 256):
        super().__init__()
        self.n_sub = n_sub
        self.top_k = top_k
        self.norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_key * 2, bias=False)
        self.k1 = nn.Parameter(torch.randn(n_sub, d_key) * (d_key ** -0.5))
        self.k2 = nn.Parameter(torch.randn(n_sub, d_key) * (d_key ** -0.5))
        self.values = nn.EmbeddingBag(n_sub * n_sub, d_model, mode="sum", sparse=False)
        self.gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.values.weight, std=d_model ** -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        h = self.norm(x.reshape(-1, orig[-1]))
        q1, q2 = self.q_proj(h).chunk(2, dim=-1)
        s1, s2 = q1 @ self.k1.T, q2 @ self.k2.T
        v1, i1 = torch.topk(s1, k=self.top_k, dim=-1)
        v2, i2 = torch.topk(s2, k=self.top_k, dim=-1)

        cand_s = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)
        cand_i = (i1.unsqueeze(-1) * self.n_sub + i2.unsqueeze(-2)).flatten(-2)
        scores, sel = torch.topk(cand_s, k=self.top_k, dim=-1)
        idx = cand_i.gather(-1, sel)
        weights = torch.softmax(scores.float(), dim=-1).to(h.dtype)

        # Fused weighted sum avoids materializing [T, top_k, d]
        retrieved = self.values(idx, per_sample_weights=weights)
        gated = F.silu(self.gate(h)) * retrieved
        return self.out_proj(gated).reshape(orig)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Silently decaying 128B memory rows:** Exclude `values.weight` from decoupled weight decay (or use sparse row-wise updates) so rare long-tail facts aren't eroded to zero between sightings.
- **Value table precision & AdamW memory:** A 128B-parameter memory table in FP32 AdamW needs >1 TB of optimizer state alone! Shard across data-parallel nodes or use reduced-precision optimizer states (`quantized-optimizer-states-8bit` / `adafactor-factored-moments` / BF16+stochastic rounding).
- **Factual recall vs reasoning skew:** Expect massive gains on knowledge-intensive QA (`TriviaQA`, `NaturalQuestions`, Wikipedia entities) and much more modest deltas on pure math/logic—report both separately when running scaling ablations so you don't extrapolate factual gains onto reasoning!
- **Key balancing / initialization:** Without normalized queries and balanced key init, early training traffic piles onto a tiny corner of the `C x C` key grid; monitor slot hit histograms early.
- **Avoid materializing `k` vectors:** Use `nn.EmbeddingBag(..., mode="sum")` or a custom Triton fused reduce kernel rather than `self.values(idx).sum(-2)`.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `layer_count` | `1 – 3` layers | Placed in middle of backbone | Keeps distributed lookup sync minimal |
| `top_k` | `32` | `16 – 64` | Number of memory slots summed per token |
| `n_sub` | `512 – 2048` | `N = n_sub^2` total rows | Total factual storage capacity |
| `input_gate` | `SiLU(W_g x)` | Multiplicative gate on retrieval | Lets reasoning tokens mute lookup noise |
| `table_wd` | `0.0` | Strictly exclude | Preserves rare long-tail fact vectors |

## 100-Step Smoke Test

1. Confirm `values` forward/backward uses fused `EmbeddingBag` / reduce semantics (check peak memory doesn't scale linearly with `top_k`).
2. Log fraction of unique memory slots accessed over 100 steps and max slot collision frequency to rule out product-key collapse.
3. Verify zero `values.weight` rows decay when untouched across 10 consecutive steps.

## When NOT to Use

- **When RAG / external retrieval is cheaper or knowledge must stay editable:** Static parametric tables require retraining/continual updates to change stale facts.
- **Single-node compute-bound reasoning runs:** Dense math/code pre-training sees smaller gains from massive lookup tables than factual QA corpora.
