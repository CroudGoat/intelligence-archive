---
id: ultramem-sparse-memory-networks
name: "UltraMem & UltraMemV2 (Ultra-Sparse Memory Networks)"
category: memory-and-scaling
modalities:
  - text
era: 2024
summary: "ByteDance's ultra-sparse key-value memory architecture scales to 20M slots (UltraMem) and 120B total / 2.5B active parameters (UltraMemV2) by integrating Tucker-decomposed, FFN-processed memory layers across every block to match 8-expert MoEs with far lower inference memory access cost."
optimizes:
  - compute-efficiency
  - downstream-inference
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - UltraMem
  - UltraMemV2
  - Ultra-Sparse Memory Network
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - late-stage-plateau
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - qk-norm
  conflicts_with: []
  evolved_from:
    - peer-product-key-million-experts
observations:
  - source_label: "Ultra-Sparse Memory Network (UltraMem, Huang et al., ICLR 2025)"
    date: "2024-11"
    scale:
      params_total: "Up to 20M memory slots (1B-class active compute)"
      precision: "bf16"
    outcome: positive
    metric: "inference_latency_and_quality"
    delta: "Matched dense/MoE quality with drastically lower inference memory access cost compared to coarse MoE (up to ~6x lower memory access latency at serving scale); trailed advanced fine-grained 8-expert MoEs prior to V2"
    notes: "Replaced brute-force product-key dot products with Tucker-decomposed query-key interaction (TDQKR) and implicit value expansion (IVE)."
    source_url: "https://arxiv.org/abs/2411.12364"
    locator: "Sections 2-4"
  - source_label: "UltraMemV2 (ByteDance, 2025)"
    date: "2025-08"
    scale:
      params_total: "120B total / 2.5B active"
      precision: "bf16"
    outcome: positive
    metric: "moe_parity_and_long_context"
    delta: "Closed the V1 quality gap to match 8-expert MoE baselines at 120B total / 2.5B active scale with superior long-context learning and far lower memory access footprint"
    notes: "Reworked block placement (memory in every block), initialization, value expansion, and memory-to-FFN compute ratio."
    source_url: "https://arxiv.org/abs/2508.18756"
    locator: "Sections 2-4"
assumptions:
  relies_on:
    - "Inference serving at small-to-medium batch size is memory-bandwidth bound on weight reads; reading a handful of memory value rows is far cheaper than streaming full FFN expert matrices."
    - "Tucker query-key decomposition and implicit value expansion preserve expressive retrieval without paying dense matrix FLOPs."
  why_it_stalled: "UltraMem V1 trailed top 8-expert MoEs on reasoning/hard benchmarks until V2 reworked architecture placement, initialization, and memory-to-FFN compute ratio; adoption still requires custom distributed embedding/memory kernels."
sources:
  - title: "Ultra-Sparse Memory Network"
    url: "https://arxiv.org/abs/2411.12364"
    kind: paper
  - title: "UltraMemV2: Memory Networks Scaling to 120B Parameters with Superior Long-Context Learning"
    url: "https://arxiv.org/abs/2508.18756"
    kind: paper
---

## Problem & Motivation

Sparse MoEs deliver great parameter-to-FLOP scaling, but at **low-batch inference** (e.g., long-context interactive decoding), routing each token in a batch to different FFN experts forces the GPU to stream **gigabytes of expert weights from HBM per step**—making MoEs severely memory-bandwidth bound!

**UltraMem** (and its frontier-ready successor **UltraMemV2**) solves the inference memory wall by shifting sparse capacity out of giant FFN matrices into **ultra-sparse key-value memory tables** (up to 20M slots / 120B total parameters). Fetching `k` tiny memory rows per token reads orders of magnitude fewer bytes from HBM than activating an 8-expert FFN!

## Mechanism & Clean-Room Architecture

UltraMem builds directly on `peer-product-key-million-experts` (PKM) with three structural upgrades designed to eliminate PKM's bottlenecks and catch up to MoEs:

1. **Tucker-Decomposed Query-Key Retrieval (TDQKR):** Instead of a rigid additive sum `s_1 + s_2` over two Cartesian sub-keys, scores interact through a compact learnable core tensor `C in R^{r x r}` (Tucker decomposition), boosting retrieval expressiveness while staying sub-linear.
2. **Implicit Value Expansion (IVE):** Rather than storing massive full-width value tables `[N, d]` directly, UltraMem retrieves smaller low-rank value embeddings `[N, d_mem]` and projects them through shared multi-virtual-memory linear/FFN projections—multiplying effective memory capacity while minimizing HBM footprint and keeping dense FLOP utilization high.
3. **UltraMemV2 scaling fixes:** Places lightweight memory layers inside **every Transformer block** (instead of sparse isolated layers), fixes value/key initialization variance so memory updates don't drown or stall behind the FFN, and balances the memory-to-FFN compute ratio (paired with FFN post-processing over retrieved memory values).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class UltraMemBlockRef(nn.Module):
    """Conceptual TDQKR + Implicit Value Expansion memory layer."""

    def __init__(self, d_model: int, d_mem: int = 256, n_sub: int = 256, top_k: int = 8, tucker_rank: int = 2):
        super().__init__()
        self.n_sub = n_sub
        self.top_k = top_k
        self.tucker_rank = tucker_rank
        self.q_proj = nn.Linear(d_model, d_mem * 2, bias=False)
        self.q1_norm = nn.LayerNorm(d_mem)
        self.q2_norm = nn.LayerNorm(d_mem)
        # Split keys per Tucker rank component so TDQKR couples both sub-key spaces via core C
        self.k1 = nn.Parameter(torch.randn(tucker_rank, n_sub, d_mem) * (d_mem ** -0.5))
        self.k2 = nn.Parameter(torch.randn(tucker_rank, n_sub, d_mem) * (d_mem ** -0.5))
        self.tucker_core = nn.Parameter(torch.eye(tucker_rank))
        self.values = nn.Embedding(n_sub * n_sub, d_mem)
        # Shared value-expansion projections (IVE) increase effective capacity cheaply
        self.value_expand = nn.Linear(d_mem, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_mem, bias=False)
        nn.init.normal_(self.values.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.q_proj(x).chunk(2, dim=-1)
        q1, q2 = self.q1_norm(q1), self.q2_norm(q2)
        # Per-rank sub-key scores: [..., R, n_sub]
        s1 = torch.einsum("...d,rnd->...rn", q1, self.k1)
        s2 = torch.einsum("...d,rnd->...rn", q2, self.k2)
        # Shortlist top_k candidates per sub-key using marginal max scores, then apply Tucker core
        _, i1 = torch.topk(s1.mean(dim=-2), k=self.top_k, dim=-1)  # [..., top_k]
        _, i2 = torch.topk(s2.mean(dim=-2), k=self.top_k, dim=-1)  # [..., top_k]
        gather_i1 = i1.unsqueeze(-2).expand(*i1.shape[:-1], self.tucker_rank, self.top_k)
        gather_i2 = i2.unsqueeze(-2).expand(*i2.shape[:-1], self.tucker_rank, self.top_k)
        v1 = s1.gather(-1, gather_i1)  # [..., R, top_k]
        v2 = s2.gather(-1, gather_i2)  # [..., R, top_k]
        # Tucker-decomposed interaction: sum_{a,b} C_{a,b} * v1_a[i] * v2_b[j]
        cand_s = torch.einsum("...ai,ab,...bj->...ij", v1, self.tucker_core, v2).flatten(-2)
        cand_i = (i1.unsqueeze(-1) * self.n_sub + i2.unsqueeze(-2)).flatten(-2)
        scores, sel = torch.topk(cand_s, k=self.top_k, dim=-1)
        idx = cand_i.gather(-1, sel)
        w = torch.softmax(scores.float(), dim=-1).to(x.dtype)

        # Gather compact values -> gated nonlinearity -> shared dense expansion
        mem = (self.values(idx) * w.unsqueeze(-1)).sum(dim=-2)
        mem = mem * F.silu(self.gate_proj(x))
        return self.value_expand(mem)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Do NOT replicate V1's sparse layer placement:** UltraMemV1 placed huge memory layers at only a few depths and trailed modern 8-expert MoEs; **UltraMemV2** showed placing balanced memory modules into *every* block dramatically boosts quality and long-context learning.
- **Keep memory table parameters decoupled from weight decay:** Just like PKM/PEER, decaying 120B sparse table rows silently erases rarely visited factual slots.
- **Memory-to-FFN compute ratio matters:** Pure memory cannot substitute for reasoning FLOPs—retain a healthy dense FFN (plus post-retrieval gating/FFN mixing) alongside the sparse lookup path.
- **Serving speedup depends on batch size & sparsity:** The headline memory-access reduction shines brightest at low-to-medium batch decoding and long contexts; at massive compute-bound training batches, custom distributed sharded embedding lookup kernels are required so lookup latency doesn't trail dense GEMMs.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `layer_placement` | Every block (V2) | Avoid isolated sparse layers (V1) | Stronger multi-layer retrieval & long context |
| `d_mem` (table width) | `256 – 512` | Compact vs `d_model` | Caps HBM bytes read per slot |
| `n_sub` | `1024 – 4096` | `N = n_sub^2` slots | Scales total capacity sub-linearly |
| `table_wd` | `0.0` | Strictly exclude | Prevents decaying rare memory entries |

## 100-Step Smoke Test

1. Check active vs total parameter count and verify peak HBM bytes read per token are dramatically lower than an equivalent-total-param MoE.
2. Monitor unique slot access rate per batch (key utilization) across all layers to detect early sub-key collapse.
3. Verify memory-branch output RMS matches FFN-branch output RMS within ~3× at step 100 (preventing initialization mismatch warned about in UltraMemV2).

## When NOT to Use

- **Small compute-bound dense training without custom distributed embedding-lookup kernels:** Standard dense `swiglu-and-gated-ffns` or `fine-grained-and-shared-experts-moe` are far simpler to deploy using off-the-shelf Megatron/TorchTitan tooling.
- **When you already have a production EP-MoE stack (`DeepEP`):** UltraMemV2 is compelling primarily when **inference HBM access cost** at low batch / long context is your binding constraint.
