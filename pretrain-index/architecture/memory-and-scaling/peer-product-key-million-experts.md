---
id: peer-product-key-million-experts
name: "Product Key Memory (PKM) & PEER (Mixture of a Million Experts)"
category: memory-and-scaling
modalities:
  - text
  - modality-agnostic
era: 2019
summary: "Uses factorized Cartesian product keys (sqrt(N) x sqrt(N)) to perform sub-linear top-k retrieval over a million+ memory value slots (PKM, 2019) or tiny single-neuron FFN experts (PEER, 2024), drastically decoupling total parameter capacity from active FLOPs."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - PKM
  - Product Key Memory
  - PEER
  - Parameter Efficient Expert Retrieval
  - Mixture of a Million Experts
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - late-stage-plateau
  - moe-router-collapse
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - qk-norm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Large Memory Layers with Product Keys (Lample et al., 2019)"
    date: "2019-07"
    scale:
      params_total: "Transformer LM + up to 1M+ memory slots"
      precision: "fp16/fp32"
    outcome: positive
    metric: "perplexity_per_flop"
    delta: "Adding product-key memory layers drastically reduced language-modeling perplexity while keeping active FLOPs nearly identical to a much smaller baseline Transformer"
    notes: "Factorized keys shrink lookup complexity from O(N*d) to O(sqrt(N)*d)."
    source_url: "https://arxiv.org/abs/1907.05242"
    locator: "Sections 2-4"
  - source_label: "Mixture of A Million Experts (He, 2024)"
    date: "2024-07"
    scale:
      params_total: "PEER layers with 1M+ single-neuron experts (up to ~1B-class LM ablations)"
      precision: "bf16"
    outcome: positive
    metric: "efficiency_vs_dense_and_coarse_moe"
    delta: "Replaced dense FFN and coarse MoE blocks with PEER retrieving tiny 1-neuron experts via product keys, improving the active-FLOP vs perplexity Pareto frontier over dense and standard MoE baselines"
    notes: "Uses multi-head retrieval and BatchNorm/LayerNorm on queries to stabilize key utilization."
    source_url: "https://arxiv.org/abs/2407.04153"
    locator: "Sections 2-4"
assumptions:
  relies_on:
    - "Cartesian product keys factorize a 1M-slot similarity search into two cheap 1,000-way dot products."
    - "Sparse embedding-bag / parameter-gather kernels keep irregular memory reads overlapped and fast."
  why_it_stalled: "Extreme gather sparsity shifts the bottleneck from Tensor Core FLOPs to irregular HBM/host-RAM bandwidth and multi-node embedding sharding; key utilization can still collapse without query normalization and multi-head diversity."
sources:
  - title: "Large Memory Layers with Product Keys"
    url: "https://arxiv.org/abs/1907.05242"
    kind: paper
  - title: "Mixture of A Million Experts"
    url: "https://arxiv.org/abs/2407.04153"
    kind: paper
---

## Problem & Motivation

Standard coarse MoEs cap `E` at `8 – 256` experts because scoring a dense router `X @ W_r` over `E = 1,000,000` experts would cost more FLOPs than the FFN itself! **Product Key Memory (PKM)** (2019) broke that `O(E)` router bottleneck using **factorized Cartesian keys**, and **PEER** (2024) pushed the idea to its extreme limit: **every memory slot becomes a tiny 1-neuron gated FFN expert** (`d -> 1 -> d`), giving true fine-grained *input-dependent* expert weights (`u_i * sigma(x · v_i)`) across a million+ experts!

## Mechanism & Clean-Room Architecture

Suppose we want `N = C^2` total experts/slots (e.g., `C = 1024` -> `N = 1,048,576`).

1. Split each normalized query vector `q in R^d` into two halves: `q_1, q_2 in R^{d/2}`.
2. Maintain two **tiny sub-key codebooks** `K_1, K_2 in R^{C x (d/2)}`.
3. Compute `s_1 = q_1 @ K_1^T` and `s_2 = q_2 @ K_2^T` (cost: only `2 * C * (d/2) = 1024 * d`, a **1,000× speedup** over naive `N * d`!).
4. Take the `top-k` indices from `s_1` and `top-k` from `s_2`, form their `k^2` Cartesian sums `s_1[i] + s_2[j]`, and take the final `top-k` winning product indices `e = i * C + j`.
5. **PKM:** Look up static value vectors `V[e]` and return their softmax-weighted sum.
6. **PEER:** Look up **pairs** of tiny rank-1 expert vectors `(u_e, v_e)` (each `R^d`), compute `sum_e softmax(s_e) * act(x · u_e) * v_e` (multi-headed across `H` independent query heads!).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class PEERLayer(nn.Module):
    """Minimal clean-room Product-Key PEER layer (N = n_subkeys^2 single-neuron experts)."""

    def __init__(self, d_model: int, n_subkeys: int = 256, n_heads: int = 8, top_k: int = 16, d_key: int = 128):
        super().__init__()
        self.n_subkeys = n_subkeys
        self.n_heads = n_heads
        self.top_k = top_k
        self.d_key = d_key
        n_experts = n_subkeys * n_subkeys

        self.q_proj = nn.Linear(d_model, n_heads * d_key, bias=False)
        self.q_norm = nn.LayerNorm(d_key)
        self.k1 = nn.Parameter(torch.randn(n_heads, n_subkeys, d_key // 2) * (d_key ** -0.5))
        self.k2 = nn.Parameter(torch.randn(n_heads, n_subkeys, d_key // 2) * (d_key ** -0.5))

        # Each expert is a 1-neuron FFN: input vector u_e and output vector v_e
        self.u_embed = nn.Embedding(n_experts, d_model)
        self.v_embed = nn.Embedding(n_experts, d_model)
        nn.init.normal_(self.u_embed.weight, std=d_model ** -0.5)
        nn.init.normal_(self.v_embed.weight, std=d_model ** -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.n_heads, self.d_key))
        q1, q2 = q.chunk(2, dim=-1)  # each [B, T, H, d_key/2]

        s1 = torch.einsum("bthk,hck->bthc", q1, self.k1)
        s2 = torch.einsum("bthk,hck->bthc", q2, self.k2)
        v1, i1 = torch.topk(s1, k=self.top_k, dim=-1)
        v2, i2 = torch.topk(s2, k=self.top_k, dim=-1)

        # Combine k x k Cartesian pairs -> pick final top-k product indices
        cand_scores = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)  # [B, T, H, k*k]
        cand_idx = (i1.unsqueeze(-1) * self.n_subkeys + i2.unsqueeze(-2)).flatten(-2)
        scores, sel = torch.topk(cand_scores, k=self.top_k, dim=-1)
        idx = cand_idx.gather(-1, sel)                                  # [B, T, H, top_k]
        weights = torch.softmax(scores.float(), dim=-1).to(x.dtype)

        # Sparse gather of 1-neuron expert weights (in production: fused Triton embedding-dot kernel)
        u = self.u_embed(idx)  # [B, T, H, top_k, d]
        v = self.v_embed(idx)
        act = F.gelu(torch.einsum("btd,bthkd->bthk", x, u))
        return torch.einsum("bthk,bthkd->btd", act * weights, v)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **CRITICAL: Materializing `[B, T, H, top_k, d]` in PyTorch OOMs immediately!** The reference snippet above is for algorithmic clarity; real training MUST fuse the gather-dot-product (`u · x`) and weighted sum (`v`) into a custom Triton/CUDA sparse-lookup kernel (see also `memory-layers-at-scale` and `ultramem-sparse-memory-networks`).
- **Key collapse (dead slots):** Without query normalization (`LayerNorm`/`BatchNorm` on `q`) and multi-head queries (`H >= 4–8`), a tiny subset of sub-keys captures almost all lookups, leaving 90%+ of the million experts untrained. Monitor % unique keys accessed per batch!
- **Weight decay on sparse embedding tables:** Applying standard AdamW `weight_decay = 0.1` to `u_embed` and `v_embed` shrinks unvisited slots toward `0` every single step while they receive zero gradients! Either exclude memory tables from weight decay or use lazy/sparse updates (`embedding-untie-and-sparse-row-updates`).
- **Embedding table optimizer state HBM:** Even if active FLOPs are tiny, storing AdamW `m, v` FP32 states for 1M × `d` parameters consumes massive memory; shard tables across ranks or pair with `quantized-optimizer-states-8bit` / `adafactor-factored-moments`.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `n_subkeys` (`C`) | `256 – 1024` | `N = C^2` total experts/slots | Total parametric memory capacity |
| `n_heads` (`H`) | `8` | `4 – 16` | Prevents key collapse; enriches compositions |
| `top_k` | `16 – 32` | Per head | Active single-neuron experts retrieved |
| `query_norm` | `LayerNorm` / `RMSNorm` | Mandatory before sub-key dot | Stabilizes key cosine coverage |
| `table_wd` | `0.0` | Exclude sparse tables from WD | Prevents decaying rarely-hit memory slots |

## 100-Step Smoke Test

1. Log **unique expert ID coverage** across a single global batch: confirm healthy diversity (not collapsing onto `< 1%` of `n_subkeys`).
2. Confirm query norm stays unit-scale and zero `NaN`s occur in sub-key `topk`.
3. Measure actual memory-bandwidth utilization of the `u_embed` / `v_embed` lookup kernel—if HBM gather latency dominates step time, fuse the embedding dot product.

## When NOT to Use

- **Without custom fused sparse-lookup / sharded embedding kernels:** Unfused PyTorch gathers bloat HBM bandwidth and activation memory so severely that dense FFNs or standard `fine-grained-and-shared-experts-moe` win easily in wall-clock speed.
- **Tasks dominated by multi-step algorithmic reasoning over rote knowledge:** Sparse lookup tables excel at factual recall/memorization more than deep sequential computation.
