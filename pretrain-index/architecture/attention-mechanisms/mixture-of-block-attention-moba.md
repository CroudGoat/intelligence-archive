---
id: mixture-of-block-attention-moba
name: "Mixture of Block Attention (MoBA)"
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2025
summary: "Applies MoE-style top-k routing directly to attention by partitioning the KV context into fixed-size blocks and routing each query token to the highest-scoring blocks (via pooled block key centroids) plus its current causal block, cutting long-context FLOPs sharply without rigid hand-crafted local/sink masks."
optimizes:
  - systems-throughput
  - compute-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - MoBA
  - Mixture of Block Attention
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - long-context-degradation
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - flash-attention-training-backward
    - rope-and-context-extension
    - grouped-query-attention
    - sequence-length-curriculum
  conflicts_with: []
  evolved_from:
    - sliding-window-and-hybrid-local-global-attention
observations:
  - source_label: "MoBA: Mixture of Block Attention for Long-Context LLMs (Lu et al., Moonshot AI, 2025)"
    date: "2025-02"
    scale:
      params_total: "8B-class"
      seq_len: "32K-1M"
      precision: "bf16"
    outcome: positive
    metric: "long_context_speedup_and_loss"
    delta: "Delivered up to ~6.5x forward attention speedup at 1M context while closely matching full dense attention perplexity and downstream long-context benchmarks, enabling seamless switching between full and sparse modes"
    notes: "Key design feature is zero extra gating parameters; block affinity uses mean-pooled key vectors inside each block, enabling direct continued pre-training from dense checkpoints."
    source_url: "https://arxiv.org/abs/2502.13189"
    locator: "Section 2-4, Figure 2-5, Table 1-3"
  - source_label: "MoonshotAI/MoBA Official Repository"
    date: "2025-02"
    outcome: positive
    metric: "implementation_availability"
    delta: "Provides reference PyTorch and FlashAttention varlen integration for block-routed causal attention"
    source_url: "https://github.com/MoonshotAI/MoBA"
    locator: "README and moba/ implementation"
assumptions:
  relies_on:
    - "Mean-pooled block keys remain representative of individual needle tokens inside each block (favors moderate block sizes)"
    - "FlashAttention varlen backend for packing routed queries per selected KV block"
  why_it_stalled: "Block-size choice creates a fundamental tension between GPU Tensor Core utilization (prefers large blocks >= 512) and fine-grained needle recall (prefers smaller blocks); subsequent ultra-frontier designs like NSA (learned compression) and DSA (token-level FP8 indexer) emerged to sharpen recall."
sources:
  - title: "MoBA: Mixture of Block Attention for Long-Context LLMs"
    url: "https://arxiv.org/abs/2502.13189"
    kind: paper
  - title: "MoonshotAI/MoBA GitHub Repository"
    url: "https://github.com/MoonshotAI/MoBA"
    kind: repository
---

## Problem & Motivation

Dense causal attention scales quadratically with sequence length, dominating step time beyond 64K–1M tokens. Static sparse patterns (sliding windows, dilated strided patterns, fixed sink windows) impose rigid structural priors that cannot retrieve arbitrary distant evidence. Meanwhile, parameter-heavy trainable sparse routers require training from scratch or complex multi-stage alignment.

**Mixture of Block Attention (MoBA)** repurposes the MoE top-`k` routing paradigm directly onto the KV cache—with **zero new trainable parameters**—so every query dynamically picks the most relevant past KV blocks and falls back seamlessly to full attention whenever needed.

## Mechanism & Clean-Room Architecture

Given a causal sequence of length `N`, partition `K` and `V` into `n = N / B` contiguous blocks of size `B` tokens (e.g. `B = 512`).
1. **Block Centroid Gating:** For each complete past block `i`, compute the mean-pooled key vector `k_bar_i = mean(K[i*B : (i+1)*B])`. Score query `q_t` against block `i` via dot product `s_{t,i} = q_t . k_bar_i`.
2. **Causal & Self-Block Rule:** A query `t` can only attend to strictly past complete blocks (`i < block_idx(t)`), and **always** attends causally to its own current block `block_idx(t)` (preventing self-masking bugs and guaranteeing local syntax continuity).
3. **Top-`k` Routing:** Select the top `k-1` past blocks with highest gating score `s_{t,i}` plus the current causal block (total `k` blocks per query).
4. **Varlen FlashAttention Dispatch:** Group queries that selected each KV block and execute packed variable-length FlashAttention—achieving hardware-friendly block-contiguous SRAM loads with standard FlashAttention primitives.

```python
import torch
import torch.nn.functional as F

def moba_route_and_attend_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    block_size: int = 512, top_k_blocks: int = 4,
):
    """Conceptual parameter-free MoBA reference (q,k,v: [B, H, N, D]).
    Production code uses varlen FlashAttention regrouping (see MoonshotAI/MoBA).
    """
    B, H, N, D = q.shape
    num_blocks = (N + block_size - 1) // block_size
    pad = num_blocks * block_size - N
    if pad > 0:
        k_pad = F.pad(k, (0, 0, 0, pad))
        v_pad = F.pad(v, (0, 0, 0, pad))
    else:
        k_pad, v_pad = k, v

    k_blocks = k_pad.view(B, H, num_blocks, block_size, D)
    # Mean-pool only valid tokens in each block (last block is never routed by other queries)
    k_centroids = k_blocks.mean(dim=3)                                    # [B, H, num_blocks, D]

    # Gate scores: [B, H, N, num_blocks]
    gate = torch.einsum("bhnd,bhmd->bhnm", q, k_centroids)
    q_blk = torch.arange(N, device=q.device) // block_size                # [N]
    blk_ids = torch.arange(num_blocks, device=q.device)                   # [M]

    # Mask out current & future blocks for top-k past selection
    past_mask = blk_ids.unsqueeze(0) < q_blk.unsqueeze(1)                 # [N, M]
    gate = gate.masked_fill(~past_mask.view(1, 1, N, num_blocks), float("-inf"))

    k_past = min(max(top_k_blocks - 1, 0), num_blocks)
    allowed_blk = torch.zeros((B, H, N, num_blocks), dtype=torch.bool, device=q.device)
    if k_past > 0:
        topk_vals, selected_past = torch.topk(gate, k=k_past, dim=-1)     # [B, H, N, k_past]
        # Filter out -inf entries when early queries have fewer than k_past strictly past blocks
        valid_past = torch.isfinite(topk_vals)
        allowed_blk.scatter_(-1, selected_past, valid_past)

    # Always include the query's own current block (masked causally below)
    self_mask = (blk_ids.unsqueeze(0) == q_blk.unsqueeze(1)).view(1, 1, N, num_blocks)
    allowed_blk = allowed_blk | self_mask

    # Expand to token mask (causal inside self-block)
    tok_mask = allowed_blk.index_select(-1, torch.arange(N, device=q.device) // block_size)
    causal = torch.arange(N, device=q.device).unsqueeze(1) >= torch.arange(N, device=q.device).unsqueeze(0)
    tok_mask = tok_mask & causal.view(1, 1, N, N)

    logits = torch.einsum("bhnd,bhmd->bhnm", q, k) * (D ** -0.5)
    logits = logits.masked_fill(~tok_mask, float("-inf"))
    probs = F.softmax(logits.float(), dim=-1).to(v.dtype)
    return torch.matmul(probs, v)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Current-block causal masking edge case:** Never rely on `topk` to pick the query's own block—its mean-pooled key centroid includes *future* tokens inside the current block, causing subtle causal leakage in gating if you don't mask `blk_ids < q_blk` strictly before `topk`!
- **Full-attention layer mixing / late-stage switch:** Pure MoBA across *all* layers during continued pre-training can trail full attention slightly on complex multi-hop tasks; the Moonshot paper shows mixing full attention in the top few layers (e.g., last 3 layers) or switching between MoBA and full attention smoothly closes the gap.
- **Block-size sensitivity:** Too large (`B >= 4096`) washes out individual needle key vectors during mean-pooling so the centroid score misses isolated facts; too small (`B <= 64`) explodes routing metadata and fragments FlashAttention varlen scheduling.
- **Zero-parameter advantage vs RoPE drift:** Because `k_centroids` averages raw *post-RoPE* keys across `block_size` tokens, high-frequency RoPE dimensions partially cancel out in the mean! For large blocks, check whether averaging pre-RoPE keys or shorter blocks improves recall (note: the official implementation pools post-RoPE keys directly unless customized).
- **Load imbalance across blocks:** Unlike MoE FFN experts, you should *not* force uniform load balancing across KV blocks (sink and salient context blocks legitimately attract most queries). Expect heavy skew in the packed varlen bucket sizes.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `block_size` | `512` | `256` to `2048` | Tradeoff between needle recall and Tensor Core efficiency |
| `top_k_blocks` | `3` to `12` | `2` to `16` | Includes the mandatory current causal block |
| Full-attn layers | Last `2-4` layers | `0` to `25%` of layers | Hybridization preserves SFT/reasoning sharpness |
| Key pooling | Mean pooling | Mean pooling | Zero extra parameters; enables seamless dense-to-MoBA warm start |
| Sparsity ratio | `~75%–95%` | `50%` to `97%` | At `L=32K-1M`, `top_k * B << L` |

## 100-Step Smoke Test

1. **Zero causal leakage test:** Perturb tokens at position `t + 1` inside the same block as query `t` and assert output at `t` is bitwise/numerically unchanged (catches gating leakage through the current-block centroid!).
2. **Dense equivalence limit:** Set `top_k_blocks = ceil(N / block_size)` and verify MoBA output and gradients match full FlashAttention within `< 1e-3`.
3. **Block routing histogram:** Check that early/anchor blocks and recent blocks both receive substantial traffic rather than collapsing strictly to the immediately preceding block.

## When NOT to Use

- Short sequences (`seq_len <= 8K`), where block routing overhead exceeds the FLOP savings over dense FlashAttention.
- Workloads demanding extreme single-token needle recall inside dense random distractors across 1M+ tokens without any full-attention layers—consider `deepseek-sparse-attention-dsa` or `native-sparse-attention-nsa` with learned compression.
