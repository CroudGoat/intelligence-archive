---
id: tensor-product-attention-tpa
name: "Tensor Product Attention (TPA / T6)"
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2025
summary: "Contextually factorizes Q, K, and V as sums of low-rank tensor (outer) products across head and channel dimensions—unifying MHA, MQA, and GQA as non-contextual special cases—to compress inference KV cache drastically while matching or beating GQA and MLA perplexity and integrating cleanly with standard RoPE."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - TPA
  - T6
  - Tensor Product Attention
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - rope-and-context-extension
    - qk-norm
    - swiglu-and-gated-ffns
  conflicts_with: []
  evolved_from:
    - grouped-query-attention
    - multi-head-latent-attention
observations:
  - source_label: "Tensor Product Attention Is All You Need (Zhang et al., 2025)"
    date: "2025-01"
    scale:
      params_total: "124M-1.5B"
      tokens: "100B (FineWeb-Edu)"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_and_kv_cache_size"
    delta: "Matched or outperformed MHA, MQA, GQA, and MLA on validation loss and downstream benchmarks while achieving up to ~10x KV cache compression relative to MHA (comparable to or smaller than MLA) with clean RoPE compatibility"
    notes: "Evaluated in the T6 Transformer architecture; stores only the low-rank contextual factor matrices A_K, B_K, A_V, B_V in the KV cache."
    source_url: "https://arxiv.org/abs/2501.06425"
    locator: "Section 3-5, Table 1-4"
assumptions:
  relies_on:
    - "Carefully fused tensor contractions (or reconstructed K/V cache mode) to avoid extra prefill memory bandwidth"
    - "Appropriate factor ranks R_Q, R_K, R_V balanced against head dimension d_h"
  why_it_stalled: "Although theoretically cleaner than MLA with RoPE, production inference engines (vLLM/SGLang) and FlashAttention pipelines have deep first-class support for GQA and MLA, leaving TPA with limited ecosystem adoption pending 100B+ frontier ablations."
sources:
  - title: "Tensor Product Attention Is All You Need"
    url: "https://arxiv.org/abs/2501.06425"
    kind: paper
---

## Problem & Motivation

Serving long-context LLMs is dominated by **KV-cache memory bandwidth**. `grouped-query-attention` (GQA) reduces KV heads statically by forcing query heads to share identical key/value vectors, while `multi-head-latent-attention` (MLA) projects tokens into a single compressed latent vector—requiring decoupled RoPE slices (`qk_rope_head_dim`) so matrix absorption works cleanly at decode time.

**Tensor Product Attention (TPA)** generalizes MHA, MQA, and GQA by expressing each token's `Q, K, V` tensors as a **context-dependent** sum of rank-`1` outer products between a head-mixing vector `A` and a channel vector `B`, storing only the tiny factors `(A_K, B_K, A_V, B_V)` in the KV cache.

## Mechanism & Clean-Room Architecture

For hidden state `x_t in R^{d_model}`, `H` heads, and head dimension `d_h`, TPA decomposes each tensor (shown here for `K`, analogously for `Q` and `V`) with rank `R_K`:

`K_t = (1 / R_K) * sum_{r=1}^{R_K} a_{t,r}^K (x) b_{t,r}^K = (1 / R_K) * (A_t^K)^T B_t^K`

where:
- `A_t^K in R^{R_K x H}` holds token-specific head weights (`a_t^K = W_A^K x_t`),
- `B_t^K in R^{R_K x d_h}` holds token-specific channel vectors (`b_t^K = W_B^K x_t`).

The KV cache stores `R_K * (H + d_h)` elements instead of `H * d_h`. When `R_K = 2` with `H = 32, d_h = 128`, this stores `2 * 160 = 320` floats vs `4096` floats (a **12.8x** KV reduction!). Because `B_t^Q` and `B_t^K` live directly in channel space `R^{d_h}`, **standard RoPE applies cleanly to the factor matrix `B_t^Q, B_t^K`** without breaking factorized caching (rotating `B` commutes with summing over outer-product head weights `A`!).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TensorProductAttention(nn.Module):
    """Clean-room Tensor Product Attention (TPA) with contextual low-rank KV factors."""
    def __init__(self, d_model: int, n_heads: int, d_head: int, r_q: int = 6, r_k: int = 2, r_v: int = 2):
        super().__init__()
        self.h, self.d = n_heads, d_head
        self.r_q, self.r_k, self.r_v = r_q, r_k, r_v

        self.wa_q = nn.Linear(d_model, r_q * n_heads, bias=False)
        self.wb_q = nn.Linear(d_model, r_q * d_head, bias=False)
        self.wa_k = nn.Linear(d_model, r_k * n_heads, bias=False)
        self.wb_k = nn.Linear(d_model, r_k * d_head, bias=False)
        self.wa_v = nn.Linear(d_model, r_v * n_heads, bias=False)
        self.wb_v = nn.Linear(d_model, r_v * d_head, bias=False)
        self.wo = nn.Linear(n_heads * d_head, d_model, bias=False)

    def forward(self, x: torch.Tensor, rope_fn=None):
        B, T, _ = x.shape
        aq = self.wa_q(x).view(B, T, self.r_q, self.h)
        bq = self.wb_q(x).view(B, T, self.r_q, self.d)
        ak = self.wa_k(x).view(B, T, self.r_k, self.h)
        bk = self.wb_k(x).view(B, T, self.r_k, self.d)
        av = self.wa_v(x).view(B, T, self.r_v, self.h)
        bv = self.wb_v(x).view(B, T, self.r_v, self.d)

        # Standard RoPE commutes linearly with the outer-product head weights A!
        if rope_fn is not None:
            bq, bk = rope_fn(bq), rope_fn(bk)

        # Reconstruct [B, H, T, D] for FlashAttention during prefill/training
        q = torch.einsum("btrh,btrd->bhtd", aq, bq) / self.r_q
        k = torch.einsum("btrh,btrd->bhtd", ak, bk) / self.r_k
        v = torch.einsum("btrh,btrd->bhtd", av, bv) / self.r_v

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).contiguous().view(B, T, -1))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Do NOT forget the `1 / R` scaling factor:** Without dividing by `R_Q, R_K, R_V` (or equivalently scaling projection init by `1/sqrt(R)`), the variance of `Q, K, V` scales linearly with rank `R` and inflates initial attention logits sharply.
- **Materialization vs absorbed decode:** Reconstructing full `[B, H, T, D]` tensors works seamlessly with stock FlashAttention during *training/prefill*, but decode memory-bandwidth savings require a custom kernel (or fused Einstein contraction) that multiplies `q` against the cached `(A_K, B_K)` factors directly without writing `[B, H, T, D]` back to HBM.
- **Low-rank parameter balance:** Setting `r_k = r_v = 1` reduces TPA to a contextual MQA-like single factor per token and can bottleneck retrieval on dense fact-heavy tasks; `r_k = r_v = 2` with larger `r_q` (e.g., `r_q = 6`) gives a much stronger quality-to-cache ratio.
- **Linear-layer projection count:** Six tiny `nn.Linear` projections per block create small-GEMM launch overhead unless fused into a single packed matmul followed by `split`.
- **RoPE application axis:** Apply RoPE to `bq` and `bk` (shape `[B, T, R, D]`) along the `D` dimension using the token position `t` (broadcast identically across rank `R`).
- **Factorized `QK-Norm` vs reconstructed `QK-Norm`:** Applying `qk-norm` after reconstructing `q, k` behaves differently than normalizing `bq, bk` directly; verify parity carefully when porting recipes.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `r_k`, `r_v` | `2` | `1` to `4` | Directly sets KV cache size `R * (H + d_h)` |
| `r_q` | `6` | `4` to `12` | Queries are never cached, so higher `r_q` is cheap |
| Normalization | `1 / R` (or `1 / sqrt(R)`) | Matches paper init | Prevents logit variance blow-up with rank |
| Factor packing | Fuse all 6 projections | 1 big GEMM | Cuts kernel launch latency |
| `non-contextual` variant | Optional `A` bias | Off / On | Setting `A` fixed recovers GQA/MQA |

## 100-Step Smoke Test

1. **RoPE commutativity check:** Verify `rope(einsum(aq, bq))` matches `einsum(aq, rope(bq))` within floating-point tolerance (`< 1e-4` BF16 / `< 1e-6` FP32).
2. **Activation variance check:** Confirm `std(q), std(k), std(v)` after reconstruction sit near `1.0` (matching an iso-dim GQA baseline at step 0).
3. **Throughput benchmark:** Measure training step time vs GQA at your target `B, T` with fused projections to quantify overhead before committing a full run.

## When NOT to Use

- Frontier production stacks tightly integrated with vLLM/SGLang/TensorRT-LLM where zero-fork GQA or MLA decode kernels are mandatory.
- Short-context runs (`T <= 4K`) where KV-cache size is never the serving bottleneck.
