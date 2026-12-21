---
id: multi-head-latent-attention
name: Multi-Head Latent Attention (MLA) with Decoupled RoPE
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2024
summary: "Compresses Keys and Values jointly into a single low-rank latent vector c_KV (and optionally compresses Queries) while routing RoPE through separate decoupled head dimensions so up-projection matrices absorb into W_Q/W_O at inference, cutting KV cache by >90% while beating MHA."
optimizes:
  - downstream-inference
  - sample-efficiency
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - MLA
  - DeepSeek MLA
  - Low-Rank KV Compression
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - rope-and-context-extension
    - pre-ln-rmsnorm
    - aux-loss-free-moe-balancing
    - fp8-blockwise-training
  conflicts_with: []
  evolved_from:
    - grouped-query-attention
observations:
  - source_label: "DeepSeek-V2 Technical Report"
    date: "2024-05"
    scale:
      params_total: "7B dense & 16B/236B MoE"
      tokens: "1.33T-8.1T"
      precision: "bf16"
    outcome: positive
    metric: "kv_cache_and_val_loss"
    delta: "Reduced KV cache by 93.3% vs DeepSeek 67B (equivalent to ~2.25 GQA KV heads per layer; 98.24% vs same-width 128-head MHA) while outperforming MHA, GQA, and MQA on language modeling & benchmarks"
    notes: "Key insight: standard RoPE placed inside the compressed K vector breaks W_UK matrix absorption at decode time; decoupling RoPE into dedicated dimensions (d_R = 64) restores exact absorption."
    source_url: "https://arxiv.org/abs/2405.04434"
    locator: "Section 2.1.2, Table 1, Table 9"
  - source_label: "DeepSeek-V3 Technical Report"
    date: "2024-12"
    scale:
      params_total: "671B (37B active)"
      tokens: "14.8T"
      seq_len: 131072
      precision: "fp8"
    outcome: positive
    metric: "production_scale_efficiency"
    delta: "Used d_c=512 KV latent + d_R=64 shared decoupled RoPE key across 128 attention heads (576 elements/token/layer vs 32,768 for MHA)"
    notes: "Also applied low-rank query compression (d_c'=1536) strictly to cut training activation memory."
    source_url: "https://arxiv.org/abs/2412.19437"
    locator: "Section 2.1.1, Section 4.2"
sources:
  - title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"
    url: "https://arxiv.org/abs/2405.04434"
    kind: paper
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
---

## Mechanism

MLA replaces direct `K, V` projections with a low-rank bottleneck `c_KV = W_DKV(h)` (typically normalized via RMSNorm before up-projection), then reconstructs full multi-head content keys `k_C = W_UK(c_KV)` and values `v_C = W_UV(c_KV)`. Because `W_UK` is linear, at decode time `q_C^T (W_UK c_KV) = (q_C^T W_UK) c_KV`, allowing `W_UK` to be absorbed into `W_Q` and `W_UV` into `W_O` so only the tiny latent `c_KV` ever enters the KV cache.

**Why Decoupled RoPE is mandatory:** Applying position-dependent RoPE `R_t` to `k_C = W_UK c_KV` inserts `R_t` between `q_C` and `W_UK`, breaking matrix associativity and destroying weight absorption. MLA fixes this by splitting every head into a **NoPE content slice** (`d_nope`, compressed via `c_KV`) and a small **RoPE positional slice** (`d_rope`, e.g., 64, with a single shared MQA-style `k_R` cached alongside `c_KV`), then concatenating `[q_C; q_R]` and `[k_C; k_R]`.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLABlock(nn.Module):
    def __init__(self, d_model=4096, n_heads=32, d_c_kv=512, d_nope=128, d_rope=64, d_v=128):
        super().__init__()
        self.n_heads, self.d_nope, self.d_rope, self.d_v = n_heads, d_nope, d_rope, d_v
        self.w_dkv = nn.Linear(d_model, d_c_kv, bias=False)
        self.kv_norm = nn.RMSNorm(d_c_kv)
        self.w_uk = nn.Linear(d_c_kv, n_heads * d_nope, bias=False)
        self.w_uv = nn.Linear(d_c_kv, n_heads * d_v, bias=False)
        # Single shared decoupled RoPE key (MQA-style positional key)
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)
        self.w_q = nn.Linear(d_model, n_heads * (d_nope + d_rope), bias=False)
        self.w_o = nn.Linear(n_heads * d_v, d_model, bias=False)

    def forward(self, x, apply_rope):
        B, S, _ = x.shape
        c_kv = self.kv_norm(self.w_dkv(x))  # Only this + k_r are cached at inference
        k_c = self.w_uk(c_kv).view(B, S, self.n_heads, self.d_nope)
        v = self.w_uv(c_kv).view(B, S, self.n_heads, self.d_v)
        k_r = apply_rope(self.w_kr(x).view(B, S, 1, self.d_rope)).expand(-1, -1, self.n_heads, -1)

        q = self.w_q(x).view(B, S, self.n_heads, self.d_nope + self.d_rope)
        q_c, q_r = q.split([self.d_nope, self.d_rope], dim=-1)
        q_r = apply_rope(q_r)

        Q = torch.cat([q_c, q_r], dim=-1).transpose(1, 2)
        K = torch.cat([k_c, k_r], dim=-1).transpose(1, 2)
        V = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        return self.w_o(out.transpose(1, 2).contiguous().view(B, S, -1))
```

## Hyperparameter Knobs & Safe Defaults

- **DeepSeek-V2/V3 ratios:** `d_c_kv = 4 * d_nope` (e.g., `512` for `d_nope = 128`), `d_rope = 64`, `d_v = 128`.
- **Latent RMSNorm (critical undocumented-in-naive-repros detail):** Always place `RMSNorm` on `c_kv` (and `c_q` if compressing Q) before the up-projections to stabilize training and avoid low-rank collapse.
- **Attention softmax scale:** Scale by `1 / sqrt(d_nope + d_rope)`, NOT `1 / sqrt(d_nope)`.

## 100-Step Smoke Test

- Verify training uses the **unabsorbed** path (standard FlashAttention on `[d_nope + d_rope]`, where `d_q = d_k = 192` and `d_v = 128`—note FlashAttention-2/3 supports `head_dim_qk != head_dim_v` via padding or FlashMLA), and verify numerical equivalence (`max |diff| < 1e-3` in FP32) between absorbed decode and unabsorbed forward pass before starting a long run.

## Tradeoffs, Failure Modes & Scale Behavior

- During **training**, MLA actually uses slightly *more* attention compute than GQA because `Q/K` head dim is `d_nope + d_rope` (e.g., 192 vs 128) and `W_UK`/`W_UV` must be materialized; the huge win is **inference KV cache + pre-training quality per cached byte**.
- **Attention logit stability with Muon:** Like MHA, MLA's decoupled RoPE keys (`k_r`) and content projections can experience logit growth under Muon; Kimi K2 solves this with `qk-clip-muonclip` applied directly to `W_Q`, `W_UK`, and `W_KR`.
