---
id: gated-attention
name: Post-SDPA Head-Specific Gated Attention
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2025
summary: "Multiplies the output of Scaled Dot-Product Attention (SDPA) by a query-dependent, head-specific sigmoid gate before W_O, introducing non-linearity and input-dependent sparsity that eliminates attention sinks, suppresses massive activations, and raises maximum stable learning rates."
optimizes:
  - stability
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Qwen Gated Attention
  - SDPA Output Gate
  - Qwen3-Next Gated Attention
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - logit-explosion
  - loss-spike
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - qk-norm
    - grouped-query-attention
    - rope-and-context-extension
  conflicts_with: []
  evolved_from:
    - swiglu-and-gated-ffns
observations:
  - source_label: "Gated Attention for LLMs (Qiu et al., Qwen / NeurIPS 2025 Best Paper)"
    date: "2025-05"
    scale:
      params_total: "1.7B dense & 15B MoE"
      tokens: "3.5T"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_and_attention_sinks"
    delta: "Consistently lowered perplexity and improved MMLU/GSM8K/long-context extrapolation across 30+ gating ablations; reduced first-token attention sink mass and eliminated massive activation spikes"
    notes: "Elementwise/head-specific sigmoid gate right after SDPA (before W_O) beat gating Q, K, V, or post-W_O placements, and tolerated substantially higher peak LRs without loss spikes."
    source_url: "https://arxiv.org/abs/2505.06708"
    locator: "Section 2-4, Table 1-3"
  - source_label: "modded-nanogpt speedrun (Sparse Attention Gate)"
    date: "2025-08"
    scale:
      params_total: "124M"
      tokens: "<1B"
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "Adopted sparse attention gating directly in speedrun records to accelerate convergence"
    notes: "Confirms gains hold even at 124M speedrun scale as well as 15B/3.5T production scale. Note: modded-nanogpt PR #317 (2026-05-28) later removed sparse attention gates alongside XSA lowering improvements (-2.17s WR)."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free"
    url: "https://arxiv.org/abs/2505.06708"
    kind: paper
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

In standard multi-head attention, softmax forces attention weights to sum to `1.0` even when no historical token is relevant—forcing the model to dump surplus probability mass onto token 0 ("attention sinks") and create massive outlier channels to act as a no-op valve. Furthermore, `W_V` followed directly by `W_O` collapses into a linear low-rank map per token.

Placing a multiplicative, query-dependent sigmoid gate **immediately after SDPA** (`Y' = SDPA(Q, K, V) * sigmoid(X W_gate)`) fixes both flaws simultaneously:
1. Gives every head a smooth **zero-output escape hatch** (eliminating attention sinks and the resulting massive activations).
2. Injects a **non-linearity** between `W_V` and `W_O`, increasing effective head expressiveness.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        # Fused Q + gate projection avoids an extra matmul launch
        self.w_qg = nn.Linear(d_model, 2 * n_heads * head_dim, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * head_dim, d_model, bias=False)

    def forward(self, x):
        B, S, _ = x.shape
        q, gate = self.w_qg(x).chunk(2, dim=-1)
        q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, S, -1, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, S, -1, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        y = y.transpose(1, 2).contiguous().view(B, S, -1)
        return self.w_o(y * torch.sigmoid(gate))
```

## Hyperparameter Knobs & Safe Defaults

- **Placement matters critically:** Gate **after SDPA and before `W_O`** (`G1` placement in Qiu et al.). Gating after `W_O` or on `K`/`V` gives much smaller gains and does **not** eliminate attention sinks.
- **Granularity:** Elementwise head-specific sigmoid (`d_model -> n_heads * head_dim`) achieves the strongest loss and sparsity; scalar per-head gate (`d_model -> n_heads`) captures most stability benefits at negligible parameter overhead.
- **Activation choice:** Sigmoid (`[0, 1]`) outperforms SiLU/ReLU for sparsity and sink suppression.

## 100-Step Smoke Test

- Log mean gate activation `mean(sigmoid(gate))` (healthy runs settle sparse, often `< 0.25–0.45` depending on layer) and first-token attention weight share; confirm attention mass on BOS/token-0 drops dramatically compared to an ungated baseline.

## Tradeoffs, Failure Modes & Scale Behavior

- Elementwise gate adds `d_model * (n_heads * head_dim)` parameters per layer (can be iso-param balanced by slightly trimming FFN width or fusing into `W_q`).
- Suppressing massive activations also provides a major **downstream bonus for FP8/FP4 quantization and training**, because outlier channels are a primary failure mode of low-bit quantization.
