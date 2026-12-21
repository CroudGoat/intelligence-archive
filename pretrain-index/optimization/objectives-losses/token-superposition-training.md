---
id: token-superposition-training
name: "Token Superposition Training (TST) — Bag-of-Tokens Warm-Start"
category: objectives-losses
modalities:
  - text
era: 2026
summary: "A drop-in two-phase pretraining method that compresses contiguous blocks of tokens into superposed bag-of-tokens input embeddings predicted via multi-hot cross-entropy (Phase 1) before switching back to standard next-token autoregressive training (Phase 2), cutting wall-clock time to target loss up to 2.5x at 10B-A1B MoE scale."
optimizes:
  - compute-efficiency
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - TST
  - Token Superposition
  - Bag-of-Tokens Pretraining
secondary_categories:
  - data-mixing-curriculum
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - sample-efficiency
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - multi-token-prediction
    - fine-grained-and-shared-experts-moe
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Efficient Pre-Training with Token Superposition (Peng, Gigant & Quesnelle, Nous Research, 2026)"
    date: "2026-05"
    scale:
      params_total: "10B total / 1B active MoE (plus smaller dense ablations)"
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_time_and_FLOPs_to_target_loss"
    delta: "Up to 2.5x reduction in total pre-training time to match standard baseline training loss while matching or improving downstream MMLU, ARC, and HellaSwag scores"
    notes: "Trades higher total raw token consumption during Phase 1 for far higher semantic throughput per forward/backward FLOP; Phase 2 recovers standard AR inference with zero architectural changes."
    source_url: "https://arxiv.org/abs/2605.06546"
    locator: "Abstract, Section 3-5"
assumptions:
  relies_on:
    - "Training is compute-constrained (plenty of unique text available) rather than strictly data-constrained (repeating a tiny fixed corpus)."
    - "Phase 2 recovery allocates enough standard next-token AR steps to restore exact token ordering, syntax, and fine-grained calibration."
  why_it_stalled: "Emerging 2026 method from Nous Research; independent replication at 70B+ frontier scale and under data-constrained regimes remains open."
sources:
  - title: "Efficient Pre-Training with Token Superposition"
    url: "https://arxiv.org/abs/2605.06546"
    kind: paper
---

## Problem & Motivation

Standard autoregressive pretraining processes exactly **1 token per Transformer sequence slot**, spending full quadratic/MLP FLOPs on every predictable subword, delimiter, and local transition. Early in pretraining, most of the loss reduction comes from coarse semantic/topic modeling, co-occurrence statistics, and broad world knowledge — not exact subword ordering. **Token-Superposition Training (TST)** asks: why not pack $k$ contiguous tokens into **one superposed input vector** per slot during Phase 1, ingesting $k\times$ more text per FLOP, and then run a standard Phase 2 autoregressive recovery phase?

Because Phase 2 restores standard single-token inputs and causal next-token CE, the resulting checkpoint requires **zero changes** to inference engines, tokenizers, architectures, or parallelism layouts.

## Mechanism & Clean-Room Architecture

TST divides training into two phases:

1. **Phase 1 — Superposition Phase:** Partition a raw stream of $k \cdot L$ tokens into $L$ contiguous blocks (bins) $B_1, \dots, B_L$ of size $k$ (e.g., $k = 2, 4$).
   - **Input superposition:** Sum (with optional power-law / decaying positional weights $w_j$) the embeddings of the tokens inside block $B_t$: $e_t^{\text{sup}} = \sum_{j=1}^{k} w_j \, E(x_{t,j})$.
   - **Multi-hot cross-entropy (MCE) target:** Train the model at slot $t$ to predict the distribution over tokens appearing in the **next** block $B_{t+1}$, weighted by normalized target weights $q_{t+1}(v)$ summing to `1`: $\mathcal{L}_{\text{MCE}} = -\sum_{t=1}^{L-1} \sum_{v \in B_{t+1}} q_{t+1}(v) \log p_\theta(v \mid e_{\le t}^{\text{sup}})$.
2. **Phase 2 — Autoregressive Recovery:** Revert to standard $k = 1$ single-token inputs and next-token cross-entropy (`q` reduces to one-hot) using the same weights, tokenizer, and optimizer state, restoring exact sequential syntax and calibration.

```python
import torch
import torch.nn.functional as F

def token_superposition_step(
    token_blocks: torch.Tensor,     # [B, L, K] contiguous K-token blocks
    embed_table: torch.nn.Embedding,
    backbone,                       # takes inputs_embeds [B, L, D] -> hidden [B, L, D]
    lm_head,                        # Linear(D, V)
    block_weights: torch.Tensor,    # [K] positive weights summing to 1.0 (e.g. power-law)
):
    B, L, K = token_blocks.shape
    w = block_weights.to(device=token_blocks.device, dtype=torch.float32)
    w = w / w.sum()

    # Input superposition: weighted sum of K embeddings per sequence slot
    emb = embed_table(token_blocks)                               # [B, L, K, D]
    sup_emb = (emb * w.view(1, 1, K, 1).to(emb.dtype)).sum(dim=2) # [B, L, D]

    hidden = backbone(sup_emb[:, :-1])                            # [B, L-1, D]
    logits = lm_head(hidden).float()                              # [B, L-1, V]
    log_probs = F.log_softmax(logits, dim=-1)                     # [B, L-1, V]

    # Exact multi-hot cross-entropy without materializing dense [B, L-1, V] targets!
    tgt = token_blocks[:, 1:, :]                                  # [B, L-1, K]
    gathered_lp = torch.gather(log_probs, dim=-1, index=tgt)      # [B, L-1, K]
    loss = -(gathered_lp * w.view(1, 1, K)).sum(dim=-1).mean()
    return loss
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Data-vs-compute tradeoff:** Because Phase 1 packs $K$ tokens per slot, it consumes roughly **$K\times$ more raw tokens** per gradient step. If your dataset is small/fixed (data-constrained regime), repeating tokens faster can erase the speedup or induce memorization — TST shines when unique text is abundant and GPU FLOPs are the bottleneck.
- **Dense target OOM trap:** Never construct a dense `[B, L, V]` multi-hot target tensor for `F.cross_entropy`. Use `torch.gather` on `log_softmax` (or fuse with Triton/chunked CE) to keep peak memory $O(B \cdot L \cdot K)$ instead of $O(B \cdot L \cdot V)$.
- **Phase transition shock:** Switching abruptly from $K > 1$ to $K = 1$ causes a temporary loss spike while attention heads re-learn strict intra-block ordering and RoPE stride semantics. Leave sufficient Phase 2 recovery budget (often paired with LR cooldown/re-warmup).
- **Norm shift on summed embeddings:** Summing $K$ uncorrelated unit-variance embeddings scales norm by $\sim \sqrt{K}$ (or `< 1` if weighted to sum to 1). Normalize input weights appropriately so early-layer residual/RMSNorm scales match Phase 2.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `K` (superposition factor) | `2` or `4` (step down toward `1` in Phase 2) | `2 – 8` | Higher `K` increases text/FLOP throughput but demands more Phase 2 AR recovery. |
| `block_weights` | Normalized power-law / uniform | `[1/K, ...]` to decaying | Decaying weights preserve soft ordering bias inside each superposed block. |
| `recovery_fraction` | Last `20% – 40%` of total FLOPs at `K = 1` | `15% – 50%` | Too short leaves syntax, code, and exact arithmetic under-recovered. |

## 100-Step Smoke Test

1. Check `sup_emb.norm(dim=-1).mean()` against single-token `embed_table(x).norm(dim=-1).mean()`: verify they sit in the same order of magnitude (`~0.5x – 1.5x`).
2. Confirm setting `K = 1` with `block_weights = [1.0]` reproduces standard `F.cross_entropy` loss **bit-identically** (within FP32 precision `< 1e-5`).
3. Verify Phase 1 loss starts below `ln(V)` or drops steadily with valid non-zero gradients into both `embed_table` and backbone layers.

## When NOT to Use

- Do **not** use TST in severely data-constrained runs where unique tokens cannot cover the extra $K\times$ ingestion rate without heavy multi-epoch repetition.
- Avoid on tiny code/math-only specialization runs where exact character/operator order dominates from step 1.
