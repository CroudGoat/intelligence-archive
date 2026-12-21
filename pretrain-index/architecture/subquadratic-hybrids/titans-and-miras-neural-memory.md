---
id: titans-and-miras-neural-memory
name: "Titans & MIRAS (Neural Long-Term Memory at Test Time)"
category: subquadratic-hybrids
modalities:
  - text
  - bio-scientific
  - modality-agnostic
era: 2025
summary: "Replaces fixed linear matrix states with a deep nonlinear MLP memory updated online at test time via gradients of a 'surprise' loss (plus momentum and forgetting gates), paired with short-term attention (e.g. MAC). MIRAS unifies Titans and linear RNNs along 4 design axes (architecture, bias, retention, optimizer) yielding Moneta, Yaad, and Memora."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Titans
  - MIRAS
  - Neural Long-Term Memory
  - Memory as Context (MAC)
  - Moneta / Yaad / Memora
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - long-context-degradation
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - sliding-window-and-hybrid-local-global-attention
  conflicts_with: []
  evolved_from:
    - test-time-training-ttt
    - gated-linear-attention-gla
observations:
  - source_label: "Titans: Learning to Memorize at Test Time (Behrouz et al., Google Research, 2025)"
    date: "2024-12"
    scale:
      params_total: "170M-760M"
      seq_len: "Up to 2M+ needle-in-a-haystack"
      precision: "bf16"
    outcome: positive
    metric: "lm_perplexity_and_long_context_recall"
    delta: "Outperformed Transformer, Mamba-2, and Gated DeltaNet baselines at matched scales and scaled effectively to >2M-token needle-in-a-haystack retrieval tasks with Memory-as-Context (MAC) / MAG / MAL variants"
    notes: "Key insight is updating deep MLP memory weights with surprise (inner-loop gradient) + momentum + adaptive weight-decay forgetting gate."
    source_url: "https://arxiv.org/abs/2501.00663"
    locator: "Section 3-5, Table 1-4"
  - source_label: "It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization (MIRAS, Behrouz et al., 2025)"
    date: "2025-04"
    scale:
      params_total: "170M-1.3B"
      precision: "bf16"
    outcome: positive
    metric: "unified_framework_and_variants"
    delta: "Generalized Titans/TTT/DeltaNet under 4 axes (memory architecture, attentional bias, retention gate, online optimizer) and showed non-L2 biases (Huber/Lp in Yaad/Moneta) and KL retention (Memora) improve robustness to outlier tokens and long-context recall"
    source_url: "https://arxiv.org/abs/2504.13173"
    locator: "Section 3-5, Table 1-3"
assumptions:
  relies_on:
    - "Chunkwise parallel approximation of inner-loop MLP updates (treating memory weights as fixed within each chunk while computing batch gradients)"
    - "Careful meta-learned bounds on inner learning rate theta_t, momentum eta_t, and forgetting alpha_t to prevent inner-weight divergence"
  why_it_stalled: "Updating a nonlinear deep MLP memory online introduces heavy autograd-through-autograd overhead, stale intra-chunk gradients, and a lack of mature production Triton/CUDA training and serving kernels—keeping Titans/MIRAS largely in research scale (<2B) relative to linear-state DeltaNet/KDA hybrids."
sources:
  - title: "Titans: Learning to Memorize at Test Time"
    url: "https://arxiv.org/abs/2501.00663"
    kind: paper
  - title: "It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization (MIRAS)"
    url: "https://arxiv.org/abs/2504.13173"
    kind: paper
---

## Problem & Motivation

Linear RNNs and SSMs compress history into a fixed linear matrix `S_t` trained by outer-product accumulation or L2 delta updates—limiting representational capacity to linear key-value associations and struggling with massive contexts containing noisy distractors. Meanwhile, full attention captures arbitrary nonlinear interactions across the context but scales quadratically in KV memory.

**Titans** replaces the matrix state with a **deep nonlinear neural memory MLP `M_t`** that learns to *memorize at test time* by taking gradient steps on its own associative-memory loss ("surprise") as tokens stream in—while pairing it with local exact attention. **MIRAS** shows that linear attention, DeltaNet, TTT, and Titans are all points in a single 4-axis design space: *(memory architecture, attentional bias loss, retention gate, online optimization algorithm)*.

## Mechanism & Clean-Room Architecture

At token/chunk `t`, project inputs into `k_t, v_t, q_t` and three data-dependent inner-loop hyperparameters: forgetting gate `alpha_t in (0, 1)`, momentum decay `eta_t in (0, 1)`, and surprise learning rate `theta_t > 0`.

1. **Surprise & Associative Loss (L2 in Titans; Huber/`L_p` in MIRAS Yaad/Moneta):**
   `l(M; k_t, v_t) = ||M(k_t) - v_t||_2^2`
   (MIRAS **Yaad** replaces L2 with Huber loss so outlier garbage tokens don't hijack the memory weights!)
2. **Surprise-with-Momentum Update:**
   `S_t = eta_t * S_{t-1} - theta_t * grad_M l(M_{t-1}; k_t, v_t)`
   `M_t = (1 - alpha_t) * M_{t-1} + S_t`
   Notice `(1 - alpha_t)` acts as **adaptive weight decay** (retention gate), smoothly forgetting obsolete memories.
3. **Integration Variants:**
   - **MAC (Memory as Context):** Retrieve long-term memory prefix `M_{t-1}(q_t)` and concatenate `[persistent_mem || retrieved_mem || current_chunk]` into full sliding-window attention.
   - **MAG (Memory as Gate):** Combine sliding-window attention output and memory output multiplicatively via a gate.
   - **MAL (Memory as Layer):** Stack neural memory sequentially before local attention.

```python
import torch
import torch.nn.functional as F

def titans_mlp_chunk_step(
    W1: torch.Tensor, W2: torch.Tensor,      # Memory MLP weights [B, D, D_m], [B, D_m, D]
    S1: torch.Tensor, S2: torch.Tensor,      # Momentum buffers matching W1, W2
    k: torch.Tensor, v: torch.Tensor, q: torch.Tensor,  # Chunk [B, C, D]
    alpha: torch.Tensor, eta: torch.Tensor, theta: torch.Tensor,  # Chunk-pooled [B, 1, 1]
    loss_type: str = "l2",
):
    """Conceptual chunkwise Titans/MIRAS neural memory update (uses manual grad for clarity;
    real implementations use vmap + torch.func.grad or fused Triton kernels).
    """
    with torch.enable_grad():
        # Keep W1, W2 attached to the autograd graph so meta-gradients flow back through g1, g2
        # into W1_0, W2_0 and prior chunks (do NOT call .detach() here!)
        if not W1.requires_grad:
            W1 = W1.requires_grad_(True)
        if not W2.requires_grad:
            W2 = W2.requires_grad_(True)
        # Forward pass of 2-layer residual MLP memory M(k)
        h = F.silu(torch.matmul(k, W1))
        pred = torch.matmul(h, W2)
        if loss_type == "l2":
            loss = 0.5 * (pred - v).pow(2).sum()
        else:
            # MIRAS Yaad-style robust Huber attentional bias
            loss = F.huber_loss(pred, v, reduction="sum", delta=1.0)
        g1, g2 = torch.autograd.grad(loss, (W1, W2), create_graph=True)

    # Normalize by chunk size C to keep step magnitude stable across chunk lengths
    c_inv = 1.0 / k.shape[1]
    S1_new = eta * S1 - theta * c_inv * g1
    S2_new = eta * S2 - theta * c_inv * g2
    W1_new = (1.0 - alpha) * W1 + S1_new
    W2_new = (1.0 - alpha) * W2 + S2_new

    # Readout using updated memory weights
    q_h = F.silu(torch.matmul(q, W1_new))
    out = torch.matmul(q_h, W2_new)
    return out, (W1_new, W2_new, S1_new, S2_new)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Inner-loop meta-gradient explosion (`create_graph=True`):** Outer-loop backprop differentiates *through* the inner-loop gradient step (`grad(loss, W)`). Activation memory grows linearly with number of chunks, and unbounded `theta_t` causes immediate second-order NaNs! Always bound `theta_t` via `sigmoid` scaled to a conservative max (e.g. `0.01–0.1`), normalize `k_t, v_t` with L2/RMSNorm, and apply activation checkpointing per chunk.
- **Stale gradients inside chunks:** Computing `grad_M` across chunk `C` (`C = 16–64`) in parallel makes the memory update fast on GPUs, *but* all tokens inside chunk `C` see the stale `M_{t-1}` from the start of the chunk. Smaller chunks improve adaptation sharpness at severe wall-clock cost.
- **Always use `alpha_t` (forgetting) in FP32:** Without the adaptive weight decay term `(1 - alpha_t)`, momentum `S_t` accumulates unboundedly across 100K–2M tokens and saturates the MLP activations.
- **Persistent memory tokens matter:** Prepending a tiny set of learned input-independent "persistent memory" tokens (as in MAC) carries task priors so the neural memory doesn't waste inner-loop capacity re-learning basic syntax.
- **Do NOT confuse `M_0` (initial weights) with normal model layers:** `W1_0, W2_0` are *meta-learned initializations* shared across all batch sequences—every sequence clones and mutates its own `(W1_t, W2_t)` state during forward pass!

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| Memory depth `L_M` | `2` layers (MLP) | `1` (linear) to `2-4` | Deep MLP yields better recall than linear matrix |
| Chunk size `C` | `16` to `64` | `16` to `64` | Tradeoff between GPU parallelism and gradient staleness |
| Architecture variant | `MAC` (strongest long-ctx) | `MAC`, `MAG`, `MAL` | MAC pairs memory retrieval with sliding-window attention |
| Inner bias (MIRAS) | `L2` or `Huber` (Yaad) | `L2`, `Huber`, `L_p` | Huber resists noisy outlier tokens |
| Inner state dtype | `fp32` | `fp32` | Prevents second-order underflow and drift |

## 100-Step Smoke Test

1. **Meta-gradient health:** Verify `grad` flows into `W1_0, W2_0` and into the projections producing `alpha_t, eta_t, theta_t` with zero `NaN`/`Inf`.
2. **State norm check:** Run a `T = 2048` forward pass and confirm `||W1_t||_F, ||W2_t||_F` stay bounded (no runaway momentum growth).
3. **MAC vs window-only sanity:** Verify zero-ing out the neural memory branch at step 100 causes measurable loss increase (confirms memory isn't ignored by the attention gate).

## When NOT to Use

- Frontier production training (`10B–100B+`) where custom second-order Triton kernels aren't built and predictable throughput is essential—use `kimi-delta-attention-kda` or `gated-deltanet-linear-attention` instead.
- Serving stacks requiring fast paged prefix sharing across requests without serializing per-sequence MLP weight states.
