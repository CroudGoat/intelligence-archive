---
id: soft-moe-differentiable-routing
name: "Soft MoE (Fully Differentiable Slot Assignment)"
category: moe-routing
modalities:
  - vision
  - multimodal
era: 2023
summary: "Replaces discrete top-k token routing with a doubly-soft, fully differentiable slot assignment where each expert processes weighted linear combinations of input tokens, eliminating token dropping, load imbalance, and discrete-gradient discontinuities."
optimizes:
  - compute-efficiency
  - systems-throughput
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Soft MoE
  - Differentiable Slot MoE
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - downstream-inference
blast_radius: local-module
symptoms_addressed:
  - moe-router-collapse
  - low-mfu
  - loss-spike
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
  conflicts_with:
    - aux-loss-free-moe-balancing
    - moe-aux-load-balance-loss
  evolved_from:
    - expert-choice-routing
observations:
  - source_label: "From Sparse to Soft Mixtures of Experts (Puigcerver et al., 2023)"
    date: "2023-08"
    scale:
      params_total: "ViT-S to ViT-H/14 Soft MoE"
      precision: "bf16"
    outcome: positive
    metric: "accuracy_per_flop_and_throughput"
    delta: "Significantly outperformed dense ViT and discrete sparse MoE on image classification and contrastive pre-training at matched inference/training cost with zero token dropping or load-balance losses"
    notes: "Slot mixing operates across all tokens in the image/sequence, making it ideal for bidirectional encoders rather than causal decoders."
    source_url: "https://arxiv.org/abs/2308.00951"
    locator: "Sections 2-4"
assumptions:
  relies_on:
    - "Bidirectional token mixing across the full sequence/image is valid (true in vision encoders and masked encoders, false in causal AR decoders)."
    - "Fixed slot count per expert matches hardware batched-GEMM dimensions."
  why_it_stalled: "Mixing tokens linearly across the entire sequence violates causality, restricting vanilla Soft MoE to bidirectional vision/multimodal encoders rather than causal frontier LLMs."
sources:
  - title: "From Sparse to Soft Mixtures of Experts"
    url: "https://arxiv.org/abs/2308.00951"
    kind: paper
---

## Problem & Motivation

Every discrete sparse MoE relies on non-differentiable `topk` selection, introducing gradient mismatch, token dropping, capacity-factor hacks, and load-balancing instability. **Soft MoE** asks: *why assign discrete tokens to experts at all?* Instead, it forms a fixed number of weighted **slot inputs** (convex combinations of all tokens in the sequence) for each expert, runs every expert on its fixed slot batch in parallel, and dispatches outputs back to tokens via another softmax.

The entire routing path is **100% smooth and differentiable**, completely immune to token dropping, expert collapse, and auxiliary loss tuning—and runs as ultra-fast static-shape dense matmuls.

## Mechanism & Clean-Room Architecture

Given token matrix `X` of shape `[B, T, d]`, `E` experts, and `p` slots per expert (`S = E * p` total slots):

1. Learn a slot-router matrix `Phi` of shape `[d, E * p]` (optionally L2-normalized along `d` with a learnable scalar scale `s` to prevent cosine saturation).
2. Compute logits `L = X @ Phi` of shape `[B, T, S]`.
3. **Dispatch weights `D` (softmax over tokens `T`):** `D = softmax(L, dim=1)`. Each slot receives a convex combination of tokens: `X_slots = D^T @ X` of shape `[B, E, p, d]`.
4. **Apply experts independently:** Each expert `e` runs `Y_slots[:, e] = FFN_e(X_slots[:, e])`.
5. **Combine weights `C` (softmax over slots `S`):** `C = softmax(L, dim=2)`. Each token receives a convex combination of slot outputs: `Y = C @ Y_slots.reshape(B, S, d)` of shape `[B, T, d]`.

Every expert processes exactly `p` vectors per sequence—even if `T` is huge and `S = E * p << T`, you gain dramatic sub-token capacity scaling at fixed compute!

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftMoE(nn.Module):
    """Fully differentiable Soft MoE (bidirectional / encoder-safe)."""

    def __init__(self, d_model: int, d_ff: int, n_experts: int = 16, slots_per_expert: int = 2):
        super().__init__()
        self.n_experts = n_experts
        self.slots_per_expert = slots_per_expert
        n_slots = n_experts * slots_per_expert

        self.phi = nn.Parameter(torch.randn(d_model, n_slots) * (d_model ** -0.5))
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.w_up = nn.Parameter(torch.randn(n_experts, d_model, d_ff) * (d_model ** -0.5))
        self.w_down = nn.Parameter(torch.randn(n_experts, d_ff, d_model) * (d_ff ** -0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d]
        x_norm = F.normalize(x.float(), dim=-1)
        phi_norm = F.normalize(self.phi.float(), dim=0)
        logits = (x_norm @ phi_norm) * self.scale.float()  # [B, T, S]

        # Dispatch: convex combination of tokens into each slot
        dispatch = torch.softmax(logits, dim=1)  # [B, T, S]
        slots = torch.einsum("bts,btd->bsd", dispatch.to(x.dtype), x)
        b, _, d = slots.shape
        slots = slots.view(b, self.n_experts, self.slots_per_expert, d)

        # Static-shape expert execution
        h = F.gelu(torch.einsum("bepd,edh->beph", slots, self.w_up))
        slot_out = torch.einsum("beph,ehd->bepd", h, self.w_down).reshape(b, -1, d)

        # Combine: convex combination of slot outputs back to each token
        combine = torch.softmax(logits, dim=2)  # [B, T, S]
        return torch.einsum("bts,bsd->btd", combine.to(x.dtype), slot_out)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **CRITICAL: Bidirectional mixing breaks causal AR LLMs.** Because `D = softmax(L, dim=1)` averages across all `T` tokens in the sequence, every slot mixes future tokens into past tokens. Never drop vanilla Soft MoE into a causal decoder-only LM without a strict causal slot mechanism (e.g., per-token or chunk-causal masking, which sacrifices Soft MoE's core efficiency).
- **Normalize both `x` and `phi` inside the router:** The paper uses cosine-style normalized dot products with a learned scalar multiplier `scale` (initialized around `1.0`) so router logits stay numerically stable in BF16 without needing `moe-router-z-loss`.
- **Sequence-length scaling:** If `slots_per_expert` is fixed while `T` increases dramatically (e.g., higher image resolution during fine-tuning), each slot averages over more tokens—potentially blurring fine details. Scale `slots_per_expert` proportionally with `T` or keep `p` matched to pre-training token density.
- **No dynamic skipping:** Unlike sparse top-`k`, every expert executes every step; gains come from shrinking `S = E * p` relative to `T` and maximizing total parameter count per active slot FLOP.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `n_experts` (`E`) | `16 – 128` | Large `E` cheap when `p = 1` | Total parameter capacity |
| `slots_per_expert` (`p`) | `1 – 2` | `p = 1` gives max `E` at fixed FLOPs | Tokens compressed per expert |
| `logit_norm` | Cosine + learned `scale` | Exclude `scale` from WD | Prevents softmax saturation |
| `aux_loss` | None (`0.0`) | Not required | Fully differentiable, immune to collapse |

## 100-Step Smoke Test

1. Inspect `dispatch` and `combine` entropy over the first 100 steps: confirm neither collapses onto a single uniform distribution nor explodes into `NaN`.
2. Verify all experts receive identical tensor shapes `[B, p, d]` and zero auxiliary loss terms exist in the loss graph.
3. Confirm `scale` grows smoothly and check gradients flow smoothly through `phi` on step 1 (unlike discrete `topk`).

## When NOT to Use

- **Causal autoregressive language models:** Vanilla Soft MoE leaks future tokens across the sequence and breaks KV-cached autoregressive decoding.
- **Very small token counts (`T < E * p`):** If total slots exceed sequence length, Soft MoE loses its compression advantage and does more FLOPs than a dense FFN.
