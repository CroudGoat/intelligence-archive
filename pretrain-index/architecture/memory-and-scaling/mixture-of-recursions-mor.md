---
id: mixture-of-recursions-mor
name: "Mixture-of-Recursions (MoR) Adaptive Token-Level Depth"
category: memory-and-scaling
modalities:
  - text
era: 2025
summary: "Combines weight-tied recursive Transformer blocks with dynamic per-token depth routing and recursion-wise KV caching so easy tokens exit early while hard tokens iterate deeper through shared weights, coupling parameter efficiency with adaptive test-time compute."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - MoR
  - Mixture-of-Recursions
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - qk-norm
  conflicts_with: []
  evolved_from:
    - looped-latent-depth-transformers
    - mixture-of-depths-mod
observations:
  - source_label: "Mixture-of-Recursions (Bae et al., 2025)"
    date: "2025-07"
    scale:
      params_total: "Transformer LMs (135M to 1.7B-class IsoFLOP & parameter ablations)"
      precision: "bf16"
    outcome: positive
    metric: "loss_vs_params_and_throughput"
    delta: "Matched or outperformed vanilla non-recursive Transformers and uniform looped baselines at equal training FLOPs and/or fewer unique parameters while shrinking KV-cache memory via selective token exit"
    notes: "Compares Expert-Choice vs Token-Choice recursive routing and recursion-wise KV caching vs KV sharing across recursion steps."
    source_url: "https://arxiv.org/abs/2507.10524"
    locator: "Sections 2-4"
assumptions:
  relies_on:
    - "Sharing weights across recursion steps gives strong parameter efficiency while per-token routing prevents wasting recursion FLOPs on easy tokens."
    - "Recursion-wise KV caching lets exited tokens stop paying attention/KV cost at deeper recursion steps."
  why_it_stalled: "Heterogeneous per-token exit depths create variable active batch sizes and KV-cache occupancy per recursion step, requiring recursion-aware batching/serving kernels to realize real wall-clock speedups."
sources:
  - title: "Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation"
    url: "https://arxiv.org/abs/2507.10524"
    kind: paper
---

## Problem & Motivation

Uniform looped Transformers (`looped-latent-depth-transformers`, e.g., Huginn/Ouro) achieve remarkable parameter efficiency by running **every token** through the same tied block `R` times—paying `R×` FLOPs even on trivial boilerplate tokens. Conversely, `mixture-of-depths-mod` lets tokens skip untied unique layers, saving FLOPs but not parameters.

**Mixture-of-Recursions (MoR)** unifies both axes: **tie weights across recursion steps** *and* run a lightweight **per-token router** deciding how many recursion steps `r in {1, ..., R}` each token performs—coupled with recursion-wise KV caching so early-exited tokens don't bloat deeper-recursion KV caches!

## Mechanism & Clean-Room Architecture

A standard MoR model consists of a prelude (first untied layer), a **shared recursive stack** executed up to `N_r` times, and a coda (final untied layer + head). Two routing designs appear in the paper:

1. **Expert-Choice per recursion step:** At each loop step `r`, the router picks the top `C_r` tokens from the *still-active* pool (`C_1 > C_2 > ... > C_{N_r}`, enforcing hierarchical exit so exited tokens never re-enter). Simple and perfectly load-balanced, but requires an auxiliary causal predictor for AR decoding (same caveat as `mixture-of-depths-mod`).
2. **Token-Choice routing (causal-safe):** At entry to the recursive loop, a router assigns every token a discrete recursion depth `r_t in {1, ..., N_r}` (via `softmax` + `argmax` with aux balance loss). Strictly causal with exact train/decode parity!

**KV-cache strategies:**
- **Recursion-wise KV caching:** Store separate K/V strictly for tokens that *actually reached* recursion step `r`—shrinking KV cache memory dynamically alongside FLOPs.
- **KV sharing:** Reuse step-1 K/V across deeper loops (maximizes memory savings and lets early tokens attend safely, at slight quality cost).

```python
import torch
import torch.nn as nn


class MoRTokenChoiceStack(nn.Module):
    """Causal-safe Token-Choice Mixture-of-Recursions (simplified reference)."""

    def __init__(self, d_model: int, shared_block: nn.Module, max_recursions: int = 3):
        super().__init__()
        self.max_recursions = max_recursions
        self.shared_block = shared_block
        self.router = nn.Linear(d_model, max_recursions, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, d]
        probs = torch.softmax(self.router(x).float(), dim=-1)    # [B, T, R]
        weights, chosen_depth = probs.max(dim=-1)                # chosen_depth in [0 .. R-1]
        depth_target = chosen_depth + 1                          # 1 .. R steps

        h = x
        for step in range(1, self.max_recursions + 1):
            active = depth_target >= step                        # [B, T]
            if not active.any():
                continue
            # Full-shape mask for clarity; note this lets deeper active tokens attend to frozen
            # states of exited tokens (diverging slightly from strict recursion-wise KV caching,
            # which drops exited tokens). Production compacts active tokens for real FLOP savings.
            delta = self.shared_block(h) - h
            step_gate = active.unsqueeze(-1).to(h.dtype)
            # Apply router weight on each token's final active step
            is_exit = (depth_target == step).unsqueeze(-1).to(h.dtype)
            scale = torch.where(is_exit > 0, weights.unsqueeze(-1).to(h.dtype), torch.ones_like(step_gate))
            h = h + delta * step_gate * scale

        return h, probs
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Distinct from uniform `looped-latent-depth-transformers`:** Uniform looped models (Huginn, Ouro) apply identical depth to all tokens; MoR explicitly routes *per-token* variable depth. Don't confuse their KV/serving profiles!
- **Expert-Choice vs Token-Choice causality trade-off:** Just like `mixture-of-depths-mod`, Expert-Choice routing across the sequence peeks at future tokens unless paired with a causal predictor; Token-Choice avoids leakage completely but needs mild load-balancing (`moe-aux-load-balance-loss` / `aux-loss-free-moe-balancing`) so tokens don't all collapse onto `r = 1` or `r = R`.
- **Keep prelude & coda untied:** First and last layers specialize in embedding-to-latent and latent-to-logit interfaces; sharing weights across *all* layers hurts early loss noticeably compared to keeping at least 1 prelude + 1 coda layer untied.
- **Compaction required for wall-clock wins:** Masked multiplication (as in the snippet above) saves zero FLOPs—real speedups require gathering only `active` tokens at each recursion step (plus forwarding true `position_ids` to RoPE).

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `max_recursions` (`R`) | `3` | `2 – 4` | Maximum shared-block iterations |
| `routing_mode` | Token-Choice (causal) or EC | EC needs aux causal predictor | Train/inference parity vs balance |
| `kv_mode` | Recursion-wise cache | Or KV-sharing for max memory savings | Cuts KV memory for early-exit tokens |
| `untied_ends` | 1 prelude + 1 coda | Recommended | Clean token/logit boundary projections |

## 100-Step Smoke Test

1. Monitor distribution of `chosen_depth` across `{1, ..., R}`: confirm non-trivial usage of every recursion depth (not collapsed to 100% `r = 1` or 100% `r = R`).
2. Compare MoR at equal FLOPs against both a standard dense baseline and a uniform looped model (`looped-latent-depth-transformers`) on early validation loss curves.
3. Verify causal invariance: perturbing token `T-1` must produce `0.0` change in outputs and `chosen_depth` for tokens `0 .. T-2`.

## When NOT to Use

- **Frontier production serving without recursion-aware batching:** Dynamic per-token recursion depths create jagged active batches and ragged per-recursion KV caches that standard serving engines don't natively schedule.
- **Short proxy comparisons ignoring wall-clock overhead:** Compaction/scatter kernels can eat theoretical FLOP savings when `T` or `d` is tiny.
