---
id: zero-computation-null-experts-moe
name: "Zero-Computation / Null Experts (MoE++ & AdaMoE)"
category: moe-routing
modalities:
  - text
  - multimodal
era: 2024
summary: "Augments the MoE router's candidate pool with trivial, near-zero-FLOP pseudo-experts—such as zero (drop), copy (identity skip), and constant experts—so easy tokens dynamically spend less FFN compute while hard tokens claim full parametric experts."
optimizes:
  - compute-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - MoE++
  - AdaMoE
  - Null Experts
  - Zero-Computation Experts
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - stability
blast_radius: local-module
symptoms_addressed:
  - low-mfu
  - moe-router-collapse
edges:
  requires: []
  synergizes_with:
    - dropless-moe-megablocks
    - fine-grained-and-shared-experts-moe
    - moe-router-z-loss
  conflicts_with: []
  evolved_from:
    - moe-aux-load-balance-loss
observations:
  - source_label: "MoE++: Accelerating Mixture-of-Experts with Zero-Computation Experts (Jin et al., 2024)"
    date: "2024-10"
    scale:
      params_total: "Sparse MoE LLMs"
      precision: "bf16"
    outcome: positive
    metric: "throughput_and_quality"
    delta: "Adding zero (skip), copy (identity), and constant experts reduced active FFN FLOPs and accelerated training/inference while matching or beating standard MoE quality"
    notes: "Pairs with gating residuals across layers so routers smoothly allocate variable compute per token."
    source_url: "https://arxiv.org/abs/2410.07348"
    locator: "Sections 3-4"
  - source_label: "AdaMoE: Token-Adaptive Routing with Null Experts (Zeng et al., 2024)"
    date: "2024-06"
    scale:
      params_total: "Mixtral / sparse MoE benchmarks"
      precision: "bf16"
    outcome: positive
    metric: "active_flops_vs_accuracy"
    delta: "Null experts enabled token-adaptive top-k routing—cutting average active expert FLOPs while maintaining or improving benchmark accuracy"
    notes: "Uses simple zero-output null slots alongside standard routed FFN experts."
    source_url: "https://arxiv.org/abs/2406.13233"
    locator: "Sections 3-4"
assumptions:
  relies_on:
    - "Token difficulty varies wildly across natural text (boilerplate/punctuation vs complex reasoning), so forcing fixed active FFN FLOPs per token wastes compute."
    - "Runtime dispatch physically skips null-expert slots rather than launching zero-filled GEMMs."
  why_it_stalled: "Standard load-balancing losses can collide with variable null-expert selection ratios, and static-shape MoE stacks cannot easily convert skipped slots into wall-clock savings without sparse/dropless execution."
sources:
  - title: "MoE++: Accelerating Mixture-of-Experts Methods with Zero-Computation Experts"
    url: "https://arxiv.org/abs/2410.07348"
    kind: paper
  - title: "AdaMoE: Token-Adaptive Routing with Null Experts for Mixture-of-Experts Language Models"
    url: "https://arxiv.org/abs/2406.13233"
    kind: paper
---

## Problem & Motivation

Standard token-choice MoEs give **every token the exact same compute budget**: top-`K` full FFN experts whether the token is a trivial closing bracket, repeated whitespace, or a crucial mathematical pivot. **Zero-computation (null) experts**—introduced independently in **AdaMoE** and expanded in **MoE++**—turn a fixed top-`K` router into an **adaptive-compute router** with almost no architectural surgery.

## Mechanism & Clean-Room Architecture

Append `E_0` lightweight pseudo-experts to the `E` real FFN experts so the router outputs logits over `E + E_0` total slots while still running standard `top-K` selection:

- **Zero expert (`AdaMoE` & `MoE++`):** Outputs `0` (exact skip—0 FLOPs, 0 parameters).
- **Copy expert (`MoE++`):** Outputs the input `x` directly (identity pass-through—0 FLOPs, 0 parameters).
- **Constant expert (`MoE++`):** Outputs a learned single vector `c in R^d` (bias shift—negligible FLOPs, `d` parameters).

Whenever a token picks `j` pseudo-experts and `K - j` real FFN experts in its top-`K`, it executes only `K - j` heavy FFN matmuls! Real tokens that need full capacity select `K` real experts; trivial tokens route slots to zero/copy/constant experts and exit cheaply.

```python
import torch
import torch.nn as nn


class NullExpertsMoE(nn.Module):
    """Minimal clean-room MoE++ style router with zero/copy/constant pseudo-experts."""

    def __init__(self, d_model: int, n_ffn: int = 8, n_zero: int = 2, n_copy: int = 1, n_const: int = 1, top_k: int = 2):
        super().__init__()
        self.n_ffn = n_ffn
        self.n_zero = n_zero
        self.n_copy = n_copy
        self.n_const = n_const
        self.n_total = n_ffn + n_zero + n_copy + n_const
        self.top_k = top_k

        self.router = nn.Linear(d_model, self.n_total, bias=False)
        self.ffn_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 2, bias=False),
                nn.SiLU(),
                nn.Linear(d_model * 2, d_model, bias=False),
            )
            for _ in range(n_ffn)
        ])
        self.const_vectors = nn.Parameter(torch.zeros(n_const, d_model)) if n_const > 0 else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        shape = x.shape
        flat_x = x.reshape(-1, shape[-1])
        probs = torch.softmax(self.router(flat_x).float(), dim=-1)
        weights, indices = torch.topk(probs, k=self.top_k, dim=-1)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-9)

        out = torch.zeros_like(flat_x)
        # 1) Real FFN experts (skip indices >= n_ffn completely in dispatch)
        for e in range(self.n_ffn):
            mask = indices == e
            if mask.any():
                tok, slot = mask.nonzero(as_tuple=True)
                y = self.ffn_experts[e](flat_x[tok])
                out.index_add_(0, tok, (y * weights[tok, slot].unsqueeze(-1)).to(flat_x.dtype))

        # 2) Zero experts: indices in [n_ffn, n_ffn + n_zero) -> no-op
        # 3) Copy experts: identity skip
        copy_start = self.n_ffn + self.n_zero
        for c in range(self.n_copy):
            mask = indices == (copy_start + c)
            if mask.any():
                tok, slot = mask.nonzero(as_tuple=True)
                out.index_add_(0, tok, (flat_x[tok] * weights[tok, slot].unsqueeze(-1)).to(flat_x.dtype))

        # 4) Constant experts: learned bias vector
        const_start = copy_start + self.n_copy
        for c in range(self.n_const):
            mask = indices == (const_start + c)
            if mask.any():
                tok, slot = mask.nonzero(as_tuple=True)
                vec = self.const_vectors[c].unsqueeze(0).expand(tok.numel(), -1)
                out.index_add_(0, tok, (vec * weights[tok, slot].unsqueeze(-1)).to(flat_x.dtype))

        real_frac = float((indices < self.n_ffn).float().mean().item())
        return out.reshape(shape), real_frac
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Do NOT blindly apply uniform load-balancing loss across real + null experts:** Standard Switch LBL forces every expert (including null experts) to receive `1 / (E + E_0)` of traffic. If `E_0` is large or tokens strongly prefer null slots, the router either **collapses onto zero experts** (killing learning) or over-penalizes real experts. Apply balance loss primarily over real FFN experts (or track a separate target active-compute ratio).
- **Skipping must happen *before* all-to-all dispatch:** If null tokens are still shuffled across NVLink/InfiniBand or padded inside a fixed-shape tensor, you gain zero wall-clock speedup—only drop them before dispatch (`dropless-moe-megablocks`).
- **Renormalization nuance:** In `AdaMoE`, keeping weights normalized over *all* `K` selected slots (including zero experts) allows a zero expert to attenuate the residual update magnitude smoothly, whereas renormalizing over *only* real experts turns a 1-real + 1-zero pick into a full-weight 1-expert output. Test both conventions carefully.
- **Train-time vs serving-time load jitter:** Variable `real_frac` across micro-batches produces oscillating step times and memory footprints unless the overall active fraction is gently stabilized.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `n_zero / n_copy / n_const` | e.g., `E/4` to `E/2` total null slots | Tune vs target FLOP savings | Upper bound on dynamic skipping |
| `top_k` | Same as base MoE (e.g., `2 – 8`) | Slots shared by real + null | Max real experts for hard tokens |
| `null_balance_mode` | Exclude or soft-target | Never naive uniform over all `E + E_0` | Prevents collapse to all-null or starved-real |
| `target_real_frac` | `0.6 – 0.85` | Optional KL/ratio regularizer | Bounds actual FLOP reduction vs quality |

## 100-Step Smoke Test

1. Log `real_frac` (fraction of top-`K` slots hitting real FFN experts) over the first 100 steps: confirm it stabilizes smoothly (e.g., `0.5 – 0.85`) and never collapses toward `0.0` (dead layer) or `1.0` (unused null experts).
2. Inspect sample token assignments: verify easy/frequent tokens (punctuation, boilerplate) route more often to zero/copy experts than rare content tokens.
3. Verify zero all-to-all packets or GEMM rows are launched for null-slot indices.

## When NOT to Use

- **Static-shape / non-sparse runtimes:** Without dropless/skip-aware dispatch, null experts save zero real wall-clock time.
- **Frontier runs needing proven predictability (`100B+`):** Not yet replicated at trillion-token `DeepSeek-V3`-class frontier scale; test rigorously at `1B–3B` IsoFLOP first against `fine-grained-and-shared-experts-moe`.
