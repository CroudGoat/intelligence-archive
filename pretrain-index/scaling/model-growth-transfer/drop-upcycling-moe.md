---
id: drop-upcycling-moe
name: "Drop-Upcycling: Sparse MoE Upcycling with Partial Weight Re-initialization"
category: model-growth-transfer
modalities:
  - text
  - multimodal
era: 2025
summary: "Improves classic dense-to-MoE upcycling by partially re-initializing a fraction (r) of each duplicated expert's weights instead of cloning the dense FFN verbatim. Breaks inter-expert symmetry immediately so experts specialize faster during continued pre-training, overcoming standard sparse upcycling's slow specialization plateau."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Drop-Upcycling
  - Partial Re-init MoE Upcycling
  - Symmetry-Breaking Upcycling
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: local-module
symptoms_addressed:
  - moe-router-collapse
  - slow-convergence
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - aux-loss-free-moe-balancing
    - moe-granularity-scaling-laws
  conflicts_with: []
  evolved_from:
    - dense-to-moe-upcycling
observations:
  - source_label: "Nakamura et al. (Drop-Upcycling, ICLR 2025)"
    date: "2025-02"
    scale:
      params_total: "dense-to-sparse MoE upcycling (multi-B)"
    outcome: positive
    metric: "continued_pretraining_efficiency_and_specialization"
    delta: "Significantly outperformed standard dense-to-MoE sparse upcycling (cloning dense FFNs verbatim) across continued pre-training benchmarks by partially re-initializing duplicated expert weights to induce rapid specialization"
    notes: "Addresses the fundamental flaw of vanilla sparse upcycling: identical expert clones share identical gradients and specialize sluggishly compared to from-scratch MoEs."
    source_url: "https://arxiv.org/abs/2502.19261"
    locator: "Abstract & Drop-Upcycling Ablations (re-init ratio r)"
assumptions:
  relies_on:
    - "A pre-trained dense Transformer checkpoint whose FFN layers are duplicated into E sparse MoE experts"
    - "Sufficient continued pre-training token budget to adapt the partially re-initialized experts (and freshly initialized router)"
    - "Well-calibrated re-initialization ratio r and initialization distribution matched to the parent FFN's statistics"
  why_it_stalled: "Trades off a slightly higher step-0 loss bump compared to exact dense cloning in exchange for much faster long-horizon expert specialization; if continued pre-training budget is extremely tiny, exact cloning may briefly stay ahead."
sources:
  - title: "Drop-Upcycling: Training Sparse Mixture of Experts with Partial Re-initialization"
    url: "https://arxiv.org/abs/2502.19261"
    kind: paper
---

## Problem & Motivation

Standard **Sparse Upcycling** (`dense-to-moe-upcycling`) initializes every MoE expert as an **exact duplicate** of a pre-trained dense checkpoint's FFN (`E` identical copies). While this preserves the dense model's step-0 loss cleanly, it creates a subtle long-horizon trap:
- Because all `E` experts start identical, their outputs, gradients, and routing affinities remain tightly correlated for tens of billions of tokens!
- Vanilla upcycling therefore suffers **sluggish expert specialization**—failing to capture the full capacity upside of a sparse MoE trained from scratch (which naturally starts with distinct random experts).

**Drop-Upcycling** (Nakamura et al., ICLR 2025) introduces a disarmingly simple fix: copy the dense FFN into each expert, then **randomly re-initialize a fraction `r`** of the weights (neuron rows/columns independently per expert) from a distribution matching the source FFN's mean/std!

## Mechanism & Clean-Room Architecture

Given a pre-trained dense FFN (`W_gate`, `W_up`, `W_down` with intermediate dimension `d_ff`) expanded into `E` experts:
1. Clone `(W_gate, W_up, W_down)` verbatim into every expert `e ∈ {1..E}`.
2. For each expert `e` **independently**, randomly select a fraction **`r`** (e.g., `r = 0.5`) of intermediate neurons (structured neuron-slice dropout works cleanly across gated projections, or elementwise mask per paper variant) and **re-initialize** their weights using the empirical per-matrix mean and standard deviation (`N(μ, σ^2)`) of the original dense FFN weight!
   - The remaining `1 - r` fraction retains rich pretrained world knowledge (preventing total reset!).
   - The re-initialized `r` fraction breaks inter-expert symmetry **immediately at step 0**, giving the MoE router crisp diversity signals to route different tokens to different experts right away.
3. Keep attention, embeddings, norms, and `lm_head` initialized verbatim from the dense checkpoint. Attach a freshly initialized router (`Linear(d_model, E)`) and run continued pre-training with standard load balancing (`aux-loss-free-moe-balancing` or `moe-aux-load-balance-loss`).

```python
import copy
import torch
import torch.nn as nn

@torch.no_grad()
def drop_upcycle_experts(
    dense_ffn: nn.Module,
    num_experts: int,
    reinit_ratio: float = 0.5,
    mode: str = "elementwise",
) -> nn.ModuleList:
    """Clean-room Drop-Upcycling: clone dense FFN and partially re-init each expert independently.

    Args:
        dense_ffn: Pre-trained dense FFN (e.g., SwiGLU with w_gate, w_up, w_down).
        num_experts: Number of target MoE experts.
        reinit_ratio: Fraction r in [0, 1] of weights re-initialized per expert.
        mode: 'elementwise' (per-parameter mask) or 'neuron' (structured intermediate dim).
    """
    experts = nn.ModuleList([copy.deepcopy(dense_ffn) for _ in range(num_experts)])
    for expert in experts:
        if mode == "elementwise":
            for p in expert.parameters():
                mask = torch.rand_like(p) < reinit_ratio
                mean = p.float().mean()
                std = p.float().std().clamp(min=1e-6)
                fresh = torch.randn_like(p, dtype=torch.float32) * std + mean
                p.copy_(torch.where(mask, fresh.to(p.dtype), p))
        elif mode == "neuron":
            # Re-init matching intermediate neurons across gate, up, and down projections
            d_ff = expert.w_gate.weight.shape[0]
            mask = torch.rand(d_ff, device=expert.w_gate.weight.device) < reinit_ratio
            for proj, dim in ((expert.w_gate.weight, 0), (expert.w_up.weight, 0), (expert.w_down.weight, 1)):
                std = proj.float().std().clamp(min=1e-6)
                fresh = torch.randn_like(proj, dtype=torch.float32) * std
                if dim == 0:
                    proj[mask, :] = fresh[mask, :].to(proj.dtype)
                else:
                    proj[:, mask] = fresh[:, mask].to(proj.dtype)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return experts
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Re-initialization scale (`std`) matters critically**: Re-initializing dropped weights with PyTorch's default Kaiming `std` when the pre-trained dense checkpoint has shrunk/grown to a very different norm causes massive layer-by-layer variance jumps at step 0! Match the **empirical `std` (and mean)** of each source matrix directly.
- **Keep `r = 0.5` as the starting point, not `r = 0.99` or `r = 0.01`**:
  - `r → 0` collapses back to vanilla sparse upcycling (slow specialization).
  - `r → 1` throws away all dense FFN knowledge (degrades toward random-FFN initialization, hurting short/medium CPT budgets).
  - Check **cross-expert cosine similarity** during the first 1,000 steps to verify healthy divergence.
- **Structured neuron vs elementwise re-init**: Check whether your MoE layers keep a **shared expert** (`fine-grained-and-shared-experts-moe`): if so, keeping the shared expert *un-dropped* (`r = 0.0`) while applying Drop-Upcycling (`r = 0.5`) to the **routed** experts preserves a zero-shock backbone while accelerating routed specialization!
- **Fresh router + load balancing**: Even with symmetry broken at step 0, an unbalanced early router can still starve the highest-loss expert; enable `aux-loss-free-moe-balancing` or `moe-aux-load-balance-loss` from step 1 of CPT.
- **Remember to scale output contribution if moving `dense -> top-k`**: When routing across `top-k` experts with normalized weights summing to `1`, output scale matches the dense FFN naturally; if using unnormalized gating or adding a shared expert, preserve the step-0 residual variance.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `reinit_ratio (r)` | `0.5` | `0.3 – 0.7`; raise for very long CPT, lower for short CPT |
| `reinit_dist` | Match source weight `N(mean, std^2)` | Never blindly use default random init without matching norm |
| `shared_expert_r` | `0.0` (if using shared expert) | Keeps dense knowledge path intact while routed experts specialize |
| `reinit_granularity` | `elementwise` or `neuron` | Verify `neuron` vs `elementwise` loss recovery in a 200-step check |

## 100-Step Smoke Test

- **Step-0 check:** Measure pairwise cosine similarity between Expert 0 and Expert 1 weights (should sit around `~1 - r`, e.g., `~0.5` for `r = 0.5`, rather than `1.0`). Check validation loss is elevated moderately (not exploding to random/NaN).
- **Steps 1–200:** Verify routing distribution stays balanced across experts, loss falls steeply below the initial bump, and compare against a `r = 0.0` vanilla upcycling control over the first `~500–1,000` steps—Drop-Upcycling should quickly cross over and stay strictly below `r = 0.0`.

## When NOT to Use

- If your continued pre-training budget is extraordinarily tiny (just enough to train a router for a few hundred steps)—exact cloning (`r = 0.0`) avoids paying the re-initialization recovery bump.
- If you are training a sparse MoE completely **from scratch** with no pre-trained dense checkpoint (every expert is already randomly initialized independently).
- When branching **already-specialized** domain checkpoints (`branch-train-merge-and-mix`), where experts already differ naturally without synthetic random dropping.
