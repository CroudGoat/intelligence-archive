---
id: base-layers-linear-assignment-routing
name: "BASE Layers (Optimal-Transport / Linear Assignment Routing)"
category: moe-routing
modalities:
  - text
  - multimodal
era: 2021
summary: "Formulates MoE token-to-expert routing as a balanced linear assignment problem—guaranteeing exact equal token quotas per expert with zero auxiliary load-balancing loss hyperparameters—via an auction/Sinkhorn optimal-transport solver."
optimizes:
  - sample-efficiency
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - BASE Layers
  - Balanced Assignment of Sparse Experts
  - Optimal Transport MoE Routing
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
  - downstream-inference
blast_radius: distributed-kernel
symptoms_addressed:
  - moe-router-collapse
  - low-mfu
edges:
  requires: []
  synergizes_with: []
  conflicts_with:
    - aux-loss-free-moe-balancing
    - moe-aux-load-balance-loss
  evolved_from: []
observations:
  - source_label: "BASE Layers: Simplifying Training of Large, Sparse Models (Lewis et al., 2021)"
    date: "2021-03"
    scale:
      params_total: "Up to 110B sparse LM"
      precision: "fp16/fp32"
    outcome: positive
    metric: "perplexity_and_efficiency"
    delta: "Matched or outperformed Switch/GShard auxiliary-loss MoE perplexity with simplified routing (no balance-loss hyperparameter tuning) and exact uniform expert load"
    notes: "Global auction assignment balances across shuffled batches across GPUs; uses greedy fallback at inference to avoid future-token leakage."
    source_url: "https://arxiv.org/abs/2103.16716"
    locator: "Sections 2-4"
assumptions:
  relies_on:
    - "Solving a global linear assignment problem (via iterative auction or Sinkhorn normalization) is cheaper than wasted capacity-factor padding."
    - "Switching from global assignment (train) to local greedy argmax (eval/inference) incurs acceptable distribution shift."
  why_it_stalled: "Cross-device iterative assignment solvers add synchronization latency and break strict causal/train-inference parity; simpler token-choice routing with `dropless-moe-megablocks`, `global-batch-moe-load-balancing`, or `aux-loss-free-moe-balancing` proved far easier to scale."
sources:
  - title: "BASE Layers: Simplifying Training of Large, Sparse Models"
    url: "https://arxiv.org/abs/2103.16716"
    kind: paper
---

## Problem & Motivation

Early MoE models (GShard, Switch Transformer) relied on sensitive auxiliary load-balancing loss coefficients that competed directly with the language modeling objective and still dropped overflow tokens. **BASE Layers** (Balanced Assignment of Sparse Experts, 2021) reframes routing as a classic combinatorial optimization problem: find the **maximum-affinity one-to-many assignment** from `T` tokens to `E` experts subject to the hard constraint that every expert receives *exactly* `T / E` tokens.

## Mechanism & Clean-Room Architecture

Given token representations `X` of shape `[T, d]` and learnable expert embeddings `W_r` of shape `[d, E]`:

1. Compute raw affinity scores `S = X @ W_r` of shape `[T, E]` (typically `top-1` routing per token).
2. Solve the balanced assignment problem maximizing `sum_t S[t, a(t)]` subject to `|{t : a(t) = e}| = T / E` for every expert `e`. In practice, the paper uses a fast GPU-friendly **auction algorithm** (or alternatively entropic optimal transport / Sinkhorn-Knopp iterations as a smooth relaxation) running on a shuffled pool of tokens spanning workers.
3. Route each token to its assigned expert `a(t)`, scaling the expert output by `sigmoid(S[t, a(t)])` so gradients flow directly back into `W_r` despite the discrete assignment step.
4. Add residual skip `x + gate * Expert_{a(t)}(x)`.

Because the hard quota guarantees every expert gets exactly `T / E` tokens, **no auxiliary load-balancing loss and no token dropping** are needed.

```python
import torch
import torch.nn as nn


def sinkhorn_balanced_assign(scores: torch.Tensor, iters: int = 10, tau: float = 1.0) -> torch.Tensor:
    """Differentiable Sinkhorn-Knopp optimal-transport approximation to BASE balanced assignment.

    Production BASE Layers use a fast discrete Bertsekas auction solver for exact integer quotas
    during training and greedy argmax per token during causal inference.
    """
    t, e = scores.shape
    log_p = scores.float() / tau
    # Target uniform column marginals (t/e) and unit row marginals (1).
    # Marginals are feasible iff sum(exp(log_row)) == sum(exp(log_col)), i.e. t * 1 == e * (t/e).
    log_row = torch.zeros(t, device=scores.device, dtype=torch.float32)
    log_col = torch.full((e,), torch.log(torch.tensor(float(t) / e, device=scores.device)), dtype=torch.float32)

    for _ in range(iters):
        log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True) + log_row[:, None]
        log_p = log_p - torch.logsumexp(log_p, dim=0, keepdim=True) + log_col[None, :]
    return torch.exp(log_p)  # approximate doubly-stochastic transport plan


class BASELayerReference(nn.Module):
    def __init__(self, d_model: int, n_experts: int = 16, iters: int = 10):
        super().__init__()
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.iters = iters
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model))
            for _ in range(n_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        flat_x = x.reshape(-1, orig[-1])
        scores = self.router(flat_x).float()
        if self.training:
            plan = sinkhorn_balanced_assign(scores, iters=self.iters)
            assign = plan.argmax(dim=-1)
        else:
            # Inference uses greedy per-token argmax (no future-token peeking)
            assign = scores.argmax(dim=-1)

        gates = torch.sigmoid(scores.gather(-1, assign.unsqueeze(-1))).to(flat_x.dtype)
        out = torch.zeros_like(flat_x)
        for e, expert in enumerate(self.experts):
            mask = assign == e
            if mask.any():
                out[mask] = expert(flat_x[mask]) * gates[mask]
        return (flat_x + out).reshape(orig)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Train / inference assignment mismatch:** During training, global batch assignment couples tokens across the batch (violating strict causality inside a sequence). At decode time, BASE falls back to independent `argmax` routing per token—creating a measurable shift if a model leaned on cross-token competition during training.
- **Global shuffle requirement:** Running balanced assignment strictly inside one unshuffled sequence lets a single homogeneous document starve specialist experts; BASE explicitly shuffles tokens across DP ranks prior to assignment (adding cross-node communication cost!).
- **Solver latency & synchronization:** Exact auction solvers are iterative and difficult to overlap cleanly with GPU compute pipelines; keep `iters` tight or evaluate modern alternatives (`aux-loss-free-moe-balancing`) that achieve near-exact balance in `O(E)` elementwise ops per step.
- **Gradient scaling via `sigmoid`:** Because the assignment itself is non-differentiable, the only gradient training `W_r` passes through the multiplicative `sigmoid(S[t, a(t)])` gate—if logits saturate near `0` or `1`, router learning stalls.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `solver` | Auction (paper) or Sinkhorn | `5 – 20` Sinkhorn iters | Balances quota exactness vs latency |
| `tau` (Sinkhorn) | `0.5 – 1.0` | Lower = sharper assignment | Entropy regularization temperature |
| `gate_fn` | `sigmoid` | Applied to chosen logit | Supplies router gradient signal |
| `aux_loss` | `0.0` (none) | Structural quota replaces LBL | Zero aux-loss hyperparameter tuning |

## 100-Step Smoke Test

1. Verify `max(expert_count) - min(expert_count) <= 1` during training under the balanced solver.
2. Compare train-mode (balanced assignment) vs eval-mode (greedy `argmax`) validation loss on the same batch at step 100: watch for large divergence (>0.05 nats) signaling excessive reliance on cross-token assignment.
3. Profile solver wall-clock share of the total step time; keep `< 5%` of MoE layer time.

## When NOT to Use

- **Modern frontier MoE pre-training:** `aux-loss-free-moe-balancing` + `fine-grained-and-shared-experts-moe` + `dropless-moe-megablocks` gives equal or better balance and specialization with zero iterative solver latency and exact train/inference routing parity.
- **Strict batch-independent or causal determinism requirements:** Global cross-sequence assignment introduces inter-sample coupling during training.
