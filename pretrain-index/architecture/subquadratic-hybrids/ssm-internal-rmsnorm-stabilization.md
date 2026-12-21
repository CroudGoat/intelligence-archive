---
id: ssm-internal-rmsnorm-stabilization
name: "SSM Internal RMSNorm Stabilization (B, C, Δ Projections)"
category: subquadratic-hybrids
modalities:
  - text
  - modality-agnostic
era: 2024
summary: "Inserts extra RMSNorm layers directly inside pure Mamba/SSM blocks after the input-dependent B, C, and Δ (step-size) projections before the selective scan recurrence. Eliminates the random loss spikes and extreme learning-rate sensitivity that destabilized naive pure attention-free SSM pre-training, enabling Falcon-Mamba-7B to train cleanly on 5.8T tokens."
optimizes:
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Falcon-Mamba RMSNorm
  - SSM B/C/Delta Norm
  - Internal SSM Normalization
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - loss-spike
  - grad-norm-explosion
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - qk-norm
    - mamba-2-structured-state-space
  conflicts_with: []
  evolved_from:
    - qk-norm
    - pre-ln-rmsnorm
observations:
  - source_label: "Falcon Mamba: The First Competitive Attention-free 7B Language Model (TII, arXiv:2410.05355)"
    date: "2024-10"
    scale:
      params_total: "7B"
      params_active: "7B"
      tokens: "5.8T"
      precision: "bf16"
    outcome: positive
    metric: "loss_spike_elimination_and_stability"
    delta: "Applying RMSNorm directly after the input-dependent B, C, and Delta projections produced dramatically more stable loss curves over 5.8T tokens than unnormalized Mamba blocks or placing RMSNorm solely before the output projection"
    notes: "Trained on AWS SageMaker P4d/H100 fleet using RefinedWeb + code + math + technical data; serves as the pure-SSM analogue of QK-Norm in Transformers."
    source_url: "https://arxiv.org/abs/2410.05355"
    locator: "Architecture & Stability Ablations"
assumptions:
  relies_on:
    - "Selective / input-dependent SSM recurrence where B(x), C(x), and Δ(x) multiply multiplicatively into the recurrent state transition"
  why_it_stalled: "Naive Mamba blocks leave input-dependent B, C, and Δ projections unnormalized; because they interact multiplicatively over thousands of timesteps (A_bar = exp(Δ A), B_bar = Δ B), transient activation growth triggers runaway exponential state norms and sudden irreversible loss spikes at 7B+ / multi-trillion-token scale."
sources:
  - title: "Falcon Mamba: The First Competitive Attention-free 7B Language Model"
    url: "https://arxiv.org/abs/2410.05355"
    kind: paper
---

## Mechanism

In a selective state-space model (Mamba / Mamba-2), each token dynamically predicts the state-space input matrix `B(x)`, output matrix `C(x)`, and discretization step `Δ(x)` via a linear projection `x_proj`. Those three tensors interact **multiplicatively** inside the recurrence:

`A_bar = exp(softplus(Δ) * A)`,  `B_bar = softplus(Δ) * B`,  `h_t = A_bar * h_{t-1} + B_bar * u_t`,  `y_t = C * h_t`

During long multi-trillion-token pre-training, any upward norm drift in `B`, `C`, or `Δ` amplifies **super-linearly** across sequence positions — exact analogue to how `Q` and `K` norm drift causes softmax entropy collapse / logit explosion in Transformers (`qk-norm`).

**SSM Internal RMSNorm** (introduced in **Falcon-Mamba-7B**) places lightweight `RMSNorm` layers **directly after the `B`, `C`, and `Δ` projections** *before* discretization (`softplus(Δ)` and selective scan), bounding the variance of all three dynamic control tensors independently of residual stream scale. Crucially, the authors found that normalizing **`B, C, Δ`** directly outperformed placing a single RMSNorm only before `out_proj`.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute variance strictly in FP32 to avoid BF16 underflow/overflow
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)

class StabilizedSSMProjections(nn.Module):
    """Falcon-Mamba-style internal RMSNorm after dynamic B, C, and dt (Delta) projections."""
    def __init__(self, d_inner: int, dt_rank: int, d_state: int, eps: float = 1e-5):
        super().__init__()
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_norm = RMSNorm(dt_rank, eps=eps)
        self.b_norm = RMSNorm(d_state, eps=eps)
        self.c_norm = RMSNorm(d_state, eps=eps)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)

    def forward(self, x_conv: torch.Tensor):
        # x_conv: [B, L, d_inner]
        proj = self.x_proj(x_conv)
        dt_raw, B_raw, C_raw = torch.split(proj, [self.dt_norm.weight.numel(),
                                                  self.b_norm.weight.numel(),
                                                  self.c_norm.weight.numel()], dim=-1)
        # Bound all three multiplicative scan inputs before softplus / selective scan
        dt = F.softplus(self.dt_proj(self.dt_norm(dt_raw)))
        B = self.b_norm(B_raw)
        C = self.c_norm(C_raw)
        return dt, B, C
```

## Hyperparameter Knobs & Safe Defaults

- **Norm placement:** Apply RMSNorm to **all three** (`dt_raw`, `B_raw`, `C_raw`) — do *not* only normalize `out_proj` or skip `Δ`.
- **Precision & eps:** Compute `RMSNorm` variance in **FP32** with `eps = 1e-5` (or `1e-6`). Keep the learnable scale parameter `weight` initialized to `1.0` with **zero weight decay** (or monitor carefully if using zero-centered RMSNorm).
- **Fused kernel integration:** Because `dt_raw`, `B_raw`, and `C_raw` are small (`dt_rank` and `d_state` are typically `16–128`), fuse all three RMSNorm ops into the preceding `conv1d`/`x_proj` or preceding selective-scan Triton kernel to minimize memory-bound kernel launches.
- **Learning rate headroom:** Once `B, C, Δ` are normalized, peak LR can be raised substantially closer to Transformer baselines without tripping mid-run spike rollbacks.

## 100-Step Smoke Test

- Log per-layer `rms(B)`, `rms(C)`, and `rms(dt_raw)` histograms every 10 steps for steps 1–100: all three must remain tightly bounded near `~1.0` (scaled by learnable `weight`) instead of drifting upward with step count.
- Verify no gradient norm spike (`grad_norm < 2–3×` rolling median) occurs at a slightly elevated LR where an unnormalized control run spikes or drifts.
- Benchmark step time delta: unfused PyTorch norms add small overhead (~1–5%); fused Triton/CUDA norms should add negligible wall-clock cost.

## Tradeoffs, Failure Modes & Scale Behavior

- **Small-scale illusion (`< 500M`):** Short runs rarely exhibit the extreme `B/C/Δ` norm drift seen over `1T–6T` tokens, so internal RMSNorm may look neutral on `< 500M` speedruns while being **critical** for 7B+ pure SSM stability.
- **Throughput overhead if unfused:** Three extra small `RMSNorm` ops per layer add measurable kernel-launch overhead during decode and training unless fused into `selective_scan` / Mamba-2 `ssd` kernels.
- **Do not apply *after* `softplus`:** Normalizing `Δ` *after* `softplus` destroys the non-negativity constraint (`Δ > 0`) required for stable decay `exp(Δ A)` with `A < 0`; always normalize `dt_raw` *before* `dt_proj` and `softplus`.
