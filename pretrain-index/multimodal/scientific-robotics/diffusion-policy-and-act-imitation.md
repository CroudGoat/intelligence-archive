---
id: diffusion-policy-and-act-imitation
name: "Action Chunking with Transformers & Visuomotor Diffusion Policy (ACT / Diffusion Policy)"
category: scientific-robotics
modalities:
  - robotics-action
  - vision
era: 2023
summary: "Establishes the foundational imitation-learning primitives underlying modern flow-matching VLAs: ACT predicts k-step future action chunks via a CVAE + Transformer with exponential temporal ensembling to slash compounding error, while Diffusion Policy learns multimodal continuous action-sequence distributions through receding-horizon iterative denoising."
optimizes:
  - sample-efficiency
  - stability
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Diffusion Policy
  - ACT
  - Action Chunking with Transformers
  - Temporal Ensembling
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - vla-action-tokenization-and-chunking
    - real-time-chunking-async-vla-execution
    - cross-embodiment-robotics-pretraining
  conflicts_with: []
  evolved_from:
    - ddpm-and-score-based-diffusion
observations:
  - source_label: "Diffusion Policy (Chi et al., Columbia/Toyota/MIT, RSS 2023)"
    date: "2023-03"
    scale:
      params_total: "CNN U-Net / Transformer denoising action policy (single-task manipulation)"
      precision: "fp32/bf16"
    outcome: positive
    metric: "manipulation_success_rate_multimodal_demos"
    delta: "Modeling receding-horizon action chunks via conditional denoising diffusion substantially outperformed MSE/GMM/IBC behavior cloning baselines on multimodal robotic manipulation tasks"
    notes: "Prevented catastrophic mode-averaging (e.g., colliding between left and right obstacle paths)."
    source_url: "https://arxiv.org/abs/2303.04137"
    locator: "Section 2-4"
  - source_label: "ACT: Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (Zhao et al., Stanford, RSS 2023)"
    date: "2023-04"
    scale:
      params_total: "CVAE + Transformer Encoder-Decoder (bimanual ALOHA tasks)"
      precision: "fp32/bf16"
    outcome: positive
    metric: "fine_grained_bimanual_task_success"
    delta: "Predicting k-step action chunks with a CVAE latent variable and exponential temporal ensembling cut effective horizon and compounding drift dramatically, solving delicate bimanual tasks from ~50 demonstrations"
    notes: "Directly inspired chunked action heads inside large generalist VLAs (π0, Octo, GR00T)."
    source_url: "https://arxiv.org/abs/2304.13705"
    locator: "Section 3-5"
assumptions:
  relies_on:
    - "Min-max or z-score normalization of continuous robot joint/end-effector action dimensions to bounded ranges (e.g., [-1, 1])"
    - "Sufficiently high-frequency demonstration logging so k-step chunks stay smooth and dynamically feasible"
  why_it_stalled: "Single-task ACT and Diffusion Policy learn narrow policies from scratch per task without internet-scale vision-language semantics; overly long chunks also degrade reactivity to dynamic moving objects and introduce jerk discontinuities at chunk handover boundaries."
sources:
  - title: "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion"
    url: "https://arxiv.org/abs/2303.04137"
    kind: paper
  - title: "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT)"
    url: "https://arxiv.org/abs/2304.13705"
    kind: paper
---

## Problem & Motivation

Naive single-step behavior cloning (predicting `a_t = f(o_t)` with MSE/L1 loss) fails on real physical manipulation for two classic reasons:
1. **Compounding Error & Non-Markovian Pauses:** Small execution errors snowball over hundreds of 50 Hz steps into out-of-distribution states, while human teleoperators naturally pause or hesitate—causing single-step reactive policies to freeze forever.
2. **Multimodal Averaging Collapse:** If half the demonstrations route around an obstacle to the **left** (`-y`) and half to the **right** (`+y`), an MSE regressor predicts `y = 0`—driving the gripper straight into the obstacle!

**ACT** and **Diffusion Policy** solved both simultaneously and established the action-head blueprint later scaled inside billion-parameter VLAs (`vla-action-tokenization-and-chunking`).

## Mechanism & Clean-Room Architecture

- **ACT (CVAE + Transformer Chunking + Temporal Ensembling):** Condition a Transformer encoder on visual features, proprioception, and a learned style latent `z ~ q_φ(z | a_{t:t+k}, s_t)` (regularized with KL toward `N(0, I)`; fixed to `z = 0` at inference!). A decoder emits an entire **`k`-step future action chunk** `â_{t:t+k}` trained with L1 loss + `β · KL`. At inference, optionally run the policy every step and blend overlapping predictions via **exponential weighting** `w_i = exp(-m · i)`.
- **Diffusion Policy (Receding-Horizon Action Denoising):** Condition a 1D temporal CNN U-Net or Transformer denoiser on the last `T_o` observation frames (`o_{t-T_o+1:t}`) and denoise a `T_p`-step noisy action sequence `a_t^{(k)} ∈ R^{T_p × D_a}`. At execution, run only the first `T_a < T_p` actions (**receding horizon**) before replanning—preserving multimodal distribution sharpness (never averaging left & right paths!).

```python
import torch
import torch.nn.functional as F

def diffusion_policy_loss(denoiser, obs_cond: torch.Tensor, actions_norm: torch.Tensor,
                          alpha_bar: torch.Tensor):
    """Receding-horizon DDPM noise-prediction loss over normalized action chunks.
    actions_norm: [B, T_p, D_a] scaled to [-1, 1]
    alpha_bar:    [num_steps] cumulative noise schedule
    """
    B = actions_norm.shape[0]
    t = torch.randint(0, alpha_bar.shape[0], (B,), device=actions_norm.device)
    ab = alpha_bar[t].view(B, 1, 1)
    eps = torch.randn_like(actions_norm)
    noisy_a = ab.sqrt() * actions_norm + (1.0 - ab).sqrt() * eps
    eps_pred = denoiser(noisy_a, t, obs_cond)
    return F.mse_loss(eps_pred.float(), eps.float())

def temporal_ensemble_action(pred_history: torch.Tensor, m: float = 0.01) -> torch.Tensor:
    """ACT exponential temporal ensembling over overlapping predictions for current step t.
    pred_history: [K_avail, D_a] oldest -> newest prediction targeting step t
    """
    k = pred_history.shape[0]
    weights = torch.exp(-m * torch.arange(k, device=pred_history.device, dtype=torch.float32))
    weights = weights / weights.sum()
    return (weights.unsqueeze(-1) * pred_history.float()).sum(dim=0)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Temporal Ensembling Can Average Bimodal Trajectories!** Using ACT's exponential ensembling on a **multimodal** Diffusion Policy re-introduces the exact mode-averaging bug diffusion was meant to solve (averaging left-grasp chunk `t-1` with right-grasp chunk `t`!). Only use exponential ensembling when chunks stay locally unimodal; otherwise execute `T_a` open-loop steps or use `real-time-chunking-async-vla-execution`.
- **Action Normalization Is Non-Negotiable:** Mixing meter-scale end-effector positions (`±0.5`) with radian joint angles (`±3.14`) and binary gripper commands (`0/1`) inside one unnormalized diffusion MSE loss causes the gripper and fine wrist motions to get drowned out. Normalize every action dimension independently to `[-1, 1]` (or clip extreme outliers by 1st/99th percentiles).
- **Chunk Horizon vs. Reactivity:** Too large a `T_a` makes the arm blind to slipping objects or moving targets; too small (`T_a = 1`) wastes diffusion compute and re-introduces teleop-pause hesitation.
- **Chunk-Boundary Jerk:** Hard-switching from chunk `k`'s final step to chunk `k+1`'s first step under model latency produces sharp motor acceleration spikes—solved cleanly in modern async VLAs by `real-time-chunking-async-vla-execution`.

## Knobs & Hyperparameters

| Knob | Safe Default | Notes |
| --- | --- | --- |
| `prediction_horizon` (`T_p` / `k`) | `16` (DiffPol) / `50–100` (ACT @ 50 Hz) | Longer chunks slash effective horizon; shorter boosts reactivity. |
| `exec_horizon` (`T_a`) | `4 – 8` (DiffPol) | Balance replanning smoothness vs. closed-loop responsiveness. |
| `obs_horizon` (`T_o`) | `2` recent frames | Lets the denoiser infer velocity & object motion direction. |
| `kl_weight` (`β`, ACT) | `~10` (small task-dependent tune) | Too large collapses `z` and blurs multimodal demos; too small hurts inference `z=0`. |
| `temporal_ensemble_m` | `0.01` (ACT only) | Avoid across multimodal diffusion modes. |
| `ema_weights` (DiffPol) | `0.995`–`0.9999` EMA | Smooths action jitter significantly during physical robot eval. |

## 100-Step Smoke Test

1. **Action Bounds Audit:** Assert `actions_norm.min() >= -1.05` and `actions_norm.max() <= 1.05` across all dimensions (confirming gripper and rotation axes share balanced variance).
2. **Bimodal Toy Test:** Train briefly on a synthetic 2D `[+1, -1]` fork trajectory; confirm Diffusion Policy samples *either* `+1` *or* `-1` cleanly rather than outputting `0`.
3. **Closed-Loop Latency Check:** Measure single-chunk inference latency against real robot control period (`1 / control_hz`); ensure chunk duration `T_a / control_hz` comfortably exceeds inference time.

## When NOT to Use

- **When building a zero-shot generalist multi-task robot policy with language instructions:** Standalone small ACT/Diffusion Policy models lack pretrained vision-language grounding—embed the chunked diffusion/flow head inside a pretrained VLM (`vla-action-tokenization-and-chunking`, `world-action-models-joint-video-action`).
- **On highly unstable dynamic tasks requiring >100 Hz torque-level reflex control:** Diffusion denoising chunks are too slow for millisecond-level balancing; use RL/MPC low-level controllers with learned chunked targets.
