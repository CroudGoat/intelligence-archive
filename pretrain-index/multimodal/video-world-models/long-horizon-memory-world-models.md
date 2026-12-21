---
id: long-horizon-memory-world-models
name: "Long-Horizon Memory & Open Scalable Interactive World Models (ReWorld, SolarWM, Genie 4 & Genie 4D)"
category: video-world-models
modalities:
  - video
  - world-models
  - multimodal
era: 2026
summary: "Resolves the tension between short-horizon action control and unbounded spatial memory via mixed per-head local/global attention with random head routing and a fixed 12-chunk KV cache backed by a pose-indexed landmark bank (ReWorld), standardizes open 1.43M-clip 5B-33B training across video backbones (SolarWM), and advances native audiovisual and 4D world simulation (Genie 4, Genie 4D)."
optimizes:
  - stability
  - downstream-inference
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - ReWorld
  - SolarWM
  - Genie 4
  - Genie 4D
  - Pose-Indexed Landmark Bank
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
  - oom-activation-memory
  - val-downstream-mismatch
edges:
  requires:
    - causal-3d-spatiotemporal-vae
    - camera-pose-and-spatial-memory-world-models
  synergizes_with:
    - self-forcing-and-causvid-rollout-distillation
    - diffusion-forcing-and-causal-world-rollout
    - framepack-context-packing-long-video
  conflicts_with: []
  evolved_from:
    - camera-pose-and-spatial-memory-world-models
    - action-conditioned-world-models-genie
observations:
  - source_label: "ReWorld: An Interactive World Model with Long-Horizon Memory (Chen et al., 2026)"
    date: "2026-08"
    scale:
      params_total: "Streaming 704x1280 video world model (4-step LoRA DMD)"
      precision: "bf16"
    outcome: positive
    metric: "rotation_error_and_revisit_consistency"
    delta: "Best of 6 recent interactive world models: 11.95 deg rotation error and intact starting-view regeneration on 64 s (384-latent) out-and-back rollouts using a fixed 12-chunk KV cache backed by a pose-indexed landmark bank"
    notes: "Metric-scale-aligned data engine aligns 8 sources (Unreal, game roaming, real footage) on one physical action scale with palindrome revisit trajectories."
    source_url: "https://arxiv.org/abs/2608.23565"
    locator: "Abstract, Sections 2-5"
  - source_label: "SolarWM: Open Data and Scalable Training (Huang et al., 2026)"
    date: "2026-09"
    scale:
      params_total: "Four 5B-33B models (Wan2.2, LTX-2.5, MiniMax-H3)"
      tokens: "1.43M canonical clips across 10 datasets"
    outcome: positive
    metric: "rollout_horizon_from_short_training"
    delta: "3-stage recipe (bidirectional adaptation -> teacher-forced AR init -> DMD) enables minute-to-hour real-time interactive rollouts after training on only 5 s sequences"
    notes: "Fully open data engine, unified metric-camera/caption/provenance contract, recipes, and weights."
    source_url: "https://arxiv.org/abs/2609.02886"
    locator: "Abstract, Sections 2-5"
  - source_label: "Genie 4D: Semantic-Prior-Guided 4D Dynamic Scene Reconstruction (2026)"
    date: "2026-04"
    scale:
      params_total: "Single consumer GPU (RTX 5090) interactive pipeline"
    outcome: positive
    metric: "tracking_apd_and_feedforward_complexity"
    delta: "Couples real-time visual-inertial Gaussian splatting with a frozen DINOv3-regularized feed-forward 4D backbone, diffusion refiner, and latent-action head while retaining O(T) time complexity on Point Odyssey and TUM-Dynamics"
    notes: "Turns hand-held phone capture into an action-controllable 4D world model."
    source_url: "https://arxiv.org/abs/2604.09877"
    locator: "Abstract, Sections 2-4"
  - source_label: "Genie 4 Official Announcement (Google DeepMind, 2026)"
    date: "2026"
    outcome: positive
    metric: "native_multimodal_world_simulation"
    delta: "Extends real-time interactive world simulation to native multimodal audio (music, ambient sounds, interactive dialogue) grounded with Gemini Omni and Gemini reasoning"
    notes: "Closed-weight announcement; exact parameter count, training budget, and architecture details are not publicly disclosed."
    source_url: "https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/"
    locator: "Announcement blog"
assumptions:
  relies_on:
    - "Metric-scale-aligned camera trajectories across heterogeneous data sources so identical actions produce consistent physical displacement"
    - "Palindrome out-and-back trajectories (ReWorld) to supply explicit revisit supervision during memory training"
  why_it_stalled: "Sliding-window interactive world models evict past scene evidence beyond the local window while full-KV attention runs out of memory on minute-scale rollouts."
sources:
  - title: "ReWorld: An Interactive World Model with Long-Horizon Memory"
    url: "https://arxiv.org/abs/2608.23565"
    kind: paper
  - title: "SolarWM: Open Data and Scalable Training for Long-Horizon Video World Models"
    url: "https://arxiv.org/abs/2609.02886"
    kind: paper
  - title: "Genie 4D: Semantic-Prior-Guided 4D Dynamic Scene Reconstruction"
    url: "https://arxiv.org/abs/2604.09877"
    kind: paper
  - title: "Genie 4: A new generation of world simulation — Google DeepMind"
    url: "https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/"
    kind: blog
---

## Mechanism

Interactive world models face a structural tension: **responsive control** depends on recent frames, while **long-horizon spatial permanence** demands revisiting evidence seen dozens of seconds or minutes earlier. 2026 architectures separate these concerns cleanly:

1. **Mixed per-head windows + random head routing (`ReWorld`):** Confine most attention heads to a short local window while a small subset of global heads attends over full history. Randomly routing which heads act globally during training prevents control and memory from rigidly binding to fixed heads, and random chunk dropping makes sparse retrieved histories in-distribution.
2. **Bounded KV cache + pose-indexed landmark bank (`ReWorld`):** At inference, hold a fixed memory budget (`12`-chunk KV cache) backed by an external pose-indexed bank of past landmark chunks, retrieving the landmarks closest to the current camera pose and viewing direction. Train with **metric-scale-aligned data** and **palindrome revisit trajectories**, then compress sampling to `4` steps with LoRA DMD (`704×1280` streaming).
3. **Unified open multi-backbone recipe (`SolarWM`):** Normalize `1.43M` canonical clips across `10` datasets into one metric-camera/caption/provenance contract, then apply a `3`-stage pipeline (`bidirectional adaptation → teacher-forced AR init → DMD`) across `5B–33B` backbones (`Wan2.2`, `LTX-2.5`, `MiniMax-H3`) to produce minute-to-hour rollouts from `5 s` training sequences.
4. **Native audiovisual & 4D extensions:** `Genie 4` adds native multimodal audio (dialogue, ambience, music) and reasoning-backed continuity to real-time interactive simulation, while `Genie 4D` couples visual-inertial Gaussian splatting with frozen DINOv3 semantic priors and a JEPA-style latent-action rollout head.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def retrieve_pose_landmarks(
    query_pos: torch.Tensor,
    query_dir: torch.Tensor,
    bank_pos: torch.Tensor,
    bank_dir: torch.Tensor,
    top_k: int = 4,
    dist_scale: float = 1.0,
) -> torch.Tensor:
    """ReWorld-style fixed-budget pose-indexed landmark retrieval by position + viewing direction."""
    dist = torch.norm(bank_pos.float() - query_pos.float().unsqueeze(0), dim=-1)
    cos_sim = F.cosine_similarity(bank_dir.float(), query_dir.float().unsqueeze(0), dim=-1)
    score = cos_sim - dist / max(dist_scale, 1e-6)
    k = min(top_k, bank_pos.size(0))
    return torch.topk(score, k=k).indices
```

## Hyperparameter Knobs & Safe Defaults

- **Fixed cache budget:** Cap active inference KV memory (`12`-chunk budget in `ReWorld`) so rollout latency and VRAM stay constant regardless of total session duration.
- **Metric scale alignment:** Normalize all heterogeneous camera sources onto a common physical displacement scale before mixing; otherwise the same discrete key press moves different distances across domains.
- **DMD adapter isolation:** Confining distribution-matching distillation (`LoRA DMD`) to a low-rank adapter lets one backbone serve both high-fidelity multi-step mode and `4`-step interactive streaming.

## 100-Step Smoke Test

- **Palindrome revisit test:** Run a synthetic out-and-back camera loop and verify `retrieve_pose_landmarks` recalls initial-view chunks (`cos_sim` peak and low Euclidean distance) when returning to the origin pose.
- **Sparse-history invariance check:** Drop random intermediate history chunks during training forward passes and confirm loss stays finite and smooth without attention-mask NaNs.

## Tradeoffs, Failure Modes & Scale Behavior

- **Static-scene bias of landmark banks:** Pose-indexed retrieval excels at static architecture and room geometry, but dynamic moving objects or multi-agent state changes require timestamp/state gating to avoid replaying stale snapshots.
- **Closed vs. open visibility:** While `ReWorld`, `SolarWM`, and `Genie 4D` disclose pipelines and methods, `Genie 4`'s architectural internals remain closed.
