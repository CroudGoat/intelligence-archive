---
id: camera-pose-and-spatial-memory-world-models
name: "Camera-Pose Plücker Conditioning & Long-Horizon Spatial Memory (CameraCtrl / WorldMem / Matrix-Game 2.0)"
category: video-world-models
modalities:
  - video
  - world-models
era: 2024
summary: "Equips video generators and interactive simulators with precise 3D camera viewpoint control via pixel-aligned Plücker ray embeddings (CameraCtrl), retrieves pose-indexed past frames from an explicit memory bank with state-aware attention to preserve 3D scene consistency on long revisits (WorldMem), and combines keyboard/mouse action injection with causal few-step distillation for real-time 25 FPS streaming environments (Matrix-Game 2.0)."
optimizes:
  - downstream-inference
  - stability
evidence_tier: T2_single_ablation
aliases:
  - CameraCtrl
  - CameraCtrl II
  - WorldMem
  - Matrix-Game 2.0
  - GameNGen
  - Plücker Ray Conditioning
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
edges:
  requires:
    - causal-3d-spatiotemporal-vae
    - dit-and-mmdit-adaln-zero
  synergizes_with:
    - self-forcing-and-causvid-rollout-distillation
    - framepack-context-packing-long-video
    - action-conditioned-world-models-genie
  conflicts_with: []
  evolved_from:
    - action-conditioned-world-models-genie
observations:
  - source_label: "CameraCtrl (He et al., CUHK/HKUST, 2024) & CameraCtrl II (2025)"
    date: "2024-04"
    scale:
      params_total: "Plug-and-play camera encoder added to pretrained T2V models"
      precision: "bf16"
    outcome: positive
    metric: "camera_trajectory_precision"
    delta: "Injecting pixel-aligned Plücker ray coordinates (o×d, d) enabled far more accurate 3D camera pose control than raw flattened extrinsic matrix conditioning, extended to dynamic scenes in CameraCtrl II"
    notes: "Required metric-consistent camera intrinsics/extrinsics across mixed datasets."
    source_url: "https://arxiv.org/abs/2404.02101"
    locator: "Section 2-4"
  - source_label: "WorldMem (Xiao et al., 2025)"
    date: "2025-04"
    scale:
      params_total: "Memory-augmented video world simulator"
      precision: "bf16"
    outcome: positive
    metric: "3d_scene_revisit_consistency"
    delta: "Retrieved pose-indexed past frames from an explicit memory bank using state-aware attention (relative pose + timestamp), preserving consistent 3D geometry and objects when revisiting previously seen viewpoints"
    notes: "Solved the sliding-window amnesia problem where turned-away rooms completely regenerate on return."
    source_url: "https://arxiv.org/abs/2504.12369"
    locator: "Section 2-4"
  - source_label: "Matrix-Game 2.0 (He et al., Skywork AI, 2025)"
    date: "2025-08"
    scale:
      params_total: "Interactive streaming causal world model (~25 FPS)"
      precision: "bf16"
    outcome: positive
    metric: "real_time_interactive_streaming_fps"
    delta: "Combined continuous mouse/keyboard action injection with causal few-step rollout distillation to deliver open-source real-time ~25 FPS interactive world simulation"
    notes: "Built directly on the GameNGen + Self-Forcing/CausVid real-time neural simulator paradigm."
    source_url: "https://arxiv.org/abs/2508.13009"
    locator: "Section 2-4"
  - source_label: "ReWorld: An Interactive World Model with Long-Horizon Memory (Chen et al., 2026)"
    date: "2026-08"
    scale:
      params_total: "Streaming 704x1280 world model (4-step LoRA DMD)"
    outcome: positive
    metric: "rotation_error_and_revisit_consistency"
    delta: "Mixed per-head local/global attention with random head routing and a fixed 12-chunk KV cache backed by a pose-indexed landmark bank achieves 11.95 deg rotation error and intact starting-view regeneration on 64 s (384-latent) out-and-back rollouts"
    notes: "See long-horizon-memory-world-models for full mechanism and retrieval pseudocode."
    source_url: "https://arxiv.org/abs/2608.23565"
    locator: "Abstract, Sections 2-5"
  - source_label: "SolarWM: Open Data and Scalable Training (Huang et al., 2026)"
    date: "2026-09"
    scale:
      params_total: "Four 5B-33B models (Wan2.2, LTX-2.5, MiniMax-H3)"
      tokens: "1.43M canonical clips across 10 datasets"
    outcome: positive
    metric: "long_horizon_rollout_from_5s_clips"
    delta: "Standardizes metric camera geometry, captions, and provenance across 1.43M clips with a 3-stage recipe (bidirectional adaptation -> teacher-forced AR init -> DMD) enabling minute-to-hour real-time rollouts from 5 s training sequences"
    notes: "Open data, recipes, weights, and pipeline."
    source_url: "https://arxiv.org/abs/2609.02886"
    locator: "Abstract, Sections 2-5"
assumptions:
  relies_on:
    - "Metric-consistent camera intrinsics K and extrinsics [R|t] across training datasets (scale ambiguity confounds translation vs. zoom)"
    - "Explicit timestamp embeddings alongside 3D pose when retrieving frames from dynamic memory banks"
  why_it_stalled: "Mixed real-world video datasets estimated by monocular SLAM/SfM suffer inconsistent global scale factors, breaking dolly-vs-zoom disentanglement; memory banks also hallucinate stale object states if dynamic actors moved while out of view without timestamp-aware gating."
sources:
  - title: "CameraCtrl: Enabling Camera Control for Text-to-Video Generation"
    url: "https://arxiv.org/abs/2404.02101"
    kind: paper
  - title: "CameraCtrl II: Dynamic Scene Exploration via Camera-controlled Video Diffusion Models"
    url: "https://arxiv.org/abs/2503.10592"
    kind: paper
  - title: "WorldMem: Long-term Consistent World Simulation with Memory"
    url: "https://arxiv.org/abs/2504.12369"
    kind: paper
  - title: "Matrix-Game 2.0: An Open-Source, Real-Time, and Streaming Interactive World Model"
    url: "https://arxiv.org/abs/2508.13009"
    kind: paper
  - title: "Diffusion Models Are Real-Time Game Engines (GameNGen)"
    url: "https://arxiv.org/abs/2408.14837"
    kind: paper
  - title: "ReWorld: An Interactive World Model with Long-Horizon Memory"
    url: "https://arxiv.org/abs/2608.23565"
    kind: paper
  - title: "SolarWM: Open Data and Scalable Training for Long-Horizon Video World Models"
    url: "https://arxiv.org/abs/2609.02886"
    kind: paper
---

## Problem & Motivation

Generic text-to-video models lack two essentials for interactive 3D world simulation:
1. **Metric Viewpoint Control:** Flattening a `4 × 4` camera matrix `[R|t]` into a 1D text/timestep vector forces the model to *guess* how camera focal length and rotation map to pixel motion per coordinate `(u, v)`.
2. **Spatial Permanence Beyond the KV Window:** In a sliding-window simulator, turn the camera 180° away and turn back 10 seconds later—the room, furniture, and walls completely morph into a brand-new hallucination!

Three tightly linked primitives solve this stack: **Plücker ray embeddings** (`CameraCtrl`) for pixel-exact camera control, **pose-indexed spatial memory retrieval** (`WorldMem`) for long-horizon 3D persistence, and **action-injected causal distillation** (`GameNGen` → `Matrix-Game 2.0`) for real-time 25 FPS playability.

## Mechanism & Clean-Room Architecture

1. **Pixel-Aligned Plücker Ray Conditioning (`CameraCtrl`):** For every pixel `(u, v)` in frame `t` with intrinsics `K`, rotation `R_t`, and camera center `o_t = -R_t^T t_t`, compute the normalized world ray direction `d(u, v) = norm(R_t K^{-1} [u, v, 1]^T)` and ray moment `m(u, v) = o_t × d(u, v)`. Concatenate `(m, d)` into a **6-channel dense map `[B, T, 6, H, W]`** normalized relative to frame `0`'s origin (`[R_0 | t_0] = [I | 0]`), encode with a lightweight Conv/ResNet, and add to video DiT patch/attention activations.
2. **Pose-Indexed Explicit Spatial Memory (`WorldMem`):** Maintain an external ring/database of `(frame_latent_i, camera_pose_i, timestamp_i)` tuples. Before synthesizing target frame `t` at pose `P_t`, score historical frames by **3D field-of-view overlap / frustum proximity** (plus recency), retrieve top-`K` relevant memory frames, and condition the generator via **state-aware cross-attention** carrying relative Plücker pose + `Δt = t - timestamp_i`.
3. **Interactive Streaming Actions (`Matrix-Game 2.0`):** Inject discrete/continuous keyboard+mouse control deltas per frame alongside Plücker/camera cues, then apply causal few-step rollout distillation (`self-forcing-and-causvid-rollout-distillation`) to sustain ~25 FPS real-time interaction.

```python
import torch
import torch.nn.functional as F

def compute_plucker_rays(K: torch.Tensor, c2w: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Pixel-aligned Plücker coordinates (o × d, d) for camera-controlled video DiTs.
    K:   [B, T, 3, 3] intrinsics (scaled to feature map H, W!)
    c2w: [B, T, 4, 4] camera-to-world matrices (relative to frame 0!)
    Returns: [B, T, 6, H, W]
    """
    B, T = K.shape[:2]
    device, dtype = K.device, torch.float32
    y, x = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype) + 0.5,
        torch.arange(W, device=device, dtype=dtype) + 0.5,
        indexing="ij",
    )
    pix = torch.stack([x, y, torch.ones_like(x)], dim=-1).view(1, 1, H * W, 3)  # [1, 1, HW, 3]
    K_inv = torch.linalg.inv(K.float())                                          # [B, T, 3, 3]
    dirs_cam = torch.einsum("btij,btkj->btki", K_inv, pix)                       # [B, T, HW, 3]

    R = c2w[..., :3, :3].float()
    o = c2w[..., :3, 3].float()                                                  # [B, T, 3]
    d = F.normalize(torch.einsum("btij,btkj->btki", R, dirs_cam), dim=-1)        # [B, T, HW, 3]
    m = torch.cross(o.unsqueeze(2).expand_as(d), d, dim=-1)                      # o × d
    plucker = torch.cat([m, d], dim=-1).transpose(-1, -2).view(B, T, 6, H, W)
    return plucker.to(c2w.dtype)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Always Canonicalize Extrinsics Relative to Frame 0:** Feeding raw arbitrary global world coordinates breaks translation invariance and causes the model to memorize dataset-specific origin offsets. Transform every clip so `c2w[:, 0] == I_4`.
- **Intrinsics / Scale Ambiguity:** Mixing SfM/SLAM clips with inconsistent global translation scales teaches blurry motion where a "forward dolly" confuses camera translation with focal-length zoom (`FOV`). Normalize translation magnitude cleanly or include synthetic/Unreal renders with exact metric depth/intrinsics in the mix.
- **Scale `K` When Computing Rays at Latent Resolution:** If you compute Plücker rays directly at VAE latent resolution `(H/8, W/8)`, you **must** divide `fx, cx` by `8` and `fy, cy` by `8`—forgetting this silently shoots rays through the wrong cone angle!
- **Dynamic Scenes Need Timestamp Encoding in Memory:** Without `Δt = t - timestamp_i` inside `WorldMem`-style state-aware attention, retrieving a 60-second-old frame forces moving NPCs/doors/clouds to snap backward in time when the camera pans back.

## Knobs & Hyperparameters

| Knob | Safe Default | Notes |
| --- | --- | --- |
| `pose_frame` | Relative to frame 0 (`I_4`) | Essential for translational/rotational generalization. |
| `plucker_precision` | `float32` for `K^{-1}` & cross product | Avoids NaN/singular inversion under fp16/bf16. |
| `memory_top_k` (`WorldMem`) | Small FOV-overlapping subset | Limits cross-attention cost while keeping revisited rooms consistent. |
| `memory_timestamp_emb` | Relative `Δt` encoding | Lets attention distinguish static walls from stale dynamic actors. |
| `action_dropout` | Optional CFG drop on pose/action | Allows adjusting camera-adherence strength at inference. |

## 100-Step Smoke Test

1. **Identity-Pose Unit Check:** Pass `c2w = I_4` for all frames and assert ray origin `o == 0`, moment `m == 0`, and center pixel ray direction `d == [0, 0, 1]` (holds when principal point `(cx, cy) = (W/2, H/2)`).
2. **FOV / Intrinsics Check:** Verify corner rays point symmetrically left/right and up/down according to `atan(W / (2 fx))`.
3. **Memory Retrieval Sanity (`WorldMem`):** Simulate a 360° camera rotation (pan out, pan back); confirm top-`K` retrieval returns frame `0` when the frustum re-overlaps.

## When NOT to Use

- **When generating pure abstract text-to-video without camera/user control:** Plücker maps require annotated or SfM-estimated camera poses for every training clip.
- **When you need strictly non-visual symbolic/latent state planning:** For fast robotics model-predictive control without rendering pixels, use `v-jepa-2-latent-video-world-models`.
