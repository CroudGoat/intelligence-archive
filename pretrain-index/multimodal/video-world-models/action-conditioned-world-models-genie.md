---
id: action-conditioned-world-models-genie
name: Action-Conditioned World Model Pre-training & Unsupervised Latent Action Models (Genie / Cosmos)
category: video-world-models
modalities:
  - world-models
  - video
  - robotics-action
era: 2024
summary: "Pre-trains interactive frame-by-frame world simulators from massive action-free internet video by co-training a bottlenecked Latent Action Model (LAM) that infers discrete/continuous inter-frame actions unsupervised (Genie), then adapts cleanly to explicit keyboard/robot control (Cosmos-Predict)."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - Genie Latent Actions
  - Latent Action Model (LAM)
  - Cosmos World Foundation Model
  - Interactive World Pre-training
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - causal-3d-spatiotemporal-vae
    - diffusion-forcing-and-causal-world-rollout
    - jepa-latent-predictive-pretraining
    - cross-embodiment-robotics-pretraining
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Genie: Generative Interactive Environments (Bruce et al., Google DeepMind, ICML 2024 Best Paper)"
    date: "2024-02"
    scale:
      params_total: "11B spatiotemporal dynamics model (200K hours unlabeled internet gameplay video)"
      precision: "bf16"
    outcome: positive
    metric: "controllable_world_simulation"
    delta: "Learned consistent, controllable interactive 2D environments purely from raw unlabeled video (zero ground-truth action labels!) via a VQ-bottlenecked Latent Action Model (|A|=8 discrete actions)"
    notes: "Critical architectural rule: the Latent Action Model must have a TINY information bottleneck (e.g. 8 discrete VQ codes or low-dim vector); if the bottleneck is too wide, LAM leaks raw pixel copies of frame t+1 instead of semantic actions!"
    source_url: "https://arxiv.org/abs/2402.15391"
    locator: "Section 2-4, Figure 2-5"
  - source_label: "Cosmos World Foundation Model Platform (NVIDIA)"
    date: "2025-01"
    scale:
      params_total: "4B-14B autoregressive & diffusion world models (20M hours curated physical video)"
      precision: "bf16/fp8"
    outcome: positive
    metric: "physical_ai_and_action_transfer"
    delta: "Pre-trained general physical-AI video world models on 20M hours of real-world driving, robotics, and human interaction video, then post-trained cleanly into camera- and robot-action-conditioned dynamics predictors"
    notes: "Showed rigorous optical-flow/physics curation + unified 3D causal tokenization unlocked strong zero-shot physical transfer to autonomous driving and manipulation."
    source_url: "https://arxiv.org/abs/2501.03575"
    locator: "Section 3-6, Table 3-6"
  - source_label: "Genie 4D: Semantic-Prior-Guided 4D Dynamic Scene Reconstruction (2026)"
    date: "2026-04"
    scale:
      params_total: "Single consumer GPU (RTX 5090) interactive pipeline"
    outcome: positive
    metric: "tracking_apd_and_feedforward_complexity"
    delta: "Combines visual-inertial Gaussian splatting, frozen DINOv3 semantic priors, a conditional diffusion refiner, and a latent-action head with JEPA-style next-embedding rollout while retaining O(T) time complexity"
    notes: "See long-horizon-memory-world-models."
    source_url: "https://arxiv.org/abs/2604.09877"
    locator: "Abstract, Sections 2-4"
  - source_label: "Genie 4 Official Announcement (Google DeepMind, 2026)"
    date: "2026"
    outcome: positive
    metric: "native_multimodal_world_simulation"
    delta: "Adds native multimodal audio (music, ambient sound, interactive dialogue) and Gemini-backed continuity reasoning to real-time interactive world simulation"
    notes: "Closed-weight blog announcement; training budget and internals are not publicly disclosed."
    source_url: "https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/"
    locator: "Announcement blog"
sources:
  - title: "Genie: Generative Interactive Environments"
    url: "https://arxiv.org/abs/2402.15391"
    kind: paper
  - title: "Cosmos World Foundation Model Platform for Physical AI"
    url: "https://arxiv.org/abs/2501.03575"
    kind: report
  - title: "Genie 4D: Semantic-Prior-Guided 4D Dynamic Scene Reconstruction"
    url: "https://arxiv.org/abs/2604.09877"
    kind: paper
  - title: "Genie 4: A new generation of world simulation — Google DeepMind"
    url: "https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/"
    kind: blog
---

## Mechanism

Action-labeled data (teleoperated robot trajectories or logged game controller inputs) is orders of magnitude scarcer than raw unlabeled video. **Unsupervised Latent Action Pre-training (Genie)** unlocks internet-scale actionless video for interactive world modeling:
1. **Latent Action Model (LAM — training-only):** An inverse-dynamics spatiotemporal Transformer takes `(frame_1..frame_t, frame_{t+1})` and compresses the transition into a **tiny quantized latent action `a_t`** (e.g., `|A| = 8` VQ codes or a small continuous bottleneck) trained purely by reconstructing `frame_{t+1}` from `(frame_1..frame_t, a_t)`.
2. **Dynamics World Model (`p(z_{t+1} | z_{<=t}, a_{<=t})`):** A large causal Transformer (MaskGIT discrete in Genie 1, or `diffusion-forcing-and-causal-world-rollout` continuous in Genie 2/3 & Cosmos-Predict) predicts the next frame conditioned on the inferred latent actions `a_t` (injected via additive embedding or `adaLN` conditioning).
3. **Zero-Shot / Few-Shot Action Alignment:** Because the bottlenecked `a_t` already captures semantically consistent motion primitives (move left, jump, pan camera, grasp), aligning `a_t` to real keyboard inputs or 7-DoF robot deltas takes only a tiny labeled calibration set!

## Minimal Clean-Room Pseudocode

```python
# Conceptual Genie training loop (LAM infers bottlenecked a_t ONLY during training; discarded at inference!)
def latent_action_world_step(lam_encoder, dynamics_model, vae_frames):
    # vae_frames: [B, T, ...]
    # 1. Inverse dynamics LAM sees frame t AND frame t+1 -> strict small bottleneck a_t
    a_t, vq_loss = lam_encoder(vae_frames)              # a_t: [B, T-1, d_action] (stop-grad or joint)
    # 2. Causal world model predicts frame t+1 from frames <= t and inferred action a_t
    pred_loss = dynamics_model.compute_loss(vae_frames, actions=a_t)
    return pred_loss + vq_loss
```

## Hyperparameter Knobs & Safe Defaults

- **Action bottleneck size (THE make-or-break knob!):** Keep the LAM codebook small (`K = 8–32` discrete actions for games/navigation, or `d_a = 4–16` continuous dims for robotics). If `K = 4096`, the LAM cheats by encoding a compressed JPEG of `frame_{t+1}` instead of an interpretable action—making the dynamics model uncontrollable at test time!
- **Action dropout (`p = 0.1–0.2`):** Randomly drop action conditioning during training (`classifier-free-guidance-and-conditioning-dropout`) so the world model supports **action CFG** (sharpening control responsiveness!) and passive video continuation.

## 100-Step Smoke Test

- **Controllability Counterfactual Test (`ΔPSNR`):** Take a fixed starting frame `z_0` and roll out `5` steps under *different* candidate actions `a_1` vs `a_2`: a genuinely controllable world model must produce visibly distinct, physically coherent trajectories (`high ΔPSNR` across actions) while repeating the *same* action across seeds produces consistent motion direction!

## Tradeoffs, Failure Modes & Scale Behavior

- In open-world real video with uncontrolled background motion (cars driving past while the camera moves), unsupervised LAM can conflate **ego-camera motion** with **world-agent motion**—solved in 2025–2026 pipelines by conditioning separately on estimated 6-DoF camera poses (from visual SLAM/DUSt3R) plus residual latent actions!
