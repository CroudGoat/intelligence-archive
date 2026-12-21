---
id: v-jepa-2-latent-video-world-models
name: "Action-Free Video JEPA & Latent World Planning (V-JEPA / V-JEPA 2 / V-JEPA 2.1)"
category: video-world-models
modalities:
  - video
  - world-models
  - robotics-action
era: 2024
summary: "Extends joint-embedding predictive pre-training to 1M+ hours of unlabeled video by predicting masked spatiotemporal target latents from an EMA teacher instead of reconstructing unpredictable pixels, then post-trains an action-conditioned latent predictor (V-JEPA 2-AC) for zero-shot robot planning; V-JEPA 2.1 adds dense predictive objectives and deep intermediate-layer supervision."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - V-JEPA
  - V-JEPA 2
  - V-JEPA 2-AC
  - V-JEPA 2.1
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
  - late-stage-plateau
edges:
  requires:
    - jepa-latent-predictive-pretraining
  synergizes_with:
    - action-conditioned-world-models-genie
    - world-action-models-joint-video-action
  conflicts_with: []
  evolved_from:
    - jepa-latent-predictive-pretraining
    - videomae-tube-and-dual-masking
observations:
  - source_label: "V-JEPA (Bardes et al., Meta FAIR, 2024)"
    date: "2024-04"
    scale:
      params_total: "ViT-L / ViT-H video encoders"
      precision: "bf16"
    outcome: positive
    metric: "frozen_video_classification_and_motion"
    delta: "Outperformed pixel-reconstruction VideoMAE baselines on frozen motion/action benchmarks while avoiding wasted capacity on unpredictable pixel noise"
    notes: "Showed multi-block spatiotemporal masking in EMA latent space learns strong motion semantics without text or human labels."
    source_url: "https://arxiv.org/abs/2404.08471"
    locator: "Section 2-4"
  - source_label: "V-JEPA 2 (Assran et al., Meta FAIR, 2025)"
    date: "2025-06"
    scale:
      params_total: "Scaled ViT-g encoder + action-conditioned latent predictor (V-JEPA 2-AC)"
      tokens: "1M+ hours unlabeled internet video"
      precision: "bf16"
    outcome: positive
    metric: "understanding_prediction_and_robot_planning"
    delta: "Pre-trained on 1M+ hours of unlabeled video and post-trained an action-conditioned predictor (V-JEPA 2-AC) that enabled zero-shot robotic manipulation planning in latent space"
    notes: "Validated internet-scale action-free video JEPA pre-training as a general physics/world-model foundation."
    source_url: "https://arxiv.org/abs/2506.09985"
    locator: "Section 2-5"
  - source_label: "V-JEPA 2.1 (Meta FAIR, 2026)"
    date: "2026-03"
    scale:
      params_total: "Video JEPA encoders with dense & deep supervision"
      precision: "bf16"
    outcome: positive
    metric: "dense_correspondence_and_spatial_features"
    delta: "Added dense predictive objectives and deep intermediate-layer supervision, closing the gap where action-free latent features previously lagged pixel-level/dense correspondence tasks"
    notes: "Addressed the key weakness of pure final-layer abstract latent prediction."
    source_url: "https://arxiv.org/abs/2603.14482"
    locator: "Section 2-4"
assumptions:
  relies_on:
    - "Stop-gradient asymmetry and slow EMA teacher weight updates to prevent trivial constant-representation collapse"
    - "Large multi-block spatiotemporal masks covering coherent spatial/temporal regions rather than scattered single tubelets"
  why_it_stalled: "Pure final-layer latent prediction discards fine spatial/pixel-level correspondence needed for dense tracking, depth, and optical flow—directly motivating V-JEPA 2.1's dense predictive loss and multi-layer deep supervision."
sources:
  - title: "Revisiting Feature Prediction for Learning Visual Representations from Video (V-JEPA)"
    url: "https://arxiv.org/abs/2404.08471"
    kind: paper
  - title: "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"
    url: "https://arxiv.org/abs/2506.09985"
    kind: paper
  - title: "V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning"
    url: "https://arxiv.org/abs/2603.14482"
    kind: paper
---

## Problem & Motivation

Pixel-reconstruction video SSL (`videomae-tube-and-dual-masking`) and video diffusion models burn the vast majority of their gradient budget memorizing **stochastic, high-frequency pixel noise** (swaying leaves, water ripples, compression artifacts, exact camera sensor grain). Yet physical understanding and robotic planning only require predicting **abstract, task-relevant dynamics** (object permanence, collisions, gravity, affordances).

**V-JEPA / V-JEPA 2** extends latent Joint-Embedding Predictive Architecture (`jepa-latent-predictive-pretraining` — which covers the foundational image I-JEPA recipe) to 1M+ hours of unlabeled web video:
- Encode context video tubelets with a student **context encoder**.
- Encode target masked video tubelets with an **EMA teacher** (stop-gradient).
- Train a lightweight **predictor** to forecast the teacher's latent embeddings of masked spatiotemporal blocks using L1 loss in latent space.
- For **V-JEPA 2-AC**, freeze the pretrained visual encoder and post-train a small **action-conditioned latent predictor** on limited robot interaction trajectories, unlocking zero-shot model-predictive control (MPC) planning in latent space without pixel rendering!

## Mechanism & Clean-Room Architecture

1. **3D Patchification (Tubelets):** Partition video `V ∈ R^{T × H × W × 3}` into 3D tubelets (e.g., `2 × 16 × 16`) with 3D-RoPE positional encoding.
2. **Multi-Block Spatiotemporal Masking:** Sample large contiguous short-range and long-range 3D blocks across the whole clip (~90% masked targets, extended across all frames as tubes so trivial adjacent-frame copying fails).
3. **Asymmetric EMA Teacher + Student Predictor:**
   - **Teacher `f_θ̄`:** Processes the *full* unmasked clip under `torch.no_grad()`, producing LayerNorm'd latent targets `y = LN(f_θ̄(V))`. (In V-JEPA 2.1, extract targets from multiple intermediate layers too for deep supervision!)
   - **Student `f_θ`:** Processes *only* visible context tubelets `x_ctx`.
   - **Predictor `g_φ`:** Takes `f_θ(x_ctx)` concatenated with learnable `[MASK]` tokens carrying target 3D positional embeddings and predicts `ŷ_mask` at masked coordinates.
4. **L1 Latent Regression Loss:** Minimize `|| ŷ_mask - sg(y_mask) ||_1` (L1 proved slightly sharper/more robust than L2 in V-JEPA).
5. **Action-Conditioned Post-Training (`V-JEPA 2-AC`):** Autoregressively roll out future latent frames `z_{t+1}` conditioned on `(z_{≤t}, a_t, s_t)` (robot action & proprioceptive state) via teacher-forced + multi-step rollout L1 latent loss.

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def update_ema(teacher, student, momentum: float):
    for p_t, p_s in zip(teacher.parameters(), student.parameters()):
        p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)

def vjepa_step(student, teacher, predictor, video: torch.Tensor,
               ctx_idx: torch.Tensor, tgt_idx: torch.Tensor):
    # video: [B, C, T, H, W]; ctx_idx / tgt_idx: index tensors over 3D tubelets
    with torch.no_grad():
        y_all = teacher(video)                                          # [B, N, D]
        y_all = F.layer_norm(y_all.float(), (y_all.shape[-1],))
        y_tgt = torch.gather(y_all, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, y_all.shape[-1]))

    h_ctx = student(video, keep_idx=ctx_idx)                            # [B, N_ctx, D]
    y_pred = predictor(h_ctx, ctx_idx=ctx_idx, tgt_idx=tgt_idx)         # [B, N_tgt, D]
    return F.l1_loss(y_pred.float(), y_tgt.detach())
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Representation Collapse Without EMA Schedule & Stop-Grad:** If the teacher momentum is too low early in training or `y_tgt` is not LayerNorm'd and detached, both encoder and predictor rapidly collapse to outputting a constant zero/mean vector (`loss -> 0`, `std(y_all) -> 0`). Always ramp EMA momentum carefully from `~0.996–0.998` up toward `1.0` with a cosine schedule.
- **Dense Spatial Task Deficit (Solved in V-JEPA 2.1):** Vanilla V-JEPA optimizes *only* the final-layer pooled/masked abstract representation, which excels at action classification and coarse physics planning yet lags on fine-grained dense tracking/depth/correspondence. V-JEPA 2.1 fixes this by adding **dense predictive losses** and **deep intermediate-layer supervision**.
- **Predictor Capacity Must Stay Bottlenecked:** If the predictor `g_φ` is too deep/wide relative to the encoder, it takes over spatial reasoning instead of forcing the context encoder `f_θ` to build reusable world representations.
- **Mask Block Size Controls Representation Level:** Tiny random scattered masks make prediction trivial via local interpolation (learning edge detectors only). Use multiple large spatial-temporal blocks covering ~90% of the frame area as temporal tubes.

## Knobs & Hyperparameters

| Knob | Safe Default | Notes |
| --- | --- | --- |
| `ema_momentum` | `0.996 → 1.0` (cosine) | Critical anti-collapse stabilizer; never keep constant low momentum. |
| `loss_fn` | `L1` on `LayerNorm` targets | LayerNorm prevents trivial norm-shrinkage collapse. |
| `mask_strategy` | Multi-block 3D tubes (~90%) | Blocks must prevent local copy shortcuts from adjacent frames. |
| `predictor_depth` | Shallow (`~1/3` of encoder) | Keeps semantic burden inside the backbone encoder `f_θ`. |
| `target_layers` | Final (v2) / Multi-layer (v2.1) | Deep supervision rescues dense spatial correspondence features. |

## 100-Step Smoke Test

1. **Anti-Collapse Telemetry (Mandatory!):** Log `teacher_emb_std` (per-dim std averaged over channels) and `effective_rank` every 20 steps. If `std` collapses monotonically toward `0`, halt immediately—stop-grad, LayerNorm, or EMA momentum is misconfigured.
2. **Non-Trivial Loss:** Ensure `l1_loss` drops smoothly while `y_tgt` variance stays healthy (`≈ 1.0` post-LayerNorm).
3. **Zero-Leakage Check:** Confirm `ctx_idx` and `tgt_idx` are strictly disjoint sets (`intersection == ∅`) for every sample in the batch.

## When NOT to Use

- **When your end product must render photorealistic RGB video pixels:** V-JEPA outputs abstract latent embeddings, not pixels. Pair it with a diffusion decoder or use causal pixel/VAE video diffusion (`self-forcing-and-causvid-rollout-distillation`, `world-action-models-joint-video-action`).
- **When training strictly on tiny curated datasets (<1K clips) with dense labels:** End-to-end supervised or fine-tuned pretrained backbones converge faster than from-scratch JEPA pre-training.
