---
id: jepa-latent-predictive-pretraining
name: Joint-Embedding Predictive Architecture (I-JEPA & V-JEPA 2 Latent World Prediction)
category: vision-multimodal
modalities:
  - vision
  - video
  - world-models
  - robotics-action
era: 2023
summary: "Predicts masked spatiotemporal target regions strictly inside an EMA encoder's abstract representation space (never raw pixels) via a lightweight conditioned predictor, avoiding wasted capacity on unpredictable pixel noise while learning strong semantic and physical dynamics."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - I-JEPA
  - Joint-Embedding Predictive Architecture
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires:
    - vit-and-navit-native-resolution
  synergizes_with:
    - action-conditioned-world-models-genie
    - cross-embodiment-robotics-pretraining
  conflicts_with: []
  evolved_from:
    - masked-autoencoders-mae
observations:
  - source_label: "I-JEPA (Assran et al., Meta FAIR, CVPR 2023)"
    date: "2023-01"
    scale:
      params_total: "ViT-H/14 (632M on ImageNet-1K)"
      precision: "bf16"
    outcome: positive
    metric: "linear_probe_and_training_compute"
    delta: "Matched or outperformed pixel-based MAE in 2.5x-10x fewer GPU hours while learning dramatically stronger frozen linear-probe semantic features without relying on hand-crafted multi-crop color augmentations"
    notes: "Key design detail: masking must use LARGE contiguous semantic blocks (15%-20% scale) rather than tiny random patch masks, otherwise local interpolation trivializes prediction."
    source_url: "https://doi.org/10.1109/cvpr52729.2023.01499"
    locator: "Section 3-4, Table 1-3"
  - source_label: "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (Assran et al., Meta FAIR)"
    date: "2025-06"
    scale:
      params_total: "1.2B ViT-g (1M+ hours of internet video)"
      precision: "bf16"
    outcome: positive
    metric: "video_understanding_and_zero_shot_robot_planning"
    delta: "Pre-trained strictly via latent masked video prediction (L1 loss) on >1M hours of video, then post-trained with <62 hours of unlabeled robot trajectories (V-JEPA 2-AC) to execute zero-shot pick-and-place MPC planning in novel labs!"
    notes: "Demonstrated that pure latent predictive pre-training transfers directly to physical robotics world-model planning without pixel generation."
    source_url: "https://arxiv.org/abs/2506.09985"
    locator: "Section 2-5, Table 1-4"
sources:
  - title: "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture"
    url: "https://doi.org/10.1109/cvpr52729.2023.01499"
    kind: paper
  - title: "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"
    url: "https://arxiv.org/abs/2506.09985"
    kind: paper
---

## Mechanism

*(For the full video-scale architecture, V-JEPA 2-AC robotics planning, and V-JEPA 2.1 dense/deep supervision details, see `v-jepa-2-latent-video-world-models`.)*

Generative pixel models (`masked-autoencoders-mae`, pixel video diffusion) must predict exact grass-blade jitter and camera sensor noise—information irrelevant to physical understanding or planning. **JEPA** predicts missing blocks **strictly in abstract representation space**:
1. **Context Encoder `f_θ`:** Encodes only the visible context patches `x_ctx`.
2. **Target Encoder `f_bar` (Stop-Gradient EMA of `f_θ`):** Encodes the full unmasked image/video once to produce LayerNorm-normalized target patch latents `y_tgt` (never receives gradients directly—this EMA asymmetry prevents trivial constant collapse!).
3. **Lightweight Predictor `g_φ`:** Takes `f_θ(x_ctx)` plus positional mask tokens for the masked target regions (and optional robot actions `a_t` in V-JEPA 2-AC!) and predicts `y_hat = g_φ(...)`, minimizing **L1 (or smooth L1)** distance `||y_hat - LayerNorm(y_tgt)||_1` strictly over masked target blocks.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def jepa_latent_loss(pred_latents: torch.Tensor, ema_target_latents: torch.Tensor) -> torch.Tensor:
    # Always LayerNorm target latents (prevents trivial scale collapse!) and use L1 loss (V-JEPA)
    target = F.layer_norm(ema_target_latents.detach().float(), (ema_target_latents.size(-1),))
    return F.l1_loss(pred_latents.float(), target)
```

## Hyperparameter Knobs & Safe Defaults

- **Multi-block masking geometry (critical!):** Sample `4` large contiguous spatial blocks (`15%–20%` of image area, aspect ratio `0.75–1.5`) or full spatiotemporal tubes (`V-JEPA`) rather than random scattered patches—small random masks let the predictor interpolate trivially without learning semantics or physics!
- **L1 vs L2 loss:** V-JEPA showed **L1 loss** over LayerNormed EMA targets is cleaner and more robust to unpredictable motion outliers than L2 MSE.
- **No heavy color jitter needed:** Unlike SimCLR/DINO, JEPA works cleanly with minimal spatial crop augmentations, preserving exact color/lighting cues needed for robotics and physics.

## 100-Step Smoke Test

- Monitor **effective rank / feature standard deviation across the batch** (`std(y_tgt, dim=0).mean()`): healthy JEPA maintains `std ~ 0.8–1.0` after LayerNorm; if target std collapses toward `0.0` while loss hits `0.000`, EMA momentum is too low or stop-gradient on the target encoder was broken!

## Tradeoffs, Failure Modes & Scale Behavior

- Because JEPA predicts in latent space (no pixel decoder), it **cannot render visual frames directly** for human inspection (unlike `diffusion-forcing-and-causal-world-rollout`); instead, it excels as a fast, semantically clean **encoder & planning world model** for video QA and robotics MPC.
