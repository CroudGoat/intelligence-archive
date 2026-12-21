---
id: masked-autoencoders-mae
name: Masked Autoencoders (MAE — Asymmetric 75% Pixel-Patch Reconstruction)
category: vision-multimodal
modalities:
  - vision
  - video
  - audio
  - bio-scientific
era: 2021
summary: "Randomly masks 75% of image patches, runs the heavy ViT encoder strictly on the remaining 25% visible patches (3x-4x faster pre-training), and reconstructs per-patch normalized pixels with a lightweight decoder—excelling at full fine-tuning while lagging DINOv2/JEPA on frozen linear probing."
optimizes:
  - compute-efficiency
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - MAE
  - Asymmetric Masked Autoencoder
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - downstream-inference
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - oom-activation-memory
edges:
  requires:
    - vit-and-navit-native-resolution
  synergizes_with:
    - adamw-decoupled
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Masked Autoencoders Are Scalable Vision Learners (He et al., Meta FAIR, CVPR 2022)"
    date: "2021-11"
    scale:
      params_total: "ViT-B / L / H (86M -> 632M on ImageNet-1K)"
      precision: "fp16/bf16"
    outcome: positive
    metric: "finetuning_accuracy_and_speedup"
    delta: "Cut pre-training compute/memory by >3x via encoder-only processing of 25% visible patches and hit 87.8% ImageNet-1K fine-tuning accuracy (ViT-H) with zero external data"
    notes: "Key tradeoff: because pixel MSE spends capacity predicting high-frequency textures, MAE frozen linear-probe features significantly trail DINOv2 and I-JEPA—MAE shines specifically when end-to-end fine-tuning or training VideoMAE/AudioMAE spectrograms."
    source_url: "https://doi.org/10.1109/cvpr52688.2022.01553"
    locator: "Section 3-4, Table 1-3, Figure 2"
sources:
  - title: "Masked Autoencoders Are Scalable Vision Learners"
    url: "https://doi.org/10.1109/cvpr52688.2022.01553"
    kind: paper
---

## Mechanism

Images have far higher spatial redundancy than text (a 15% BERT mask is trivially solved by interpolating neighboring pixels!). **MAE** fixes both redundancy and speed via an **asymmetric encoder-decoder**:
1. Drop **75%** of image patches randomly (`90%` for video in VideoMAE due to temporal redundancy!).
2. Pass **only the 25% visible patches** (no `[MASK]` tokens!) through the deep ViT encoder—cutting encoder `O(S^2)` attention FLOPs and activation memory by `>4×`!
3. Insert learnable `[MASK]` tokens at the dropped positions and run a tiny lightweight decoder (e.g., 8 layers, width 512) to predict **per-patch mean/variance-normalized raw pixels** strictly on the masked patches (`MSE` loss).
4. Discard the decoder after pre-training.

## Minimal Clean-Room Pseudocode

```python
import torch

def mae_patch_mse_loss(pred_patches: torch.Tensor, target_patches: torch.Tensor, mask: torch.Tensor, norm_pix: bool = True):
    # pred_patches, target_patches: [B, N, P*P*3], mask: [B, N] (1 = masked, 0 = visible)
    if norm_pix:
        mean = target_patches.mean(dim=-1, keepdim=True)
        var = target_patches.var(dim=-1, keepdim=True)
        target_patches = (target_patches - mean) / (var + 1e-6).sqrt()
    mse = (pred_patches.float() - target_patches.float()).pow(2).mean(dim=-1)
    return (mse * mask).sum() / mask.sum().clamp(min=1.0)
```

## Hyperparameter Knobs & Safe Defaults

- **Mask ratio:** `0.75` for natural images, `0.80` for audio spectrograms (AudioMAE), `0.90` for video tubes (VideoMAE).
- **Normalized pixel target (`norm_pix=True`):** Normalizing each patch's local mean/std prevents the model from wasting capacity on flat lighting/color shifts and consistently boosts representation quality.
- **Keep decoder narrow (`dim=512`):** Making the decoder too powerful lets the decoder solve reconstruction itself, leaving the encoder with weak features!

## 100-Step Smoke Test

- Verify **zero `[MASK]` tokens enter the encoder** (check encoder input sequence length is `0.25 * N`), verify loss is computed **only on masked patches**, and visually inspect reconstructed patches at epoch 20 to confirm sharp structure emergence.

## Tradeoffs, Failure Modes & Scale Behavior

- **Frozen representation weakness:** For frozen VLM vision backbones or zero-shot retrieval/segmentation, `dinov2-self-distillation-vision`, `clip-and-siglip-contrastive-pretraining`, and `jepa-latent-predictive-pretraining` decisively outperform MAE because latent/contrastive objectives ignore unpredictable pixel-level texture noise.
