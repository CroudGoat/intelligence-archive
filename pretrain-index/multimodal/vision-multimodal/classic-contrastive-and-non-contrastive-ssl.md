---
id: classic-contrastive-and-non-contrastive-ssl
name: "Classic Image Self-Supervised Foundations (SimCLR, MoCo v1-v3, BYOL & SwAV)"
category: vision-multimodal
modalities:
  - vision
era: 2019
summary: "Learns label-free visual representations from augmented positive views via InfoNCE contrastive learning (SimCLR, MoCo v1-v3), negative-free EMA target regression with asymmetric predictors (BYOL), or online Sinkhorn-Knopp cluster-assignment swapping (SwAV)."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - SimCLR
  - MoCo
  - MoCo v2
  - MoCo v3
  - BYOL
  - SwAV
  - InfoNCE Vision SSL
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - compute-efficiency
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - vit-and-navit-native-resolution
    - layerscale-cait
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "MoCo (He et al., CVPR 2020)"
    date: "2019-11"
    scale:
      params_total: "25M (ResNet-50, ImageNet-1M / IG-1B)"
    outcome: positive
    metric: "imagenet_linear_eval_and_detection_transfer"
    delta: "Decoupled negative dictionary size from mini-batch size via a momentum-updated queue encoder, enabling strong ImageNet linear-probe accuracy and outperforming supervised pre-training across multiple COCO/VOC detection and segmentation tasks"
    notes: "Later evolved into MoCo v2 (MLP projection head + stronger augmentations) and MoCo v3 (in-batch InfoNCE without queue for ViTs, freezing the random patch projection to stop gradient spikes)."
    source_url: "https://arxiv.org/abs/1911.05722"
    locator: "Section 3-4, Table 1-6"
  - source_label: "SimCLR (Chen et al., ICML 2020)"
    date: "2020-02"
    scale:
      params_total: "25M -> 375M (ResNet-50 1x-4x, ImageNet-1M)"
      batch_tokens: "up to 8192 images/batch"
    outcome: positive
    metric: "imagenet_top1_linear_probe"
    delta: "Showed that a nonlinear MLP projection head, strong color jitter + random resized crop composition, and large batch sizes (4096-8192) lift ResNet-50 linear eval dramatically, with 4x width matching supervised ResNet-50 top-1 accuracy"
    notes: "Projector output is discarded after pre-training; downstream transfer uses the backbone representation before the MLP head."
    source_url: "https://arxiv.org/abs/2002.05709"
    locator: "Section 2-5, Table 1, Figure 2-9"
  - source_label: "BYOL (Grill et al., NeurIPS 2020)"
    date: "2020-06"
    scale:
      params_total: "25M -> 375M (ResNet-50 1x-4x, ImageNet-1M)"
    outcome: positive
    metric: "imagenet_top1_linear_probe"
    delta: "Eliminated explicit negative pairs and large-queue overhead by regressing online predictor outputs onto stop-gradient EMA target projections, surpassing SimCLR with stronger robustness to smaller batch sizes and weaker color-jitter augmentations"
    notes: "Early reports debated implicit negatives from BatchNorm; follow-up ablations with GroupNorm + weight standardization confirmed stop-gradient + predictor asymmetry suffices when properly normalized."
    source_url: "https://arxiv.org/abs/2006.07733"
    locator: "Section 3-4, Table 1-4"
  - source_label: "SwAV (Caron et al., NeurIPS 2020)"
    date: "2020-06"
    scale:
      params_total: "25M (ResNet-50, ImageNet-1M)"
    outcome: positive
    metric: "imagenet_top1_linear_probe"
    delta: "Replaced pairwise feature comparison with online Sinkhorn-Knopp equipartitioned clustering and introduced multi-crop (2 global + multiple small local views), reducing compute per semantic view while boosting linear and semi-supervised transfer"
    notes: "Multi-crop became standard in DINO, DINOv2, and nearly all subsequent discriminative vision SSL pipelines."
    source_url: "https://arxiv.org/abs/2006.09882"
    locator: "Section 3-4, Table 1-3"
  - source_label: "MoCo v3 (Chen et al., ICCV 2021)"
    date: "2021-04"
    scale:
      params_total: "22M -> 307M (ViT-S/B/L, ImageNet-1M)"
    outcome: mixed
    metric: "vit_training_stability_and_linear_eval"
    delta: "Naive self-supervised ViT training suffered sudden sharp dips in k-NN/linear accuracy tied to gradient spikes in the first patch-projection layer; freezing the random patch embedding layer completely eliminated the instability and restored strong ViT SSL accuracy"
    notes: "A foundational stability finding for pre-training ViTs under contrastive/self-distillation losses without labels."
    source_url: "https://arxiv.org/abs/2104.02057"
    locator: "Section 3-4, Figure 2-4"
assumptions:
  relies_on:
    - "Carefully tuned hand-crafted view augmentations (random resized crop, color jitter, Gaussian blur, solarization) that preserve object identity."
    - "Synchronized multi-GPU negative gathering (InfoNCE) or batch-balanced normalization/centering (non-contrastive)."
    - "Discardable MLP projection head so invariance pressure does not destroy spatial/color information needed downstream."
  why_it_stalled: "Pure instance-discrimination objectives focus heavily on global image-level invariance and depend on brittle augmentation recipes; modern frontier vision encoders shifted to dense patch-level + global self-distillation (DINOv2/v3), language-aligned contrastive/captioning (CLIP/SigLIP 2), or multi-teacher distillation (AM-RADIO)."
sources:
  - title: "A Simple Framework for Contrastive Learning of Visual Representations (SimCLR)"
    url: "https://arxiv.org/abs/2002.05709"
    kind: paper
  - title: "Momentum Contrast for Unsupervised Visual Representation Learning (MoCo)"
    url: "https://arxiv.org/abs/1911.05722"
    kind: paper
  - title: "Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning (BYOL)"
    url: "https://arxiv.org/abs/2006.07733"
    kind: paper
  - title: "Unsupervised Learning of Visual Features by Contrasting Cluster Assignments (SwAV)"
    url: "https://arxiv.org/abs/2006.09882"
    kind: paper
  - title: "An Empirical Study of Training Self-Supervised Vision Transformers (MoCo v3)"
    url: "https://arxiv.org/abs/2104.02057"
    kind: paper
---

## Problem & Motivation

Before label-free visual foundation models scaled to web-scale image-text pairs or dense self-distillation, visual pre-training relied heavily on supervised ImageNet-1K classification. Supervised labels capture only a narrow ontology (1,000 coarse categories), discarding rich spatial, textural, and compositional structure present in unlabeled images.

Classic self-supervised learning (SSL) solves this via **instance discrimination** and **multi-view consistency**: create two differently augmented crops of the same image and train a backbone so their projected embeddings agree, while preventing the trivial **collapse solution** (mapping every image to the same constant vector). The four canonical families differ primarily in how they prevent collapse:
- **SimCLR / MoCo v3:** Repulsion from large in-batch negatives via temperature-scaled InfoNCE (requires global all-gather across ranks).
- **MoCo v1/v2:** Repulsion from a FIFO queue of stale keys produced by a slow EMA momentum encoder (decouples negative count from batch size).
- **BYOL:** No negatives at all; breaks symmetry using an extra online **predictor MLP** plus a stop-gradient EMA target network.
- **SwAV:** Online prototype clustering via **Sinkhorn-Knopp** optimal transport enforcing balanced cluster assignments across the batch, paired with **multi-crop** views.

## Mechanism & Clean-Room Architecture

All four families share the same macro pipeline: apply stochastic augmentations `(x_1, x_2)`, encode with `backbone -> projector` (plus optional `predictor` in BYOL), compute a view-invariance loss, and **discard the projector/predictor** before downstream evaluation or fine-tuning.

```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

def infonce_loss(q: torch.Tensor, k: torch.Tensor, temp: float = 0.2) -> torch.Tensor:
    """Symmetric in-batch InfoNCE (SimCLR / MoCo v3 style, single-rank view)."""
    q = F.normalize(q.float(), dim=-1)
    k = F.normalize(k.float(), dim=-1)
    logits = (q @ k.T) / temp
    labels = torch.arange(q.size(0), device=q.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

class BYOLWrapper(nn.Module):
    def __init__(self, encoder: nn.Module, proj_dim: int = 256, hid_dim: int = 4096):
        super().__init__()
        self.online = encoder  # backbone + MLP projector
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, hid_dim, bias=False),
            nn.BatchNorm1d(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, proj_dim),
        )
        self.target = copy.deepcopy(encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_target(self, momentum: float = 0.996):
        for p_o, p_t in zip(self.online.parameters(), self.target.parameters()):
            p_t.data.mul_(momentum).add_(p_o.data, alpha=1.0 - momentum)

    def forward(self, v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        p1, p2 = self.predictor(self.online(v1)), self.predictor(self.online(v2))
        with torch.no_grad():
            t1, t2 = self.target(v1), self.target(v2)
        def reg(p, t):
            p, t = F.normalize(p.float(), dim=-1), F.normalize(t.float(), dim=-1)
            return 2.0 - 2.0 * (p * t).sum(dim=-1).mean()
        return 0.5 * (reg(p1, t2) + reg(p2, t1))

@torch.no_grad()
def sinkhorn_knopp(scores: torch.Tensor, eps: float = 0.05, iters: int = 3) -> torch.Tensor:
    """SwAV balanced soft-assignment solver over [B, K] prototype logits."""
    scaled = scores.float() / eps
    Q = torch.exp(scaled - scaled.max()).T  # [K, B], max-shifted for overflow safety
    Q /= torch.sum(Q)
    K, B = Q.shape
    for _ in range(iters):
        Q /= torch.sum(Q, dim=1, keepdim=True).clamp_min(1e-12)
        Q /= K
        Q /= torch.sum(Q, dim=0, keepdim=True).clamp_min(1e-12)
        Q /= B
    return (Q * B).T
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **BatchNorm shortcut leakage (MoCo / BYOL):** Standard per-GPU BatchNorm computes statistics over correlated positive/local samples; in MoCo this lets the encoder cheat by matching batch stats unless you use **ShufflingBN** across GPUs (or switch to SyncBN / LayerNorm).
- **Random patch projection freezing (MoCo v3):** In ViTs, self-supervised training triggers sudden gradient spikes in the linear patch-embed layer that permanently degrade accuracy. Freezing the randomly initialized patch embedding (`patch_embed.proj.weight.requires_grad_(False)`) stabilizes training at negligible capacity cost.
- **Augmentation shortcut collapse:** Weak color jitter allows the network to match two crops purely by their RGB color histogram. Strong color jitter + random grayscale + solarization (applied asymmetrically across the two views) is mandatory for semantic representations.
- **Projection head retention bug:** Evaluating or fine-tuning from the **projector output** instead of the backbone trunk drops downstream accuracy sharply, because the projector intentionally strips away pose, color, and localization detail to satisfy the invariance loss.
- **Temperature & momentum coupling:** In InfoNCE, `tau` acts as an implicit hard-negative mining knob (`tau = 0.07–0.2` for cosine-normalized features; `tau = 0.2` in MoCo v3 with `2*tau` loss scaling). In BYOL, setting target EMA too low (`< 0.99`) risks collapse; too high (`> 0.999` early) stalls convergence—use a cosine ramp `0.996 -> 1.0`.
- **Precision footgun:** Always compute InfoNCE matrix multiplications, Sinkhorn-Knopp `exp(scores / eps)`, and L2 normalization in **FP32**; BF16/FP16 overflow or underflow breaks equipartitioning and temperature gradients.

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| Global batch size | `4096` (SimCLR/MoCo v3) / `1024–4096` (BYOL/SwAV) | InfoNCE degrades sharply below `512` without a MoCo queue |
| InfoNCE temperature `tau` | `0.1` (SimCLR) / `0.2` (MoCo v2/v3) | Lower `tau` focuses harder on nearest negatives; risk of gradient spikes if `< 0.05` |
| EMA momentum `m` | Cosine `0.996 -> 1.0` (BYOL) / `0.99 -> 1.0` (MoCo v3) | Must stay high enough that target changes slowly relative to predictor |
| Projector / Predictor MLP | 2-3 layers (`2048–4096` hidden -> `256` out) | Adding BN in hidden layers (SimCLR/BYOL) boosts linear-probe sharply |
| Multi-crop views (SwAV) | `2` global (`224px`) + `6` local (`96px`) | Local crops never serve as target assignments, only as predicted inputs |
| Sinkhorn `eps` / `iters` | `eps = 0.05`, `iters = 3` | Smaller `eps` sharpens assignments toward hard clusters; watch for `NaN` |
| ViT patch embed LR | Frozen random init (MoCo v3) | Eliminates sudden loss/accuracy crashes during first 100 epochs |

## 100-Step Smoke Test

- **Collapse detector:** Log per-dimension standard deviation `emb.std(dim=0).mean()` of normalized backbone outputs (before the projector) every 25 steps. Under L2 normalization on unit sphere `R^d`, healthy features maintain `std ≈ 1 / sqrt(d)` (e.g., `~0.03–0.05` for `d=512–1024`); a drop below `0.1 / sqrt(d)` signals imminent collapse.
- **Stop-gradient sanity:** Assert zero gradient norm on `target` parameters in BYOL/MoCo and verify `online` predictor gradients are finite and nonzero from step 1.
- **Effective rank & uniformity:** Track covariance eigenvalue entropy on a fixed 256-image validation batch; effective rank should climb monotonically after warmup rather than collapsing to rank 1–5.
- **SwAV balance check:** Verify max cluster share in `Q.mean(dim=0)` stays within `[0.5/K, 2.0/K]` across batches.

## When NOT to Use

- **When you need dense OCR, object detection, or fine-grained spatial alignment:** Pure global instance discrimination drops local texture and text detail; prefer dense patch self-distillation (`dinov2-self-distillation-vision`), masked modeling (`masked-autoencoders-mae`), or multi-teacher distillation (`am-radio-agglomerative-vision-distillation`).
- **When paired alt-text/captions exist at web scale:** Contrastive image-text (`clip-and-siglip-contrastive-pretraining`) yields dramatically stronger zero-shot semantics and VLM grounding per GPU-hour.
- **Small single-GPU budgets with InfoNCE only:** Without large batches (`>= 2048`) or a MoCo queue, SimCLR wastes capacity on weak negatives—switch to BYOL, SwAV, or DINO-style self-distillation.
