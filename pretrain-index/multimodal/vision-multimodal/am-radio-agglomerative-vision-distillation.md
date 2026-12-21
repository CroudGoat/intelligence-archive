---
id: am-radio-agglomerative-vision-distillation
name: "AM-RADIO & RADIOv2.5 Multi-Teacher Agglomerative Vision Distillation"
category: vision-multimodal
modalities:
  - vision
  - multimodal
  - robotics-action
era: 2023
summary: "Distills complementary frozen vision foundation models (CLIP/SigLIP semantics, DINOv2 geometry, SAM boundaries) into a single student ViT using multi-head cosine + smooth-L1 matching over both summary and dense spatial tokens, adding RADIOv2.5 loss balancing and scale-equivariant alignment to fix cross-resolution mode switching."
optimizes:
  - downstream-inference
  - sample-efficiency
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - AM-RADIO
  - RADIO
  - RADIOv2.5
  - Agglomerative Vision Distillation
  - Multi-Teacher ViT Distillation
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - compute-efficiency
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires:
    - vit-and-navit-native-resolution
  synergizes_with:
    - clip-and-siglip-contrastive-pretraining
    - dinov2-self-distillation-vision
    - vlm-connectors-perceiver-qformer-pixel-unshuffle
  conflicts_with: []
  evolved_from:
    - clip-and-siglip-contrastive-pretraining
    - dinov2-self-distillation-vision
observations:
  - source_label: "AM-RADIO (Ranzinger et al., NVIDIA, CVPR 2024)"
    date: "2023-12"
    scale:
      params_total: "ViT-B / L / H distilled from CLIP, DINOv2, and SAM"
      precision: "bf16"
    outcome: positive
    metric: "multi_benchmark_vision_and_vlm_transfer"
    delta: "Matched or outperformed individual specialist teachers (CLIP zero-shot, DINOv2 k-NN/segmentation, SAM dense features) simultaneously using one shared ViT trunk with lightweight per-teacher adaptor heads"
    notes: "Showed that naively averaging or ensembling multiple frozen encoders at VLM inference triples memory/latency, whereas agglomerative distillation collapses all teachers into a single backbone."
    source_url: "https://arxiv.org/abs/2312.06709"
    locator: "Section 3-5, Table 1-8"
  - source_label: "RADIOv2.5 (Heinrich et al., NVIDIA, CVPR 2025)"
    date: "2024-12"
    scale:
      params_total: "ViT-B / L / H / g (multi-resolution 128px-1024px+)"
      precision: "bf16"
    outcome: positive
    metric: "dense_feature_consistency_and_vlm_ocr"
    delta: "Resolved the resolution 'mode switch' failure (abrupt feature shifts between low and high input resolutions) via multi-resolution training, balanced teacher gradient weighting, and SigLIP/DFN-CLIP/DINOv2/SAM teacher integration"
    notes: "Also introduced dedicated teacher-specific summary tokens and showed strong gains on high-resolution VLM document/OCR tasks over single-teacher encoders."
    source_url: "https://arxiv.org/abs/2412.07679"
    locator: "Section 2-4, Table 1-6, Figure 2-5"
assumptions:
  relies_on:
    - "High-quality complementary frozen teachers already exist for the target domain (e.g., CLIP/SigLIP, DINOv2, SAM)."
    - "Sufficient forward-pass FLOPs and VRAM (or offline precomputed feature shards) to supply aligned teacher targets."
    - "Per-teacher spatial resolution alignment so dense student patch grids interpolate cleanly onto each teacher's token grid."
  why_it_stalled: "Main adoption friction is distillation throughput cost (running 3-4 large ViT-H/g teachers online per step) and the need to re-distill whenever a stronger teacher generation ships (though RADIOv2.5 demonstrates rapid incremental upgrades)."
sources:
  - title: "AM-RADIO: Agglomerative Vision Foundation Model Reduce All Domains Into One"
    url: "https://arxiv.org/abs/2312.06709"
    kind: paper
  - title: "RADIOv2.5: Improved Baselines for Agglomerative Vision Foundation Models"
    url: "https://arxiv.org/abs/2412.07679"
    kind: paper
---

## Problem & Motivation

No single vision pre-training objective wins everywhere:
- **CLIP / SigLIP** excels at open-vocabulary semantics and text grounding, yet suffers from noisy spatial maps and poor fine-grained geometry.
- **DINOv2** captures crisp 3D geometry, correspondence, and part-level features, yet lacks open-vocabulary language alignment.
- **SAM** delivers sharp object boundaries and dense segmentation localization, yet lacks high-level semantics.

Modern VLMs and robotics policies often concatenate 2–3 frozen encoders side by side, multiplying vision-encoder FLOPs, activation memory, and connector complexity. **AM-RADIO** replaces multi-encoder ensembles with **one shared student ViT** distilled from all teachers simultaneously, attaching lightweight **discardable adaptor heads** that project the student's shared summary and spatial tokens into each teacher's native feature space.

## Mechanism & Clean-Room Architecture

Given an image `x` (possibly fed at different resolutions to each teacher, matching its native pre-training scale):
1. Run the single student ViT (with `num_summary_tokens = num_teachers` or a shared CLS + teacher-specific summary tokens, plus optional register tokens) to produce summary tokens `S` and dense spatial tokens `F_s`.
2. For each teacher `k ∈ {CLIP, SigLIP, DINOv2, SAM}`, apply a small MLP adaptor `A_k^sum` to `S[k]` and a `1x1` linear/MLP adaptor `A_k^dense` to `F_s` (bilinearly interpolating the spatial grid if student and teacher patch grids differ).
3. Match **summary tokens** with cosine distance (scale-invariant directional alignment) and **dense spatial tokens** with a blend of **cosine + Smooth-L1** loss (preserving both angle and feature magnitude).
4. **RADIOv2.5 upgrades:**
   - **Balanced Loss Weighting (`phi` / variance normalization):** Prevents teachers with larger feature norms or steeper gradients (e.g., SAM or high-dim DINOv2) from starving smaller-gradient semantic teachers.
   - **Multi-Resolution Training:** Samples mixed native resolutions every step/batch rather than a single fixed size, preventing the ViT's positional embeddings and attention maps from exhibiting abrupt **"mode switch"** discontinuities when deployed at unseen VLM resolutions.
   - **Teacher-Specific Summary Tokens:** Prevents conflicting global pooling pressures (e.g., DINOv2 CLS vs CLIP global text-aligned token) from colliding inside a single `[CLS]` vector.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class RadioDistillLoss(nn.Module):
    def __init__(self, teacher_dims: dict[str, int], student_dim: int, weights: dict[str, float]):
        super().__init__()
        self.weights = weights
        self.summary_adaptors = nn.ModuleDict({
            k: nn.Sequential(nn.Linear(student_dim, d), nn.GELU(), nn.Linear(d, d))
            for k, d in teacher_dims.items()
        })
        self.spatial_adaptors = nn.ModuleDict({
            k: nn.Linear(student_dim, d) for k, d in teacher_dims.items()
        })

    def forward(
        self,
        student_summary: dict[str, torch.Tensor],   # k -> [B, Ds]
        student_spatial: torch.Tensor,              # [B, Hs, Ws, Ds]
        teacher_targets: dict[str, tuple[torch.Tensor, torch.Tensor]],  # k -> (sum [B,Dk], dense [B,Ht,Wt,Dk])
        alpha_cos: float = 0.9,
        beta_l1: float = 0.1,
    ) -> torch.Tensor:
        total = student_spatial.new_zeros((), dtype=torch.float32)
        for k, (t_sum, t_dense) in teacher_targets.items():
            # Summary: cosine distance in FP32
            s_sum = self.summary_adaptors[k](student_summary[k]).float()
            loss_sum = 1.0 - F.cosine_similarity(s_sum, t_sum.float(), dim=-1).mean()

            # Spatial: bilinear grid align + cosine + Smooth-L1
            Ht, Wt = t_dense.shape[1], t_dense.shape[2]
            s_grid = student_spatial.permute(0, 3, 1, 2)  # [B, Ds, Hs, Ws]
            if (s_grid.shape[2], s_grid.shape[3]) != (Ht, Wt):
                s_grid = F.interpolate(s_grid, size=(Ht, Wt), mode="bilinear", align_corners=False)
            s_dense = self.spatial_adaptors[k](s_grid.permute(0, 2, 3, 1)).float()
            t_d = t_dense.float()
            loss_cos = 1.0 - F.cosine_similarity(s_dense, t_d, dim=-1).mean()
            loss_l1 = F.smooth_l1_loss(s_dense, t_d)
            total = total + self.weights[k] * (loss_sum + alpha_cos * loss_cos + beta_l1 * loss_l1)
        return total
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Teacher "mode switch" across resolutions:** AM-RADIO v1 trained primarily at a narrow set of resolutions; at inference on `512px–1024px`, dense feature maps suddenly broke into different clustering regimes (high-frequency artifacts or semantic flips). RADIOv2.5 fixes this by sampling low, medium, and high resolutions continuously with scale-aligned positional embeddings.
- **Unnormalized teacher feature scale imbalance:** Raw output norms vary wildly across CLIP, DINOv2, and SAM (often by 5×–20×). Applying raw L2/Smooth-L1 without per-teacher variance normalization or balanced loss weighting causes one teacher to hijack 90% of gradient norm.
- **Mixing SAM's massive native resolution (`1024px`) naively:** Running SAM-H at `1024px` inside the online training loop dominates total GPU step time. Practitioners commonly run heterogeneous teacher crops or precompute/quantize offline teacher features (though online training permits richer random augmentations).
- **Adaptor leakage at deployment:** When plugging RADIO into a VLM, verify whether the downstream connector expects the **shared backbone trunk** (most flexible for VLMs) or a **specific teacher adaptor output** (required for zero-shot CLIP-text matching against the original CLIP text encoder!).
- **Data distribution mismatch:** Distilling purely on narrow ImageNet images starves CLIP's long-tail semantics and OCR capacity; web-scale diverse datasets (with text/documents included) are critical for VLM-ready students.

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| Teacher set | `DFN-CLIP/SigLIP` + `DINOv2` + `SAM` | Semantics + geometry + dense boundaries; keep teachers frozen in eval mode |
| Spatial loss blend | `0.9 * Cosine + 0.1 * Smooth-L1` | Cosine ensures angular match; small L1 keeps magnitude well-conditioned |
| Summary tokens | 1 dedicated token per teacher (+ registers) | Eliminates gradient conflict between CLS/global objectives |
| Per-teacher weights | Gradient-norm or variance-balanced | Prevents SAM/DINOv2 feature norms from drowning out CLIP/SigLIP |
| Resolution mix | Multi-res (e.g., `256px` to `1024px` buckets) | Mandatory in RADIOv2.5 to prevent mode switching |
| Teacher precision | `bf16` forward; loss computed in `fp32` | Verify no overflow in teacher attention before caching targets |

## 100-Step Smoke Test

- **Per-teacher loss drop:** Verify all `K` individual teacher cosine losses drop smoothly in parallel within 100 steps—if one teacher stays flat while others plummet, your loss weighting or spatial interpolation grid is buggy.
- **Gradient norm share:** Log `||grad_k||` at the final student ViT block for each teacher loss separately on step 10 and step 100; confirm no single teacher accounts for `> 70%` of total gradient norm.
- **Cross-resolution stability check:** Feed the same image at `256px` and `512px`, downsample the `512px` dense map to match `256px`, and confirm mean patch cosine similarity exceeds baseline single-res training (and rises with multi-res steps).
- **Grid alignment check:** Flip the teacher target horizontally without flipping the student input; loss must jump dramatically (`> 2x`), catching transposed `(H, W)` interpolation bugs immediately.

## When NOT to Use

- **When you already have a clean single-domain objective:** If you only need pure zero-shot image-text retrieval with minimal training cost, direct `clip-and-siglip-contrastive-pretraining` is far cheaper than running 3–4 teachers.
- **Strict pre-training FLOP budgets without teacher access:** Online multi-teacher inference significantly inflates step cost; if you cannot amortize distillation across many downstream tasks/VLMs, train a single strong ViT instead.
- **Native unified pixel-and-text pre-training from scratch:** If your architecture uses shared early-fusion vision/text weights or continuous generative latents, teacher-forced discriminative distillation may over-constrain low-level pixel fidelity.
