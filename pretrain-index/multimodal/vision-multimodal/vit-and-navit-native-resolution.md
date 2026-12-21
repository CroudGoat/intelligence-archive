---
id: vit-and-navit-native-resolution
name: Vision Transformer Patchification, NaViT Patch n' Pack & 2D M-RoPE Native Resolution
category: vision-multimodal
modalities:
  - vision
  - multimodal
era: 2020
summary: "Tokenizes images into linear P x P patches (ViT) and eliminates fixed-aspect-ratio resizing distortion by packing variable-resolution patch sequences with intra-image block-diagonal masking (NaViT) and 2D axial/multimodal RoPE."
optimizes:
  - sample-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - ViT
  - NaViT
  - Patch n' Pack
  - Native Resolution Vision
  - 2D M-RoPE
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - document-packing-intra-doc-masking
    - rope-and-context-extension
    - flash-attention-training-backward
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "An Image is Worth 16x16 Words: ViT (Dosovitskiy et al., Google, ICLR 2021)"
    date: "2020-10"
    scale:
      params_total: "86M -> 632M (ViT-H/14 on JFT-300M)"
      precision: "bf16"
    outcome: positive
    metric: "imagenet_accuracy_vs_resnet_compute"
    delta: "Matched or beat state-of-the-art CNNs at substantially lower pre-training compute once dataset scale exceeded ~100M images, proving inductive biases of convolutions wash out at scale"
    notes: "Fixed 224x224 square resizing distorted text/OCR documents and wide aspect ratios until NaViT solved native-resolution packing."
    source_url: "https://arxiv.org/abs/2010.11929"
    locator: "Section 3-4, Table 2, Figure 3"
  - source_label: "Patch n' Pack: NaViT (Dehghani et al., Google DeepMind, NeurIPS 2023)"
    date: "2023-07"
    scale:
      params_total: "ViT-B / L / G (up to 4B)"
      precision: "bf16"
    outcome: positive
    metric: "training_throughput_and_ocr_aspect_accuracy"
    delta: "Allowed 5x more images per fixed token budget via variable-resolution packing + random token dropping while eliminating aspect-ratio distortion across OCR, high-res detection, and multimodal VLMs"
    notes: "Directly adopted across Qwen2-VL/Qwen2.5-VL (with 2D/3D M-RoPE), Gemma 3 (Pan & Scan), Pixtral, and DINOv3 (2D axial RoPE)."
    source_url: "https://doi.org/10.52202/075280-0106"
    locator: "Section 2-4, Figure 1-4"
sources:
  - title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
    url: "https://arxiv.org/abs/2010.11929"
    kind: paper
  - title: "Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution"
    url: "https://doi.org/10.52202/075280-0106"
    kind: paper
---

## Mechanism

Standard ViT warps every input image to a rigid `224 × 224` or `384 × 384` square before slicing it into `P × P` patches (`P = 14` or `16`), destroying aspect ratios on tall PDFs, screenshots, and wide panoramas.

**NaViT (Patch n' Pack) + 2D Axial RoPE** brings `document-packing-intra-doc-masking` to vision:
1. Resize each image strictly preserving aspect ratio so its patch count stays within `[min_patches, max_patches]` (dimensions rounded to multiples of `P`, or `2P` when using `2×2` spatial pixel-unshuffle merging into an LLM).
2. Pack variable-sized patch sequences from multiple images tightly into one fixed-length buffer using `flash_attn_varlen_func(cu_seqlens)` with **intra-image bidirectional block-diagonal attention** (zero cross-image leakage!).
3. Replace fixed 2D learned position grids with **2D Axial RoPE** (splitting each head dimension in half: `dim[:D/2]` rotates by patch `y`-coordinate, `dim[D/2:]` rotates by patch `x`-coordinate)—generalizing cleanly to unseen resolutions and aspect ratios!

## Minimal Clean-Room Pseudocode

```python
import torch

def build_2d_patch_coords(grid_h: int, grid_w: int, device="cuda"):
    # Returns [grid_h * grid_w, 2] integer (y, x) coordinates for 2D Axial RoPE
    ys = torch.arange(grid_h, device=device)
    xs = torch.arange(grid_w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
```

## Hyperparameter Knobs & Safe Defaults

- **Patch size `P`:** `14` or `16` pixels (`P = 14` aligns nicely with `224 = 16×14` and `336 = 24×14`; `P = 16` aligns cleanly with Tensor Core multiples and `2×2` pixel-shuffle downsampling to `32px` per LLM token).
- **Random token dropping during ViT pre-training (NaViT):** Dropping `25%–50%` of patches during contrastive/classification pre-training speeds up early convergence `2×` (turn off dropping in final high-res cooldown!).
- **Register tokens (Darcet et al. 2023):** Add `4` learnable `[REG]` register tokens per image to absorb global background/sink activations and keep dense spatial patch maps artifact-free!

## 100-Step Smoke Test

- Pack 3 images of distinct aspect ratios (`1:3`, `1:1`, `3:1`) into one sequence, perturb pixel values in Image 1, and assert **exact `0.0` change** in Image 2 and Image 3 patch embeddings (verifies `cu_seqlens` intra-image mask integrity and 2D RoPE coordinate resets!).

## Tradeoffs, Failure Modes & Scale Behavior

- Without a `max_pixels` cap per image, a single 8K scan can blow up `O(S^2)` attention HBM on one DP rank and create severe cluster stragglers; enforce a clean `[min_pixels, max_pixels]` budget and pack micro-batches to uniform total patch count!
