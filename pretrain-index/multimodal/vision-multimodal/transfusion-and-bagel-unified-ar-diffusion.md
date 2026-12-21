---
id: transfusion-and-bagel-unified-ar-diffusion
name: Unified Autoregressive + Diffusion Pre-training & Mixture-of-Transformers (Transfusion / BAGEL)
category: vision-multimodal
modalities:
  - multimodal
  - text
  - vision
  - video
era: 2024
summary: "Pre-trains one unified Transformer on interleaved text and continuous visual latents—combining causal next-token CE on text with bidirectional intra-image flow matching/diffusion loss—and decouples modality-specific FFN/QKV weights (Mixture-of-Transformers) to eliminate modality competition without discrete VQ loss."
optimizes:
  - sample-efficiency
  - downstream-inference
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - Transfusion
  - BAGEL
  - Mixture-of-Transformers
  - MoT Multimodal
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
  - loss-spike
edges:
  requires:
    - latent-diffusion-and-vae-kl-bottleneck
  synergizes_with:
    - rectified-flow-and-logit-normal-sampling
    - qk-norm
    - vit-and-navit-native-resolution
  conflicts_with:
    - early-fusion-native-multimodal-chameleon
  evolved_from:
    - early-fusion-native-multimodal-chameleon
observations:
  - source_label: "Transfusion: Predict the Next Token and Diffuse Images (Zhou et al., Meta, ICLR 2025)"
    date: "2024-08"
    scale:
      params_total: "0.16B -> 7B (2T multimodal tokens)"
      tokens: "2T"
      precision: "bf16"
    outcome: positive
    metric: "fid_and_text_scaling_vs_chameleon"
    delta: "Matched Chameleon's text perplexity while achieving drastically better FID image generation at less than 1/3 the compute (2x-3x scaling multiplier over discrete VQ early-fusion); intra-image bidirectional attention was essential"
    notes: "Modality-specific lightweight U-Net patchify/unpatchify layers further improved high-compression visual fidelity."
    source_url: "https://arxiv.org/abs/2408.11039"
    locator: "Section 3-5, Figure 1-5, Table 1-3"
  - source_label: "BAGEL: Emerging Properties in Unified Multimodal Pretraining (Deng et al., ByteDance Seed)"
    date: "2025-05"
    scale:
      params_total: "14B total / 7B active Mixture-of-Transformers (trillions of interleaved text/image/video tokens)"
      precision: "bf16"
    outcome: positive
    metric: "unified_understanding_and_generation"
    delta: "Using Mixture-of-Transformers (shared cross-modal self-attention with separate modality-specific FFN/QKV experts for understanding vs generation) eliminated modality interference and unlocked emergent free-form image editing, 3D manipulation, and world navigation"
    notes: "Key architectural lesson: give understanding (ViT/SigLIP continuous features) and generation (VAE latents + Rectified Flow) dedicated experts while sharing full global self-attention!"
    source_url: "https://arxiv.org/abs/2505.14683"
    locator: "Section 2-4, Table 1-4"
sources:
  - title: "Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model"
    url: "https://arxiv.org/abs/2408.11039"
    kind: paper
  - title: "Emerging Properties in Unified Multimodal Pretraining (BAGEL)"
    url: "https://arxiv.org/abs/2505.14683"
    kind: report
---

## Mechanism

Discrete early-fusion (`early-fusion-native-multimodal-chameleon`) suffers from both VQ quantization loss and cross-modal norm competition. **Transfusion + Mixture-of-Transformers (MoT / BAGEL)** resolves both cleanly:
1. **Hybrid Objective in One Sequence:** Discrete text tokens use standard causal next-token cross-entropy (`L_LM`); continuous VAE image patches (bracketed by `<BOI> ... <EOI>`) use `rectified-flow-and-logit-normal-sampling` / diffusion loss (`L_diff`) with `L_total = L_LM + lambda * L_diff`.
2. **Hybrid Attention Mask:** Text attends causally to all prior text and clean/noised images, while tokens **inside the same image attend bidirectionally** to one another (critical—causal masking inside an image destroys diffusion FID!).
3. **Mixture-of-Transformers (MoT, Liang et al. / BAGEL):** Keeps **one shared self-attention interaction** across all tokens so text and vision fuse deeply, while routing text tokens and visual-generation tokens through **separate modality-specific QKV, FFN, and RMSNorm weights**—eliminating modality interference at zero extra active FLOPs per token!

## Minimal Clean-Room Pseudocode

```python
import torch

def build_transfusion_mask(is_image_span_id: torch.Tensor) -> torch.Tensor:
    # is_image_span_id: [S] where 0 = text token, k > 0 = token belongs to image k
    S = is_image_span_id.numel()
    idx = torch.arange(S, device=is_image_span_id.device)
    causal = idx[:, None] >= idx[None, :]
    same_image = (is_image_span_id[:, None] > 0) & (is_image_span_id[:, None] == is_image_span_id[None, :])
    return causal | same_image  # Causal globally, bidirectional inside every image block!
```

## Hyperparameter Knobs & Safe Defaults

- **Loss balance weight `lambda`:** `lambda = 5.0` in Transfusion (`MSE` noise/velocity loss has smaller raw magnitude than text CE nats—verify gradient norm ratio `||g_diff|| / ||g_lm||` stays balanced!).
- **Dual visual encoders (BAGEL recipe):** Feed **SigLIP/ViT semantic tokens** for *understanding* inputs and **VAE continuous latents** for *generation* targets so neither task compromises the other's representation space!

## 100-Step Smoke Test

- Verify `build_transfusion_mask` allows bidirectional attention strictly inside `<BOI>...<EOI>` while never leaking future text tokens backward into earlier text, and check that `||grad_text_expert||` and `||grad_vision_expert||` stay within `~3×` of each other.

## Tradeoffs, Failure Modes & Scale Behavior

- Doubles non-embedding parameter count in HBM (2× FFN/QKV experts for MoT) while keeping per-token active FLOPs identical—an overwhelmingly positive tradeoff at `7B–70B+` scale!
- Using `torch.nn.attention.flex_attention` compiles the custom hybrid causal + intra-image bidirectional mask with FlashAttention speed instead of falling back to slow dense `O(S^2)` float masks.
