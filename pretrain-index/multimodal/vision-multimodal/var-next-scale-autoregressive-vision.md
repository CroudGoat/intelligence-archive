---
id: var-next-scale-autoregressive-vision
name: "Visual Autoregressive Modeling (VAR Next-Scale Prediction)"
category: vision-multimodal
modalities:
  - vision
era: 2024
summary: "Replaces 1D raster-scan next-token prediction with coarse-to-fine 'next-scale prediction' over a multi-scale residual VQ-VAE pyramid (1x1 -> 2x2 -> ... -> 16x16), predicting each scale in parallel with bidirectional intra-scale and causal inter-scale attention for LLM-like scaling laws and ~20x faster sampling."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - VAR
  - Next-Scale Prediction
  - Visual Autoregressive Modeling
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires:
    - discrete-visual-tokenizers-vqgan-lfq-fsq
  synergizes_with:
    - classifier-free-guidance-and-conditioning-dropout
  conflicts_with:
    - mar-masked-autoregressive-diffusion-loss
  evolved_from:
    - discrete-visual-tokenizers-vqgan-lfq-fsq
observations:
  - source_label: "VAR (Tian et al., ByteDance, NeurIPS 2024 Best Paper)"
    date: "2024-04"
    scale:
      params_total: "310M -> 2B (ImageNet-256 & 512, 10-scale pyramid 1x1..16x16)"
    outcome: positive
    metric: "imagenet_256_fid_speed_and_scaling_laws"
    delta: "Delivered clean power-law scaling curves, ~20x faster inference than raster-scan autoregressive baselines (only 10 parallel forward passes instead of 256 sequential tokens), and surpassed DiT-XL/2 on ImageNet-256 FID at comparable/lower sampling latency"
    notes: "Later follow-ups (Infinity, HART, Star) addressed continuous residuals and text-to-image scaling to eliminate discrete VQ quantization limits."
    source_url: "https://arxiv.org/abs/2404.02905"
    locator: "Section 3-5, Table 1-4, Figure 1-6"
assumptions:
  relies_on:
    - "A specialized multi-scale residual VQ-VAE (MS-VQ-VAE) that shares a codebook across K progressively larger spatial grids and produces cumulative residual feature maps."
    - "Fixed predetermined resolution pyramid schedule (e.g., v_k = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16) for 256px)."
    - "Teacher-forcing inputs constructed from downsampled cumulative residuals (interpolated from level 1..k-1 up to resolution k)."
  why_it_stalled: "Pure discrete residual VQ caps fine detail fidelity at high resolutions (motivating hybrid continuous-residual follow-ups), and the fixed square multi-scale token pyramid complicates arbitrary aspect ratios, native-resolution packing, and interleaved multimodal text-image tokenization."
sources:
  - title: "Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction"
    url: "https://arxiv.org/abs/2404.02905"
    kind: paper
---

## Problem & Motivation

Standard visual autoregressive models (VQGAN-AR, LlamaGen) flatten a `16×16` grid of image tokens into a `256`-token 1D **raster-scan sequence** (top-left to bottom-right). That breaks two fundamental properties of images:
1. **Unnatural unidirectional locality:** Predicting the top-right edge of a subject without seeing the bottom-left context forces the causal Transformer to commit blindly to inconsistent geometry.
2. **Slow sequential sampling:** Generating a `16×16` (`256`-token) or `32×32` (`1,024`-token) image requires `256–1,024` autoregressive decoding steps.

**VAR** redefines "autoregressive order" on images from **left-to-right spatial scan** to **coarse-to-fine scale prediction**: predict the entire `1×1` token map, then all `2×2` tokens in parallel conditioned on `1×1`, then `3×3`, ..., all the way to `16×16` in just **10 autoregressive steps**.

## Mechanism & Clean-Room Architecture

1. **Multi-Scale Residual VQ-VAE (MS-VQ-VAE):**
   - Encode image `x` to continuous latent `f ∈ R^{h × w × C}` (e.g., `16×16`).
   - Loop over `K` scales `(h_1, w_1) < (h_2, w_2) < ... < (h_K, w_K) = (h, w)` (for `256px`: `[1, 2, 3, 4, 5, 6, 8, 10, 13, 16]`, total `680` tokens!).
   - At scale `k`: downsample the remaining residual `f_rem` to `(h_k, w_k)`, quantize against a **shared codebook** `Z` (with a small learned residual `phi_k` conv refinement layer after upsampling), upsample `z_k` back to `(h, w)`, and subtract from `f_rem`.
   - Crucially, the ground-truth AR target is the sequence of discrete maps `(r_1, ..., r_K)`, while the **Transformer teacher-forced input** at scale `k` is the **cumulative reconstruction `f_hat_{k-1}` downsampled to `(h_k, w_k)`** (NOT raw `r_{k-1}`!).
2. **Block-Causal Multi-Scale Transformer:**
   - Standard **bidirectional** self-attention *within* each scale `k` (all `h_k × w_k` tokens see each other).
   - **Causal** attention across scales (scale `k` attends strictly to scales `1..k`).
   - **Level embeddings** + **2D spatial position embeddings** + AdaLN class/text conditioning.
   - Standard cross-entropy loss summed across all `sum(h_k * w_k)` tokens.

```python
import torch
import torch.nn.functional as F

def build_var_block_causal_mask(scales: list[int], device="cuda") -> torch.Tensor:
    """Boolean additive mask: True = allowed, False = masked (bidirectional intra-scale, causal inter-scale)."""
    scale_ids = torch.cat([
        torch.full((s * s,), k, dtype=torch.long, device=device)
        for k, s in enumerate(scales)
    ])
    # Token i may attend to token j iff scale_id[j] <= scale_id[i]
    return scale_ids[:, None] >= scale_ids[None, :]

@torch.no_grad()
def multiscale_residual_quantize(f_map: torch.Tensor, codebook: torch.Tensor, scales: list[int], refine_convs):
    """MS-VQ-VAE encoding loop (clean-room schematic). f_map: [B, C, H, W], codebook: [V, C]."""
    B, C, H, W = f_map.shape
    f_rem = f_map.clone()
    f_hat = torch.zeros_like(f_map)
    gt_indices = []
    tf_inputs = []  # teacher-forcing inputs for scales k=2..K (scale 1 uses class/SOS token)

    for k, s in enumerate(scales):
        if k > 0:
            # Downsample cumulative reconstruction so far -> input token map for scale k
            tf_inputs.append(F.interpolate(f_hat, size=(s, s), mode="area"))
        # Downsample residual -> nearest-neighbor quantize against shared codebook
        r_small = F.interpolate(f_rem, size=(s, s), mode="area") if (s, s) != (H, W) else f_rem
        flat = r_small.permute(0, 2, 3, 1).reshape(-1, C)          # [B*s*s, C]
        dists = torch.cdist(flat.float(), codebook.float())
        idx = dists.argmin(dim=-1)
        gt_indices.append(idx.view(B, s * s))
        q_small = codebook[idx].view(B, s, s, C).permute(0, 3, 1, 2)
        # Upsample + small residual conv phi_k (keeps scale transitions smooth!)
        q_up = F.interpolate(q_small, size=(H, W), mode="bicubic")
        q_up = refine_convs[k](q_up)
        f_hat = f_hat + q_up
        f_rem = f_rem - q_up
    return gt_indices, tf_inputs
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Train-test exposure mismatch in MS-VQ-VAE:** Feeding raw discrete `r_{k-1}` into the VAR Transformer instead of the **interpolated cumulative feature map `f_hat_{k-1}`** destroys spatial continuity between scales and causes dramatic sampling degradation.
- **Total token count is LARGER than 2D grid (`680` vs `256`):** Even though inference takes only `10` parallel forward passes (very fast!), total training sequence length sums `1^2 + 2^2 + ... + 16^2 = 680` tokens—`2.65×` longer than a flat `16×16` grid! Factor that into training memory/attention FLOPs.
- **Bicubic vs. bilinear/area interpolation:** Mixing interpolation modes between tokenizer training and AR sampling creates subtle scale blur/ringing; share the exact `phi_k` and interpolation helper between MS-VQ-VAE and VAR sampler.
- **Scale-varying gradient/loss weight:** Later scales (`13×13`, `16×16`) dominate token count (`425/680 = 62%`), while tiny early scales (`1×1`, `2×2`, `3×3`) determine **100% of global composition**. Monitor per-scale cross-entropy separately; early errors cannot be undone later!
- **Forgetting CFG progressive scheduling:** VAR ramps Classifier-Free Guidance strength across scales (`cfg_k = cfg * k / (K - 1)` or linear ramp) so coarse scales keep diversity while fine scales sharpen texture.

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| Scale pyramid (`256px`) | `[1, 2, 3, 4, 5, 6, 8, 10, 13, 16]` | `10` steps, `680` total tokens; `f=16` base grid |
| Shared VQ codebook | `4096` entries, `dim=32` | Shared across all `K` scales with scale-specific `phi_k` residual convs |
| Residual conv `phi_k` | `3x3` conv blended with `0.1 * conv(x) + 0.9 * x` | Reduces upsampling aliasing & stabilizes deep residual accumulation |
| CFG schedule | Progressive linear ramp across scales `1..K` | Prevents over-saturated/rigid global layouts at coarse scales |
| Attention mask | Block-causal (`scale_j <= scale_i`) | Enable KV caching per scale during inference (`~20x` speedup!) |

## 100-Step Smoke Test

- **Causal leakage check:** Perturb target tokens at scale `k = 5` and assert **exact `0.0` change** in logits at scales `k <= 5` (especially scale `k = 1..4`); perturb scale `k = 2` and verify scales `k >= 3` *do* change.
- **MS-VQ-VAE scale-by-scale reconstruction:** Decode partial cumulative reconstructions `f_hat_1, f_hat_3, f_hat_6, f_hat_10` on a validation image—visually verify smooth coarse-to-fine sharpening rather than abrupt color shifts between scales.
- **Per-scale CE tracking:** Confirm early coarse-scale CE (`1×1..4×4`) drops smoothly in parallel with late scales (`10×10..16×16`).

## When NOT to Use

- **Arbitrary aspect ratios or unified multi-resolution video/text models:** Fixed square pyramid schedules (`1×1..16×16`) complicate variable-resolution packing and native multimodal interleaving.
- **When you need top-tier fine-grained text/texture editing without VQ limits:** Continuous diffusion/flow models (`dit-and-mmdit-adaln-zero`, `rectified-flow-and-logit-normal-sampling`, `mar-masked-autoregressive-diffusion-loss`) handle high-frequency details and editing masks far more naturally.
- **Zero-budget tokenizer reuse:** You cannot reuse a standard off-the-shelf SD-VAE or single-scale VQGAN; you must train (or adopt) a dedicated multi-scale residual VQ-VAE.
