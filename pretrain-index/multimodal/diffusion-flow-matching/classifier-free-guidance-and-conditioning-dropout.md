---
id: classifier-free-guidance-and-conditioning-dropout
name: Classifier-Free Guidance (CFG) Conditioning Dropout & Guidance Interval / Distillation
category: diffusion-flow-matching
modalities:
  - vision
  - video
  - audio
  - multimodal
era: 2022
summary: "Randomly drops text/class conditioning to a learned null embedding (p=0.10-0.15) during diffusion/flow pre-training so one model learns both conditional and unconditional scores—unlocking sharp CFG extrapolation at inference, plus guidance-interval and CFG-distillation refinements."
optimizes:
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Classifier-Free Guidance
  - CFG Dropout
  - Flux Guidance Embedding
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: config-only
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - ddpm-and-score-based-diffusion
    - rectified-flow-and-logit-normal-sampling
    - dit-and-mmdit-adaln-zero
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Classifier-Free Diffusion Guidance (Ho & Salimans, NeurIPS Workshop 2021 / arXiv 2022)"
    date: "2022-07"
    scale:
      params_total: "ImageNet 64/128/256 conditional diffusion"
      precision: "fp16/bf16"
    outcome: positive
    metric: "fid_vs_inception_score"
    delta: "Eliminated separate noisy-image classifiers by jointly training unconditional (p_drop=0.1-0.2) and conditional branches inside one model, slashing ImageNet FID dramatically"
    notes: "Universal pre-training primitive across virtually all conditional image, video, and audio diffusion/flow models."
    source_url: "https://arxiv.org/abs/2207.12598"
    locator: "Section 3-4, Table 1-2"
  - source_label: "Guidance Interval (Kynkäänniemi et al., NVIDIA, NeurIPS 2024)"
    date: "2024-04"
    scale:
      params_total: "EDM2 / DiT-XL / SDXL"
      precision: "bf16"
    outcome: positive
    metric: "fid_diversity_tradeoff"
    delta: "Applying CFG ONLY inside a middle noise interval rather than across all timesteps eliminated oversaturation and diversity collapse across EDM2, DiT-XL, and SDXL without retraining"
    notes: "CFG near high noise kills sample diversity; CFG near low noise adds high-frequency oversaturation artifacts."
    source_url: "https://arxiv.org/abs/2404.07724"
    locator: "Section 3-5, Table 1-4"
  - source_label: "REPA (Yu et al., ICLR 2025)"
    date: "2024-10"
    scale:
      params_total: "DiT-XL / SiT-XL (ImageNet-256)"
      precision: "bf16"
    outcome: positive
    metric: "fid_with_guidance_interval"
    delta: "Paired representation-aligned SiT-XL with Kynkäänniemi et al.'s guidance interval (applied only in an intermediate noise window), pushing ImageNet-256 FID down to 1.42"
    notes: "Guidance Interval is credited to Kynkäänniemi et al. (2404.07724); REPA (Yu et al., 2410.06940) adopted it at sampling time."
    source_url: "https://arxiv.org/abs/2410.06940"
    locator: "Section 4, Table 1-2"
sources:
  - title: "Classifier-Free Diffusion Guidance"
    url: "https://arxiv.org/abs/2207.12598"
    kind: paper
  - title: "Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models"
    url: "https://arxiv.org/abs/2404.07724"
    kind: paper
  - title: "Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think"
    url: "https://arxiv.org/abs/2410.06940"
    kind: paper
---

## Mechanism

Plain conditional diffusion samples average over all plausible interpretations of a prompt, looking slightly blurry or weak in prompt alignment. **CFG** trains a single network `v_θ(x_t, t, c)` by randomly replacing conditioning `c` with an empty/null conditioning `∅` with probability `p_drop ≈ 0.10` during pre-training. At inference, extrapolate away from the unconditional score:

```
v_guided = v_θ(x_t, t, ∅) + w * (v_θ(x_t, t, c) - v_θ(x_t, t, ∅))   (w > 1)
```

**Modern Frontier Refinements:**
- **Independent Multi-Condition Dropout (SD3 / Video):** When conditioning on multiple encoders (e.g., CLIP + T5 + image reference), drop each encoder *independently* (e.g., `p = 0.1` each) plus joint drop (`p = 0.1`) so the model never over-relies on one encoder and supports independent text/image CFG weights at inference!
- **Guidance Distillation (`Flux.1-dev`):** After pre-training with CFG dropout, distill `v_guided(x_t, t, c, w)` directly into a single-pass network conditioned on scalar `w`—halving inference NFE by eliminating the second unconditional forward pass!

## Minimal Clean-Room Pseudocode

```python
import torch

def apply_cfg_dropout(cond_emb: torch.Tensor, null_emb: torch.Tensor, p_drop: float = 0.1) -> torch.Tensor:
    # cond_emb: [B, L, D], null_emb: [1, L, D] (precomputed empty-string embedding or learned null vector)
    drop_mask = (torch.rand(cond_emb.size(0), 1, 1, device=cond_emb.device) < p_drop)
    return torch.where(drop_mask, null_emb.expand_as(cond_emb), cond_emb)
```

## Hyperparameter Knobs & Safe Defaults

- **Pre-training dropout rate `p_drop`:** **`0.10`** (`10%`) is the near-universal sweet spot (`0.20` can be useful on smaller datasets; `< 0.05` leaves the unconditional score under-trained and noisy!).
- **Null embedding:** For text-conditioned models, encode the literal empty string `""` through the frozen text encoder(s) (NOT an all-zero tensor unless explicitly trained that way!) so token statistics stay in-distribution.

## 100-Step Smoke Test

- After 5,000 steps, sample the exact same random seed at `w = 1.0` (unguided) vs `w = 4.0` (CFG): `w = 4.0` must visibly sharpen prompt adherence and contrast; if `w = 4.0` produces identical images or explodes to neon noise, either `null_emb` wasn't dropped during training or the guidance sign is inverted!

## Tradeoffs, Failure Modes & Scale Behavior

- Doubles inference compute (2 forward passes per ODE step) unless distilled into a guidance-embedded student (`Flux` style).
- **Do NOT use CFG `w > 1` on `t ≈ 0` or `t ≈ 1`:** Use **Guidance Interval** (apply `w > 1` strictly in the middle noise window) to avoid fried saturation and mode collapse.
