---
id: autoguidance-and-diffusion-guidance-intervals
name: "AutoGuidance & Limited-Interval Diffusion Guidance"
category: diffusion-flow-matching
modalities:
  - vision
  - video
  - audio
era: 2024
summary: "Fixes CFG's core failure modes (diversity collapse, color oversaturation, and relying on an unrelated unconditional task) via two orthogonal upgrades: Guidance Intervals restrict extrapolation strictly to mid-noise levels, while AutoGuidance replaces the unconditional guide with a systematically degraded version of the same model (smaller capacity / earlier checkpoint)."
optimizes:
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - AutoGuidance
  - Guidance Interval
  - Limited-Interval Guidance
  - Bad-Version Guidance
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
  requires:
    - classifier-free-guidance-and-conditioning-dropout
  synergizes_with:
    - edm-and-edm2-preconditioning-power-ema
    - dit-and-mmdit-adaln-zero
    - sit-scalable-interpolant-transformers
    - repa-representation-alignment-diffusion
  conflicts_with: []
  evolved_from:
    - classifier-free-guidance-and-conditioning-dropout
observations:
  - source_label: "Applying Guidance in a Limited Interval Improves Sample and Distribution Quality (Kynkaanniemi et al., NVIDIA, NeurIPS 2024)"
    date: "2024-04"
    scale:
      params_total: "EDM2 / DiT-XL/2 / SDXL (ImageNet-512 & T2I)"
    outcome: positive
    metric: "fid_precision_recall_pareto_frontier"
    delta: "Turning CFG strictly OFF at very high noise (early steps) and very low noise (late steps), applying it only inside a mid-noise interval (sigma_lo, sigma_hi], simultaneously improved FID, diversity (Recall), and visual aesthetics at zero retraining cost—and lowered NFE slightly by skipping the unconditional pass outside the interval"
    notes: "Later adopted across REPA, LightningDiT/VA-VAE, RAE, and many production video/image samplers."
    source_url: "https://arxiv.org/abs/2404.07724"
    locator: "Section 3-5, Table 1-4, Figure 1-5"
  - source_label: "Guiding a Diffusion Model with a Bad Version of Itself / AutoGuidance (Karras et al., NVIDIA, NeurIPS 2024)"
    date: "2024-06"
    scale:
      params_total: "EDM2-XS/S/M/L/XL/XXL on ImageNet-512 & synthetic manifolds"
    outcome: positive
    metric: "imagenet_512_fid_and_unconditional_guidance"
    delta: "Replaced the unconditional CFG guide with a smaller, less-trained version of the exact same model (same conditioning!), pushing ImageNet-512 FID dramatically below CFG baselines (down to ~1.25 FID with EDM2-XXL) while eliminating CFG's diversity collapse and even working on purely unconditional models"
    notes: "Key theoretical insight: CFG implicitly combines two entangled effects (sharpening prompt adherence + fixing score errors); AutoGuidance isolates error-correction directly using a matched 'bad' guide model."
    source_url: "https://arxiv.org/abs/2406.02507"
    locator: "Section 2-5, Table 1-4, Figure 2-6"
assumptions:
  relies_on:
    - "Guidance Interval: an already-trained CFG-compatible conditional diffusion/flow model; zero retraining needed."
    - "AutoGuidance: a degraded companion checkpoint sharing the exact same architecture family, conditioning, and noise parameterization—typically smaller capacity (e.g., 1/4-1/2 params) trained for ~1/16 of the main model's iterations."
  why_it_stalled: "Guidance Interval is nearly universally free and adopted wherever CFG is used; AutoGuidance sees slightly slower production T2I adoption because storing and evaluating a second separate guide checkpoint increases serving VRAM and deployment complexity vs. simply toggling null-text embeddings on one model."
sources:
  - title: "Applying Guidance in a Limited Interval Improves Sample and Distribution Quality (Guidance Interval)"
    url: "https://arxiv.org/abs/2404.07724"
    kind: paper
  - title: "Guiding a Diffusion Model with a Bad Version of Itself (AutoGuidance)"
    url: "https://arxiv.org/abs/2406.02507"
    kind: paper
---

## Problem & Motivation

Standard **Classifier-Free Guidance (CFG)** (`classifier-free-guidance-and-conditioning-dropout`) extrapolates away from the unconditional model across *every* denoising step:

$$
D_w = D_\text{uncond} + w \cdot (D_\text{cond} - D_\text{uncond})
$$

This produces two classic side effects:
1. **Diversity collapse & oversaturation near `t = 1` (pure noise) and `t = 0` (near clean):** At high noise (`t ≈ 1`), CFG violently shoves trajectories into a tiny handful of canonical layouts, destroying sample diversity (Recall!). At low noise (`t ≈ 0`), fine texture is already determined, so CFG simply cranks contrast and burns highlights.
2. **Entangled unconditional objective:** Pushing away from an *unconditional* model confuses *two* different jobs—following the prompt *and* suppressing blurry/outlier generation errors (which even hurts unconditional models where CFG cannot be used at all!).

## Mechanism & Clean-Room Architecture

### 1. Limited-Interval Guidance (Zero Retraining, Free Speedup!)
Only turn CFG **on** inside an intermediate noise window `[t_lo, t_hi]` (in flow matching `t=0` clean -> `t=1` noise, roughly `t ∈ [0.15, 0.75]` or `[0.25, 0.85]`; in EDM sigma space, tuned `[sigma_lo, sigma_hi]`):
- **Outside the interval:** Set effective guidance `w_eff = 1.0` and **skip the unconditional forward pass entirely** (saving `20%–40%` total inference NFE!).
- **Inside the interval:** Apply standard CFG (or AutoGuidance) at full strength `w`!

### 2. AutoGuidance ("Guide with a Bad Version of Itself")
Instead of subtracting an *unconditional* prediction `D_θ(x, t, ∅)`, subtract a **systematically degraded *conditional* prediction** `D_{θ_bad}(x, t, c)` produced by a smaller model and/or earlier training checkpoint (`θ_bad` trained on the exact same data & conditioning `c`!):

$$
D_\text{auto}(x, t, c) = D_{\theta_\text{bad}}(x, t, c) + w \cdot \big(D_{\theta_\text{main}}(x, t, c) - D_{\theta_\text{bad}}(x, t, c)\big)
$$

Because `θ_bad` makes the *same types of systematic errors* as `θ_main` (only worse—blurrier silhouettes, weaker coherence), extrapolating from `bad -> main` specifically amplifies **perceptual correctness and manifold adherence** without restricting prompt diversity or requiring unconditional dropout!

```python
import torch

@torch.no_grad()
def guided_step_prediction(
    main_model,
    x: torch.Tensor,
    t: torch.Tensor,              # scalar or [B] in [0, 1] (0=clean, 1=noise)
    cond,
    uncond=None,
    bad_model=None,               # optional AutoGuidance degraded model (same cond!)
    guidance_scale: float = 2.5,
    interval: tuple[float, float] = (0.15, 0.80),  # (t_lo, t_hi) for flow time
) -> torch.Tensor:
    """Unified Limited-Interval CFG & AutoGuidance wrapper (Kynkaanniemi / Karras 2024)."""
    t_val = float(t.flatten()[0].item())
    t_lo, t_hi = interval
    in_interval = (t_lo <= t_val <= t_hi) and (guidance_scale != 1.0)

    pred_main = main_model(x, t, cond)
    if not in_interval:
        # Outside guidance interval: skip second forward pass completely!
        return pred_main

    if bad_model is not None:
        # AutoGuidance: compare against degraded version with the EXACT SAME condition
        pred_guide = bad_model(x, t, cond)
    else:
        # Standard CFG: compare against unconditional pass
        pred_guide = main_model(x, t, uncond)

    return pred_guide + guidance_scale * (pred_main - pred_guide)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Mixing `t_lo, t_hi` convention (clean vs. noise!):** Applying `(0.15, 0.80)` is roughly symmetric—*until* you tune an asymmetric window like `(0.1, 0.7)` (skipping early noise `> 0.7`) on a repo where `t = 0` is noise! Verify whether `t = 0` is clean (`SD3/Flux` and canonical `SiT`, `arXiv:2401.08740`) or noise (`JiT`, or certain `SiT` forks) before setting the interval!
- **AutoGuidance "bad" model must share the same error distribution:** Using a completely different architecture family (e.g., guiding a DiT with a random CNN) or an *over-degraded* step-100 checkpoint gives random/adversarial noise directions rather than aligned error correction. Karras et al. recommend a **smaller model (same family, e.g., `XS`/`S` guiding `XL`/`XXL`) trained for roughly `1/16` (or `~1/8–1/4`) of the main model's iterations**!
- **Don't forget to scale `w` upward slightly with Guidance Intervals:** Turning guidance off near `t = 1` removes early layout forcing, so the optimal `w` *inside* the mid-noise interval is often slightly higher (`1.2×–1.5×`) than full-range CFG—yet yields strictly better FID *and* Recall!
- **Saving an early checkpoint costs zero extra training:** Even if you don't train a smaller `XS` guide model, **simply keeping an early checkpoint (`T/16` to `T/8` steps)** from your main run lets you run a practical checkpoint-only AutoGuidance ablation for free! (Just account for the extra VRAM during serving.)
- **AutoGuidance skips prompt amplification on unconditional tasks:** For unconditional models, AutoGuidance works out of the box. For text-to-image where *strong prompt following* is also desired, practitioners sometimes combine mild AutoGuidance with mild CFG (or keep prompt-adherence CFG inside a limited interval).

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| Guidance interval (flow `t=0` clean) | `[0.15, 0.80]` (sweep `t_lo ∈ [0, 0.3]`, `t_hi ∈ [0.65, 0.9]`) | Turning off high-`t` guidance restores diversity; turning off low-`t` avoids burn |
| Guidance scale `w` (with interval) | `1.5–4.0` (ImageNet DiT/EDM2); `3.5–7.5` (T2I) | Sweep `w` on your exact interval since off-interval steps use `w = 1.0` |
| AutoGuidance `bad_model` | Smaller sibling trained `~T/16` steps (or same model at `~T/8`) | Same architecture family, dataset, and parameterization |
| Inference speedup | Skip guide pass outside `[t_lo, t_hi]` | Saves `20%–40%` sampling FLOPs for free! |

## 100-Step Smoke Test

- **Interval gating check:** Print which sampling steps execute `2` NFEs vs `1` NFE across a 25-step trajectory; verify pure `1`-NFE execution at step 0 (`t ≈ 1`) and final steps (`t ≈ 0`).
- **AutoGuidance alignment check:** On 10 validation batches, verify cosine similarity between `(pred_main - pred_bad)` and `(target - pred_bad)` is positive across intermediate `t` (`pred_main` is strictly closer to truth than `pred_bad`!).
- **Diversity sanity check:** Generate 16 samples from the same prompt/class with `interval=(0, 1)` vs `interval=(0.2, 0.75)`—variance/diversity of layouts should rise noticeably without losing object sharpness!

## When NOT to Use

- **1-step distilled / MeanFlow / sCM generators:** Limited-interval guidance and two-model AutoGuidance require multiple sampling steps (though CFG/interval targets can be distilled *into* the student during training!).
- **Memory-constrained edge deployment (AutoGuidance only):** Serving two full model weights simultaneously (`main` + `bad`) can blow tight GPU/device RAM; use **Guidance Interval** alone with standard single-model CFG instead.
