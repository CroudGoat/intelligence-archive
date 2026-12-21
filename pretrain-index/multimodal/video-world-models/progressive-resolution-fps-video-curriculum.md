---
id: progressive-resolution-fps-video-curriculum
name: Joint Image-Video Pre-training & Progressive Resolution/Duration Curriculum (256p → 480p → 720p/1080p)
category: video-world-models
modalities:
  - video
  - vision
  - world-models
era: 2024
summary: "Pre-trains Video DiTs first on massive low-resolution images + short clips (192p-256p) where 3D attention is 50x cheaper, then progressively scales resolution, aspect buckets, frame count, and Rectified Flow timestep shift s up to 720p/1080p—slashing frontier video training compute by >5x."
optimizes:
  - compute-efficiency
  - systems-throughput
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Progressive Video Curriculum
  - Multi-Resolution Aspect Bucketing
  - Joint Image-Video Pre-training
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - oom-activation-memory
  - low-mfu
edges:
  requires:
    - causal-3d-spatiotemporal-vae
    - rectified-flow-and-logit-normal-sampling
  synergizes_with:
    - 3d-full-attention-and-mrope-video
    - context-parallelism-ring-ulysses
    - qk-norm
  conflicts_with: []
  evolved_from:
    - sequence-length-curriculum
observations:
  - source_label: "Movie Gen (Polyak et al., Meta, 2024) & Wan 2.1 (Alibaba, 2025) & HunyuanVideo (Tencent, 2024)"
    date: "2024-10"
    scale:
      params_total: "13B-30B Video Flow Transformers"
      precision: "bf16/fp8"
    outcome: positive
    metric: "training_compute_and_visual_diversity"
    delta: "Starting with pure text-to-image (T=1) -> low-res 256p video -> 480p -> 720p/1080p (mixed with high-res images throughout) cut total compute >5x while transferring vast visual concept coverage from billions of still images into video"
    notes: "Crucial companion knob: MUST raise Rectified Flow timestep shift s (e.g. s=1 -> 3 -> 5 -> 8-12) at every resolution/duration jump so effective SNR stays matched!"
    source_url: "https://arxiv.org/abs/2410.13720"
    locator: "Section 3.3, Table 2"
sources:
  - title: "Movie Gen: A Cast of Media Foundation Models"
    url: "https://arxiv.org/abs/2410.13720"
    kind: report
  - title: "Wan: Open and Advanced Large-Scale Video Generative Models"
    url: "https://arxiv.org/abs/2503.20314"
    kind: report
  - title: "HunyuanVideo: A Systematic Framework For Large Video Generative Models"
    url: "https://arxiv.org/abs/2412.03603"
    kind: report
---

## Mechanism

Training a `14B` 3D-Full-Attention Video DiT from random initialization directly on 5-second `720p` clips (`~60,000` tokens/clip) is brutally slow (`O(S^2)` attention is `>50×` more expensive than `256p`!) and starves the model of diverse semantic concepts (high-quality captioned video datasets are `10×–100×` smaller than image datasets).

**4-Stage Frontier Video Curriculum (Movie Gen / Wan / HunyuanVideo / Cosmos):**
1. **Stage 0 — Text-to-Image Pre-training (`T = 1`, `256p`):** Learn broad visual semantics, composition, typography, and prompt alignment across billions of images using the exact `causal-3d-spatiotemporal-vae` (`T = 1 → 1`).
2. **Stage 1 — Low-Res Joint Image + Video (`192p–256p`, `5s @ 16fps`):** Introduce motion physics while keeping `20%–30%` still images in every batch (preserving crisp aesthetic quality and concept breadth!).
3. **Stage 2 — Mid-Res Multi-Aspect Bucketing (`480p`, varied durations & aspect ratios):** Group clips of matching `(T, H, W)` into buckets (or pack sequences with `flash_attn_varlen_func`) so GPUs waste zero FLOPs on padding!
4. **Stage 3 — High-Res Aesthetic Cooldown (`720p–1080p`, ultra-curated motion/aesthetic filter):** Turn on `context-parallelism-ring-ulysses`, raise `rectified-flow-and-logit-normal-sampling` timestep shift `s = 5.0–12.0`, and anneal LR (`wsd-schedule`) over the top-5% aesthetic + smooth-motion + rich-caption video subset!

## Minimal Clean-Room Pseudocode

```python
# Resolution + duration aware Flow Matching timestep shift scaling rule
import math

def video_flow_timestep_shift(tokens_current: int, tokens_base: int = 1024, base_shift: float = 1.0) -> float:
    # Scales noise shift s proportional to sqrt(token_count / base_token_count) to hold effective SNR invariant!
    return max(base_shift, base_shift * math.sqrt(tokens_current / tokens_base))
```

## Hyperparameter Knobs & Safe Defaults

- **Motion-score & shot-cut filtering (critical video data curation!):** Before Stage 1, run automated **shot-boundary detection** (splitting clips cleanly at hard cuts so the model doesn't learn random scene jumps!) and **optical-flow motion filtering** (dropping both static slideshow videos AND shaky blurred camera footage).
- **Retain `15%–25%` image batches in Stages 1–3:** Dropping still images completely during video stages causes rapid degradation in text rendering and rare-object fidelity!

## 100-Step Smoke Test

- Right after stepping from `256p → 480p` or `480p → 720p`, verify (a) `qk-norm` keeps max attention logits bounded despite the `4×` sequence jump, (b) `video_flow_timestep_shift` was raised proportionally, and (c) global batch token count (not clip count!) stays balanced so gradient noise scale doesn't jump wildly.

## Tradeoffs, Failure Modes & Scale Behavior

- Without multi-aspect-ratio bucketing balanced across DP ranks, one rank receiving a `720p 10s` clip stalls every other rank waiting on `256p` images (`silent-data-corruption-and-straggler-mitigation`)—always synchronize bucket sampling across DP ranks per step!
