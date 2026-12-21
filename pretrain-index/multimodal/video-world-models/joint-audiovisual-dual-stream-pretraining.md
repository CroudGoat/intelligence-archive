---
id: joint-audiovisual-dual-stream-pretraining
name: "Native Asymmetric Dual-Stream Audio-Visual Foundation Models (LTX-2 & Seedance 2.0)"
category: video-world-models
modalities:
  - video
  - audio
  - multimodal
era: 2026
summary: "Generates synchronized video, speech, foley, and ambient audio jointly in a single foundation model using an asymmetric dual-stream transformer (14B video + 5B audio in open-source LTX-2) coupled by bidirectional cross-attention, cross-modality AdaLN, and modality-CFG—scaled in frontier systems like Seedance 2.0 to 4 input modalities."
optimizes:
  - compute-efficiency
  - downstream-inference
  - sample-efficiency
evidence_tier: T3_production_adopted
aliases:
  - LTX-2
  - Seedance 2.0
  - Asymmetric Dual-Stream Audio-Video DiT
  - modality-CFG
scale_regimes:
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
  - stability
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
  - low-mfu
edges:
  requires:
    - dit-and-mmdit-adaln-zero
    - rectified-flow-and-logit-normal-sampling
  synergizes_with:
    - causal-3d-spatiotemporal-vae
    - joint-audiovisual-and-music-diffusion-pretraining
  conflicts_with: []
  evolved_from:
    - joint-audiovisual-and-music-diffusion-pretraining
observations:
  - source_label: "LTX-2: Efficient Joint Audio-Visual Foundation Model (HaCohen et al., Lightricks, 2026)"
    date: "2026-01"
    scale:
      params_total: "19B asymmetric dual-stream (14B video stream + 5B audio stream)"
      precision: "bf16"
    outcome: positive
    metric: "joint_audiovisual_generation_efficiency"
    delta: "Open-source asymmetric dual-stream transformer coupled via bidirectional audio-video cross-attention with temporal positional embeddings, cross-modality AdaLN, multilingual text encoder, and modality-CFG generates synchronized speech, foley, and ambient audio alongside video"
    notes: "Allocates capacity asymmetrically to reflect video's higher spatial-temporal entropy compared to 1D audio."
    source_url: "https://arxiv.org/abs/2601.03233"
    locator: "Abstract, Sections 2-5"
  - source_label: "Seedance 2.0: Advancing Video Generation for World Complexity (ByteDance Seedance Team, 2026)"
    date: "2026-04"
    scale:
      params_total: "Frontier unified multimodal audio-video model (+ Fast variant)"
    outcome: positive
    metric: "multimodal_reference_av_generation"
    delta: "Supports 4 input modalities (text, image, audio, video) for native 4-15 s 480p/720p joint audio-video generation, accepting up to 3 reference videos, 9 images, and 3 audio clips"
    notes: "Closed-weight frontier benchmark demonstrating unified multi-reference native audio-video generation."
    source_url: "https://arxiv.org/abs/2604.14148"
    locator: "Abstract, Sections 1-4"
assumptions:
  relies_on:
    - "Frame-accurate wall-clock timestamp alignment between video latent frames and audio latent frames"
    - "Independent conditioning dropout for text and cross-modal audio/video streams to support modality-CFG"
  why_it_stalled: "Symmetric MMDiT streams waste massive capacity on the lower-dimensional audio branch or starve video capacity, while silent video generators require brittle post-hoc foley dubbing pipelines."
sources:
  - title: "LTX-2: Efficient Joint Audio-Visual Foundation Model"
    url: "https://arxiv.org/abs/2601.03233"
    kind: paper
  - title: "Seedance 2.0: Advancing Video Generation for World Complexity"
    url: "https://arxiv.org/abs/2604.14148"
    kind: paper
---

## Mechanism

Post-hoc video-to-audio pipelines (`joint-audiovisual-and-music-diffusion-pretraining`) synthesize sound *after* pixels are fixed, preventing audio cues (speech cadence, off-screen events, musical beat) from shaping visual motion. **Asymmetric Dual-Stream Audio-Visual Transformers (`LTX-2`)** pre-train video and audio jointly while keeping compute proportional to each modality's dimensionality:

1. **Asymmetric dual streams:** Allocate a much wider backbone to video than to audio (`14B` video + `5B` audio in open-source `LTX-2`), avoiding wasted FLOPs on symmetric audio blocks.
2. **Bidirectional cross-attention + temporal positional embeddings:** Couple both streams in every block (or periodic coupling layers) with wall-clock temporal positional embeddings so lip sync, footsteps, and room acoustics align in both directions.
3. **Cross-modality AdaLN & `modality-CFG`:** Share timestep conditioning via cross-modality AdaLN, and drop text and cross-modal streams independently during training so inference can tune prompt guidance and audiovisual coupling separately.

Frontier unified models (`Seedance 2.0`) generalize this paradigm to accept **4 input modalities** (`text`, `image`, `audio`, `video`) and multiple reference clips simultaneously for controllable native audio-video generation.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn

class AsymmetricAVCrossAttn(nn.Module):
    """LTX-2 style bidirectional coupling between wide video stream and narrower audio stream."""
    def __init__(self, d_video: int, d_audio: int, d_shared: int, n_heads: int = 4):
        super().__init__()
        self.v2a_q = nn.Linear(d_audio, d_shared)
        self.v2a_kv = nn.Linear(d_video, d_shared)
        self.a2v_q = nn.Linear(d_video, d_shared)
        self.a2v_kv = nn.Linear(d_audio, d_shared)
        self.attn = nn.MultiheadAttention(d_shared, n_heads, batch_first=True)
        self.out_a = nn.Linear(d_shared, d_audio)
        self.out_v = nn.Linear(d_shared, d_video)
        nn.init.zeros_(self.out_a.weight)
        nn.init.zeros_(self.out_a.bias)
        nn.init.zeros_(self.out_v.weight)
        nn.init.zeros_(self.out_v.bias)

    def forward(self, v: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a_ctx, _ = self.attn(self.v2a_q(a), self.v2a_kv(v), self.v2a_kv(v), need_weights=False)
        v_ctx, _ = self.attn(self.a2v_q(v), self.a2v_kv(a), self.a2v_kv(a), need_weights=False)
        return v + self.out_v(v_ctx), a + self.out_a(a_ctx)

def modality_cfg(
    cond_pred: torch.Tensor,
    uncond_txt: torch.Tensor,
    uncond_other: torch.Tensor,
    s_txt: float = 4.0,
    s_mod: float = 2.0,
) -> torch.Tensor:
    return uncond_txt + s_txt * (cond_pred - uncond_txt) + s_mod * (cond_pred - uncond_other)
```

## Hyperparameter Knobs & Safe Defaults

- **Video-to-audio capacity ratio:** Roughly `~2.5×–3×` parameter allocation toward video (`14B:5B` in `LTX-2`) preserves visual fidelity without starving speech/foley modeling.
- **Zero-init coupling projections:** Initialize bidirectional cross-attention output projections to zero so pretrained single-modality video/audio weights start undisturbed at step 0.
- **Independent CFG dropout (`s_txt`, `s_mod`):** Balance prompt adherence separately from cross-modal synchronization; excessive `s_mod` can over-sharpen audio transients or freeze subtle motion.

## 100-Step Smoke Test

- Verify step-0 identity behavior: with zero-initialized `out_v`/`out_a`, confirm `AsymmetricAVCrossAttn(v, a)` returns `(v, a)` identically.
- Check wall-clock timestamp alignment between video latent frames and audio latent frames on a clip with a sharp percussive event (clap/impact) before scaling full pre-training.

## Tradeoffs, Failure Modes & Scale Behavior

- **Synchronization drift on corrupted datasets:** Silent clips, dubbed audio tracks, or mismatched frame rates in web corpora teach the cross-attention layers to ignore temporal coupling—aggressive audio-video sync filtering is mandatory.
- **Inference cost of `modality-CFG`:** Evaluating additional unconditional branches increases per-step NFE cost unless folded into few-step distillation.
