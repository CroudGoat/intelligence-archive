---
id: delay-pattern-and-hierarchical-audio-lm
name: Multi-Codebook Audio Autoregression (MusicGen Delay Pattern & Moshi RQ Depth Transformer)
category: audio-speech
modalities:
  - audio
  - multimodal
era: 2023
summary: "Solves the Q-codebook sequence-length explosion of RVQ audio tokens (8 codebooks x 50Hz = 400 tokens/s) by either staggering codebooks by 1 frame diagonally (MusicGen Delay Pattern) or running a tiny per-frame Depth Transformer vertically over codebooks (RQ-Transformer / Moshi)."
optimizes:
  - systems-throughput
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - MusicGen Delay Pattern
  - Codebook Interleaving
  - RQ-Transformer
  - Depth Transformer
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires:
    - neural-audio-codecs-rvq-mimi
  synergizes_with:
    - full-duplex-streaming-speech-moshi
  conflicts_with:
    - continuous-speech-lm-ar-diffusion
    - single-codebook-semantic-speech-codecs
  evolved_from: []
observations:
  - source_label: "Simple and Controllable Music Generation: MusicGen (Copet et al., Meta, NeurIPS 2023)"
    date: "2023-06"
    scale:
      params_total: "300M / 1.5B / 3.3B (EnCodec 4 codebooks @ 50Hz)"
      precision: "bf16"
    outcome: positive
    metric: "fad_quality_vs_steps_per_second"
    delta: "The 1-step diagonal Delay Pattern matched fully flattened (4x longer) autoregression on music quality (FAD/KLD) while keeping sequence length equal to 1x frame rate (50 steps/s instead of 200 steps/s)!"
    notes: "Showed naive parallel prediction (predicting all Q codebooks independently at step t) degrades audio coherence badly because fine codebooks depend on coarse codebooks at the same frame!"
    source_url: "https://doi.org/10.52202/075280-2066"
    locator: "Section 3.2, Table 1, Figure 1"
  - source_label: "Moshi (Défossez et al., Kyutai — Temporal + Depth Transformer)"
    date: "2024-10"
    scale:
      params_total: "7B Temporal Backbone + lightweight Depth Transformer (Mimi 8 codebooks @ 12.5Hz)"
      precision: "bf16"
    outcome: positive
    metric: "exact_intra_frame_modeling_and_latency"
    delta: "Running a small 6-layer Depth Transformer vertically across the Q=8 codebooks (plus text token) inside each 80ms frame captured exact intra-frame codebook dependencies at ~160ms streaming latency with negligible FLOP overhead vs the 7B Temporal Transformer"
    notes: "Combines the 1x sequence length of Delay Pattern with exact causal intra-frame factorization (RQ-Transformer lineage)."
    source_url: "https://arxiv.org/abs/2410.00037"
    locator: "Section 3.3, Figure 2-3"
sources:
  - title: "Simple and Controllable Music Generation"
    url: "https://doi.org/10.52202/075280-2066"
    kind: paper
  - title: "Moshi: a speech-text foundation model for real-time dialogue"
    url: "https://arxiv.org/abs/2410.00037"
    kind: report
---

## Mechanism

An RVQ codec outputs `Q` discrete tokens `(c_{t,1}, ..., c_{t,Q})` at every frame `t`. Naive flattening (`Q × T` sequence length) blows up `O(S^2)` attention by `Q^2` (`64×` for `Q = 8`!), whereas naive parallel prediction ignores the strict conditional dependence of acoustic residuals `c_{t,2..Q}` on semantic codebook `c_{t,1}`.

Two clean pre-training solutions cut sequence length back down to **`1 × T`**:
1. **Delay Pattern (MusicGen):** Shift codebook `q` right by `q - 1` frames (`[c_{t,1}, c_{t-1,2}, c_{t-2,3}, ...]`), sum their embeddings into one single vector per timestep `t`, and predict all `Q` shifted logits in parallel from the Transformer output—so when predicting `c_{t,q}`, the model has already seen `c_{t,1..q-1}` in the previous steps! (Tiny latency cost: `Q - 1` frames.)
2. **Hierarchical Temporal + Depth Transformer (RQ-Transformer / Moshi):** The big **Temporal Transformer** (`7B`) advances once per frame `t` (summing all `Q` embeddings of frame `t-1`) to emit hidden state `h_t`; a tiny **Depth Transformer** (`~100M`, `L=6` layers, sequence length `Q + 1`!) autoregressively decodes `c_{t,1} -> c_{t,2} -> ... -> c_{t,Q}` conditioned on `h_t` with **zero delay**!

## Minimal Clean-Room Pseudocode

```python
import torch

def apply_musicgen_delay_pattern(codes: torch.Tensor, pad_id: int) -> torch.Tensor:
    # codes: [B, Q, T] -> delayed: [B, Q, T + Q - 1]
    B, Q, T = codes.shape
    delayed = torch.full((B, Q, T + Q - 1), pad_id, dtype=codes.dtype, device=codes.device)
    for q in range(Q):
        delayed[:, q, q : q + T] = codes[:, q, :]
    return delayed
```

## Hyperparameter Knobs & Safe Defaults

- **Semantic vs Acoustic loss weighting (critical Moshi/MusicGen detail!):** Upweight the **semantic codebook `q = 1`** (e.g., `weight = 2.0–10.0` vs `1.0` for acoustic codebooks `q = 2..8`) so gradient updates prioritize intelligibility and coherent phrasing over high-frequency hiss!
- **Delay Pattern vs Depth Transformer choice:** Use **Delay Pattern** for maximum simplicity in offline music/TTS generation (`Q <= 4–8`); use **Temporal + Depth Transformer** (with a `1–2` frame semantic-to-acoustic acoustic delay!) for ultra-low-latency streaming dialogue (`full-duplex-streaming-speech-moshi`).

## 100-Step Smoke Test

- Verify **exact target alignment** after applying `apply_musicgen_delay_pattern` (`pad_id` targets masked with `ignore_index = -100`), and verify that **un-delaying** `delayed` recovers `codes` bit-for-bit before starting training!

## Tradeoffs, Failure Modes & Scale Behavior

- In a Depth Transformer, `c_{t,1..Q}` predictions run sequentially per frame (`Q` tiny steps), but because the Depth Transformer has tiny sequence length `Q <= 16` and runs only on the hidden state `h_t`, its total FLOPs are `< 5%` of the 7B Temporal backbone!
