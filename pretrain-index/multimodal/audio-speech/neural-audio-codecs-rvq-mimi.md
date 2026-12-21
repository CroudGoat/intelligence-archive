---
id: neural-audio-codecs-rvq-mimi
name: Streaming Neural Audio Codecs & Split Semantic-Acoustic RVQ (SoundStream → EnCodec → Mimi 12.5Hz)
category: audio-speech
modalities:
  - audio
  - multimodal
era: 2021
summary: "Compresses 24kHz raw audio into low-frame-rate discrete token streams via causal Residual Vector Quantization (SoundStream/EnCodec), refined in Kyutai's Mimi (12.5 Hz) by distilling WavLM semantics into codebook 1 via a split RVQ so speech LMs model semantics and acoustics at 1.1 kbps."
optimizes:
  - systems-throughput
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - SoundStream
  - EnCodec
  - Mimi Codec
  - Split Semantic-Acoustic RVQ
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - oom-activation-memory
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - delay-pattern-and-hierarchical-audio-lm
    - full-duplex-streaming-speech-moshi
    - interleaved-text-speech-pretraining
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "SoundStream (Zeghidour et al., Google, 2021) & EnCodec (Défossez et al., Meta, 2022)"
    date: "2022-10"
    scale:
      params_total: "Lightweight causal conv encoder-decoder (24kHz-48kHz)"
      precision: "fp32/bf16"
    outcome: positive
    metric: "bitrate_and_mushra_fidelity"
    delta: "Compressed 24kHz speech/music to 1.5-6 kbps via multi-scale STFT adversarial + Residual Vector Quantization (RVQ) at 50-75 Hz, founding discrete audio LM pre-training"
    notes: "Early RVQ codecs suffered from high frame rates (50-75 Hz = 400-600 tokens/sec across 8 codebooks!) and mixed phonetic/acoustic features inside codebook 1."
    source_url: "https://arxiv.org/abs/2210.13438"
    locator: "Section 3-4, Table 1-3"
  - source_label: "Moshi / Mimi Codec (Défossez et al., Kyutai)"
    date: "2024-10"
    scale:
      params_total: "Streaming causal Transformer+Conv codec (24kHz -> 12.5Hz, 8 codebooks)"
      precision: "bf16"
    outcome: positive
    metric: "frame_rate_and_semantic_quality"
    delta: "Dropped frame rate to 12.5 Hz (80ms frames, 1.1 kbps) while adding a split-RVQ semantic codebook distilled from WavLM, enabling real-time 7B speech LM modeling with strong phonemic intelligibility AND natural voice fidelity"
    notes: "Critical architectural fix: putting the WavLM semantic distillation on a PARALLEL split VQ branch (not naive sequential RVQ level 1!) prevented semantic loss from hurting acoustic waveform reconstruction!"
    source_url: "https://arxiv.org/abs/2410.00037"
    locator: "Section 3.2, Table 1-2"
sources:
  - title: "Moshi: a speech-text foundation model for real-time dialogue"
    url: "https://arxiv.org/abs/2410.00037"
    kind: report
  - title: "High Fidelity Neural Audio Compression (EnCodec)"
    url: "https://arxiv.org/abs/2210.13438"
    kind: paper
  - title: "SoundStream: An End-to-End Neural Audio Codec"
    url: "https://doi.org/10.1109/taslp.2021.3129994"
    kind: paper
---

## Mechanism

Raw 24 kHz audio contains `24,000` samples per second—impossible to feed directly into an autoregressive Transformer. **Streaming Neural Audio Codecs** downsample audio via causal strided convolutions (+ causal Transformer bottlenecks in Mimi) to a low frame rate `f` (`12.5–50 Hz`), then discretize each frame vector `z_t` into `Q` discrete token IDs via **Residual Vector Quantization (RVQ)**:
1. Quantizer `q = 1` picks the nearest codebook vector `c_1` to `z_t` and computes residual `r_1 = z_t - c_1`.
2. Quantizer `q = 2` quantizes `r_1`, and so on across `Q = 8` codebooks (with **quantizer dropout** during codec training so any prefix `1..k` decodes cleanly!).
3. **Mimi's Split-RVQ Breakthrough (2024):** Distilling self-supervised speech semantics (WavLM cosine loss) directly into RVQ level-1 forces acoustic information out of level-1 and degrades reconstruction. Mimi splits the bottleneck into **two parallel branches**: a 1-level **Semantic VQ** (distilled from WavLM) plus a parallel 7-level **Acoustic RVQ**, summed back together before the decoder—yielding both crisp linguistic tokens AND studio-quality 12.5 Hz streaming audio!

## Minimal Clean-Room Pseudocode

```python
import torch

def rvq_encode_step(z: torch.Tensor, codebooks: list[torch.Tensor]):
    # z: [B, T, D], codebooks: list of [K, D]
    residual = z
    indices, quantized_sum = [], torch.zeros_like(z)
    for cb in codebooks:
        # Nearest codebook entry by L2 distance
        dists = torch.cdist(residual.float(), cb.float())
        idx = dists.argmin(dim=-1)
        q = cb[idx]
        quantized_sum = quantized_sum + q
        residual = residual - q
        indices.append(idx)
    # Straight-Through Estimator preserves gradients into encoder
    z_q = z + (quantized_sum - z).detach()
    return z_q, torch.stack(indices, dim=-1)  # indices: [B, T, Q]
```

## Hyperparameter Knobs & Safe Defaults

- **Frame rate `f`:** **`12.5 Hz`–`25 Hz`** (Mimi = `12.5 Hz`, `80ms` frames, `K = 2,048` per codebook) is the modern sweet spot—low enough that a 60-second audio clip is only `750` temporal steps!
- **EMA codebook updates + dead-code expiry:** Update VQ codebooks via EMA (`decay = 0.99`) and re-initialize unused dead codebook vectors from random active encoder vectors every batch to prevent VQ codebook collapse!
- **Strictly causal convolutions & attention:** Never use non-causal padding inside a codec meant for streaming/duplex dialogue; non-causal lookahead adds irreversible buffering latency!

## 100-Step Smoke Test

- Check **codebook perplexity / utilization** across all `Q` levels (healthy codebooks use `> 85%` of entries with high entropy; `< 30%` signals codebook collapse!), and verify causal streaming invariance (appending future audio must change past frame tokens by exact `0`).

## Tradeoffs, Failure Modes & Scale Behavior

- Pure GAN + multi-scale STFT reconstruction loss optimizes perceptual audio smoothness but requires **semantic distillation (WavLM/HuBERT)** in codebook 1—without semantic alignment, downstream audio LMs waste massive capacity modeling speaker acoustics instead of coherent speech content!
