---
id: flow-matching-non-ar-speech-synthesis
name: "Alignment-Free Flow-Matching & Masked-Semantic Non-AR Speech Synthesis (Voicebox / E2-TTS / F5-TTS / MaskGCT / CosyVoice)"
category: audio-speech
modalities:
  - audio
  - multimodal
era: 2023
summary: "Eliminates brittle phone-level duration predictors and monotonic alignment search by casting zero-shot TTS as masked speech infilling trained with Conditional Flow Matching / DiT over filler-padded text sequences (Voicebox, E2-TTS, F5-TTS), or decoupling alignment-free semantic token prediction from flow-matching acoustic decoding (MaskGCT, CosyVoice)."
optimizes:
  - downstream-inference
  - sample-efficiency
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Voicebox
  - E2 TTS
  - F5-TTS
  - Sway Sampling
  - MaskGCT
  - CosyVoice
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
  - long-context-degradation
edges:
  requires:
    - rectified-flow-and-logit-normal-sampling
  synergizes_with:
    - dit-and-mmdit-adaln-zero
    - classifier-free-guidance-and-conditioning-dropout
    - whisper-and-w2v-bert-speech-pretraining
  conflicts_with: []
  evolved_from:
    - rectified-flow-and-logit-normal-sampling
observations:
  - source_label: "Voicebox (Le et al., Meta AI, NeurIPS 2023)"
    date: "2023-06"
    scale:
      params_total: "~330M audio model (plus separate duration predictor)"
      precision: "fp16/bf16"
    outcome: positive
    metric: "zero_shot_tts_wer_and_speed"
    delta: "Demonstrated fast non-AR conditional flow-matching speech infilling with significantly higher inference speed than autoregressive audio LMs"
    notes: "Required frame-aligned phoneme durations, which E2-TTS and F5-TTS subsequently eliminated."
    source_url: "https://arxiv.org/abs/2306.15687"
    locator: "Section 2-4"
  - source_label: "E2 TTS (Eskimez et al., Microsoft, 2024)"
    date: "2024-06"
    scale:
      params_total: "Transformer with U-Net skip connections"
      precision: "bf16"
    outcome: positive
    metric: "alignment_free_zero_shot_tts"
    delta: "Removed phoneme-level duration predictors and grapheme-to-phoneme pipelines completely by padding raw character sequences with filler tokens to match mel length"
    notes: "Pure text-padding simplified the training stack dramatically but exhibited slower convergence on hard text-audio alignment than F5-TTS."
    source_url: "https://arxiv.org/abs/2406.18009"
    locator: "Section 2-3"
  - source_label: "F5-TTS (Chen et al., SJTU, 2024)"
    date: "2024-10"
    scale:
      params_total: "~336M DiT + ConvNeXt text refiner"
      precision: "bf16"
    outcome: positive
    metric: "wer_similarity_and_convergence"
    delta: "Added ConvNeXt V2 text refinement before padding concatenation and inference-time Sway Sampling, accelerating alignment convergence and improving zero-shot intelligibility and RTF over E2 TTS"
    notes: "Established ConvNeXt-refined filler-padded DiT flow matching as the dominant open non-AR TTS baseline."
    source_url: "https://arxiv.org/abs/2410.06885"
    locator: "Section 3-4"
  - source_label: "MaskGCT (Wang et al., 2024) & CosyVoice / CosyVoice 2 (Du et al., Alibaba, 2024)"
    date: "2024-12"
    scale:
      params_total: "Two-stage semantic + acoustic/flow-matching stacks"
      precision: "bf16"
    outcome: positive
    metric: "zero_shot_wer_and_robustness"
    delta: "Decoupled alignment-free semantic token prediction from acoustic flow-matching decoding, lowering WER and eliminating duration-estimation errors on difficult punctuation and long utterances"
    notes: "CosyVoice uses supervised semantic tokens; MaskGCT uses masked generative semantic prediction followed by acoustic reconstruction."
    source_url: "https://arxiv.org/abs/2412.10117"
    locator: "Section 2-4"
assumptions:
  relies_on:
    - "Reasonable total utterance duration estimate at inference time for filler-padded non-AR models (E2/F5-TTS)"
    - "High-quality neural vocoder (e.g., Vocos/BigVGAN) mapping predicted mel spectrograms back to waveform"
  why_it_stalled: "Pure filler-padded non-AR TTS has no built-in stopping token, so extreme length ratios, pauses, or out-of-domain punctuation can trigger skipped/repeated words or unnatural speaking rates—pushing newer production stacks toward two-stage semantic-LM + flow-matching decoders (CosyVoice 2)."
sources:
  - title: "Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale"
    url: "https://arxiv.org/abs/2306.15687"
    kind: paper
  - title: "E2 TTS: Embarrassingly Easy Fully Non-Autoregressive Zero-Shot TTS"
    url: "https://arxiv.org/abs/2406.18009"
    kind: paper
  - title: "F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching"
    url: "https://arxiv.org/abs/2410.06885"
    kind: paper
  - title: "MaskGCT: Zero-Shot Text-to-Speech with Masked Generative Codec Transformer"
    url: "https://arxiv.org/abs/2409.00750"
    kind: paper
  - title: "CosyVoice: A Scalable Multilingual Zero-shot Text-to-Speech Synthesizer based on Supervised Semantic Tokens"
    url: "https://arxiv.org/abs/2407.05407"
    kind: paper
  - title: "CosyVoice 2: Scalable Streaming Speech Synthesis with Large Language Models"
    url: "https://arxiv.org/abs/2412.10117"
    kind: paper
---

## Problem & Motivation

Zero-shot TTS historically split into two fragile camps:
- **Classic non-AR TTS (FastSpeech/Voicebox):** Fast parallel decoding, but requires a forced aligner (MFA), grapheme-to-phoneme (G2P) frontend, and an explicit **phone-level duration predictor**—breaking down on multilingual text, code-switching, and expressive prosody.
- **Autoregressive discrete audio LMs (VALL-E style):** Alignment-free, but slow token-by-token decoding with catastrophic error accumulation (hallucinated loops, skipped phrases, or early EOS cutoffs).

**Alignment-free flow matching** resolves this by treating TTS as **masked speech infilling** with a straight-line Conditional Flow Matching (CFM) vector field:
- **E2-TTS & F5-TTS:** Concatenate raw character tokens padded with filler tokens `[FILL]` to match the target mel length directly with the masked audio sequence, letting a DiT discover alignment implicitly via self-attention.
- **MaskGCT & CosyVoice 1/2:** Split the problem into two stages—an alignment-free semantic-token model (masked generative transformer or LLM with supervised ASR semantic tokens) followed by a conditional flow-matching decoder rendering speaker-conditioned mel spectrograms.

## Mechanism & Clean-Room Architecture

In the canonical **F5-TTS** masked infilling CFM recipe:
1. **Sequence Preparation:** Given mel frames `x_1 ∈ R^{T × F}` and character/pinyin sequence `c` (`L ≤ T`), pad `c` with filler tokens to length `T`. Optionally pass the padded text embeddings through a lightweight **ConvNeXt V2 stack** (F5-TTS) so local character n-grams align smoothly with mel frames before entering the DiT.
2. **Infilling Mask:** Sample a contiguous span mask `m ∈ {0, 1}^T` (e.g., masking 70–100% of frames during training; at inference, `m=0` for the reference prompt and `m=1` for the target speech).
3. **Optimal-Transport Flow Interpolation:** Sample `t ∈ [0, 1]` and Gaussian noise `x_0 ~ N(0, I)`. Form `x_t = (1 - t) x_0 + t x_1` and target velocity `u_t = x_1 - x_0`.
4. **Conditioning & CFG Dropout:** Feed `[x_t, (1 - m) * x_1, z_text]` concatenated along channels into a DiT with RoPE. Apply random dropout independently to both text and masked-audio context for Classifier-Free Guidance (CFG).
5. **Masked Velocity Loss:** Regress `|| v_θ(x_t, x_ctx, z_text, t) - (x_1 - x_0) ||_2^2` strictly on masked frames `m = 1`.
6. **Sway Sampling (Inference):** Bias ODE integration timesteps non-uniformly toward `t → 0` (early coarse structure/alignment steps) using `t_sway = t + s * (cos(π t / 2) - 1 + t)` with negative coefficient `s` (e.g., `s = -1.0`), drastically improving alignment faithfulness at low NFE (16–32 steps).

```python
import math
import torch
import torch.nn.functional as F

def sway_schedule(n_steps: int, s: float = -1.0, device="cuda") -> torch.Tensor:
    """F5-TTS Sway Sampling: concentrates ODE steps near t=0 for cleaner text alignment."""
    t = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    if s != 0.0:
        t = t + s * (torch.cos(math.pi * 0.5 * t) - 1.0 + t)
    return t.clamp(0.0, 1.0)

def f5_cfm_infill_loss(dit, text_refiner, x1: torch.Tensor, text_ids: torch.Tensor,
                       mask: torch.Tensor, cfg_drop_prob: float = 0.2):
    # x1: [B, T, F] target mel, text_ids: [B, T] filler-padded to T, mask: [B, T] bool (True=predict)
    B, T, _ = x1.shape
    t = torch.rand(B, device=x1.device)
    x0 = torch.randn_like(x1)
    t_view = t.view(B, 1, 1)
    xt = (1.0 - t_view) * x0 + t_view * x1
    target_v = x1 - x0

    x_ctx = torch.where(mask.unsqueeze(-1), torch.zeros_like(x1), x1)
    # Apply CFG dropout independently to prompt context & text
    drop_all = torch.rand(B, 1, 1, device=x1.device) < cfg_drop_prob
    drop_ctx = (torch.rand(B, 1, 1, device=x1.device) < 0.3) | drop_all
    x_ctx = torch.where(drop_ctx, torch.zeros_like(x_ctx), x_ctx)
    text_emb = text_refiner(text_ids, drop_mask=drop_all.squeeze(-1).squeeze(-1))

    pred_v = dit(torch.cat([xt, x_ctx, text_emb], dim=-1), t)
    err = (pred_v.float() - target_v.float()).pow(2).mean(dim=-1)      # [B, T]
    return (err * mask.float()).sum() / mask.float().sum().clamp(min=1.0)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Filler-Pad Length Mismatch Causes Word Drops or Repeats:** In single-stage E2/F5-TTS, the model *must* fit the entire text into the user-specified target duration `T_target`. If `T_target` is estimated purely from character ratio on text with digits, URLs, or long dramatic pauses, the model speeds up unnaturally or drops/repeats syllables. Always normalize numbers/abbreviations first and compute duration ratios relative to the *reference prompt's speaking rate*.
- **Unrefined Raw Text Padding Converges Slowly:** E2-TTS's pure character padding forces the DiT layers to spend early capacity learning local character-to-frame smoothing and alignment simultaneously. Adding a shallow ConvNeXt V2 text refiner (F5-TTS) drastically stabilizes alignment before DiT attention kicks in.
- **Supervised Semantic Tokens Trade Spontaneity for WER:** CosyVoice's ASR-supervised semantic tokens give markedly lower zero-shot WER and cleaner streaming than unconstrained acoustic tokens, at the cost of slightly flattening non-verbal spontaneity (laughter, sighs, extreme pitch excursions).
- **Separate CFG Drop for Context vs. Text:** Dropping only `(context + text)` jointly makes speaker-style conditioning hard to separate from text adherence; dropping audio prompt context slightly more frequently encourages better zero-shot timbre fidelity and generalization to unseen speakers.

## Knobs & Hyperparameters

| Knob | Safe Default | Notes |
| --- | --- | --- |
| `mask_ratio` (train) | `0.7 – 1.0` span | Always leave some unmasked prompt context on most batches so the DiT learns in-context voice cloning. |
| `cfg_strength` (eval) | `2.0` | Higher values sharpen intelligibility/WER but add metallic vocoder artifacts. |
| `sway_coeff` (`s`) | `-1.0` | Negative `s` shifts ODE steps earlier (`t≈0`); tune per NFE budget (`16–32` steps). |
| `nfe_steps` | `16 – 32` | Euler/midpoint ODE solver; `16` steps is often real-time friendly with Sway Sampling. |
| `cfg_drop_prob` | `0.2` (joint) / `0.3` (audio) | Essential for clean CFG scaling at inference. |
| `text_len_limit` | `L_text ≤ T_mel` | Pad short text with `[FILL]` tokens; truncate or split ultra-long prompts exceeding max chunk length. |

## 100-Step Smoke Test

1. **Overfit Single Utterance (Prompt + Text Alignment):** Run 100–200 steps on 1 speaker clip masked over the last 70% of frames. Inspect predicted mel spectrogram attention/reconstruction: verify energy onset aligns monotonically with text position (no mirrored/collapsed flat bands).
2. **Verify Loss Masking:** Assert zero gradient contribution from unmasked prompt frames (`m = 0`) when comparing masked loss against full-sequence MSE.
3. **Check `sway_schedule` Bounds:** Confirm `t[0] == 0.0`, `t[-1] == 1.0`, and `t` is strictly monotonically increasing for `s = -1.0`.

## When NOT to Use

- **When natural speaking rate, pauses, and spontaneous emotion matter more than single-stage simplicity:** Pure filler-padded non-AR models force the caller to guess total duration externally. Prefer a two-stage autoregressive semantic LM + flow-matching decoder (CosyVoice 2) or continuous AR-diffusion (`continuous-speech-lm-ar-diffusion`).
- **When strict ultra-low-latency full-duplex streaming (<200 ms) is required:** Non-AR whole-utterance infilling needs the target text chunk up front; use chunked streaming semantic models (`full-duplex-streaming-speech-moshi`).
