---
id: full-duplex-streaming-speech-moshi
name: Full-Duplex Multi-Stream Speech Pre-training & Inner Monologue (Moshi)
category: audio-speech
modalities:
  - audio
  - text
  - multimodal
era: 2024
summary: "Models simultaneous user and assistant audio tracks in parallel at 12.5 Hz (zero turn-taking VAD boundaries) while prefixing every assistant audio frame with an aligned time-stamped Inner Monologue text token stream, achieving 160-200ms conversational latency with natural interruptions and backchannels."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Moshi Full-Duplex
  - Inner Monologue Speech LM
  - Dual-Stream Dialogue Pre-training
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires:
    - neural-audio-codecs-rvq-mimi
    - delay-pattern-and-hierarchical-audio-lm
  synergizes_with:
    - interleaved-text-speech-pretraining
  conflicts_with: []
  evolved_from:
    - interleaved-text-speech-pretraining
observations:
  - source_label: "Moshi: A Speech-Text Foundation Model for Real-Time Dialogue (Défossez et al., Kyutai)"
    date: "2024-10"
    scale:
      params_total: "7B Helium backbone + Depth Transformer (7M hours audio + 20K+ hours synthetic multi-stream dialogue, 100K multi-stream post-training steps)"
      precision: "bf16"
    outcome: positive
    metric: "latency_and_spoken_qa_coherence"
    delta: "Achieved 160ms theoretical / 200ms practical full-duplex latency (vs 2-5s for ASR->LLM->TTS cascades); ablations proved the time-aligned Inner Monologue text prefix dramatically improved spoken factual QA, linguistic coherence, and turn-taking overlap!"
    notes: "Key pre-training trick: Stage 1 pre-trains single-stream audio + Inner Monologue on 7M hours of podcasts/monologues, then Stage 2 extends to dual-stream (user + agent) multi-track dialogue!"
    source_url: "https://arxiv.org/abs/2410.00037"
    locator: "Section 3-4, Table 3-5, Figure 3"
  - source_label: "PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models (Roy et al., NVIDIA, 2026)"
    date: "2026-01"
    scale:
      params_total: "Full-duplex conversational speech model (hybrid system prompts)"
    outcome: positive
    metric: "role_adherence_speaker_similarity_and_latency"
    delta: "Extends full-duplex speech models beyond fixed voice/role via hybrid text-role + speech-voice-cloning system prompts trained on synthetic paired conversations, surpassing prior duplex and hybrid LLM systems on extended multi-role Full-Duplex-Bench"
    notes: "See personaplex-role-conditioned-duplex-speech."
    source_url: "https://arxiv.org/abs/2602.06053"
    locator: "Abstract, Sections 2-5"
sources:
  - title: "Moshi: a speech-text foundation model for real-time dialogue"
    url: "https://arxiv.org/abs/2410.00037"
    kind: report
  - title: "PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models"
    url: "https://arxiv.org/abs/2602.06053"
    kind: paper
---

## Mechanism

Turn-based voice pipelines (`VAD → ASR → LLM → TTS`) suffer 2–5 second latency and cannot handle interruptions ("barge-in"), overlapping laughter, or "uh-huh" backchannels. **Moshi's Full-Duplex Multi-Stream Pre-training** removes turn boundaries completely:
1. **Simultaneous Dual Tracks:** At every `80ms` (`12.5 Hz`) frame `t`, the model receives the **user's** `8` Mimi audio tokens (`U_t`) AND its **own** `8` audio tokens (`M_t`) concurrently—predicting `M_t` continuously whether the user is speaking, pausing, or interrupting!
2. **Time-Aligned Inner Monologue (The Secret Weapon):** At every `80ms` frame `t`, **before** the Depth Transformer predicts Moshi's `8` audio codebooks `M_{t,1..8}`, it first predicts a single time-aligned **text token `W_t`** (either the exact word currently starting to be spoken, `<PAD>` during sustained speech, or `<EPAD>` during silence), delayed by `1–2` frames ahead of the acoustic codebooks!
3. **Why Inner Monologue works:** It lets the 7B Temporal Transformer think in crisp text tokens (reusing 100% of its pre-trained text LLM intelligence!) while instantaneously synthesizing aligned speech in the exact same forward pass—and switching the delay direction (`audio -> text`) even gives free streaming ASR!

## Minimal Clean-Room Pseudocode

```python
# Alignment of word-level transcripts onto a 12.5 Hz (80ms) Inner Monologue text grid
def align_words_to_frame_grid(word_events: list[tuple[float, list[int]]], num_frames: int, fps: float = 12.5, pad_id: int = 0):
    # word_events: list of (start_sec, bpe_token_ids)
    grid = [pad_id] * num_frames
    cursor = 0
    for start_sec, tok_ids in word_events:
        f = max(cursor, int(round(start_sec * fps)))
        for tid in tok_ids:
            if f < num_frames:
                grid[f] = tid
                f += 1
        cursor = f
    return grid
```

## Hyperparameter Knobs & Safe Defaults

- **Acoustic delay (`1–2` frames = `80–160ms`):** Giving the Inner Monologue text token `1–2` frames of lead time ahead of acoustic codebooks `2..8` noticeably boosts pronunciation accuracy and coherence at minimal latency cost!
- **Two-stage audio data curriculum:** Real stereo dual-channel human conversations are scarce (~2K–10K hours); pre-train first on millions of hours of mono podcasts (diarized into pseudo-dual-tracks via speaker separation + Whisper word timestamps), then fine-tune on clean stereo/synthetic multi-speaker TTS dialogue!

## 100-Step Smoke Test

- Verify **zero future text leakage** (at frame `t`, the Inner Monologue token `W_t` is generated *before* `M_t`, never peeking at `U_{t+1}`!), and test live barge-in behavior: feeding overlapping user speech tokens while Moshi is mid-sentence should smoothly yield/adapt within `3–5` frames (`240–400ms`).

## Tradeoffs, Failure Modes & Scale Behavior

- **Echo / speaker bleed trap in training data:** If training stereo tracks have acoustic crosstalk (user mic leaking into assistant track), the model learns to echo the user! Enforce strict source separation / clean synthetic stereo separation on Stage 2 dialogue data.
