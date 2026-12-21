---
id: personaplex-role-conditioned-duplex-speech
name: "Role- & Voice-Conditioned Full-Duplex Speech (PersonaPlex)"
category: audio-speech
modalities:
  - audio
  - text
  - multimodal
era: 2026
summary: "Extends full-duplex streaming speech-to-speech models beyond a single fixed assistant persona by conditioning on hybrid system prompts (text role instructions plus an audio voice-cloning sample), trained on large-scale synthetic paired prompt/conversation data generated with open LLMs and TTS models."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - PersonaPlex
  - Role-Conditioned Duplex Speech
  - Voice-Prompted Full-Duplex
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - stability
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires:
    - full-duplex-streaming-speech-moshi
  synergizes_with:
    - interleaved-text-speech-pretraining
    - neural-audio-codecs-rvq-mimi
  conflicts_with: []
  evolved_from:
    - full-duplex-streaming-speech-moshi
observations:
  - source_label: "PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models (Roy et al., NVIDIA, 2026)"
    date: "2026-01"
    scale:
      params_total: "Full-duplex conversational speech model (hybrid system prompts)"
      precision: "bf16"
    outcome: positive
    metric: "role_adherence_speaker_similarity_and_latency"
    delta: "Surpassed prior duplex speech models and hybrid LLM speech systems on role adherence, speaker similarity, conversational latency, and naturalness on an extended multi-role Full-Duplex-Bench"
    notes: "Trained on large-scale synthetic paired prompt and user-agent conversation data generated with open-source LLMs and TTS models."
    source_url: "https://arxiv.org/abs/2602.06053"
    locator: "Abstract, Sections 2-5"
assumptions:
  relies_on:
    - "A low-latency dual-stream full-duplex backbone (Moshi-style parallel user and assistant tracks)"
    - "Diverse synthetic paired (text role prompt, voice sample, full-duplex dialogue) corpora covering multi-turn interruptions and role constraints"
  why_it_stalled: "First-generation full-duplex speech models baked a single fixed voice and assistant persona into weights, forcing teams to choose between slow turn-based ASR->LLM->TTS cascades (controllable) and rigid fixed-persona duplex models (low latency)."
sources:
  - title: "PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models"
    url: "https://arxiv.org/abs/2602.06053"
    kind: paper
---

## Mechanism

Prior full-duplex streaming models (`full-duplex-streaming-speech-moshi`) eliminated turn-taking latency (`~160–200 ms`) but locked the deployed system into **one fixed voice and one fixed persona**. **`PersonaPlex`** unlocks steerable, real-world full-duplex dialogue through **hybrid system prompts**:

1. **Text role conditioning:** Inject natural-language persona instructions (tone, policy, domain role such as customer service agent) as a text prefix stream before live audio frames begin.
2. **Speech voice-cloning prefix:** Pair the role text with a short reference audio clip encoded through the same streaming neural audio codec, anchoring timbre and prosody without retraining per voice.
3. **Synthetic paired prompt/dialogue corpus:** Because real stereo dual-channel dialogues rarely include varied role instructions and paired voice references, generate large-scale paired `(role_prompt, voice_sample, multi-stream_conversation)` training episodes using open-source LLMs and TTS models.

## Minimal Clean-Room Pseudocode

```python
def build_hybrid_duplex_prompt(
    role_text_ids: list[int],
    voice_codec_frames: list[list[int]],
    role_sep_id: int = 1,
    voice_sep_id: int = 2,
) -> dict:
    """PersonaPlex-style hybrid prompt combining text role instructions with voice-clone audio prefix."""
    return {
        "text_prefix": [role_sep_id, *role_text_ids],
        "voice_prefix_frames": voice_codec_frames,
        "voice_marker": voice_sep_id,
        "num_voice_frames": len(voice_codec_frames),
    }
```

## Hyperparameter Knobs & Safe Defaults

- **Voice-prompt diversity:** Sample wide speaker timbre, accent, and speaking-rate diversity during synthetic TTS generation so voice conditioning generalizes to unseen enrollment clips without drifting into memorized speakers.
- **Role-adherence evaluation:** Evaluate beyond generic assistant chat using multi-role scenarios (e.g., the extended `Full-Duplex-Bench` customer-service tasks) measuring **both** role fidelity and natural barge-in latency simultaneously.
- **Prompt length vs. latency:** Pre-compute KV states for the hybrid `(role_text, voice_prefix)` prompt before the user speaks so live turn latency stays comparable to unprompted duplex baselines.

## 100-Step Smoke Test

- Feed two contrasting `(role_prompt, voice_sample)` pairs into the same checkpoint against identical user audio; verify distinct speaker similarity and prompt-consistent text/speech behavior with zero crosstalk leakage from the voice-enrollment clip into generated replies.

## Tradeoffs, Failure Modes & Scale Behavior

- **Synthetic TTS artifacts:** Poor or overly sterile TTS dialogue synthesis degrades natural backchannels, laughter, and overlap prosody compared to real stereo human conversations; mix real conversational data with synthetic role-conditioned dialogues.
- **Voice-cloning safety:** Conditioning arbitrary voice samples in low-latency speech models requires deployment-time consent and spoofing safeguards.
