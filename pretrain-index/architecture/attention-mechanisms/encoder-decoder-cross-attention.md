---
id: encoder-decoder-cross-attention
name: "Encoder-Decoder Cross-Attention & Span-Corruption Architecture (T5 / UL2)"
category: attention-mechanisms
modalities:
  - text
  - multimodal
  - audio
era: 2017
summary: "Pairs a bidirectional self-attention encoder with an autoregressive causal decoder connected via cross-attention layers (Q from decoder, K/V from encoder states), unlocking full bidirectional prompt conditioning that remains strong for translation, reranking, speech ASR, and multimodal conditioning."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Encoder-Decoder
  - Cross-Attention
  - T5 Architecture
  - Seq2Seq Transformer
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - t5-relative-position-bias
    - span-corruption-and-ul2-denoising
    - grouped-query-attention
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5, Raffel et al., 2020)"
    date: "2019-10"
    scale:
      params_total: "60M-11B"
      tokens: "34B-1T (C4)"
    outcome: positive
    metric: "downstream_nlp_transfer"
    delta: "Encoder-decoder architecture paired with span corruption outperformed decoder-only and prefix-LM baselines at matched parameter/FLOP budgets on classification, QA, summarization, and translation benchmarks"
    notes: "Showed bidirectional attention over inputs provides a strong inductive bias for conditional text-to-text tasks, though total parameter count doubles for equal depth."
    source_url: "https://arxiv.org/abs/1910.10683"
    locator: "Section 3.2, Table 2"
  - source_label: "UL2: Unifying Language Learning Paradigms (Tay et al., Google, 2022)"
    date: "2022-05"
    scale:
      params_total: "20B"
      tokens: "1T (C4)"
    outcome: positive
    metric: "few_shot_and_finetuned_transfer"
    delta: "Combining encoder-decoder cross-attention with Mixture-of-Denoisers (R/S/X-denoisers) and mode-switching prefixes closed much of the zero-shot/few-shot prompting gap with decoder-only LLMs"
    source_url: "https://arxiv.org/abs/2205.05131"
    locator: "Section 3-5, Table 1-4"
assumptions:
  relies_on:
    - "Clean separation between conditioning input (encoder sequence) and generated target (decoder sequence)"
    - "Training objective that utilizes bidirectional encoder representations (e.g., span corruption, UL2, or paired ASR/translation)"
  why_it_stalled: "For open-ended multi-turn chat and frontier code/agentic LLMs, pure decoder-only models won on operational simplicity, unified KV caching across turns, zero-shot prompting flexibility, and uniform distributed load balancing."
sources:
  - title: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer"
    url: "https://arxiv.org/abs/1910.10683"
    kind: paper
  - title: "UL2: Unifying Language Learning Paradigms"
    url: "https://arxiv.org/abs/2205.05131"
    kind: paper
---

## Problem & Motivation

In pure causal decoder-only Transformers, prompt tokens can only attend *leftward*, forcing early tokens in a source document, image patch grid, or audio spectrogram to be encoded without seeing the rest of the input. In tasks with a natural source→target boundary (translation, document summarization, ASR like Whisper, multimodal image/video conditioning, reranking), **encoder-decoder cross-attention** unlocks full bidirectional representation learning on the conditioning input while keeping autoregressive generation strictly causal.

## Mechanism & Clean-Room Architecture

Each decoder layer contains **three** sublayers instead of two:
1. **Causal Self-Attention:** `Q, K, V` projected from decoder hidden states `x_dec`, masked causally.
2. **Cross-Attention:** `Q` projected from `x_dec`, while `K` and `V` are projected from the *final* bidirectional encoder hidden states `h_enc` (with padding mask only—no causal mask). Notice that during autoregressive decode, `K_cross, V_cross` depend *only* on `h_enc` and are computed once during prefill!
3. **Feed-Forward Network (FFN):** Standard SwiGLU/GEGLU block.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DecoderCrossAttention(nn.Module):
    """Cross-attention block linking autoregressive decoder queries to encoder KV states."""
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None):
        super().__init__()
        self.h = n_heads
        self.h_kv = n_kv_heads or n_heads
        self.d = d_model // n_heads
        self.wq = nn.Linear(d_model, n_heads * self.d, bias=False)
        self.wk = nn.Linear(d_model, self.h_kv * self.d, bias=False)
        self.wv = nn.Linear(d_model, self.h_kv * self.d, bias=False)
        self.wo = nn.Linear(n_heads * self.d, d_model, bias=False)

    def forward(
        self,
        x_dec: torch.Tensor,          # [B, T_dec, D]
        h_enc: torch.Tensor,          # [B, T_enc, D]
        enc_pad_mask: torch.Tensor | None = None,  # [B, 1, 1, T_enc], True = keep
    ) -> torch.Tensor:
        B, Tq, _ = x_dec.shape
        Tk = h_enc.shape[1]
        q = self.wq(x_dec).view(B, Tq, self.h, self.d).transpose(1, 2)
        k = self.wk(h_enc).view(B, Tk, self.h_kv, self.d).transpose(1, 2)
        v = self.wv(h_enc).view(B, Tk, self.h_kv, self.d).transpose(1, 2)
        if self.h_kv != self.h:
            rep = self.h // self.h_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        # Non-causal over encoder states; pad mask prevents attending to padding tokens
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=enc_pad_mask, is_causal=False)
        return self.wo(out.transpose(1, 2).contiguous().view(B, Tq, -1))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Asymmetric compute & pipeline-parallel bubbles:** Because encoder sequences are typically much longer (or different length) than decoder sequences during pre-training (e.g., span corruption with 15% corrupted tokens yields `T_enc >> T_dec`), naive symmetric pipeline parallelism leaves half the cluster idle. Pack encoder and decoder tokens carefully or balance layer counts (`encoder-heavy` vs `decoder-heavy`—Flan-T5/UL2 often keep balanced depth; inference-heavy apps often use deeper encoder + shallow decoder).
- **Double parameter count vs IsoFLOP:** An encoder-decoder model with `L` encoder + `L` decoder layers has ~2× the parameters of a `L`-layer decoder-only model, yet roughly similar *per-token* FLOPs when each token passes through either encoder or decoder (not both). Always compare **IsoFLOP**, not just IsoParam!
- **Cross-attention padding mask bug:** In FlashAttention/SDPA, `attn_mask` with `bool` dtype interprets `True` = attend in PyTorch `F.scaled_dot_product_attention`, which is the **exact opposite** of `nn.MultiheadAttention(key_padding_mask=...)` where `True` = ignore/pad! Mixing them up silently zeroes out all real encoder tokens.
- **Noisy embedding/target shift:** Remember to prepend the decoder BOS/sentinel token and shift targets right by 1; bidirectional encoder tokens must NEVER contain unmasked copies of the target span.
- **Tied embeddings & RoPE:** Encoder and decoder usually share `wte` (when same modality); do NOT add causal RoPE offsets linking decoder index `0` to encoder index `0` as if they were adjacent unless deliberately designing cross-modal alignment—cross-attention is typically NoPE or independent relative bias.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| Encoder : Decoder depth | `1 : 1` (balanced) | `1:1` to `3:1` | Asymmetric deeper encoder speeds up AR decoding |
| Pre-training objective | UL2 / Span corruption | 15%–50% masked | Include S-denoising (prefix-LM style) for prompting |
| Cross-attn KV cache | Computed once | Static per request | Saves repeated encoder projection during decoding |
| `enc_pad_mask` polarity | `True = valid` (SDPA) | Verify backend | Opposite of `nn.MultiheadAttention` |
| Shared weights | Tie `wte` & `lm_head` | Optional | Standard for T5/Flan-T5 text-only models |

## 100-Step Smoke Test

1. **Mask polarity test:** Zero out the padding tokens in `h_enc` vs filling them with `+1e4` garbage; decoder output on unpadded inputs must remain bitwise/numerically identical.
2. **Bidirectionality check:** Perturb the *last* encoder token and verify that the *first* encoder token's hidden state changes (confirming bidirectional encoder self-attention), while perturbing the last *decoder* token does NOT change the first decoder token.
3. **Cross-attention gradient flow:** Assert non-zero, balanced gradient norms into `encoder.layers[-1]` through `decoder.cross_attn`.

## When NOT to Use

- Open-ended multi-turn chat, agentic tool-use loops, and long-context prefix caching where the boundary between "prompt" and "generation" shifts every turn—decoder-only LLMs reuse one unified KV cache across turns much more cleanly.
- Extreme frontier text scaling where uniform FSDP/PP/TP sharding over identical transformer blocks maximizes MFU.
