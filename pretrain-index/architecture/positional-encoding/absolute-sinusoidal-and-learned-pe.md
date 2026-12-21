---
id: absolute-sinusoidal-and-learned-pe
name: "Absolute Sinusoidal & Learned Positional Embeddings"
category: positional-encoding
modalities:
  - text
  - vision
  - audio
  - multimodal
era: 2017
summary: "The foundational Transformer positional encodings: add either fixed geometric-frequency sinusoids (Vaswani et al. 2017) or trainable per-position lookup vectors (BERT, GPT-2/3) directly to token embeddings before layer 0. Simple and fast, but capped at max_pos with weak length extrapolation compared to RoPE."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Sinusoidal PE
  - Learned Positional Embeddings
  - APE
  - Absolute Position Embedding
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: small-scale-only
trades_off:
  - downstream-inference
  - sample-efficiency
blast_radius: local-module
symptoms_addressed: []
edges:
  requires: []
  synergizes_with:
    - post-ln-and-deepnorm
    - vit-and-navit-native-resolution
  conflicts_with:
    - rope-and-context-extension
    - alibi-linear-position-biases
    - t5-relative-position-bias
  evolved_from: []
observations:
  - source_label: "Attention Is All You Need (Vaswani et al., 2017)"
    date: "2017-06"
    scale:
      params_total: "65M-213M"
      seq_len: "512"
    outcome: positive
    metric: "wmt_bleu_and_convergence"
    delta: "Fixed sinusoidal encodings matched learned positional embeddings on WMT translation quality while introducing zero extra parameters"
    source_url: "https://arxiv.org/abs/1706.03762"
    locator: "Section 3.5, Table 3"
  - source_label: "BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018)"
    date: "2018-10"
    scale:
      params_total: "110M-340M"
      seq_len: 512
    outcome: positive
    metric: "glue_and_mlm_adoption"
    delta: "Standardized learned absolute positional embeddings (wpe) across BERT, GPT-2, and GPT-3-era pre-training before relative biases and RoPE superseded them for length generalization"
    source_url: "https://arxiv.org/abs/1810.04805"
    locator: "Section 3, Figure 2"
assumptions:
  relies_on:
    - "Fixed, bounded evaluation context length <= max_position_embeddings"
    - "Absolute position grid structure (e.g., fixed-resolution ViT patch tokens or fixed audio frames)"
  why_it_stalled: "Learned embeddings literally lack rows beyond max_pos and cannot extrapolate zero-shot; even fixed sinusoids lose relative-distance invariance after mixing through nonlinear FFN/LayerNorm projections, leading modern text LLMs to standardize on RoPE/iRoPE while retaining learned/sinusoidal PE mainly in fixed-grid vision/audio stems."
sources:
  - title: "Attention Is All You Need"
    url: "https://arxiv.org/abs/1706.03762"
    kind: paper
  - title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    url: "https://arxiv.org/abs/1810.04805"
    kind: paper
---

## Problem & Motivation

Self-attention is mathematically **permutation-equivariant**: without positional signal, a Transformer sees every input sequence as an unordered bag of tokens. The original 2017 Transformer and BERT/GPT-1/2/3 solved this in the simplest possible way—adding a position-indexed vector `p_t` directly to the token embedding `x_t = e_t + p_t` before layer 0.

While superseded by `rope-and-context-extension` for frontier text LLMs, absolute positional encodings remain the canonical baseline in ablation tables and are still used inside fixed-grid ViT image encoders, audio spectrogram stems, and diffusion transformer (DiT) patch grids.

## Mechanism & Clean-Room Architecture

- **Fixed Sinusoidal PE:** For position `t` and even/odd channel pair `(2i, 2i+1)`:
  `PE(t, 2i) = sin(t / base^{2i / d})`, `PE(t, 2i+1) = cos(t / base^{2i / d})`, where `base = 10000`.
  While linear transformations can map `PE(t)` to `PE(t + k)` in theory, subsequent nonlinear FFN layers and LayerNorm distort the phase relationship in practice.
- **Learned Absolute PE (`wpe`):** An embedding lookup table `nn.Embedding(max_seq_len, d_model)` trained end-to-end with standard weight initialization (`std = 0.02` in GPT-2/3).

```python
import math
import torch
import torch.nn as nn

class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 8192, base: float = 10000.0):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)          # [L, 1]
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(base) / d_model)
        )
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)          # [1, L, D]

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # position_ids: [B, T] -> [B, T, D]
        return self.pe[0, position_ids].to(dtype)

class LearnedAbsolutePE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048, init_std: float = 0.02):
        super().__init__()
        self.wpe = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.wpe.weight, mean=0.0, std=init_std)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return self.wpe(position_ids)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Zero-padding / hard length ceiling:** Learned `wpe` throws an out-of-bounds index error the moment `T > max_len`; extending context later requires randomly initializing new rows or interpolating embeddings (e.g., bicubic interpolation for 2D ViT patches) plus substantial continued pre-training.
- **Weight-scale mismatch with token embeddings (`sqrt(d)`):** In Vaswani et al. (2017), token embeddings were scaled by `sqrt(d_model)` before adding unit-amplitude `[-1, 1]` sinusoids. If you use small `init_std = 0.02` token embeddings (GPT-2 style) *without* scaling them and blindly add raw unit-amplitude sinusoids, the **positional signal is ~50× louder than the token embedding** at step 0 and stalls optimization!
- **Under-trained tail positions:** In learned `wpe`, if pre-training packs mostly short documents or variable-length sequences, rows near `max_len - 1` receive very few gradient updates (analogous to glitch tokens), destabilizing full-length inference.
- **Weight decay on `wpe`:** Heavy weight decay shrinks rarely visited high-index rows toward zero; exempt or gently decay `wpe` depending on sequence-length uniformity.
- **Even/odd vs split-half convention:** HuggingFace/PyTorch tutorials vary between interleaved `(sin, cos)` pairs and concatenated `[sin..., cos...]` halves; both are mathematically equivalent up to channel permutation, but mixing checkpoints silently scrambles positions.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| Sinusoidal `base` | `10000.0` | `10000` (classic) | Fixed geometric wavelengths |
| `wpe` `init_std` | `0.02` | `0.01` to `0.02` | Match `wte` scale so `‖wpe‖` doesn't swamp `‖wte‖` |
| `max_len` | Task context ceiling | `512` to `4096` | Hard cap for learned `wpe` |
| Embedding scaling | `sqrt(d)` if sinusoidal | Match `wte` init | Avoid 50× positional dominance at step 0 |

## 100-Step Smoke Test

1. **Norm ratio check at step 0:** Verify `std(pe_out) / std(tok_emb)` sits around `0.1–1.0` (never `> 10x`!).
2. **Shift/pack check:** On packed documents with reset `position_ids`, verify document 2 token 0 receives `pe[0]`, not `pe[doc1_len]`.
3. **Gradient coverage (learned `wpe`):** Confirm rows `0 .. seq_len - 1` all show non-zero gradient norms.

## When NOT to Use

- Any modern text LLM targeting `>= 4K` context, length extrapolation, or best-in-class sample efficiency—use `rope-and-context-extension` or `nope-and-hybrid-irope`.
- Multi-resolution/AnyRes vision models where patch grids change aspect ratio dynamically (use 2D RoPE or `multimodal-rope-mrope` instead of rigid 1D learned tables).
