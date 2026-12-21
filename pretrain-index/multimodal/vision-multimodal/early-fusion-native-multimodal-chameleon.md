---
id: early-fusion-native-multimodal-chameleon
name: Early-Fusion Discrete Mixed-Modal Pre-training (Chameleon Stability Recipe)
category: vision-multimodal
modalities:
  - multimodal
  - text
  - vision
era: 2024
summary: "Pre-trains a single unified autoregressive Transformer over interleaved discrete text BPE tokens and VQ-VAE image tokens from step 0—exposing severe cross-modal softmax norm competition that requires QK-Norm, output z-loss, and Swin-style norm reordering to stabilize at 7B-34B."
optimizes:
  - downstream-inference
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Chameleon Early Fusion
  - Unified Discrete Multimodal LM
  - Modality Competition Stability
scale_regimes:
  - small-mid
  - large
scaling_verdict: large-scale-only
trades_off:
  - sample-efficiency
blast_radius: local-module
symptoms_addressed:
  - loss-spike
  - logit-explosion
  - grad-norm-explosion
edges:
  requires:
    - qk-norm
    - z-loss
  synergizes_with:
    - post-ln-and-deepnorm
    - pre-ln-rmsnorm
  conflicts_with:
    - janus-decoupled-visual-encoding
    - transfusion-and-bagel-unified-ar-diffusion
    - vlm-connectors-perceiver-qformer-pixel-unshuffle
  evolved_from:
    - qk-norm
observations:
  - source_label: "Chameleon: Mixed-Modal Early-Fusion Foundation Models (Meta)"
    date: "2024-05"
    scale:
      params_total: "7B & 34B (4.4T mixed-modal tokens)"
      tokens: "4.4T"
      precision: "bf16"
    outcome: mixed
    metric: "mixed_modal_stability_and_quality"
    delta: "Standard Llama Pre-LN diverged repeatedly past 20%-30% of training on mixed text+VQ-image streams due to modality norm competition; combining QK-Norm + z-loss (1e-5) + Swin-style post-sublayer norm reordering eliminated divergence at 34B"
    notes: "Crucial negative/ablation insight: turning OFF image generation eliminated the divergence immediately, proving cross-modal entropy disparity inside shared softmaxes caused the instability—and VQ tokenization still lost fine visual OCR detail compared to continuous visual encoders."
    source_url: "https://arxiv.org/abs/2405.09818"
    locator: "Section 2.2-2.3, Figure 3-5"
sources:
  - title: "Chameleon: Mixed-Modal Early-Fusion Foundation Models"
    url: "https://arxiv.org/abs/2405.09818"
    kind: report
---

## Mechanism

Late-fusion VLMs (LLaVA / Qwen-VL) bolt a frozen vision encoder onto an LLM, preventing unified text+image generation. **Early-Fusion Discrete Pre-training (Chameleon)** tokenizes every image into discrete VQ-VAE codebook IDs (e.g., `1,024` tokens from an `8,192`-entry codebook) appended straight into the LLM vocabulary so a single causal Transformer predicts arbitrary interleaved text and image tokens with one cross-entropy loss.

**The Infamous Modality-Competition Instability (Hard-Won Meta Ablation):**
When image tokens (high entropy, uniform spatial structure) and text tokens (peaked Zipfian distribution) share the **exact same attention and output softmax**, the translation invariance of softmax lets each modality "shout louder" by inflating its residual-stream L2 norm faster than the other modality! Over tens of thousands of steps, activation norms spiral past BF16 dynamic range and explode!

**Chameleon's 3-Part Stability Cure:**
1. **`qk-norm`** inside every attention head (eliminates ~1/3 of spikes by bounding attention logits).
2. **`z-loss` (`1e-5`)** on output logits (anchors `log Z` across both text and image vocabulary partitions!).
3. **Post-sublayer Norm Reordering (`post-ln-and-deepnorm` / Swin-style)** (`x = x + Norm(Attn(x))`, `x = x + Norm(FFN(x))`) at `34B` scale, because SwiGLU's multiplicative output still amplified residual norms under standard Pre-LN! *(Note: `7B` also needed `dropout = 0.1` alongside QK-Norm; `34B` relied on norm reordering + QK-Norm + z-loss!)*

## Minimal Clean-Room Pseudocode

```python
# Chameleon-34B Swin-style norm reordering (bounds SwiGLU + cross-modal norm escalation)
def chameleon_34b_block(x, attn_norm, ffn_norm, attn_with_qknorm, swiglu_ffn):
    x = x + attn_norm(attn_with_qknorm(x))
    x = x + ffn_norm(swiglu_ffn(x))
    return x
```

## Hyperparameter Knobs & Safe Defaults

- **Separate modality loss monitoring (mandatory):** Always log `text_loss`, `image_loss`, `text_hidden_norm`, and `image_hidden_norm` separately every 50 steps! If `image_hidden_norm / text_hidden_norm` drifts past `2×–3×`, modality competition is actively starting!
- **Per-modality loss scaling / weighting:** Prevent 1,024 image tokens per image from drowning out 20-token captions in gradient magnitude.

## 100-Step Smoke Test

- Compare `rms(h_text)` vs `rms(h_image)` across every layer depth at steps 100 and 1,000: with `qk-norm` + norm reordering + `z-loss`, both modalities' residual norms should track tightly together instead of diverging exponentially.

## Tradeoffs, Failure Modes & Scale Behavior

- **Discrete VQ bottleneck:** Compressing images into discrete VQ tokens inevitably discards crisp small text (OCR) and fine photographic textures compared to continuous encoders (`vit-and-navit-native-resolution`) or continuous diffusion heads—which drove the 2024–2025 pivot toward `transfusion-and-bagel-unified-ar-diffusion`!
