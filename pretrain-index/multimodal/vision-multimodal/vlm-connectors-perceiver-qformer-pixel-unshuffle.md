---
id: vlm-connectors-perceiver-qformer-pixel-unshuffle
name: "Late-Fusion VLM Connectors (Perceiver Resampler, Q-Former & Pixel-Unshuffle MLP)"
category: vision-multimodal
modalities:
  - vision
  - video
  - multimodal
era: 2022
summary: "Bridges pretrained vision encoders and LLMs by translating variable patch grids into LLM-digestible visual token budgets—comparing fixed-query cross-attention bottlenecks (Perceiver Resampler, Q-Former) against spatial-preserving 2x2 pixel-unshuffle + MLP projectors dominant in modern high-OCR VLMs."
optimizes:
  - downstream-inference
  - systems-throughput
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Perceiver Resampler
  - Q-Former
  - Pixel Unshuffle MLP
  - Pixel Shuffle Connector
  - VLM Projector
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
  - sample-efficiency
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
  - val-downstream-mismatch
edges:
  requires:
    - vit-and-navit-native-resolution
  synergizes_with:
    - anyres-dynamic-tiling-vlm
    - am-radio-agglomerative-vision-distillation
    - vlm-dense-recaptioning-and-ocr-data-curation
  conflicts_with:
    - early-fusion-native-multimodal-chameleon
  evolved_from: []
observations:
  - source_label: "Flamingo (Alayrac et al., DeepMind, NeurIPS 2022)"
    date: "2022-04"
    scale:
      params_total: "3B -> 80B (frozen Chinchilla + NFNet visual encoder)"
    outcome: positive
    metric: "interleaved_few_shot_vqa_and_kv_budget"
    delta: "Perceiver Resampler compressed arbitrary spatial/video frame token grids down to a fixed small latent token count (64 tokens per image/video chunk) via learned cross-attention queries, enabling few-shot multimodal conditioning inside an 80B LLM"
    notes: "Later VLMs found fixed 64-token bottlenecks severely hurt dense OCR, small-text reading, and object counting."
    source_url: "https://arxiv.org/abs/2204.14198"
    locator: "Section 2.2, Table 1-4, Appendix"
  - source_label: "BLIP-2 (Li et al., Salesforce, ICML 2023)"
    date: "2023-01"
    scale:
      params_total: "188M Q-Former bridging frozen ViT and frozen OPT/Flan-T5"
    outcome: positive
    metric: "parameter_efficient_captioning_and_vqa"
    delta: "Q-Former bridged frozen vision encoders and frozen LLMs using 32 learned queries trained with a two-stage ITC/ITM/ITG + generative alignment objective, achieving strong zero-shot VQA/captioning at very low trainable parameter cost"
    notes: "Because 32 queries act as a narrow semantic filter, fine spatial geometry and dense document text are heavily compressed."
    source_url: "https://arxiv.org/abs/2301.12597"
    locator: "Section 3-4, Table 1-5"
  - source_label: "InternVL 1.5 (Chen et al., OpenGVLab, 2024)"
    date: "2024-04"
    scale:
      params_total: "26B (6B InternViT + 20B InternLM2)"
    outcome: positive
    metric: "ocr_chart_docvqa_vs_token_budget"
    delta: "Replacing fixed-query resamplers with 2x2 pixel-unshuffle (4x token reduction: 1024 -> 256 tokens per 448px tile) followed by a lightweight 2-layer MLP preserved strict 2D spatial layout while cutting LLM visual prefill cost 4x, driving strong DocVQA/ChartQA/OCRBench accuracy"
    notes: "Spatial pixel-unshuffle + MLP (or 2x2 patch merger) became the dominant connector design across InternVL, Qwen2/2.5-VL, DeepSeek-VL2, and LLaVA-NeXT."
    source_url: "https://arxiv.org/abs/2404.16821"
    locator: "Section 2.1-2.2, Table 1-3"
assumptions:
  relies_on:
    - "A strong pretrained vision encoder outputting spatially structured patch embeddings (for pixel-unshuffle) or cross-attendable key/value tokens."
    - "Matching visual embedding scale/norm to the LLM token embedding distribution during connector warmup."
  why_it_stalled: "Fixed-query connectors (Perceiver/Q-Former) largely stalled for OCR, GUI grounding, and high-res document VLMs because compressing thousands of pixels into 32-64 unordered queries destroys exact spatial locality; they remain relevant mainly for ultra-long video/audio streaming where token budgets dominate."
sources:
  - title: "Flamingo: a Visual Language Model for Few-Shot Learning"
    url: "https://arxiv.org/abs/2204.14198"
    kind: paper
  - title: "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models"
    url: "https://arxiv.org/abs/2301.12597"
    kind: paper
  - title: "How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites (InternVL 1.5)"
    url: "https://arxiv.org/abs/2404.16821"
    kind: paper
---

## Problem & Motivation

A high-resolution vision encoder emits far more patch tokens than an LLM wants to ingest—for example, a single `448×448` image with patch size `14` yields `32×32 = 1,024` tokens, and a multi-tile document or 60-second video easily explodes past `10K–100K` tokens. Yet LLM prefill attention is quadratic and KV-cache memory scales linearly with visual token count.

Late-fusion VLM **connectors** sit on the exact seam between the vision encoder and the LLM input stream, trading off **compression ratio vs. spatial fidelity**:
1. **Perceiver Resampler (Flamingo):** `M` learned latent queries (e.g., `64`) attend over flattened visual tokens (with optional time embeddings) across `2–6` cross-attention layers, outputting a strictly constant `M` tokens regardless of image size or video frame count.
2. **Q-Former (BLIP-2):** A BERT-like lightweight Transformer initialized with `M` learned queries (e.g., `32`) that share self-attention with text during Stage-1 contrastive/matching/captioning alignment, then cross-attend into frozen ViT features before projecting into the frozen LLM.
3. **Pixel-Unshuffle (Space-to-Channel) + MLP (InternVL 1.5 / Qwen-VL / DeepSeek-VL2):** Zero information-discarding query bottleneck! Folds each `r × r` (`r = 2`) neighborhood of adjacent patch vectors along the channel dimension (`[H, W, D] -> [H/r, W/r, r^2 * D]`), cutting sequence length by **`r^2 = 4x`**, then maps `r^2 * D -> D_llm` with a simple `LayerNorm + 2-layer GELU MLP`.

## Mechanism & Clean-Room Architecture

Why did **2×2 Pixel-Unshuffle + MLP** overtake Perceiver/Q-Former for document/OCR/agentic VLMs? Because cross-attention bottlenecks force a tiny fixed set of queries to act as a lossy bag-of-concepts filter—they drop tiny characters, exact `(x, y)` coordinates, and crowded counts. By contrast, space-to-channel folding preserves **every bit of patch feature information** in exact raster order while slashing token count `4x` (and keeping `H, W` proportional to aspect ratio).

```python
import torch
import torch.nn as nn

class PixelUnshuffleMLPConnector(nn.Module):
    """InternVL / Qwen-VL style lossless r x r spatial token merger + MLP projector."""
    def __init__(self, vis_dim: int, llm_dim: int, scale_factor: int = 2):
        super().__init__()
        self.r = scale_factor
        in_dim = vis_dim * (scale_factor ** 2)
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, patch_tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
        # patch_tokens: [B, h*w, D]; pad if h or w is not divisible by r
        B, N, D = patch_tokens.shape
        x = patch_tokens.view(B, h, w, D)
        pad_h = (self.r - h % self.r) % self.r
        pad_w = (self.r - w % self.r) % self.r
        if pad_h or pad_w:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        Hp, Wp = x.shape[1], x.shape[2]
        # Fold r x r neighbors into channel dim (keeps exact 2D spatial order)
        x = x.view(B, Hp // self.r, self.r, Wp // self.r, self.r, D)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, (Hp // self.r) * (Wp // self.r), self.r * self.r * D)
        return self.proj(x)

class PerceiverResampler(nn.Module):
    """Fixed-query cross-attention bottleneck (Flamingo style)."""
    def __init__(self, vis_dim: int, llm_dim: int, num_latents: int = 64, depth: int = 2, heads: int = 8):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_latents, vis_dim) * 0.02)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm_q": nn.LayerNorm(vis_dim),
                "norm_kv": nn.LayerNorm(vis_dim),
                "attn": nn.MultiheadAttention(vis_dim, heads, batch_first=True),
                "norm_ff": nn.LayerNorm(vis_dim),
                "ff": nn.Sequential(nn.Linear(vis_dim, vis_dim * 4), nn.GELU(), nn.Linear(vis_dim * 4, vis_dim)),
            })
            for _ in range(depth)
        ])
        self.out_proj = nn.Linear(vis_dim, llm_dim)

    def forward(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        latents = self.latents.expand(vis_tokens.size(0), -1, -1)
        for layer in self.layers:
            kv = layer["norm_kv"](vis_tokens)
            q = layer["norm_q"](latents)
            kv_cat = torch.cat([kv, q], dim=1)  # Flamingo attends over [visual, latents]
            latents = latents + layer["attn"](q, kv_cat, kv_cat, need_weights=False)[0]
            latents = latents + layer["ff"](layer["norm_ff"](latents))
        return self.out_proj(latents)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **CLS token drop bug:** ViT backbones often prepend a `[CLS]` token (and `4` `[REG]` register tokens). Forgetting to slice them off before reshaping `[B, h*w, D]` causes either shape crashes or silent spatial misalignment.
- **Hidden-order transpose bug in pixel-unshuffle:** Swapping `(r_h, r_w)` with `(H//r, W//r)` silently scrambles the image into interleaved strips! Always verify with a colored-quadrant test tensor.
- **Downstream OCR cliff on fixed queries:** Swapping a `256`-token pixel-unshuffle MLP for a `32–64`-token Q-Former/Perceiver can look near-parity on captioning/VQA benchmarks (`COCO`, `VQAv2`) while crashing sharply on `DocVQA`, `TextVQA`, `ChartQA`, and GUI coordinate pointing.
- **Visual-vs-text embedding norm mismatch:** Freshly initialized MLP connectors emit vectors whose L2 norm differs from the LLM's frozen embedding table by 3×–10×, spiking early gradients in layer 0. Adding `LayerNorm` before/after projection and warming up *only* the connector (Stage 1) before unfreezing the LLM/ViT prevents catastrophic text degradation.
- **Aspect-ratio padding vs cropping:** When `H` or `W` is odd for `r = 2`, either round input resize dimensions to multiples of `2 * patch_size` (preferred, e.g., `28px` or `32px`) so zero padding tokens enter the LLM.

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| Connector choice | `2x2` Pixel-Unshuffle + MLP (images/OCR); Perceiver (long video) | Pixel-unshuffle wins spatial tasks; Perceiver caps KV cache on hours-long video |
| Downsample factor `r` | `2` (`4x` token reduction) | `r = 3` or `4` saves prefill FLOPs further but blurs sub-10px text |
| Projector hidden dim | `llm_dim` (2-layer GELU MLP + pre-LayerNorm) | Larger projectors rarely beat clean 2-layer MLPs once unfreezing begins |
| Perceiver/Q-Former queries | `64` (Flamingo) / `32` (BLIP-2) | Increasing to `144–256` helps VQA somewhat but approaches MLP compute anyway |
| Stage-1 alignment LR | `1e-3` (connector only, ViT & LLM frozen) | Brief warmup (`10M–100M` image-text pairs) before Stage-2 joint fine-tuning |

## 100-Step Smoke Test

- **Spatial order invariant test (pixel-unshuffle):** Feed a synthetic grid where `x[0, y, x, :] = [y, x, 0, ...]`, run pixel-unshuffle, and assert each output token contains the exact `(2*iy, 2*ix)` through `(2*iy+1, 2*ix+1)` neighbor values with zero row/col transpose.
- **Embedding norm ratio:** Compare `mean(||v_proj||)` vs `mean(||embed_text||)` at step 0 and step 100; confirm the ratio stays within `[0.3, 3.0]` to avoid dominating layer-0 RMSNorm/attention logits.
- **Gradient flow check:** Ensure all connector weights receive non-zero gradients and that Perceiver latent query norms do not collapse to identical vectors (measure mean pairwise cosine similarity `< 0.7` among the `M` queries).

## When NOT to Use

- **Early-fusion native multimodal architectures:** If visual tokens share the exact Transformer weights and tokenizer path from scratch (e.g., `early-fusion-native-multimodal-chameleon` or `transfusion-and-bagel-unified-ar-diffusion`), late-fusion connectors are unnecessary.
- **Fixed-query bottlenecks for OCR/documents/GUI agents:** Do not choose `32–64`-query Perceiver/Q-Former if your workload reads dense tables, receipts, code screenshots, or fine spatial boxes.
- **Raw un-shuffled high-res patches into dense attention:** Feeding `4,096+` unshuffled patch tokens per image directly into a 70B LLM kills prefill latency and KV cache without adding much over `2×2` pixel-unshuffle.
