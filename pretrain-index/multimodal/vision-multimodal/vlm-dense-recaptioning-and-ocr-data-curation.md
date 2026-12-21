---
id: vlm-dense-recaptioning-and-ocr-data-curation
name: "Dense Recaptioning & OCR/Document/Chart Data Curation for VLM & T2I Pre-training"
category: vision-multimodal
modalities:
  - vision
  - video
  - multimodal
era: 2023
summary: "Replaces sparse, noisy web alt-text with highly descriptive synthetic captions capturing spatial layout, attributes, backgrounds, and verbatim OCR text (DALL-E 3, ShareGPT4V, CapsFusion, PixMo)—while blending back raw alt-text to prevent rare named-entity erasure and synthetic hallucination drift."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Dense Recaptioning
  - Synthetic Image Captioning
  - CapsFusion
  - ShareGPT4V
  - PixMo
  - DALL-E 3 Recaptioning
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - compute-efficiency
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - clip-and-siglip-contrastive-pretraining
    - anyres-dynamic-tiling-vlm
    - vlm-connectors-perceiver-qformer-pixel-unshuffle
    - dit-and-mmdit-adaln-zero
    - synthetic-textbook-rephrasing
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Improving Image Generation with Better Captions / DALL-E 3 (Betker et al., OpenAI, 2023)"
    date: "2023-10"
    scale:
      params_total: "Web-scale T2I pre-training (95% synthetic recaptioned + 5% ground-truth blend)"
    outcome: positive
    metric: "prompt_following_and_spatial_composition"
    delta: "Replacing noisy web alt-text with richly detailed synthetic captions describing objects, spatial relationships, styles, and visible text massively improved prompt adherence, attribute binding, and text-rendering fidelity in text-to-image generation"
    notes: "Key production detail: blending ~5% ground-truth/raw captions preserved short user-prompt behavior and avoided brittle overfitting to verbose synthetic caption phrasing."
    source_url: "https://cdn.openai.com/papers/dall-e-3.pdf"
    locator: "Section 2-4, Table 1-3, Figure 2-6"
  - source_label: "CapsFusion (Yu et al., BAAI, CVPR 2024)"
    date: "2023-10"
    scale:
      params_total: "120M+ LAION image-text pairs (fused via fine-tuned LLM)"
    outcome: positive
    metric: "world_knowledge_entity_retention_and_caption_quality"
    delta: "Demonstrated that replacing web alt-text with pure synthetic captions degrades real-world named-entity knowledge (landmarks, celebrities, species, products); using an LLM to fuse raw alt-text + synthetic visual caption preserved both dense visual detail and long-tail entity grounding"
    notes: "Also improved training sample efficiency over raw alt-text and pure synthetic-only baselines."
    source_url: "https://arxiv.org/abs/2310.20550"
    locator: "Section 3-4, Table 1-5"
  - source_label: "ShareGPT4V (Chen et al., CUHK / Shanghai AI Lab, ECCV 2024)"
    date: "2023-11"
    scale:
      params_total: "100K GPT-4V seed + 1.2M scaled ShareCaptioner captions (7B-13B VLMs)"
    outcome: positive
    metric: "multimodal_understanding_and_hallucination_reduction"
    delta: "Scaling high-density captions covering world knowledge, spatial positioning, aesthetic style, and OCR boosted LLaVA/VLM benchmarks substantially when mixed into both Stage-1 alignment and Stage-2 supervised instruction tuning"
    notes: "Highlighted the cost-effective bootstrap pattern: curate a small frontier-teacher seed (~100K), train a fast open captioner, then recaption 1M-100M+ images."
    source_url: "https://arxiv.org/abs/2311.12793"
    locator: "Section 3-4, Table 1-6"
  - source_label: "Molmo & PixMo (Deitke et al., AI2, 2024)"
    date: "2024-09"
    scale:
      params_total: "1B -> 72B open VLMs trained on human-spoken dense PixMo captions"
    outcome: positive
    metric: "open_vlm_accuracy_without_proprietary_distillation"
    delta: "Collecting 60-90 second spoken dense descriptions directly from humans (transcribed cleanly via speech-to-text) produced far richer, less repetitive, hallucination-free image descriptions than template-heavy VLM distillation—allowing open Molmo models to rival proprietary frontier VLMs"
    notes: "Also introduced PixMo-Points (2D coordinate pointing supervision) and synthetic/manual document/chart QA suites."
    source_url: "https://arxiv.org/abs/2409.17146"
    locator: "Section 2-4, Table 1-7"
assumptions:
  relies_on:
    - "A strong teacher captioner (or human-spoken annotation pipeline like PixMo) that reads high-resolution images accurately without heavy hallucination."
    - "Explicit mixing or fusion with original web alt-text / metadata so rare named entities, proper nouns, and historical/brand context survive."
    - "Prompt-length diversity (mixing short natural queries, mid-length summaries, and ultra-dense paragraphs) for T2I robustness."
  why_it_stalled: "Pure synthetic recaptioning plateaus due to teacher blind spots (misread OCR, counting hallucinations, repetitive boilerplate phrasing like 'In this captivating image...'), driving modern pipelines toward CapsFusion-style entity merging, multi-resolution OCR engines, and human-grounded PixMo curation."
sources:
  - title: "Improving Image Generation with Better Captions (DALL-E 3)"
    url: "https://cdn.openai.com/papers/dall-e-3.pdf"
    kind: paper
  - title: "CapsFusion: Rethinking Image-Text Data at Scale"
    url: "https://arxiv.org/abs/2310.20550"
    kind: paper
  - title: "ShareGPT4V: Improving Large Multi-Modal Models with Better Captions"
    url: "https://arxiv.org/abs/2311.12793"
    kind: paper
  - title: "Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models"
    url: "https://arxiv.org/abs/2409.17146"
    kind: paper
---

## Problem & Motivation

Raw web image-text pairs (LAION, COYO, DataComp alt-text) are notoriously noisy and underspecified: an image of a golden retriever jumping over a red fence next to a coffee shop sign labeled "ROAST" might carry the alt-text `"IMG_4829.jpg"` or `"cute dog outdoors"`. Both **VLMs** and **text-to-image (T2I) generators** waste massive capacity trying to guess omitted objects, backgrounds, positions, colors, and verbatim text—teaching models to ignore prompt details!

Yet replacing web alt-text wholesale with a synthetic VLM caption creates a *different* failure mode: **entity amnesia**. A generic captioner turns *"A photo of the 1969 Porsche 917K at Le Mans"* into *"A white and red vintage racing car on a track,"* permanently erasing real-world knowledge. Modern data pipelines therefore combine **high-density visual recaptioning**, **CapsFusion-style raw+synthetic entity fusion**, and **dedicated OCR/document/chart curation**.

## Mechanism & Clean-Room Architecture

A production-grade multimodal captioning pipeline operates in **four clean stages**:
1. **Quality & Resolution Pre-filtering:** Filter blurry, watermarked, tiny, and duplicate images (CLIP score + perceptual hash / resolution floor) *before* spending captioner GPU FLOPs.
2. **Teacher Bootstrapping (ShareGPT4V pattern) or Human Speech (PixMo pattern):**
   - Collect a high-diversity seed (`50K–1M` images) with detailed spatial/OCR/style descriptions (using either a frontier VLM or **60–90s spoken human descriptions** transcribed via ASR to avoid LLM boilerplate!).
   - Fine-tune a fast open captioner (e.g., `7B–13B` high-res AnyRes VLM) to recaption `10M–1B+` images economically.
3. **Entity-Preserving Fusion (CapsFusion):** Feed `(raw_alt_text, synthetic_caption)` into a small fast text LLM (`~3B–8B`) instructed to keep *only* factual proper nouns/dates/entities from `raw_alt_text` that are consistent with the image description, strip SEO junk/filenames/hashtags, and output a clean dense caption.
4. **Multi-Granularity & OCR/Chart Stratification:** For T2I models, store **short + medium + long** captions per image (sampling across lengths so short user prompts still work!). For VLMs, explicitly upweight **verbatim OCR transcriptions, structured Markdown tables, rendered code screenshots, and chart-to-CSV/JSON** pairs.

```python
from dataclasses import dataclass
import random

@dataclass
class CaptionRecord:
    raw_alt: str
    dense_syn: str
    fused_cap: str
    short_cap: str
    ocr_text: str

def build_capfusion_prompt(raw_alt: str, dense_syn: str) -> str:
    """Clean-room CapsFusion prompt to preserve real-world entities while dropping SEO noise."""
    return (
        "Merge the noisy web alt-text and the detailed visual caption into ONE accurate, "
        "natural English description.\n"
        "- Preserve specific proper nouns, landmarks, brands, species, and dates from the alt-text "
        "ONLY if consistent with the visual caption.\n"
        "- Drop URLs, hashtags, camera filenames, SEO spam, and boilerplate openers.\n"
        "- Keep exact spatial layout, colors, and quoted text verbatim.\n\n"
        f"Alt-text: {raw_alt.strip()}\n"
        f"Visual caption: {dense_syn.strip()}\n"
        "Merged caption:"
    )

def sample_training_caption(rec: CaptionRecord, mode: str = "t2i", p_raw: float = 0.05) -> str:
    """Balances dense detail, short-prompt generalization, and raw entity retention."""
    r = random.random()
    if mode == "t2i":
        if r < p_raw and rec.raw_alt:
            return rec.raw_alt          # DALL-E 3 style raw blend (~5%)
        if r < p_raw + 0.20 and rec.short_cap:
            return rec.short_cap        # supports concise user prompts
        return rec.fused_cap or rec.dense_syn
    # VLM pre-training: emphasize rich fused descriptions + explicit OCR verification
    return rec.fused_cap or rec.dense_syn
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Boilerplate hallucination loops:** Naive VLM recaptioners start 80% of captions with *"This image showcases a vibrant..."* and hallucinate moods, emotions, or unreadable tiny text. Post-process with regex stripping + n-gram diversity filters + **OCR confidence gating** (never copy hallucinated gibberish text as "verbatim OCR").
- **Loss of rare entities (100% synthetic trap):** Training strictly on synthetic captions destroys proper-noun accuracy on celebrities, historical buildings, medical instruments, and product SKUs. Mixing `5%–15%` raw alt-text (DALL-E 3) or running LLM entity fusion (CapsFusion) fixes this directly.
- **T2I prompt-length distribution collapse:** If a T2I model sees *only* 200-word dense paragraphs during pre-training, inference with a 5-word prompt (`"a red fox in snow"`) produces flat or distorted compositions because it falls off-distribution. Mix short/medium/long captions (and keep a small raw share) or use prompt-expansion at inference.
- **Captioner resolution bottleneck on OCR:** Running a `224px` or `336px` single-tile teacher captioner silently drops small text and misreads numbers on charts/receipts—always recaption document/chart pools using a **high-resolution dynamic-tiling/native-res VLM** (`anyres-dynamic-tiling-vlm`).
- **Silent bias & truncation:** Verify tokenizer `max_length` does *not* silently chop off the end of long 250-token dense captions (where quoted OCR text and background details typically live!).

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| Raw alt-text blend (`T2I`) | `~5%` (DALL-E 3) | Preserves short prompt tolerance and niche web tags |
| Dense vs. short mix (`T2I`) | `~75%` long fused + `~20%` short + `~5%` raw | Balances complex spatial obedience against concise queries |
| Captioner input resolution | Native high-res / dynamic tiles (`>= 768px`) | Mandatory for charts, PDFs, UI screenshots, and text rendering |
| Max text length | `256–512` tokens (T2I/CLIP-text) / `1024+` (VLM) | Raising beyond `77` tokens requires replacing legacy CLIP-77 text encoders! |
| Entity-fusion LLM | Fast `3B–8B` open LLM (CapsFusion) | Cheap batch inference; strips SEO garbage while rescuing proper nouns |

## 100-Step Smoke Test

- **Boilerplate & opener audit:** Sample 500 output captions and print the top 15 leading 3-grams; if any generic opener exceeds `~10%` (e.g., `"The image shows"`), tighten prompt instructions or diversify teacher templates.
- **Entity-retention spot check:** Run 50 known landmark/product/species images with accurate alt-text through CapsFusion and verify proper nouns survive without hallucinating unrelated names from noisy SEO alt-text.
- **Truncation audit:** Measure the fraction of training captions hitting `max_length`—should be `< 2%` so background and OCR clauses aren't systematically cut off.
- **OCR exact-match spot check:** Verify 20 text-heavy screenshots/signs have exact quoted strings matching the actual rendered characters (not paraphrases or gibberish).

## When NOT to Use

- **Legacy 77-token CLIP text encoders:** Feeding 250-token dense captions into a frozen 77-token CLIP encoder truncates ~70% of the signal—upgrade to long-context text encoders (`T5`, `Qwen/LLM` encoder, or `SigLIP`/`LocCa` extended context) first.
- **When you need exact pixel-level correspondence or geometric supervision:** Dense prose captions are weak for exact `(x, y)` coordinates or 3D camera pose—supplement with explicit grounding/pointing data (e.g., PixMo-Points, bounding boxes, depth maps).
- **Strict zero-hallucination regulatory/medical corpora:** Never overwrite verified expert radiology/scientific reports with synthetic VLM prose; keep ground-truth labels isolated and auditable.
