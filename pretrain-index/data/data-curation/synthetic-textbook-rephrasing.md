---
id: synthetic-textbook-rephrasing
name: Synthetic Web Rephrasing & Textbook Generation (WRAP / Nemotron-CC / Cosmopedia)
category: data-curation
modalities:
  - text
  - multimodal
era: 2024
summary: "Uses an existing LLM to rewrite noisy or information-dense web pages into clean Wikipedia, Q&A, textbook, or step-by-step reasoning formats grounded in real source documents, unlocking 2x-3x sample efficiency and expanding high-quality token supply without pure-synthetic model collapse."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - WRAP
  - Web Rephrasing
  - Synthetic Pre-training Data
  - Nemotron-CC Synthetic
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - compute-efficiency
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - model-based-quality-filtering
    - mid-training-annealing-cooldown
    - data-constrained-epoch-scaling
    - synthetic-rewriting-and-token-effectiveness-scaling
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Rephrasing the Web: WRAP (Maini et al., CMU, ACL 2024)"
    date: "2024-01"
    scale:
      params_total: "128M-1.3B"
      tokens: "15B-100B"
      precision: "bf16"
    outcome: positive
    metric: "pretraining_speedup_and_zeroshot"
    delta: "Mixing real web text with LLM-rephrased styles (Wikipedia, Q&A, easy/medium/hard) sped up pre-training by ~3x and lifted zero-shot QA accuracy by >2% over real-only baselines"
    notes: "Crucial mechanism: grounding synthetic rewrites in diverse real web documents prevents the vocabulary/entropy collapse seen in prompt-only ungrounded synthetic generation."
    source_url: "https://doi.org/10.18653/v1/2024.acl-long.757"
    locator: "Section 3-5, Table 1-2"
  - source_label: "Cosmopedia (HuggingFaceTB, 2024)"
    date: "2024-02"
    scale:
      tokens: "~25B tokens (30M+ synthetic files)"
    outcome: positive
    metric: "open_synthetic_textbook_scale"
    delta: "Generated ~25B tokens of synthetic textbooks, blog posts, stories, and WikiHow guides using Mixtral-8x7B-Instruct-v0.1 seeded from web topics and educational outlines (OpenStax, Khan Academy, Stanford courses)"
    notes: "Inspired by Phi-1.5 'Textbooks Are All You Need'; released open-source generation pipeline and clustering recipes."
    source_url: "https://huggingface.co/blog/cosmopedia"
    locator: "Main post"
  - source_label: "Nemotron-CC (Su et al., NVIDIA, ACL 2025)"
    date: "2024-12"
    scale:
      params_total: "8B (up to 15T tokens)"
      precision: "bf16"
    outcome: positive
    metric: "long_horizon_token_supply_and_mmlu"
    delta: "Generating ~1.9T tokens of diverse rewrites (Wikipedia-style, QA, distill, extract-knowledge, diverse-QA) over both low-quality and high-quality Common Crawl buckets significantly boosted MMLU, ARC, and GSM8K across 15T tokens"
    notes: "Showed rewriting even MEDIUM/LOW quality noisy pages (stripping HTML/SEO noise while keeping real facts) rescues trillions of usable unique tokens!"
    source_url: "https://doi.org/10.18653/v1/2025.acl-long.123"
    locator: "Section 4-5, Table 5-6"
  - source_label: "Bridging Compute- and Data-Optimal Pretraining (Qin et al., 2026)"
    date: "2026-07"
    scale:
      params_total: "14M - 600M (Dolma-3)"
    outcome: positive
    metric: "token_effectiveness_eta"
    delta: "Quantifies paraphrasing and repetition via a non-constant token-effectiveness function eta depending jointly on model size, tokens-per-parameter ratio, and derived-data volume"
    notes: "See synthetic-rewriting-and-token-effectiveness-scaling for full CD scaling formulation."
    source_url: "https://arxiv.org/abs/2607.25271"
    locator: "Abstract, Sections 2-5"
  - source_label: "Rewriting Scaling Laws for Synthetic Data (Roberts et al., 2026)"
    date: "2026-10"
    scale:
      params_total: "Extrapolated 33x FLOPs to 22B"
    outcome: positive
    metric: "compute_charged_optimal_rewrite_fraction"
    delta: "Charging rewrite-generation FLOPs directly, optimal rewrite fraction rises from <10% at 3e18 FLOPs to 32% at 1e22 FLOPs; 22B model lands within 1.1% of predicted loss and beats its rewriter on several web domains at 1/10th the rewriter's training compute"
    notes: "Same-size self-rewrites also outperform natural-data-only runs in data-limited settings up to 3B."
    source_url: "https://arxiv.org/abs/2610.31867"
    locator: "Abstract, Sections 2-6"
sources:
  - title: "Rephrasing the Web: A Recipe for Compute and Data-Efficient Language Modeling"
    url: "https://doi.org/10.18653/v1/2024.acl-long.757"
    kind: paper
  - title: "Cosmopedia: how to create large-scale synthetic data for pre-training"
    url: "https://huggingface.co/blog/cosmopedia"
    kind: blog
  - title: "Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset"
    url: "https://doi.org/10.18653/v1/2025.acl-long.123"
    kind: paper
  - title: "Bridging Compute- and Data-Optimal Pretraining"
    url: "https://arxiv.org/abs/2607.25271"
    kind: paper
  - title: "Rewriting Scaling Laws for Synthetic Data with Compute and Data Constraints"
    url: "https://arxiv.org/abs/2610.31867"
    kind: paper
---

## Mechanism

Purely ungrounded synthetic data ("write a textbook chapter about physics") rapidly collapses onto repetitive phrasing and narrow topic coverage ("model collapse"). **Grounded Web Rephrasing** solves diversity by conditioning every synthetic generation on a **unique real source document** from Common Crawl / ArXiv / Code:
1. **Low-quality rescue (Wikipedia/clean rewrite):** Strip ads, boilerplate, and broken formatting from medium-tier web documents while preserving all factual content.
2. **High-quality expansion (multi-format synthesis):** Transform top-tier technical, math, and educational documents into multiple pedagogical views—Q&A pairs, worked reasoning explanations, concise summaries, and knowledge lists—multiplying effective unique high-signal tokens by `2×–4×`!

## Minimal Clean-Room Pseudocode

```python
# Prompt-template diversity router (prevents single-style synthetic monotony)
SYNTH_STYLES = {
    "wiki_clean": "Rewrite the following passage into clear, neutral encyclopedic prose preserving all facts and numbers.",
    "qa_extract": "Generate diverse factual and reasoning Q&A pairs strictly grounded in the passage below.",
    "knowledge_distill": "Extract structured technical explanations and step-by-step derivations from the source below.",
}
```

## Hyperparameter Knobs & Safe Defaults

- **Always mix with real text (`1:1` to `3:1` real:synthetic during main pre-training):** Training on 100% synthetic prose narrows lexical diversity and hurts out-of-distribution language modeling; reserving higher synthetic ratios (`30%–50%`) for `mid-training-annealing-cooldown` yields the highest ROI.
- **Deduplicate & length-filter synthetic outputs:** Teacher LLMs occasionally loop or emit refusal boilerplate ("As an AI language model..."); run exact-prefix and repetition filters on every generated shard.

## 100-Step Smoke Test

- Inspect 50 random generated samples for refusal artifacts, hallucinated facts absent from the source passage, and n-gram diversity vs real FineWeb; confirm teacher-generation cost (in FLOPs/GPU-hours) is accounted for when claiming "compute efficiency".

## Tradeoffs, Failure Modes & Scale Behavior

- **Hidden upstream FLOP cost:** Generating 2T synthetic tokens with a 70B FP8 teacher costs substantial inference GPU-hours—amortizes brilliantly when training *multiple* student models (or a much larger 400B–1T student), but can cost more than training itself for a one-off small model!
- **Recursive contamination risk:** Never scrape synthetic outputs back into the next generation's teacher corpus unmixed; always anchor generations on fresh real-world source documents.
