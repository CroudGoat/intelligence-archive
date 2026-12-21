---
id: model-based-quality-filtering
name: Model-Based Quality Classifiers (FineWeb-Edu, DCLM fastText & Nemotron-CC Ensembles)
category: data-curation
modalities:
  - text
  - vision
  - multimodal
era: 2024
summary: "Replaces brittle hand-crafted heuristics with fast CPU/GPU quality classifiers (fastText or DeBERTa/BGE regressors trained on LLM-annotated educational/reasoning rubrics), delivering 2x-5x effective compute multipliers on downstream benchmarks."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - FineWeb-Edu Classifier
  - DCLM Filtering
  - Quality Classifier Filtering
  - Nemotron-CC Classifier
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires:
    - minhash-and-exact-deduplication
  synergizes_with:
    - synthetic-textbook-rephrasing
    - mid-training-annealing-cooldown
    - propella-multilingual-annotation-filtering
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "DataComp-LM / DCLM (Li et al., NeurIPS 2024)"
    date: "2024-06"
    scale:
      params_total: "400M -> 7B controlled benchmark ladder"
      tokens: "2.5T"
      precision: "bf16"
    outcome: positive
    metric: "core_and_mmlu_accuracy"
    delta: "A tiny fastText binary classifier trained on OpenHermes-2.5 + ELI5 positive examples beat every heuristic and perplexity filter tested, lifting 7B MMLU to 64% (matching Mistral/Llama-3-class data efficiency)"
    notes: "Crucial finding: model-based quality filtering was the single highest-leverage intervention in the entire DCLM data pipeline."
    source_url: "https://doi.org/10.52202/079017-0455"
    locator: "Section 3-4, Table 1-3"
  - source_label: "The FineWeb Datasets / FineWeb-Edu (HuggingFace, NeurIPS 2024)"
    date: "2024-06"
    scale:
      params_total: "1.82B"
      tokens: "350B"
      precision: "bf16"
    outcome: positive
    metric: "mmlu_arc_openbookqa"
    delta: "Distilling Llama-3-70B 0-5 educational rubric annotations into a lightweight Snowflake-arctic-embed regressor (keeping score >= 3, ~1.3T tokens) lifted MMLU and ARC by +4 to +12 points over unfiltered FineWeb"
    notes: "Showed small 100M encoder classifiers run fast enough to score 15T tokens at modest GPU cost."
    source_url: "https://doi.org/10.52202/079017-0970"
    locator: "Section 4, Figure 7-8"
  - source_label: "Nemotron-CC (Su et al., NVIDIA, ACL 2025)"
    date: "2024-12"
    scale:
      params_total: "8B (1T-15T tokens)"
      precision: "bf16"
    outcome: positive
    metric: "long_horizon_mmlu_and_diversity"
    delta: "Ensembling multiple diverse quality classifiers (educational + general quality + DCLM) and bucketing data into 5 quality tiers avoided the narrow-domain overfitting of aggressive single-classifier top-10% filtering over 15T-token horizons"
    notes: "Major multi-trillion insight: keeping only top-10% of one classifier exhausts unique tokens quickly; multi-classifier ensembling preserves 4T-6T+ unique high-quality tokens!"
    source_url: "https://doi.org/10.18653/v1/2025.acl-long.123"
    locator: "Section 3-5, Table 2-4"
  - source_label: "Nemotron-CC-v2 (NVIDIA, Hugging Face)"
    date: "2025"
    scale:
      tokens: "Multi-tier quality splits (High-Quality, High-Quality-Synthetic, Medium-High, Medium, Diverse-QA, Translated-Diverse-QA)"
    outcome: positive
    metric: "production_multi_tier_curation"
    delta: "Second-generation multi-tier Common Crawl corpus extending quality bucketing with synthetic rewrites and translated QA configs; used in Nemotron Nano 2, Nemotron 3, and Nemotron 3.5 families"
    notes: "Follows the multi-tier bucketing principle to preserve diversity across multi-trillion-token horizons."
    source_url: "https://huggingface.co/datasets/nvidia/Nemotron-CC-v2"
    locator: "Dataset card README"
  - source_label: "propella-1 Multi-Property Document Annotation (Idahl et al., 2026)"
    date: "2026-02"
    scale:
      params_total: "0.6B, 1.7B, and 4B multilingual annotator LLMs"
      tokens: ">3B annotated documents across FineWeb-2, FinePDFs, HPLT 3.0, Nemotron-CC"
    outcome: positive
    metric: "schema_constrained_multi_property_agreement"
    delta: "Replaces 1D scalar scores with 18 structured JSON document properties across 6 categories and 57 languages; 4B annotator exceeds much larger general-purpose LLMs in agreement with a frontier reference"
    notes: "See propella-multilingual-annotation-filtering for full mechanism and pseudocode."
    source_url: "https://arxiv.org/abs/2602.12414"
    locator: "Abstract, Sections 2-5"
sources:
  - title: "DataComp-LM: In search of the next generation of training sets for language models"
    url: "https://doi.org/10.52202/079017-0455"
    kind: paper
  - title: "The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale"
    url: "https://doi.org/10.52202/079017-0970"
    kind: paper
  - title: "Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset"
    url: "https://doi.org/10.18653/v1/2025.acl-long.123"
    kind: paper
  - title: "nvidia/Nemotron-CC-v2 Dataset"
    url: "https://huggingface.co/datasets/nvidia/Nemotron-CC-v2"
    kind: repository
  - title: "propella-1: Multi-Property Document Annotation for LLM Data Curation at Scale"
    url: "https://arxiv.org/abs/2602.12414"
    kind: paper
---

## Mechanism

Rule-based heuristic filters (C4/Gopher word counts, punctuation ratios, KenLM perplexity) remove gross garbage but cannot distinguish high-density reasoning/technical prose from fluent SEO spam. **Model-based quality filtering** trains a tiny, fast scorer to predict document quality:
1. **Synthetic Rubric Distillation (FineWeb-Edu / Nemotron-CC):** Prompt a strong frontier LLM (e.g. 70B+) to score `500K` diverse web pages on a `0–5` educational/reasoning rubric, then distill those labels into a fast `30M–110M` embedding encoder + linear head (`~10K+ docs/sec/GPU`).
2. **Contrastive fastText Filtering (DCLM):** Train a CPU-speed `fastText` n-gram classifier separating curated high-signal positives (e.g., instruction/QA/ELI5/textbook prose) from random Common Crawl negatives, then keep the top `10%–20%` scored documents.
3. **Ensemble Tiering (Nemotron-CC / Long-Horizon Best Practice):** Combine 2–3 orthogonal classifiers into quality buckets (`high`, `medium-high`, `medium`, `low`) so you sample heavily from top tiers during cooldown while keeping broad token diversity across a 15T run!

## Minimal Clean-Room Pseudocode

```python
# Nemotron-CC style ensemble quality bucketing (avoids single-classifier blind spots)
def assign_quality_bucket(edu_score: float, dclm_prob: float, math_prob: float) -> str:
    # Take max percentile rank across diverse scorers so strong code/math isn't dropped by an English-edu filter!
    best_signal = max(edu_score / 5.0, dclm_prob, math_prob)
    if best_signal >= 0.85:
        return "tier_high"
    if best_signal >= 0.60:
        return "tier_mid"
    return "tier_low"
```

## Hyperparameter Knobs & Safe Defaults

- **Single-classifier tunnel vision trap:** Training solely on `FineWeb-Edu >= 3` yields huge gains on MMLU/ARC/STEM at `300B` tokens, but degrades conversational fluency, fiction, and niche domains if used as 100% of a `15T` run. Always **ensemble** multiple rubric scorers (educational + general discourse + code/math) and mix buckets via `automated-domain-mixing-doremi-regmix`.
- **Decontaminate classifier training data:** Never train your quality classifier on benchmark test questions (MMLU/GSM8K prompts), or the classifier will silently hunt down benchmark leaks across Common Crawl!

## 100-Step Smoke Test

- Train two identical `300M` models for `10B` tokens on (a) random baseline crawl vs (b) classifier-filtered crawl and compare `bpb-and-scaling-ladder-evals` (MMLU/ARC/HellaSwag/C4 BPB): a clean quality filter lifts downstream tasks decisively while C4 raw perplexity may look *slightly higher* (classic `val-downstream-mismatch`—raw web perplexity favors SEO boilerplate!).

## Tradeoffs, Failure Modes & Scale Behavior

- Aggressive top-10% filtering works wonders in compute-constrained (`<= 1T` token) runs, but in **data-constrained** (`10T–20T` token) runs you must pair ensemble bucketing with `synthetic-textbook-rephrasing` and `data-constrained-epoch-scaling` to avoid repeating the same top-10% pool 15 times.
