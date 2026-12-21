---
id: propella-multilingual-annotation-filtering
name: "Multi-Property Structured Document Annotation (propella-1)"
category: data-curation
modalities:
  - text
  - multimodal
era: 2026
summary: "Replaces brittle single-scalar quality classifiers with small multilingual LLMs (0.6B-4B) that emit schema-constrained JSON annotations across 18 document properties in 6 categories and 57 languages, enabling interpretable multi-dimensional corpus filtering and compositional auditing at multi-billion-document scale."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - propella-1
  - propella-annotations
  - Multi-Property Document Annotation
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - compute-efficiency
  - systems-throughput
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - minhash-and-exact-deduplication
    - model-based-quality-filtering
    - importance-resampling-and-multidim-selection
    - synthetic-textbook-rephrasing
  conflicts_with: []
  evolved_from:
    - model-based-quality-filtering
observations:
  - source_label: "propella-1: Multi-Property Document Annotation at Scale (Idahl et al., 2026)"
    date: "2026-02"
    scale:
      params_total: "0.6B, 1.7B, and 4B multilingual annotator LLMs"
      tokens: ">3B annotated documents (FineWeb-2, FinePDFs, HPLT 3.0, Nemotron-CC)"
    outcome: positive
    metric: "reference_llm_agreement_and_corpus_audit"
    delta: "4B annotator achieved higher agreement with a frontier commercial LLM reference across 18 schema-constrained properties and 57 languages than much larger general-purpose models, releasing >3B document annotations"
    notes: "Exposes stark differences in quality, reasoning depth, and content composition across major open pre-training corpora that single scalar scores collapse."
    source_url: "https://arxiv.org/abs/2602.12414"
    locator: "Abstract, Sections 2-5"
assumptions:
  relies_on:
    - "A compact, stable JSON schema covering orthogonal dimensions (core content, classification, quality & value, audience & purpose, safety & compliance, geographic relevance)"
    - "Sufficient GPU inference budget to score deduplicated corpora once and reuse annotations across multiple pre-training runs"
  why_it_stalled: "Single-score classifiers (FineWeb-Edu / DCLM) conflate educational tone, reasoning depth, safety, and domain into one number, forcing teams to re-run ad hoc classifiers every time a data mix changes."
sources:
  - title: "propella-1: Multi-Property Document Annotation for LLM Data Curation at Scale"
    url: "https://arxiv.org/abs/2602.12414"
    kind: paper
---

## Mechanism

Single-scalar quality filtering (`model-based-quality-filtering`) collapses distinct document attributes—technical rigor, audience level, safety compliance, geographic scope, and reasoning depth—into one opaque score. **Multi-Property Document Annotation (`propella-1`)** distills a frontier LLM reference annotator into small, fast **0.6B, 1.7B, and 4B multilingual LLMs** that emit schema-constrained JSON records covering **18 properties across 6 categories** (`core content`, `classification`, `quality & value`, `audience & purpose`, `safety & compliance`, and `geographic relevance`) in **57 languages**.

Because annotations are stored once alongside each deduplicated document (for example across `FineWeb-2`, `FinePDFs`, `HPLT 3.0`, and `Nemotron-CC`), data-mixing pipelines can slice, audit, and rebalance training recipes declaratively via structured predicates instead of re-scoring raw text for every run.

## Minimal Clean-Room Pseudocode

```python
def filter_by_propella_schema(
    docs: list[dict],
    min_quality: int = 3,
    allowed_langs: tuple[str, ...] = ("en", "de", "ja"),
    block_unsafe: bool = True,
) -> list[dict]:
    kept = []
    for d in docs:
        ann = d["annotation"]
        if ann["language"] not in allowed_langs:
            continue
        if block_unsafe and ann.get("safety_flag", False):
            continue
        if ann["quality_score"] >= min_quality and ann["reasoning_depth"] >= 1:
            kept.append(d)
    return kept
```

## Hyperparameter Knobs & Safe Defaults

- **Annotator size (`0.6B` / `1.7B` / `4B`):** Use `0.6B`–`1.7B` for initial bulk corpus passes where throughput dominates; reserve `4B` for high-value shards, multilingual tail languages, or annealing pools where reference-LLM agreement matters most.
- **Schema-constrained decoding:** Enforce strict grammar/JSON decoding during annotation inference so invalid keys or dropped fields never silently corrupt downstream filters.
- **Run post-deduplication:** Always run after `minhash-and-exact-deduplication` so you avoid paying LLM annotation FLOPs on duplicate boilerplate pages.

## 100-Step Smoke Test

- Annotate a stratified sample of 100 documents across high-resource and low-resource target languages; verify 100% JSON schema validity, zero truncated outputs, and expected property distributions before scaling to millions of documents.
- Check that filtering predicates preserve code, math, and conversational slices rather than inadvertently dropping non-encyclopedic formats.

## Tradeoffs, Failure Modes & Scale Behavior

- **Higher labeling cost per document than fastText/encoder scorers:** Small autoregressive LLMs are substantially slower than CPU `fastText` or 100M encoder classifiers; amortize the one-time pass across many model sizes, ablations, and annealing schedules.
- **Annotation-schema drift:** Hard-coding thresholds on one annotator version can shift domain ratios when upgrading schemas or model sizes; track per-property histograms before replacing an existing data mix.
