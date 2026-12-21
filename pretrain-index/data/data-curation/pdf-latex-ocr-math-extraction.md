---
id: pdf-latex-ocr-math-extraction
name: "Scientific PDF/HTML-to-LaTeX Extraction & Iterative Math Mining"
category: data-curation
modalities:
  - text
  - multimodal
era: 2023
summary: "Recovers intact equations, superscripts, tables, and proofs destroyed by generic HTML/PDF parsers by combining LaTeX-preserving web extraction (OpenWebMath), iterative seed-to-fastText Common Crawl mining (DeepSeekMath: ~15B seed to 120B math tokens), and neural/layout-aware PDF-to-Markdown+LaTeX OCR (Nougat, MinerU)."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - OpenWebMath
  - DeepSeekMath Mining
  - Nougat OCR
  - MinerU PDF Extraction
  - Iterative Math Mining
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
  - compute-efficiency
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - html-extraction-and-markdown-table-preservation
    - single-digit-and-abacus-number-encoding
    - reasoning-cot-midtraining-corpora
    - model-based-quality-filtering
  conflicts_with: []
  evolved_from:
    - heuristic-and-url-rule-filtering
observations:
  - source_label: "OpenWebMath (Paster et al., 2023)"
    date: "2023-10"
    scale:
      tokens: "14.7B math tokens"
    outcome: positive
    metric: "math_downstream_sample_efficiency"
    delta: "Built a high-quality 14.7B-token LaTeX-preserving web math corpus directly from Common Crawl HTML by recovering MathJax/KaTeX/MathML equations dropped by standard extractors"
    notes: "Served as the seed pool for subsequent iterative math mining pipelines."
    source_url: "https://arxiv.org/abs/2310.06786"
    locator: "Section 2-4"
  - source_label: "DeepSeekMath (Shao et al., 2024)"
    date: "2024-02"
    scale:
      params_total: "7B"
      tokens: "120B math tokens mined from Common Crawl"
    outcome: positive
    metric: "math_corpus_yield_and_benchmark_gain"
    delta: "Iterative fastText seed-mining pipeline expanded ~15B seed tokens (OpenWebMath) to 120B high-quality math web tokens via 4 iterative rounds with human-annotated domain recall"
    notes: "Dramatically outperformed standard Common Crawl math slices and even rivaled much larger models on GSM8K/MATH."
    source_url: "https://arxiv.org/abs/2402.03300"
    locator: "Section 2.1"
  - source_label: "Nougat (Blecher et al., 2023)"
    date: "2023-08"
    outcome: positive
    metric: "scientific_pdf_to_latex_fidelity"
    delta: "Vision-transformer OCR directly transcribing academic PDF page images to clean MultiMarkdown + LaTeX, recovering equations garbled by pdftotext/pypdf"
    notes: "GPU-heavy and susceptible to occasional repetition hallucinations on noisy/scanned pages."
    source_url: "https://arxiv.org/abs/2308.13418"
    locator: "Section 2-4"
  - source_label: "MinerU (Wang et al., 2024)"
    date: "2024-09"
    outcome: positive
    metric: "multilingual_layout_aware_pdf_extraction"
    delta: "Layout-detection + specialized formula/table/OCR pipeline converting complex multi-column academic PDFs into structured Markdown + LaTeX while filtering headers, footers, and watermarks"
    notes: "Substantially reduces hallucinated loops compared to end-to-end unguided page OCR."
    source_url: "https://arxiv.org/abs/2409.18839"
    locator: "Section 2-4"
  - source_label: "Nemotron-CC-Math (NVIDIA, 2025)"
    date: "2025-08"
    scale:
      tokens: "133B (3+) and 52B (4+) math tokens from Common Crawl"
    outcome: positive
    metric: "latex_math_corpus_scale_and_quality"
    delta: "Recovers MathJax, KaTeX, and MathML equations via layout-aware lynx rendering plus targeted LLM-based cleaning to produce Nemotron-CC-Math-3+ (133B tokens) and Nemotron-CC-Math-4+ (52B tokens)"
    notes: "Standardizes notation into LaTeX while stripping boilerplate and repairing inconsistent formatting across Common Crawl math pages."
    source_url: "https://arxiv.org/abs/2508.15096"
    locator: "Abstract, Sections 2-4"
  - source_label: "FinePDFs (HuggingFaceFW, 2025/2026)"
    date: "2025"
    scale:
      tokens: "~3T tokens across 475M PDF documents (1,733 language-script pairs, ~3.65 TB)"
    outcome: positive
    metric: "multilingual_pdf_corpus_yield"
    delta: "Extracts ~3T tokens from 475M documents across 105 Common Crawl snapshots (summer 2013 - Feb 2025) using datatrove (978 language-script pairs >1M tokens, 66 >1B tokens, ODC-By 1.0)"
    notes: "Unlocks large-scale multilingual PDF corpora beyond saturated HTML web text."
    source_url: "https://huggingface.co/datasets/HuggingFaceFW/finepdfs"
    locator: "Dataset card README"
assumptions:
  relies_on:
    - "Raw HTML (preserving MathJax/KaTeX/MathML/SVG alt-text) for web math, or rendered PDF page images for scientific OCR"
    - "Strict decontamination against GSM8K/MATH/AMC/AIME before training on mined web math"
  why_it_stalled: "Generic text extractors treat `<math>` tags and PDF formula glyph encodings as garbage, stripping equations out of the exact documents that teach multi-step symbolic reasoning."
sources:
  - title: "OpenWebMath: An Open Dataset of High-Quality Mathematical Web Text"
    url: "https://arxiv.org/abs/2310.06786"
    kind: paper
  - title: "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models"
    url: "https://arxiv.org/abs/2402.03300"
    kind: paper
  - title: "Nougat: Neural Optical Understanding for Academic Documents"
    url: "https://arxiv.org/abs/2308.13418"
    kind: paper
  - title: "MinerU: An Open-Source Solution for Precise Document Content Extraction"
    url: "https://arxiv.org/abs/2409.18839"
    kind: paper
  - title: "Nemotron-CC-Math: A 133 Billion-Token-Scale High Quality Math Pretraining Dataset"
    url: "https://arxiv.org/abs/2508.15096"
    kind: paper
  - title: "HuggingFaceFW/finepdfs Dataset"
    url: "https://huggingface.co/datasets/HuggingFaceFW/finepdfs"
    kind: repository
  - title: "FinePDFs: Liberating 3T of the finest tokens from PDFs"
    url: "https://huggingface.co/spaces/HuggingFaceFW/FinePDFsBlog"
    kind: blog
---

## Problem & Motivation

Mathematical and scientific pre-training corpora suffer from massive silent signal loss under standard parsers. On the web, equations rendered via MathJax, KaTeX, MathML, or Wikipedia LaTeX image `alt` tags are stripped or flattened (`\frac{a}{b}` disappears or becomes `ab`). In PDFs, two-column academic papers, vector-positioned glyphs, matrices, and subscripts turn into scrambled character soup under `pdftotext`. Furthermore, general web math represents only a tiny fraction of Common Crawl—so mining high-recall, clean STEM pages requires iterative domain discovery rather than naive keyword rules.

## Mechanism & Clean-Room Architecture

Modern STEM curation combines three complementary pipelines:

1. **LaTeX-Preserving Web Extraction (`OpenWebMath`):** Parse raw HTML/DOM trees to intercept `<script type="math/tex">`, MathML `<math>`, KaTeX annotations, and equation-image `alt` attributes, converting them deterministically into unified `$...$` / `$$...$$` LaTeX before boilerplate removal runs.
2. **Iterative Seed-to-fastText Mining (`DeepSeekMath`):** Start with a clean seed corpus (`OpenWebMath`) as positives and random Common Crawl docs as negatives. Train a fastText classifier, score Common Crawl (plus deduplicated URL domains), promote high-recall domains/pages using human-verified labeling of borderline domains, append verified math domains to the positive pool, and repeat for 3–4 rounds (expanding ~15B seeds → 120B tokens while stripping boilerplate).
3. **Layout-Aware PDF OCR (`MinerU` / `Nougat`):** For scanned or formula-heavy PDFs, prefer modular layout detection → reading-order sorting → dedicated formula/table OCR + native text layer alignment (`MinerU`) over single-pass end-to-end page-image OCR (`Nougat`), stripping running headers, footers, page numbers, and citation blocks.
4. **2025–2026 Web-Scale PDF & Math Pipelines (`FinePDFs`, `Nemotron-CC-Math`):** Modern corpora extend this pattern to full Common Crawl PDF snapshots (`FinePDFs`: ~3T tokens / 475M docs / 1,733 language-script pairs via `datatrove`) and layout-aware `lynx` rendering + targeted LLM LaTeX cleaning (`Nemotron-CC-Math`: 133B `3+` and 52B `4+` tokens).

```python
def iterative_math_mining_round(
    seed_positives: list[str],
    crawl_negatives: list[str],
    crawl_pool_iter,
    domain_stats: dict[str, list[int]],
    train_fasttext_fn,
    threshold: float = 0.5,
) -> tuple[list[dict], list[str]]:
    clf = train_fasttext_fn(pos=seed_positives, neg=crawl_negatives)
    mined_docs = []
    for doc in crawl_pool_iter:
        score = clf.predict_pos_prob(doc["text"])
        d = doc["domain"]
        domain_stats.setdefault(d, [0, 0])
        domain_stats[d][1] += 1
        if score >= threshold:
            domain_stats[d][0] += 1
            mined_docs.append({**doc, "math_score": score})

    # Surface domains where >10% of pages match for targeted human audit / seed expansion
    candidate_domains = [
        d for d, (hits, total) in domain_stats.items()
        if total >= 20 and (hits / total) >= 0.10
    ]
    return mined_docs, candidate_domains
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **OCR repetition-loop hallucinations:** End-to-end neural OCR models (`Nougat`) occasionally fall into infinite repeating LaTeX loops (`\begin{aligned} & ... \\`) on blank margins, watermarks, or blurry scans, poisoning token budgets with pure repetition noise. Run n-gram repetition filters and cross-check extracted alphanumeric ratios against the PDF text layer (where present).
- **Reading-order corruption in multi-column PDFs:** Reading left-to-right straight across two columns splices unrelated theorems and equations mid-sentence. Always use layout-aware column sorting (`MinerU`).
- **Math-domain benchmark contamination:** Iterative web mining aggressively discovers AoPS threads, StackExchange solutions, Olympiad prep PDFs, and blog write-ups quoting `GSM8K`/`MATH`/`AIME` problems verbatim. Run strict n-gram and semantic decontamination (`benchmark-decontamination-and-canary-probes`) **after** every mining round!
- **LaTeX-preserving extraction vs. prose filters:** Raw LaTeX heavily triggers Gopher symbol-to-word, stopword, and curly-brace rejection rules (`heuristic-and-url-rule-filtering`). Always route mined math pages through math-calibrated heuristic filters.
- **FastText iteration overfitting:** After 3–4 rounds, mining classifiers latch onto URL boilerplate or navigation chrome shared by seed sites (e.g., MathJax CDN words, forum signatures). Re-sample hard negatives from rejected candidate domains and audit domain precision manually each round.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Iterative mining rounds | `3 - 4` rounds | Medium | Diminishing precision beyond round 4 without human-audited hard negatives |
| Domain promotion threshold | `>= 10%` of pages classified positive | Medium | Surfacing whole math domains recovers non-English & sparse-LaTeX gems |
| PDF parser strategy | Native LaTeX source (arXiv) → `MinerU` layout OCR → skip corrupted scans | High | Always prefer raw arXiv `.tex` source over OCR when available |
| Repetition guard | Drop pages with high repeated 4-gram / 10-gram ratio | High | Eliminates OCR loop hallucinations |

## 100-Step Smoke Test

- Inspect 30 randomly sampled extracted documents across HTML math sites and 2-column academic PDFs; verify fractions, matrices, limits, and subscripts render cleanly into valid LaTeX delimiters.
- Measure exact n-gram overlap against held-out `GSM8K` and `MATH` test sets right after mining before creating training shards.
- Check total token yield and per-round fastText precision on 100 newly surfaced domains between round `r` and `r+1`.

## When NOT to Use

- Running full GPU-intensive neural PDF OCR over massive collections of clean born-digital arXiv papers where raw `.tex` source tarballs already exist.
- General-domain prose pipelines that contain negligible scientific formulas and do not allocate GPU budget to STEM/reasoning capabilities.
