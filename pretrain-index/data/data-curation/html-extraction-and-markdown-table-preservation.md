---
id: html-extraction-and-markdown-table-preservation
name: "Structure-Preserving HTML-to-Markdown Extraction & Multi-Extractor Unions"
category: data-curation
modalities:
  - text
era: 2025
summary: "Replaces single heuristic HTML-to-text strippers (Trafilatura vs Resiliparse) with either multi-extractor unions or compact fine-tuned HTML-to-Markdown SLMs (ReaderLM-v2, MinerU-HTML/AICC) that preserve tables, nested lists, code blocks, and formulas—recovering up to 10-point WikiTQ drops and boosting surviving DCLM token yield up to 71%."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - ReaderLM-v2
  - MinerU-HTML
  - AICC HTML Parsing
  - Multi-Extractor Union
  - HTML-to-Markdown Extraction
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
    - heuristic-and-url-rule-filtering
    - pdf-latex-ocr-math-extraction
    - model-based-quality-filtering
  conflicts_with: []
  evolved_from:
    - heuristic-and-url-rule-filtering
observations:
  - source_label: "ReaderLM-v2 (Wang et al., 2025)"
    date: "2025-03"
    scale:
      params_total: "1.5B (SLM extractor)"
    outcome: positive
    metric: "html_to_markdown_fidelity"
    delta: "Compact 1.5B fine-tuned HTML-to-Markdown SLM outperforms heuristic DOM strippers and much larger general LLMs at preserving tables, nested lists, and code blocks"
    notes: "Designed specifically for clean structured web parsing."
    source_url: "https://arxiv.org/abs/2503.01151"
    locator: "Section 3-4"
  - source_label: "AICC / MinerU-HTML (Ma et al., 2025)"
    date: "2025-11"
    scale:
      params_total: "0.6B (LM HTML parser) -> 62B-token controlled pretraining"
    outcome: positive
    metric: "html_extraction_f1_and_downstream_avg"
    delta: "MinerU-HTML achieved 81.8% ROUGE-N F1 on MainWebBench vs Trafilatura's 63.6% (90.9% code blocks, 94.0% formulas); 7.3T-token AICC reached 50.8% avg across 13 benchmarks (+1.08pp over Trafilatura-extracted TfCC at 62B tokens) and surpassed RefinedWeb/FineWeb on key tasks"
    notes: "Reformulates HTML extraction as sequence labeling with a 0.6B-parameter LM rather than text-density heuristics."
    source_url: "https://arxiv.org/abs/2511.16397"
    locator: "Abstract / Main Results"
  - source_label: "Beyond a Single Extractor (Li et al., Findings of EACL 2026)"
    date: "2026-02"
    outcome: positive
    metric: "table_code_accuracy_and_token_yield"
    delta: "Unioning diverse HTML extractors boosted surviving DCLM-Baseline token yield by up to 71% while preserving benchmark performance; extractor choice on tables and code caused swings of up to 10 p.p. on WikiTQ and 3 p.p. on HumanEval"
    notes: "Demonstrates that different heuristic extractors succeed on disjoint subsets of web pages."
    source_url: "https://aclanthology.org/2026.findings-eacl.307/"
    locator: "Abstract / Main Results"
assumptions:
  relies_on:
    - "Access to raw WARC/HTML payloads rather than pre-extracted plain-text WET files"
    - "GPU inference budget for SLM-based extraction (or parallel CPU budget for multi-extractor unions)"
  why_it_stalled: "Most public crawls ship pre-stripped Common Crawl WET plain text—silently flattening every HTML table, `<pre><code>` block, heading hierarchy, and MathML formula before researchers ever touch the data."
sources:
  - title: "ReaderLM-v2: Small Language Model for HTML to Markdown and JSON"
    url: "https://arxiv.org/abs/2503.01151"
    kind: paper
  - title: "AICC: Parse HTML Finer, Make Models Better"
    url: "https://arxiv.org/abs/2511.16397"
    kind: paper
  - title: "Beyond a Single Extractor: Re-thinking HTML-to-Text Extraction for LLM Pretraining"
    url: "https://aclanthology.org/2026.findings-eacl.307/"
    kind: paper
---

## Problem & Motivation

The earliest stage of web pre-training—converting raw HTML (`WARC`) into text—is widely treated as a solved plumbing chore. In practice, using Common Crawl's pre-extracted `WET` files or a single aggressive DOM boilerplate stripper silently mangles the highest-value structured web content: `<table>` rows flatten into unaligned whitespace soup, nested lists collapse, `<pre><code>` indentation vanishes, and superscripts/formulas lose meaning.

Moreover, heuristic extractors fail on **disjoint** websites: one extractor accidentally truncates the article body on SPA/documentation pages where another succeeds cleanly. Upgrading extraction directly lifts table QA, coding, math, and total surviving unique tokens before deduplication or quality classifiers ever run.

## Mechanism & Clean-Room Architecture

Two complementary patterns outperform single-extractor `WET` pipelines:

1. **Multi-Extractor Union (CPU-friendly):** Run 2+ complementary heuristic extractors (e.g., `Trafilatura` and `Resiliparse`) over raw `WARC` HTML, pass each candidate extraction through downstream quality filters, and take the union/highest-scoring output per URL (falling back when one extractor drops the main content or destroys markup).
2. **SLM Structure-Preserving HTML→Markdown (High-Fidelity):** Strip non-content DOM noise (`<script>`, `<style>`, `<svg>`, tracking attributes), chunk/serialize compact structural HTML preserving `<table>`, `<thead>`, `<tr>`, `<td>`, `<pre>`, `<code>`, `<ol>`, `<ul>`, `<h1>..<h6>`, and MathML/LaTeX tags, then run a compact fine-tuned HTML-to-Markdown model (`ReaderLM-v2` / `MinerU-HTML`)—or fast rule-based Markdown serializer—to emit faithful GitHub-Flavored Markdown + LaTeX.

```python
def select_best_html_extraction(
    html_bytes: bytes,
    extractors: dict,
    quality_score_fn,
    min_chars: int = 200,
) -> tuple[str, str] | None:
    best_name, best_text, best_score = None, "", float("-inf")
    for name, fn in extractors.items():
        # Each extractor preserves markdown tables / fenced code blocks differently
        md = fn(html_bytes)
        if not md or len(md) < min_chars:
            continue
        # Bonus for intact structural signals (tables/code fences) if raw HTML actually had them
        score = quality_score_fn(md)
        if score > best_score:
            best_name, best_text, best_score = name, md, score
    return (best_name, best_text) if best_name is not None else None
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Do NOT start from WET files for frontier/STEM mixes:** Common Crawl `WET` strips all HTML tags blindly; once `<table>`, `<sup>`, and `<pre>` are gone, no downstream neural classifier can reconstruct them.
- **Downstream heuristic filters can accidentally drop good Markdown:** Markdown tables (`| col | col |`) and fenced code blocks increase symbol-to-word ratios and trigger Gopher `max_symbol_to_word` or C4 punctuation filters! Pair Markdown extraction with structure-aware heuristic rules (`heuristic-and-url-rule-filtering`).
- **SLM hallucination & repetition loops:** Generative HTML-to-Markdown SLMs can enter infinite repetition loops or subtly alter digits inside large tables. Apply hard output-length caps, table cell-count sanity checks against the source DOM, and fallback to deterministic HTML extraction when verification fails.
- **Extractor union needs URL-level dedup:** If you union outputs from multiple extractors for the same crawl, deduplicate *by URL* (picking the best survivor) before training so you don't accidentally multiply near-identical pages across epochs.
- **Throughput / cost planning:** Running a 1.5B SLM over 100T raw HTML tokens is prohibitively expensive; reserve neural HTML→Markdown for high-value filtered subsets (documentation, Wikipedia/academic pages, pages containing `<table>`/`<math>`/`<pre>`).

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Source format | Raw `WARC` HTML (not `WET`) | High | Required to preserve tables, code blocks, and math tags |
| Extractor union | 2+ diverse extractors (`Trafilatura` + `Resiliparse`, or SLM fallback) | High | Recovers disjoint extraction failures |
| SLM selective routing | Run only on pages containing `<table>`, `<pre>`, `<math>`, or high quality score | High | Keeps GPU cost a small fraction of pre-training FLOPs |
| Table / digit sanity check | Compare extracted numeric token counts vs. DOM text | Medium | Catches SLM hallucination or truncated table rows |
| Output markup | GitHub-Flavored Markdown + fenced code + `$...$` LaTeX | Medium | Aligns with modern SFT/post-training formatting |

## 100-Step Smoke Test

- Curate 100 hard real-world HTML pages (Wikipedia infoboxes, financial tables, API docs with nested code blocks, StackExchange math pages, JS-heavy blogs).
- Compare `WET`, heuristic extractor, and Markdown-preserving extractor side-by-side: verify zero flattened tables, intact code indentation, and intact superscripts/exponents (`x^2` never becomes `x2`).
- Measure **downstream survivor rate** after running your existing heuristic + quality filters to confirm higher Markdown yield isn't silently rejected.

## When NOT to Use

- Plain narrative corpora (novels, plain news wires, transcripts) where raw HTML contains virtually zero tables, lists, code, or equations—fast deterministic extractors already recover nearly 100% of signal.
- Ultra-tight compute/CPU budgets without access to raw `WARC` snapshots.
