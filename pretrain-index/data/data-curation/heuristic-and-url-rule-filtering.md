---
id: heuristic-and-url-rule-filtering
name: "Heuristic Line/Document Rules & URL/Domain Blocklist Filtering (C4, Gopher, FineWeb, FineWeb2)"
category: data-curation
modalities:
  - text
era: 2019
summary: "Applies fast deterministic URL/domain blocklists and line- or document-level statistical ratios (word length, symbol/ellipsis ratios, terminal punctuation, stop-word presence, duplicate line fractions) to strip spam, adult/SEO farms, and boilerplate before costly deduplication or neural filtering—adapted per language family in FineWeb2."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Gopher Rules
  - C4 Filters
  - FineWeb Heuristics
  - FineWeb2 Per-Language Filtering
  - URL Blocklist Filtering
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - sample-efficiency
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - ccnet-kenlm-perplexity-filtering
    - minhash-and-exact-deduplication
    - model-based-quality-filtering
    - html-extraction-and-markdown-table-preservation
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "T5 / C4 (Raffel et al., 2019)"
    date: "2019-10"
    outcome: positive
    metric: "clean_web_corpus_creation"
    delta: "Pioneered deterministic line-level hygiene (terminal punctuation, JS/cookie boilerplate removal, naughty-word list, minimum line count) producing the 750GB C4 benchmark corpus"
    notes: "Later found overly aggressive on code, dialogues, tables, and non-English scripts."
    source_url: "https://arxiv.org/abs/1910.10683"
    locator: "Section 2.2"
  - source_label: "Gopher (Rae et al., 2021)"
    date: "2021-12"
    scale:
      params_total: "up to 280B"
    outcome: positive
    metric: "downstream_web_quality"
    delta: "Established canonical document-level quality rules (word count 50-100K, mean word length 3-10, symbol-to-word <=0.1, >=2 English stop words, duplicate line/n-gram caps)"
    notes: "Still serves as the default baseline filter suite in open pre-training pipelines."
    source_url: "https://arxiv.org/abs/2112.11446"
    locator: "Appendix A.1"
  - source_label: "FineWeb (Penedo et al., 2024)"
    date: "2024-06"
    scale:
      params_total: "1.82B (ablation models)"
      tokens: "15T (corpus)"
    outcome: positive
    metric: "controlled_downstream_benchmark_avg"
    delta: "Controlled ablations across 96 Common Crawl snapshots showed Gopher + C4 + custom FineWeb repetition/line-punctuation rules markedly outperform raw extraction and naive C4"
    notes: "Replaced brittle C4 terminal-punctuation line deletion with softer document-level ratios."
    source_url: "https://arxiv.org/abs/2406.17557"
    locator: "Section 3-4"
  - source_label: "FineWeb2 (Penedo et al., 2025)"
    date: "2025-06"
    scale:
      tokens: "multilingual (1000+ languages)"
    outcome: positive
    metric: "multilingual_filtering_recall_and_quality"
    delta: "Re-tuned heuristic thresholds and word-splitting rules per language family instead of copying English Gopher/C4 constants, preventing catastrophic drops on CJK, Arabic, and low-resource scripts"
    notes: "Also introduced duplication-aware quality rehydration."
    source_url: "https://arxiv.org/abs/2506.20920"
    locator: "Section 3-4"
assumptions:
  relies_on:
    - "Language-specific tokenization/word-boundary rules (whitespace splitting fails on CJK/Thai/Khmer)"
    - "Domain-specific filter profiles (code, math, tables, and prose require distinct threshold sets)"
  why_it_stalled: "Naively copying English C4/Gopher magic numbers globally deletes legitimate technical documentation, markdown tables, code blocks, and non-Latin languages."
sources:
  - title: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5 / C4)"
    url: "https://arxiv.org/abs/1910.10683"
    kind: paper
  - title: "Scaling Language Models: Methods, Analysis & Insights from Training Gopher"
    url: "https://arxiv.org/abs/2112.11446"
    kind: paper
  - title: "The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale"
    url: "https://arxiv.org/abs/2406.17557"
    kind: paper
  - title: "FineWeb2: One Pipeline to Scale Them All — Adapting Pre-Training Data Processing to Every Language"
    url: "https://arxiv.org/abs/2506.20920"
    kind: paper
---

## Problem & Motivation

Before spending CPU cycles on MinHash deduplication or GPU cycles on neural quality scoring, raw web crawls contain a huge volume of deterministic garbage: parked domains, adult/gambling SEO farms, cookie banners, scraped navigation menus, broken JavaScript stubs, and pages consisting entirely of repeated boilerplate lines. Heuristic rules run in microseconds per document, parallelize embarrassingly across CPUs, and shrink downstream pipeline volume dramatically with fully interpretable audit logs.

## Mechanism & Clean-Room Architecture

Modern rule-based hygiene stacks three lightweight passes in order:

1. **URL & Domain Filtering:** Match hostname/path against curated blocklists (adult, malware, spam farms, scraped mirror lists) and simple lexical cues (excessive hyphens, suspicious TLDs, known junk URL substrings).
2. **Document-Level Ratios (Gopher / FineWeb style):** Compute cheap scalar statistics per document—word count bounds, mean word length, fraction of lines ending in bullets/ellipsis, symbol-to-word ratio (`#`, `...`), fraction of lines containing zero alphabetic characters, top repeated n-gram character fraction (2-gram through 10-gram), and minimum stop-word hits.
3. **Line-Level Cleanup (FineWeb refinement):** Strip UI boilerplate lines (`"all rights reserved"`, `"lorem ipsum"`, cookie/JS notices) and cap short/non-punctuated lines only as soft *document* ratios rather than blindly deleting every unpunctuated line (which destroys headers, bullet lists, tables, and poems).

```python
import re

def gopher_fineweb_doc_pass(text: str, stopwords: set[str], cfg: dict) -> tuple[bool, str]:
    lines = text.splitlines()
    if not lines:
        return False, "empty"
    words = text.split()
    n_words = len(words)
    if n_words < cfg["min_words"] or n_words > cfg["max_words"]:
        return False, "word_count"

    mean_wlen = sum(len(w) for w in words) / n_words
    if mean_wlen < cfg["min_mean_word_len"] or mean_wlen > cfg["max_mean_word_len"]:
        return False, "mean_word_len"

    # Ratio of hash/ellipsis symbols to words catches scraped UI & SEO soup
    n_hashes = text.count("#")
    n_ellipsis = text.count("...") + text.count("…")
    if (n_hashes + n_ellipsis) / n_words > cfg["max_symbol_to_word"]:
        return False, "symbol_ratio"

    bullet_lines = sum(1 for ln in lines if ln.lstrip().startswith(("-", "*", "•")))
    if bullet_lines / len(lines) > cfg["max_bullet_line_frac"]:
        return False, "bullet_frac"

    ellipsis_lines = sum(1 for ln in lines if ln.rstrip().endswith(("...", "…")))
    if ellipsis_lines / len(lines) > cfg["max_ellipsis_line_frac"]:
        return False, "ellipsis_frac"

    dup_lines = len(lines) - len(set(lines))
    if dup_lines / len(lines) > cfg["max_dup_line_frac"]:
        return False, "dup_lines"

    alpha_words = sum(1 for w in words if any(ch.isalpha() for ch in w))
    if alpha_words / n_words < cfg["min_alpha_word_frac"]:
        return False, "alpha_frac"

    sw_hits = sum(1 for w in words if w.lower().strip(".,!?;:") in stopwords)
    if sw_hits < cfg["min_stopwords"]:
        return False, "stopwords"

    return True, "ok"
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **C4 terminal-punctuation rule destroys structure:** Deleting every line that doesn't end with `.`, `?`, or `!` silently shreds markdown headings, list items, dialogue scripts, recipes, poems, tables, and embedded code snippets. FineWeb explicitly demonstrated that replacing hard line deletion with softer document-level punctuation ratios improves both retention and downstream accuracy.
- **English constants catastrophically break multilingual crawls:** Whitespace `.split()`, `mean_word_len in [3, 10]`, and ASCII punctuation checks wipe out valid Chinese, Japanese, Thai, and Arabic documents (FineWeb2). Always plug in language-specific word segmenters, sentence-ending punctuation sets (e.g., `。`, `।`, `؟`), and per-language threshold quantiles.
- **Order of operations shifts deduplication results:** Stripping boilerplate lines *before* MinHash makes two different articles on the same blog stop colliding on their shared footer/sidebar—improving both recall and true dedup precision.
- **Code & math need separate tracks:** Never pass source code, LaTeX, or Markdown tables through prose `symbol_to_word` or `stopword` gates; route them to dedicated extractors before prose heuristics run.
- **Log per-rule drop counts:** A bug in a single regex (e.g., catastrophic backtracking or an overly broad blocklist token) can silently delete 30% of your best domain; always emit a histogram of rejection reasons per shard.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| `min_words` / `max_words` | `50 - 100,000` (English prose) | Medium | Adjust using script-appropriate tokenizer for non-spaced languages |
| `max_symbol_to_word` | `<= 0.1` (prose only) | High | Disable completely for code/math/markdown-table streams |
| `max_bullet_line_frac` | `<= 0.9` | Low | Allows legitimate outlines while dropping pure menu scrapes |
| `max_dup_line_frac` | `<= 0.3` | Medium | Catches repeated template lines and scraped tables |
| `min_stopwords` | `>= 2` (language-matched list) | High | Cheap secondary language & prose sanity check |

## 100-Step Smoke Test

- Run the filter suite on a `10,000`-document random crawl slice and print the **drop-reason funnel** (`reason -> % dropped`).
- Manually inspect 20 *dropped* documents from each top-3 rejection rule to verify false positives (especially code snippets, tables, and minority dialects) stay acceptable.
- Run the exact same suite on a small known-clean golden set (Wikipedia, arXiv prose, StackExchange answers) and verify recall exceeds `95%`.

## When NOT to Use

- Applying prose Gopher/C4 rules directly to source code repositories, structured JSON/CSV tables, or symbolic math dumps.
- Hard keyword/blocklist deletion as a substitute for calibrated toxicity tagging (`pii-toxicity-and-opt-out-filtering`), which risks silently purging medical, legal, and dialectal text.
