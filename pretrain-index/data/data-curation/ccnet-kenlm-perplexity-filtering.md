---
id: ccnet-kenlm-perplexity-filtering
name: "CCNet KenLM N-Gram Perplexity Band Filtering"
category: data-curation
modalities:
  - text
era: 2019
summary: "Trains a lightweight Kneser-Ney smoothed 5-gram KenLM model on clean reference prose (typically Wikipedia) to cheaply score and bucket raw Common Crawl documents across 100+ languages by perplexity on CPU. Retaining the head/middle band rather than only the lowest-perplexity tail avoids repetitive template spam while removing garbled text."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T3_production_adopted
aliases:
  - CCNet
  - KenLM Perplexity Filtering
  - Perplexity Bucketing
scale_regimes:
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
  requires:
    - heuristic-and-url-rule-filtering
  synergizes_with:
    - minhash-and-exact-deduplication
    - model-based-quality-filtering
    - multilingual-temperature-sampling-unimax
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data (Wenzek et al., 2019)"
    date: "2019-11"
    scale:
      tokens: "multi-billion tokens across 100+ languages"
    outcome: positive
    metric: "downstream_language_quality_and_cpu_throughput"
    delta: "Produced clean high-quality monolingual corpora in 100+ languages from raw Common Crawl snapshots using cheap CPU-only 5-gram KenLM perplexity bucketing (head/middle/tail)"
    notes: "Used in major pipelines including LLaMA 1 (English CCNet head bucket) and RedPajama-V2 metadata signals."
    source_url: "https://arxiv.org/abs/1911.00359"
    locator: "Section 2-4"
  - source_label: "facebookresearch/cc_net reference implementation"
    date: "2019"
    outcome: positive
    metric: "operational_adoption"
    delta: "Standardized reproducible Common Crawl download, SHA1 paragraph dedup, fastText LID, and KenLM perplexity scoring pipeline"
    notes: "Official Meta/FAIR open-source pipeline."
    source_url: "https://github.com/facebookresearch/cc_net"
    locator: "README / cc_net/perplexity.py"
assumptions:
  relies_on:
    - "Clean, representative reference corpus per target language (commonly Wikipedia) to fit the Kneser-Ney n-gram model"
    - "Consistent SentencePiece tokenization matching the KenLM model training vocabulary"
  why_it_stalled: "Pure Wikipedia-referenced KenLM perplexity penalizes valid non-encyclopedic registers (conversational dialogue, code, LaTeX, slang) and favors Wikipedia-like templates, motivating neural quality classifiers (DCLM/FineWeb-Edu) for final ranking."
sources:
  - title: "CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data"
    url: "https://arxiv.org/abs/1911.00359"
    kind: paper
  - title: "facebookresearch/cc_net — Official CCNet Repository"
    url: "https://github.com/facebookresearch/cc_net"
    kind: repository
---

## Problem & Motivation

Raw web crawls contain vast quantities of machine-generated gibberish, mojibake (corrupted encodings), keyword-stuffed SEO pages, and broken HTML residue that pass basic length checks. Scoring tens of terabytes of multilingual Common Crawl dumps with neural language models or transformer classifiers is prohibitively expensive on GPU, especially for 100+ low- and mid-resource languages.

CCNet solves this first-pass linguistic filtering problem on **CPUs alone**: a compressed Kneser-Ney 5-gram KenLM model trained on clean reference prose (e.g., Wikipedia) scores millions of documents per CPU core-hour and separates natural prose from garbled noise.

## Mechanism & Clean-Room Architecture

1. **Language ID & Paragraph Dedup:** Classify each document's language (fastText `lid.176.bin`), normalize text lightly, and drop duplicate boilerplate paragraphs via rolling SHA hashes.
2. **Per-Language KenLM Fitting:** Tokenize the clean reference corpus (e.g., target-language Wikipedia) with a small language-specific SentencePiece model and train a 5-gram modified Kneser-Ney language model quantized into a compact trie.
3. **Document Perplexity Scoring & Bucketing:** Compute length-normalized perplexity `PPL(d) = 10^(-log10 P(d) / N_tokens)` and assign each document to `head`, `middle`, or `tail` buckets by language-specific percentile thresholds (instead of one global cutoff!).
4. **Band Filtering:** Drop extreme high-perplexity documents (garbled text / wrong language) **and** audit or cap extreme low-perplexity documents (repetitive cookie banners, scraped Wikipedia mirrors, template spam).

```python
import math

def kenlm_perplexity_band_filter(
    docs: list[dict],
    low_ppl_cutoff: float,
    high_ppl_cutoff: float,
    keep_middle: bool = True,
) -> list[dict]:
    # docs[i] carries precomputed per-language KenLM perplexity 'ppl'
    kept = []
    for d in docs:
        ppl = d["ppl"]
        if not math.isfinite(ppl):
            continue
        # Reject extreme low-PPL repetitive/template boilerplate and high-PPL noise
        if ppl < low_ppl_cutoff:
            continue
        if ppl > high_ppl_cutoff:
            continue
        if not keep_middle and d.get("bucket") == "middle":
            continue
        kept.append(d)
    return kept
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Keeping only the lowest-perplexity tail destroys diversity:** A classic beginner mistake is sorting by `ppl` ascending and taking the lowest `X%`. Ultra-low perplexity overwhelmingly selects verbatim Wikipedia clones, repetitive legal disclaimers, and listicle templates ("Click here to continue..."). Always inspect samples across quantiles and apply a **lower floor** as well as an upper ceiling.
- **Reference-corpus bias drops STEM and code:** A Wikipedia-trained KenLM assigns terrible perplexity scores to Python scripts, mathematical proofs, chemical formulas, Reddit/forum Q&A, and creative fiction. Never run prose KenLM globally without first separating code/math/markup streams or using it strictly as a **metadata signal** rather than a hard drop gate.
- **Thresholds are non-transferable across languages:** Perplexity depends sharply on morphology, script, and SentencePiece vocabulary granularity. A cutoff calibrated on English (`ppl < 300`) will either nuke agglutinative languages or pass junk in analytic ones. Always bucket per language (e.g., quantile thresholds inside each language partition).
- **Duplicate-line inflation:** Repeating a clean sentence 50 times artificially drives KenLM perplexity toward zero—run exact/line deduplication *before* or alongside perplexity scoring.
- **Wikipedia leakage risk:** Scoring against Wikipedia naturally over-selects Wikipedia mirrors on the web; follow up with strict deduplication (`minhash-and-exact-deduplication`) and decontamination (`benchmark-decontamination-and-canary-probes`).

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| N-gram order | `5`-gram (modified Kneser-Ney) | Low | Standard CCNet sweet spot between context and RAM |
| Quantization | Trie + `8-bit` quantized probs/backoff | Low | Huge RAM savings with negligible ranking drift |
| Bucket scheme | `head` (top ~33%), `middle` (~33%), `tail` (~33%) per language | High | Tune cutoffs separately for every language & domain |
| Lower PPL floor | Set empirically after inspecting lowest `1-5%` quantile | High | Strips repetitive templates and boilerplate |
| Reference domain | Wikipedia (or curated multi-domain reference mix) | High | Multi-domain references reduce encyclopedic bias |

## 100-Step Smoke Test

- Sample 25 documents each from the `0–2%`, `10–20%`, `40–60%`, `80–90%`, and `98–100%` perplexity quantiles **per language** and read them by eye before dropping a single shard.
- Confirm code, LaTeX math, and tabular web pages are routed around Wikipedia KenLM or tagged rather than silently deleted.
- Verify language-ID confidence distribution on kept `head`/`middle` buckets to catch misclassified transliterated text.

## When NOT to Use

- Filtering raw code repositories, structured JSON/tables, or equation-heavy scientific PDFs (use AST/heuristic filters and domain classifiers instead).
- Final precision ranking once a GPU/CPU-fast neural quality classifier (`model-based-quality-filtering`) is already available on the candidate pool—keep KenLM only as an inexpensive upstream metadata feature or coarse junk gate.
