---
id: benchmark-decontamination-and-canary-probes
name: Multi-Stage Benchmark Decontamination & Synthetic Canary Probes
category: data-curation
modalities:
  - text
  - multimodal
era: 2024
summary: "Practitioner hygiene protocol removing exact/fuzzy 13-gram and embedding overlaps against held-out eval benchmarks before pre-training—and injecting private synthetic canary strings—so internal scaling-ladder gains reflect genuine generalization rather than accidental test-set memorization."
optimizes:
  - downstream-inference
evidence_tier: T4_practitioner_lore
aliases:
  - Benchmark Decontamination
  - 13-Gram Decontamination
  - Canary Memorization Probes
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires:
    - minhash-and-exact-deduplication
  synergizes_with:
    - bpb-and-scaling-ladder-evals
    - model-based-quality-filtering
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "The FineWeb Datasets / OLMo 2 / Llama 3 / GPT-3 Decontamination Practices"
    date: "2024-07"
    scale:
      params_total: "1B -> 405B"
      tokens: "4T-15.6T"
      precision: "bf16"
    outcome: positive
    metric: "eval_signal_integrity"
    delta: "Standard 13-gram exact match + fuzzy Jaccard/embedding decontamination prevents large false benchmark spikes caused by leaked GitHub/HuggingFace eval JSONs in Common Crawl"
    notes: "Practitioner lore (T4): modern Common Crawl snapshots contain massive amounts of benchmark discussions, paraphrased MMLU/GSM8K questions, and HuggingFace dataset viewers—13-gram exact match alone misses paraphrases!"
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.1, Section 5"
sources:
  - title: "Language Models are Few-Shot Learners (GPT-3)"
    url: "https://arxiv.org/abs/2005.14165"
    kind: paper
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
  - title: "The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale"
    url: "https://doi.org/10.52202/079017-0970"
    kind: paper
---

## Mechanism

One of the easiest ways an autonomous pre-training agent (or human team) fools itself into shipping a worse model is **silent benchmark contamination**: adding a new scraped dataset or aggressive `model-based-quality-filtering` classifier that accidentally pulls in scraped MMLU/GSM8K/HumanEval test items!

Frontier data teams enforce a **3-layer decontamination shield** before any shard enters training:
1. **Exact & Normalized N-Gram Substring Removal:** Strip punctuation/case/whitespace and drop any training document sharing an exact `8-gram` (for short QA questions) or `13-gram` (standard GPT-3/FineWeb rule) overlap with held-out benchmark prompts/answers.
2. **Fuzzy & Paraphrase Decontamination (Critical post-2024):** Run MinHash / embedding nearest-neighbor search (`cosine > 0.85`) against held-out eval suites *especially* on `synthetic-textbook-rephrasing` and Q&A dumps, because LLM rewrites break exact 13-gram matching while preserving the exact test question!
3. **Private Held-Out Temporal / Canary Eval Split:** Maintain at least one strictly post-cutoff or privately authored validation suite that has **zero** chance of existing anywhere in Common Crawl—if public MMLU jumps `+6%` while your private post-cutoff suite moves `0.0%`, your data pipeline just leaked!

## Minimal Clean-Room Pseudocode

```python
import re

def normalized_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    tokens = re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()
    return {tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))}
```

## Hyperparameter Knobs & Safe Defaults

- **Use `8-gram` (not just `13-gram`) for short-form math/QA/code prompts** (`GSM8K`, `HumanEval`, `ARC`), since many test questions are shorter than 13 normalized words!
- **Never over-drop common English boilerplate:** Exclude common 13-gram phrases appearing in `>100` unrelated web pages from your banlist so you don't accidentally purge clean Wikipedia/textbook documents.

## 100-Step Smoke Test

- Inject 10 known test-set questions (plus 10 paraphrased versions) into a 10,000-document test shard, run your decontamination pipeline, and assert **100%** of exact copies and `>= 90%` of paraphrases are flagged and dropped before running cluster-scale ETL!

## Tradeoffs, Failure Modes & Scale Behavior

- Costs negligible CPU/Spark compute during ETL (`<1%` of data pipeline cost) while protecting the entire validity of every downstream hill-climbing decision across `100M` to `1T` runs.
