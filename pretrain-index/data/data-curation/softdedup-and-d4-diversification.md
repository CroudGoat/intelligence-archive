---
id: softdedup-and-d4-diversification
name: "Soft Deduplication (SoftDedup) & Document Diversification (D4)"
category: data-curation
modalities:
  - text
era: 2023
summary: "Goes beyond binary hard deduplication: D4 chains embedding-space deduplication with prototype-based cluster diversification (~20% LLM pre-training efficiency gain), while SoftDedup scores n-gram 'data commonness' to smoothly down-weight repetitive documents instead of deleting them outright—avoiding hard-cutoff information loss in data-constrained runs."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - D4 Diversification
  - SoftDedup
  - Document De-Duplication and Diversification
  - Commonness Reweighting
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - compute-efficiency
  - systems-throughput
blast_radius: data-pipeline
symptoms_addressed:
  - late-stage-plateau
  - slow-convergence
edges:
  requires:
    - minhash-and-exact-deduplication
  synergizes_with:
    - data-constrained-epoch-scaling
    - importance-resampling-and-multidim-selection
    - model-based-quality-filtering
  conflicts_with: []
  evolved_from:
    - minhash-and-exact-deduplication
observations:
  - source_label: "D4: Document De-Duplication and Diversification (Tirumala et al., NeurIPS 2023)"
    date: "2023-08"
    scale:
      params_total: "up to 6.7B"
    outcome: positive
    metric: "pretraining_compute_efficiency"
    delta: "Chaining SSL deduplication (SemDeDup) with K-means prototype-based diversification achieved ~20% improvement in LLM pre-training efficiency over standard baselines"
    notes: "Balances removing dense semantic clusters with keeping rare diverse modes."
    source_url: "https://arxiv.org/abs/2308.12284"
    locator: "Section 3-4"
  - source_label: "SoftDedup (He et al., ACL 2024)"
    date: "2024-07"
    scale:
      params_total: "small-mid LLMs (40B-token RedPajama CC ablations)"
    outcome: positive
    metric: "steps_to_perplexity_and_fewshot_accuracy"
    delta: "Cut training steps required to reach baseline perplexity by >=26% (up to 39% depending on setup) and lifted average 12-task few-shot downstream accuracy by +1.77% (36.78% -> 38.55%) vs hard binary dedup/baseline"
    notes: "Avoids GPU embedding clustering cost; runs using fast corpus n-gram counts."
    source_url: "https://arxiv.org/abs/2407.06654"
    locator: "Section 3-5"
  - source_label: "SemDeDup foundation (Abbas et al., 2023)"
    date: "2023-03"
    outcome: positive
    metric: "semantic_redundancy_reduction"
    delta: "Demonstrated K-means embedding-space semantic deduplication removes near-duplicate paraphrases missed by MinHash while maintaining or improving downstream performance"
    notes: "Core upstream stage extended by D4."
    source_url: "https://arxiv.org/abs/2303.09540"
    locator: "Section 2-4"
assumptions:
  relies_on:
    - "Exact/MinHash deduplication already completed so extreme verbatim spam does not warp embedding cluster centroids or commonness histograms"
    - "For D4: GPU compute budget to embed the corpus and run distributed K-means clustering"
  why_it_stalled: "Hard binary dedup is simpler and stateless; D4 requires expensive GPU embedding + clustering passes at 10T+ scale, while practitioners often omit SoftDedup unless training in data-constrained multi-epoch regimes."
sources:
  - title: "D4: Document De-Duplication and Diversification"
    url: "https://arxiv.org/abs/2308.12284"
    kind: paper
  - title: "SoftDedup: an Efficient Data Reweighting Method for Speeding Up Language Model Pre-training"
    url: "https://arxiv.org/abs/2407.06654"
    kind: paper
  - title: "SemDeDup: Data-efficient learning at web-scale through semantic deduplication"
    url: "https://arxiv.org/abs/2303.09540"
    kind: paper
---

## Problem & Motivation

Standard exact and MinHash deduplication (`minhash-and-exact-deduplication`) eliminates near-verbatim copies, yet leaves two subtler forms of redundancy untouched:

1. **Cluster imbalance / topic collapse:** Millions of semantically distinct news rewrites, boilerplate product pages, and template listicles still flood dense pockets of embedding space—causing gradient updates to over-index on popular topics while starving rare informative modes.
2. **Binary cutoff loss:** Hard semantic deduplication throws away entire documents whenever similarity exceeds an arbitrary threshold `eps`, permanently discarding unique sentences or figures embedded inside partially overlapping sources—which hurts severely when fresh tokens are scarce (`data-constrained-epoch-scaling`).

**D4** solves the first via embedding-space deduplication + prototype diversification; **SoftDedup** solves the second via cheap continuous n-gram commonness down-weighting.

## Mechanism & Clean-Room Architecture

- **D4 (3-Step Pipeline):**
  1. Cluster document embeddings (e.g., OPT/dense retriever embeddings) into `K` K-means clusters.
  2. Run **SemDeDup** inside each cluster: drop points whose cosine similarity to another retained point exceeds `1 - eps`.
  3. Run **SSL Prototypes** (diversification): compute each remaining point's distance to its cluster centroid, rank documents *farthest* from the centroid (most atypical/diverse), and subsample globally across clusters to reach target budget `R`.
- **SoftDedup (CPU-friendly):**
  1. Compute corpus n-gram frequency statistics (e.g., hashed 13-grams / rare n-gram counts).
  2. Assign each document a continuous **commonness** score `c(d)` summarizing how frequently its n-grams appear elsewhere in the corpus.
  3. Convert `c(d)` into a smooth sampling probability or loss weight `w(d) = exp(-beta * c(d))` (clamped to `[w_min, 1.0]`), ensuring redundant boilerplate appears rarely while never blindly deleting unique tail facts.

```python
import math
from collections import Counter

def softdedup_weights(
    docs_ngrams: list[set[int]],
    beta: float = 0.5,
    w_min: float = 0.1,
) -> list[float]:
    # Count document frequency of each n-gram hash across the corpus chunk
    df = Counter()
    for ngs in docs_ngrams:
        df.update(ngs)

    weights = []
    for ngs in docs_ngrams:
        if not ngs:
            weights.append(0.0)
            continue
        # Mean log excess frequency captures "data commonness" smoothly
        commonness = sum(math.log1p(max(0, df[g] - 1)) for g in ngs) / len(ngs)
        w = max(w_min, math.exp(-beta * commonness))
        weights.append(w)
    return weights
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **D4 centroid-distance trap (noise magnification!):** Ranking documents *farthest* from their K-means centroid systematically promotes **garbled OCR, weird spam, and off-language outliers** if heuristic/quality filtering wasn't run strictly beforehand. Always pair D4 with upstream quality filtering (`heuristic-and-url-rule-filtering` + `model-based-quality-filtering`).
- **Compute overhead at 10T+ scale:** Embedding and clustering 10T–30T tokens consumes nontrivial GPU-hours (and huge vector-storage I/O). Run D4 on pre-filtered sub-pools (e.g., top-quality `1T–3T` cooldown/mid-training pools) or shard-wise K-means, and use SoftDedup when staying CPU-only.
- **Keep SoftDedup sampling vs. loss weighting aligned:** Down-weighting *sampling probability* saves compute (fewer forward/backward passes on common text), whereas keeping documents in the batch and scaling loss by `w(d)` still burns full FLOPs on redundant tokens—prefer **sampling** for compute-optimal runs.
- **Cluster-count sensitivity (`K`):** Too few clusters blurs distinct topics together; too many creates singleton clusters where prototype ranking degenerates into random selection. Typical web rules of thumb set `K` in the thousands to tens of thousands proportional to corpus size.
- **SoftDedup hash collisions:** Using a tiny hash table for n-gram DF counts artificially flags rare documents as "common"—use 64-bit hashes or Count-Min Sketch sized to the chunk vocabulary.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| D4 SemDeDup `eps` | `0.05 - 0.15` (cosine distance) | High | Aggressive `eps` trims near-paraphrases; tune per domain |
| D4 retention ratio `R` | `0.5 - 0.8` of deduped pool | High | Keep higher when data-constrained |
| SoftDedup n-gram size | `9 - 13`-grams (word or token) | Medium | Too short (2–3) penalizes normal English grammar |
| SoftDedup temperature `beta` | `0.2 - 1.0` | High | Controls sharpness of down-weighting common docs |
| SoftDedup floor `w_min` | `0.05 - 0.20` | Low | Prevents permanent erasure of partially unique docs |

## 100-Step Smoke Test

- Inspect the **top-20 most-downweighted** and **top-20 highest-priority (farthest-from-centroid)** documents; verify high-priority picks are genuinely informative/diverse rather than garbled HTML/spam outliers!
- Compare token-level n-gram entropy and topic cluster Gini coefficient before vs. after D4/SoftDedup.
- Confirm that SoftDedup sampling weights are properly normalized so total epoch tokens stay matched against the baseline run.

## When NOT to Use

- Running on raw, unfiltered web crawls before exact/MinHash dedup and basic spam removal (outliers will hijack D4's diversity selection).
- Ultra-cheap speedruns where MinHash + a fast quality classifier already saturate the short token budget.
