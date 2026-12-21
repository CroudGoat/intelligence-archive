---
id: minhash-and-exact-deduplication
name: Web-Scale Fuzzy (MinHash LSH), Exact-Substring & Semantic Deduplication
category: data-curation
modalities:
  - text
  - vision
  - multimodal
era: 2021
summary: "Removes near-duplicate documents (MinHash LSH), repeated boilerplate substrings (suffix arrays), and semantic clusters (embedding k-means) from web crawls, cutting memorization/regurgitation and improving sample efficiency—while warning against over-aggressive global dedup across 10T+ crawls."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - MinHash LSH Dedup
  - Exact Substring Dedup
  - SemDeDup
  - FineWeb Deduplication
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - model-based-quality-filtering
    - data-constrained-epoch-scaling
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Deduplicating Training Data Makes Language Models Better (Lee et al., Google, ACL 2022)"
    date: "2021-07"
    scale:
      params_total: "1.5B"
      precision: "bf16"
    outcome: positive
    metric: "val_perplexity_and_memorization"
    delta: "Exact substring + MinHash near-dedup reduced verbatim memorization by >10x, cut train-test overlap, and matched baseline perplexity in fewer training steps"
    notes: "Showed exact substring dedup catches repeated headers, navigation bars, and license blocks that document-level MinHash misses."
    source_url: "https://doi.org/10.18653/v1/2022.acl-long.577"
    locator: "Section 3-5, Table 2-3"
  - source_label: "The FineWeb Datasets (Penedo et al., HuggingFace, NeurIPS 2024)"
    date: "2024-06"
    scale:
      params_total: "1.82B ablations across 15T-token Common Crawl pipeline"
      tokens: "28B-350B per ablation"
      precision: "bf16"
    outcome: mixed
    metric: "downstream_eval_score"
    delta: "Per-dump MinHash LSH deduplication beat aggressive global cross-dump deduplication across 96 Common Crawl snapshots!"
    notes: "Crucial counter-intuitive finding: global cross-snapshot dedup disproportionately discards high-value evergreen pages (tutorials, encyclopedic articles) that persist across crawls while keeping ephemeral low-quality spam!"
    source_url: "https://doi.org/10.52202/079017-0970"
    locator: "Section 3.2, Figure 4"
  - source_label: "SemDeDup (Abbas et al., Meta)"
    date: "2023-03"
    scale:
      params_total: "OPT-125M / CLIP vision-language"
      precision: "bf16"
    outcome: positive
    metric: "data_efficiency"
    delta: "Embedding-based semantic deduplication pruned 20%-50% of semantically redundant web samples with equal or better downstream performance"
    notes: "More compute-expensive than MinHash; typically applied selectively after URL + MinHash filtering."
    source_url: "https://arxiv.org/abs/2303.09540"
    locator: "Section 3-4, Figure 2"
sources:
  - title: "Deduplicating Training Data Makes Language Models Better"
    url: "https://doi.org/10.18653/v1/2022.acl-long.577"
    kind: paper
  - title: "The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale"
    url: "https://doi.org/10.52202/079017-0970"
    kind: paper
  - title: "SemDeDup: Data-efficient learning at web-scale through semantic deduplication"
    url: "https://arxiv.org/abs/2303.09540"
    kind: paper
---

## Mechanism

Raw Common Crawl contains 50%–85% duplicated pages, mirror sites, and boilerplate footers. Repeating noisy web templates wastes FLOPs, biases generation toward regurgitation, and causes catastrophic double-descent/overfitting at large scale (Hernandez et al. showed even 0.1% heavily repeated data can noticeably degrade a 1B+ model!).

Production pipelines layer deduplication in order of rising compute cost:
1. **Exact URL & Exact Document Hash** (SHA-256 / xxHash64 on normalized text).
2. **Fuzzy Document MinHash LSH:** Compute `128–140` MinHash signatures over word 5-grams (e.g., `14 bands × 8 rows` targeting Jaccard similarity `>= 0.8`) to collapse near-duplicate pages.
3. **Exact Substring / Line Dedup:** Strip repeated `>= 50`-token boilerplate spans (cookie banners, Apache licenses, navbars) within or across documents.
4. **Optional Semantic Dedup (`SemDeDup`):** Cluster dense document embeddings via k-means and prune points within cosine distance `epsilon` inside each cluster.

## Minimal Clean-Room Pseudocode

```python
# Standard MinHash LSH banding parameters:
# Probability a pair with Jaccard similarity s shares >= 1 band: P = 1 - (1 - s^r)^b
def lsh_match_prob(jaccard: float, bands: int = 14, rows: int = 8) -> float:
    return 1.0 - (1.0 - jaccard ** rows) ** bands
# With b=14, r=8 (112 hashes): s=0.8 -> P=0.92, s=0.5 -> P=0.05 (sharp threshold ~0.75-0.80)
```

## Hyperparameter Knobs & Safe Defaults

- **FineWeb global-dedup trap (high-value practitioner insight!):** On multi-trillion corpora spanning many Common Crawl dumps, **deduplicating globally across all dumps can HURT downstream accuracy** because high-quality evergreen pages appear in many snapshots and get collapsed down to 1 copy while low-quality ephemeral spam survives! Either deduplicate *per dump* (FineWeb) or track duplicate cluster multiplicity and **upweight high-quality multi-hit clusters** (Nemotron-CC / DCLM)!
- **Keep cluster-size metadata:** Store each surviving document's duplicate count as a feature for downstream quality classifiers.

## 100-Step Smoke Test

- Inspect 100 random *removed* pairs and 100 random *kept* documents before running full cluster ETL; verify Jaccard threshold (`~0.8`) is not collapsing distinct code files that share a license header (strip license headers first or raise threshold for code!).

## Tradeoffs, Failure Modes & Scale Behavior

- Over-deduplicating code repositories (especially boilerplate imports or unit test suites) can destroy coding benchmarks; code pipelines often use higher Jaccard thresholds (`0.85–0.90`) or repository-level deduplication.
