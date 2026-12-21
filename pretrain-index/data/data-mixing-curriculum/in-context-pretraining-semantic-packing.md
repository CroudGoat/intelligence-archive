---
id: in-context-pretraining-semantic-packing
name: "In-Context Pretraining (Semantic Nearest-Neighbor Document Packing)"
category: data-mixing-curriculum
modalities:
  - text
era: 2023
summary: "Replaces random document concatenation during packing with approximate nearest-neighbor (ANN) chains of semantically related documents retrieved via dense embeddings (e.g., Contriever) and ordered via graph traversal—boosting reading comprehension, RAG, in-context learning, and multi-doc reasoning with zero architecture changes."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - In-Context Pretraining
  - ICP
  - Semantic Packing
  - Nearest-Neighbor Document Packing
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
  - stability
blast_radius: data-pipeline
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
edges:
  requires:
    - minhash-and-exact-deduplication
  synergizes_with:
    - sequence-length-curriculum
    - rope-and-context-extension
    - repository-level-code-packing-toposort
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "In-context Pretraining: Language Modeling Beyond Document Boundaries (Shi et al., ICLR 2024)"
    date: "2023-10"
    scale:
      params_total: "7B (continual & from-scratch ablations)"
      tokens: "up to 300B+"
    outcome: positive
    metric: "icl_rag_and_reading_comprehension"
    delta: "Replacing random document packing with dense-retrieval nearest-neighbor chains yielded consistent gains on in-context learning, reading comprehension, factual consistency, and RAG without architecture changes"
    notes: "Relies on cross-document causal attention inside each packed sequence."
    source_url: "https://arxiv.org/abs/2310.10638"
    locator: "Section 3-5"
assumptions:
  relies_on:
    - "Cross-document causal attention enabled within each semantic pack (conflicts with strict per-document attention masking when applied identically)"
    - "Strong deduplication beforehand—otherwise nearest-neighbor retrieval packs near-identical duplicates back-to-back!"
    - "Dense embedding + ANN index build budget (e.g., FAISS/ScaNN)"
  why_it_stalled: "Standard pre-training recipes switched to strict intra-document attention masking to stop unrelated cross-document contamination, forgetting that *intentionally* related document chains teach multi-document synthesis and RAG."
sources:
  - title: "In-context Pretraining: Language Modeling Beyond Document Boundaries"
    url: "https://arxiv.org/abs/2310.10638"
    kind: paper
---

## Problem & Motivation

During pre-training, unrelated documents are concatenated end-to-end into fixed-length context blocks (`8K–128K`). Under naive cross-document attention, random neighbors act as pure distraction noise, which motivated strict intra-document attention masking (`document-packing-intra-doc-masking`). However, strict per-document isolation prevents the model from ever practicing **multi-document reading, cross-referencing, retrieval-augmented generation (RAG), and in-context learning** across distinct document boundaries during base pre-training.

**In-Context Pretraining (ICP)** turns document boundaries into a feature: it packs semantically related *non-duplicate* documents into coherent sequences using dense embedding nearest neighbors.

## Mechanism & Clean-Room Architecture

1. **Deduplicate Strictly First:** Run exact and fuzzy MinHash deduplication (and ideally semantic dedup thresholds) so nearest neighbors are *topically related* rather than verbatim copies.
2. **Dense Document Embedding & ANN Search:** Embed each document (or leading chunk) with a compact bi-encoder (e.g., Contriever) and build an approximate nearest-neighbor (ANN) graph (e.g., FAISS IVF/HNSW) retrieving top-`k` neighbors per document.
3. **Maximal-Coverage Traversal:** Walk the neighbor graph greedily—starting at an unvisited document and repeatedly jumping to its closest *unvisited* neighbor—to partition the entire corpus into semantic chains of length `L` with zero repeated documents.
4. **Hybrid Packing Schedule:** Optionally mix semantic chains (cross-document attention **enabled**) with random isolated documents (intra-document masking **enabled**) so the model retains strong single-document calibration and avoids cross-doc hallucination on unrelated inputs.

```python
def build_semantic_chains(
    neighbors: dict[int, list[int]],
    max_chain_docs: int = 8,
) -> list[list[int]]:
    # neighbors[u] lists top-k ANN doc IDs sorted by descending similarity (duplicates removed)
    visited: set[int] = set()
    chains: list[list[int]] = []
    for start in neighbors.keys():
        if start in visited:
            continue
        chain = [start]
        visited.add(start)
        cur = start
        while len(chain) < max_chain_docs:
            nxt = next((v for v in neighbors.get(cur, []) if v not in visited), None)
            if nxt is None:
                break
            chain.append(nxt)
            visited.add(nxt)
            cur = nxt
        chains.append(chain)
    return chains
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Duplicate-chain disaster:** If deduplication missed near-duplicates or template pages from the same website, nearest-neighbor packing puts 5 copies of the same press release inside one sequence! The model trivially learns to *copy verbatim* across `<eos>` instead of reasoning, inflating validation loss illusions and ruining generation diversity. Filter same-URL/same-domain or ultra-high cosine similarity (`cos > 0.92`) edges out of the ANN graph.
- **Direct conflict with strict intra-document masking:** Turning on `document-packing-intra-doc-masking` completely zeroes out the benefit of semantic packing! If you want both benefits, apply cross-doc causal attention *only* on semantic-chain shards and keep intra-doc block-diagonal masking on random-pack shards (or reset attention only at chain boundaries).
- **Homogeneous mini-batches destabilize gradients:** If an entire batch contains tightly clustered topical chains (e.g., all tax-law pages on one step, all recipes on the next), gradient variance rises. Always **shuffle across chains** globally when assembling batches!
- **Per-token loss looks artificially lower:** Related documents make later docs in the chain easier to predict—so raw validation loss measured *on semantic packs* is not comparable to random-pack loss. Always evaluate validation perplexity on isolated, shuffled held-out documents (`bpb-and-scaling-ladder-evals`).
- **Indexing cost at 10T+ scale:** Embedding and running global ANN over billions of documents is heavy; shard-wise ANN within large random shards (e.g., 10M–50M docs per shard) captures most of the topical gain for a fraction of the RAM/index build cost.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Retrieval granularity | Shard-wise ANN (`10M - 50M` docs/shard) or global | Medium | Shard-wise cuts RAM/build cost with strong recall |
| Similarity ceiling | Drop neighbors with cosine `> 0.90 - 0.95` | High | Prevents verbatim/boilerplate copy chains |
| Same-domain filter | Optional cap or penalty on identical hostname | Medium | Forces diverse perspectives instead of mirroring one blog |
| Cross-doc attention | Enabled *within* chain, masked *between* chains | High | Required to learn multi-document attention |
| Chain-pack mix ratio | `30 - 100%` (often strong in mid-training / long-context stage) | Medium | Test mixed random+semantic vs. pure semantic |

## 100-Step Smoke Test

- Print 5 assembled semantic chains (titles + first 150 chars of each doc) and verify documents are **topically connected yet genuinely distinct** (zero near-duplicates or same-template scrapes).
- Verify global batch shuffling mixes chains from unrelated topics inside every micro-batch.
- Confirm FlashAttention mask/RoPE positions allow attention across documents *within* the same chain while blocking leakage *across* unrelated chains.

## When NOT to Use

- Small un-deduplicated crawls where nearest neighbors collapse into verbatim copy loops.
- Strict single-document training/evaluation runs that mandate block-diagonal intra-document masking on 100% of tokens.
- Tight compute budgets where dense embedding + ANN indexing over the entire corpus costs more than the expected downstream gain on short-context benchmarks.
