---
id: multilingual-temperature-sampling-unimax
name: "Multilingual Temperature Sampling, UniMax Epoch Capping & Duplication-Aware Upsampling"
category: data-mixing-curriculum
modalities:
  - text
  - multimodal
era: 2019
summary: "Rebalances extreme cross-lingual corpus skew via temperature sampling (p_i proportional to N_i^alpha, typically alpha in [0.3, 0.7]), then fixes tiny-language overfitting using UniMax explicit max-epoch caps and reallocation of excess budget to richer languages—extended in FineWeb2 with duplication-aware quality rehydration."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Temperature Sampling
  - UniMax
  - Multilingual Epoch Capping
  - Alpha-Sampling
  - FineWeb2 Rehydration
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - sample-efficiency
blast_radius: data-pipeline
symptoms_addressed:
  - late-stage-plateau
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - ccnet-kenlm-perplexity-filtering
    - data-constrained-epoch-scaling
    - cross-tokenizer-embedding-transfer
    - heuristic-and-url-rule-filtering
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "XLM-R (Conneau et al., ACL 2020)"
    date: "2019-11"
    scale:
      params_total: "270M - 550M"
    outcome: positive
    metric: "multilingual_cross_lingual_accuracy"
    delta: "Exponential temperature sampling p_i ~ N_i^alpha (alpha = 0.3) boosted low-resource languages across 100 languages over naive natural-frequency sampling"
    notes: "Showed high-resource dilution if alpha is set too low."
    source_url: "https://arxiv.org/abs/1911.02116"
    locator: "Section 3.1"
  - source_label: "mT5 (Xue et al., NAACL 2021)"
    date: "2020-10"
    scale:
      params_total: "300M - 13B"
    outcome: positive
    metric: "multilingual_balance_alpha"
    delta: "Used alpha = 0.3 temperature sampling on mC4 (101 languages) to balance head vs. tail representation across scales up to 13B"
    notes: "Later superseded by UniMax due to severe repetition on tail languages."
    source_url: "https://arxiv.org/abs/2010.11934"
    locator: "Section 3.1"
  - source_label: "UniMax (Chung et al., ICLR 2023)"
    date: "2023-04"
    scale:
      params_total: "up to multi-billion PaLM/mT5 ablations"
    outcome: positive
    metric: "head_and_tail_multilingual_quality"
    delta: "Replacing blind N_i^alpha with explicit per-language max-epoch caps N_cap and reallocating remaining tokens evenly across under-cap languages consistently outperformed standard temperature sampling on both high- and low-resource tasks"
    notes: "Eliminates 20-100x harmful repetition of tiny corpora."
    source_url: "https://arxiv.org/abs/2304.09151"
    locator: "Section 3-5"
  - source_label: "FineWeb2 (Penedo et al., 2025)"
    date: "2025-06"
    scale:
      tokens: "multilingual (1000+ languages)"
    outcome: positive
    metric: "low_resource_duplication_and_rehydration"
    delta: "Combined per-language adapted filtering with duplication-aware rehydration (re-introducing filtered/duplicate clusters carefully) to expand usable multilingual budgets without pure blind repetition"
    notes: "Addresses the tiny-corpus cliff observed across hundreds of long-tail languages."
    source_url: "https://arxiv.org/abs/2506.20920"
    locator: "Section 3-5"
assumptions:
  relies_on:
    - "Accurate per-language token counts N_i *after* tokenization (fertility differs wildly across scripts!)"
    - "Consistent language ID and deduplication per language so duplicate mirrors don't masquerade as unique corpus size"
  why_it_stalled: "Naive temperature sampling (alpha = 0.3) ignores absolute token budget B—so when scaling B from 100B to 10T tokens, tail languages silently explode from 3 epochs to 100+ epochs of pure memorization."
sources:
  - title: "Unsupervised Cross-lingual Representation Learning at Scale (XLM-R)"
    url: "https://arxiv.org/abs/1911.02116"
    kind: paper
  - title: "mT5: A massively multilingual pre-trained text-to-text transformer"
    url: "https://arxiv.org/abs/2010.11934"
    kind: paper
  - title: "UniMax: Fairer and More Effective Language Sampling for Large-Scale Multilingual Pretraining"
    url: "https://arxiv.org/abs/2304.09151"
    kind: paper
  - title: "FineWeb2: One Pipeline to Scale Them All — Adapting Pre-Training Data Processing to Every Language"
    url: "https://arxiv.org/abs/2506.20920"
    kind: paper
---

## Problem & Motivation

Web-scale multilingual corpora follow an extreme Zipfian distribution: English accounts for ~40–60% of tokens while hundreds of tail languages differ by **4–6 orders of magnitude** in size. Natural sampling (`alpha = 1.0`) starves low-resource languages to `< 0.01%` of updates. Classic temperature sampling (`p_i ∝ N_i^α`, `α ∈ [0.3, 0.7]`) lifts tail languages—**but without an epoch cap**, scaling the total training budget `B` forces tiny corpora to repeat 30–100+ times, causing severe memorization/overfitting past ~4 epochs (`data-constrained-epoch-scaling`) while simultaneously robbing high-resource languages of fresh unique tokens.

**UniMax** fixes this mathematically by allocating budget **with a hard maximum-epoch cap `N_cap`** per language.

## Mechanism & Clean-Room Architecture

Given languages `i = 1..L` with unique token counts `c_i`, total training budget `B`, and maximum allowed epochs `N_cap` (typically `1..4`):

1. Sort languages ascending by unique token count `c_i`.
2. Maintain remaining budget `R = B` and remaining unallocated languages `m = L`.
3. For each language `i`: compute an equal share `u = R / m`.
   - If `u <= N_cap * c_i`, allocate `u` tokens to language `i` (and to all remaining larger languages, terminating early!).
   - Otherwise, cap language `i` at `N_cap * c_i` tokens, subtract that from `R`, decrement `m`, and move to the next language.

```python
def unimax_allocation(
    token_counts: dict[str, int],
    total_budget: int,
    max_epochs: float = 4.0,
) -> dict[str, float]:
    # Sort languages ascending by available unique tokens
    items = sorted(token_counts.items(), key=lambda kv: kv[1])
    alloc: dict[str, float] = {}
    rem_budget = float(total_budget)
    rem_langs = len(items)

    for i, (lang, c_i) in enumerate(items):
        cap = max_epochs * c_i
        fair_share = rem_budget / rem_langs
        if fair_share <= cap:
            # All remaining languages can receive equal share without exceeding max_epochs
            for rem_lang, _ in items[i:]:
                alloc[rem_lang] = fair_share
            rem_budget = 0.0
            break
        else:
            alloc[lang] = cap
            rem_budget -= cap
            rem_langs -= 1

    # Normalize to sampling probabilities (if sum(caps) < total_budget, renormalize)
    total_alloc = sum(alloc.values())
    return {k: v / total_alloc for k, v in alloc.items()}
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Measure `c_i` in *tokenized* tokens, not raw GB/bytes:** Under an English-centric tokenizer, 1 GB of Burmese/Indic/Thai text can consume 3–6x more tokens than 1 GB of English. If you run UniMax on byte counts instead of post-tokenization counts, high-fertility scripts get severely distorted budgets (and worse, waste capacity on fragmented bytes).
- **Check exact `total_budget >= sum(cap_i)` edge case:** If `max_epochs * sum(c_i) < total_budget`, naive UniMax exhausts every language's cap with budget left over! Either raise `max_epochs` slightly on high-resource languages (or English/code) or renormalize with an explicit priority group (e.g., high-resource anchor languages soak up residual budget).
- **Curse of multilinguality at small model capacity:** Giving equal budget to 100+ languages in a `<= 1B` model severely degrades per-language capability because embedding/FFN capacity saturates. Reserve broad uniform tails for larger models or use targeted language families.
- **Dedup before measuring `c_i`:** Counting scraped mirror duplicates inflates a language's apparent unique corpus size, causing UniMax to grant extra budget to spam clones.
- **Tail-language quality drop:** Even at 2–4 epochs, a tiny crawled language often contains far more machine-translated junk than English; pair with per-language heuristics (`heuristic-and-url-rule-filtering` / FineWeb2) and duplication-aware rehydration rather than blindly repeating toxic/noisy text.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Temperature `alpha` (legacy) | `0.3 - 0.7` (use only *with* epoch caps) | High | `0.3` over-repeats tiny corpora heavily at `>1T` budgets |
| UniMax `max_epochs` (`N_cap`) | `1.0 - 4.0` (align with `data-constrained-epoch-scaling`) | High | Prevents tail-language memorization cliff |
| Minimum anchor share | Reserve explicit % for English/code/math if target-weighted | Medium | Pure equal-share UniMax over-allocates to tiny languages for English-primary products |
| Count unit | Post-tokenization token count (after dedup) | High | Never compute allocations from raw file size |

## 100-Step Smoke Test

- Print a table of `(lang, unique_tokens, alloc_tokens, effective_epochs, prob)` sorted by `effective_epochs` descending; assert **no language exceeds `N_cap`** (unless total unique corpus is smaller than `total_budget / N_cap`).
- Sample 10 documents per tail language to confirm machine-translation spam and wrong-script boilerplate aren't dominating capped budgets.
- Check multilingual **bits-per-byte (BPB)**—never raw token CE—across head, mid, and tail language buckets during early ablations.

## When NOT to Use

- Monolingual or heavily English-dominant models where only a small multilingual tail (`< 5%`) is desired—standard weighted budgets with a simple `<= 4`-epoch cap per auxiliary language are simpler and avoid starving English/code.
- Ultra-high-resource languages paired with tiny models where even `30` languages exceed capacity.
