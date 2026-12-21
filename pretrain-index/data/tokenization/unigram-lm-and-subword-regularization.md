---
id: unigram-lm-and-subword-regularization
name: "Unigram LM Tokenization & Subword Regularization (with BPE-Dropout)"
category: tokenization
modalities:
  - text
era: 2018
summary: "Replaces greedy bottom-up BPE merges with top-down probabilistic Unigram LM pruning for cleaner morphological segmentation, or adds stochastic segmentation during training via Unigram n-best sampling or BPE-dropout to expose the model to multiple valid subword splits of the same surface form."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - SentencePiece Unigram
  - Unigram LM Tokenizer
  - BPE-Dropout
  - Subword Regularization
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - bpb-and-scaling-ladder-evals
    - glitch-token-detection-and-regex-drift
  conflicts_with:
    - canonical-bpe-logit-masking
  evolved_from: []
observations:
  - source_label: "Subword Regularization (Kudo, ACL 2018)"
    date: "2018-04"
    outcome: positive
    metric: "translation_and_robustness_bleu"
    delta: "Consistent gains over deterministic BPE/Unigram segmentation across low-resource and out-of-domain NMT benchmarks via probabilistic n-best sampling"
    notes: "Introduced the EM-based top-down Unigram LM vocabulary pruning algorithm implemented in SentencePiece."
    source_url: "https://arxiv.org/abs/1804.10959"
    locator: "Section 3-5"
  - source_label: "BPE-Dropout (Provilkov et al., ACL 2020)"
    date: "2019-10"
    outcome: positive
    metric: "translation_bleu_vs_bpe"
    delta: "Simple random merge dropout with probability p during training matches or outperforms Unigram subword regularization while staying drop-in compatible with standard BPE"
    notes: "Evaluation uses standard deterministic BPE (p = 0)."
    source_url: "https://arxiv.org/abs/1910.13267"
    locator: "Section 3-4"
  - source_label: "Byte Pair Encoding is Suboptimal for Language Model Pretraining (Bostrom & Durrett, EMNLP 2020)"
    date: "2020-04"
    outcome: positive
    metric: "downstream_qa_and_morphological_alignment"
    delta: "Unigram LM pre-training produced better morphological boundary alignment and improved downstream QA/NLI accuracy compared to greedy BPE at matched vocabulary size"
    notes: "Evaluated on RoBERTa-style pre-training; highlights BPE's tendency to form greedy non-morphemic chunks."
    source_url: "https://arxiv.org/abs/2004.03720"
    locator: "Section 3-5"
assumptions:
  relies_on:
    - "On-the-fly CPU tokenization (or multi-epoch pre-tokenized variants) when stochastic regularization is enabled"
    - "Byte-fallback enabled in SentencePiece Unigram so unseen UTF-8 characters never collapse to <unk>"
  why_it_stalled: "Frontier decoder-only pipelines optimize heavily for static offline pre-tokenized binary shards (np.uint16/uint32 memmaps) and ultra-fast Rust BPE encoders, making per-epoch stochastic re-tokenization harder to feed at H100/B200 saturation."
sources:
  - title: "Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates"
    url: "https://arxiv.org/abs/1804.10959"
    kind: paper
  - title: "BPE-Dropout: Simple and Effective Subword Regularization"
    url: "https://arxiv.org/abs/1910.13267"
    kind: paper
  - title: "Byte Pair Encoding is Suboptimal for Language Model Pretraining"
    url: "https://arxiv.org/abs/2004.03720"
    kind: paper
---

## Problem & Motivation

Greedy bottom-up BPE makes irreversible merge decisions solely by raw pair frequency. This frequently splits words inside morphemes (for example, slicing a root word in half to swallow a common prefix-plus-letter pair) and assigns each word a single rigid token sequence. When models see only one canonical segmentation, spelling variations, typos, hyphenation shifts, or code whitespace differences shatter familiar embeddings into unrecognizable subword sequences.

Unigram LM solves the **vocabulary construction** problem via top-down probabilistic pruning, while subword regularization (Unigram lattice sampling or BPE-dropout) solves the **rigidity** problem by injecting controlled segmentation noise during training.

## Mechanism & Clean-Room Architecture

- **Unigram LM Training:** Initialize with a large seed vocabulary of frequent substrings (plus all single characters/bytes). Repeatedly run EM: (E-step) compute token posterior probabilities under the current unigram distribution using the forward-backward algorithm over the segmentation lattice; (M-step) update token probabilities and compute the corpus log-likelihood loss of deleting each candidate token; prune the bottom fraction (e.g., 10–20%) until reaching target size `V`. At deterministic inference, decode with Viterbi to select the maximum-probability segmentation.
- **Unigram Regularization:** Sample a segmentation from the forward-filtering backward-sampling lattice with inverse-temperature `alpha` (smoothness parameter).
- **BPE-Dropout:** Keep a standard BPE merge table, but at each merge step during training independently skip an eligible merge with probability `p` (typically `p = 0.05–0.1`). Set `p = 0` at evaluation.

```python
import random

def bpe_dropout_encode(word_bytes: bytes, merge_rank: dict[tuple[bytes, bytes], int], p_drop: float = 0.1, rng=random) -> list[bytes]:
    tokens = [bytes([b]) for b in word_bytes]
    while len(tokens) > 1:
        # Gather all currently adjacent pairs that exist in the merge table
        candidates = [
            (merge_rank[(tokens[i], tokens[i + 1])], i)
            for i in range(len(tokens) - 1)
            if (tokens[i], tokens[i + 1]) in merge_rank
        ]
        if not candidates:
            break
        # Independently drop merges with probability p_drop
        active = [(r, i) for r, i in candidates if rng.random() >= p_drop]
        if not active:
            break
        _, best_i = min(active, key=lambda x: x[0])
        # Merge ONLY the selected surviving occurrence (do not override dropped occurrences)
        tokens = tokens[:best_i] + [tokens[best_i] + tokens[best_i + 1]] + tokens[best_i + 2 :]
    return tokens
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Static `.bin` shards kill stochasticity:** Pre-tokenizing the corpus once into fixed memory-mapped shards completely disables subword regularization. To use BPE-dropout or Unigram sampling, run fast multi-threaded CPU tokenization in the dataloader workers or emit `K` distinct offline views for multi-epoch data.
- **Canonical-token probability leakage:** Subword regularization deliberately teaches non-canonical segmentations, which conflicts with `canonical-bpe-logit-masking` (where non-canonical continuations are masked out as zero-probability). Also, during validation, always disable dropout (`p = 0`, Viterbi) so perplexity numbers stay reproducible.
- **SentencePiece normalization defaults:** Legacy SentencePiece configs default to Unicode NFKC normalization, dummy prefix spaces (`▁`), and whitespace collapsing—which silently mangle Python indentation, LaTeX spacing, and byte-exact code round-trips unless explicitly configured with `normalization_rule_name="identity"` and `add_dummy_prefix=False`.
- **Higher `p_drop` stretches sequences:** Dropping merges increases average token count per document by roughly 5–20% depending on `p_drop`. Account for sequence-length inflation when matching total *byte* budgets across ablations.
- **Deterministic Unigram inference can still surprise:** Unlike BPE's single merge replay, Unigram's Viterbi segmentation depends on floating-point log-probability sums across all substrings, so tiny score edits between library versions can shift edge-case splits.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| `shrinking_factor` (Unigram) | `0.75 - 0.85` per EM iteration | Low | Faster pruning if closer to 0.75; cleaner vocabs around 0.8–0.85 |
| `nbest_size` / `alpha` (Unigram reg.) | `alpha = 0.1 - 0.5` | Medium | Lower `alpha` gives flatter, noisier segmentations |
| `p_drop` (BPE-dropout) | `0.05 - 0.10` | High | Above `0.2`, sequences bloat and LM loss degrades on canonical eval |
| `byte_fallback` | `True` | High | Mandatory to eliminate `<unk>` on rare Unicode/code |
| Eval mode | Deterministic (`p_drop = 0` / Viterbi) | High | Never evaluate validation BPB with stochastic sampling |

## 100-Step Smoke Test

- Verify exact byte round-trip fidelity on whitespace-heavy code, emojis, CJK, and Arabic strings (confirm SentencePiece normalization did not strip newlines or tabs).
- Compare average sequence length (`tokens / byte`) at `p_drop = 0` vs. training `p_drop` to confirm sequence inflation stays within expected budget (typically `<15%`).
- Check CPU dataloader throughput under peak training step time to confirm on-the-fly tokenization does not stall GPU utilization (MFU).

## When NOT to Use

- Compute-saturated single-epoch frontier pre-training where static Rust/tiktoken pre-tokenized shards are required to keep dataloaders ahead of thousands of GPUs.
- Workflows tightly coupled to canonical BPE continuation masking (`canonical-bpe-logit-masking`) or exact prefix-token tree caches assuming one unique tokenization per string.
- Purely fixed-format numeric/symbolic pipelines where single-digit or custom domain tokenizers already enforce optimal boundaries.
