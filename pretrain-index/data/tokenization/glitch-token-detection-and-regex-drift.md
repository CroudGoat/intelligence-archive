---
id: glitch-token-detection-and-regex-drift
name: "Under-Trained ('Glitch') Token Detection & Pre-Tokenization Regex Drift"
category: tokenization
modalities:
  - text
  - multimodal
era: 2023
summary: "Detects vocabulary rows that entered the tokenizer merge table (e.g., rare usernames or HTML artifacts) or became unreachable yet rarely appear in pre-training—shrinking under weight decay and triggering erratic outputs—while also guarding against silent pre-tokenization regex drift across tokenizer library versions that creates mismatch between pre-training and serving."
optimizes:
  - stability
  - downstream-inference
evidence_tier: T4_practitioner_lore
aliases:
  - Glitch Tokens
  - Fishing for Magikarp
  - SolidGoldMagikarp
  - GlitchMiner
  - Pre-Tokenization Regex Drift
  - Under-Trained Tokens
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - sample-efficiency
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - logit-explosion
edges:
  requires:
    - bpe-and-vocab-scaling
  synergizes_with:
    - fp32-precision-islands-and-wd-masks
    - cross-tokenizer-embedding-transfer
    - bpb-and-scaling-ladder-evals
  conflicts_with: []
  evolved_from:
    - bpe-and-vocab-scaling
observations:
  - source_label: "SolidGoldMagikarp (Rumbelow & Watkins, LessWrong 2023)"
    date: "2023-02"
    scale:
      params_total: "GPT-2 / GPT-3 family"
    outcome: positive
    metric: "failure_mode_identification"
    delta: "Identified anomalous vocabulary entries (e.g., Reddit usernames present in tokenizer training data but absent from pre-training) causing hallucinated repetitions and erratic completions"
    notes: "Triggered widespread auditing of tokenizer-vs-corpus distribution shifts."
    source_url: "https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation"
    locator: "Main post"
  - source_label: "Fishing for Magikarp (Land & Bartolo, EMNLP 2024)"
    date: "2024-05"
    scale:
      params_total: "multiple open-weight LLMs (up to 70B+)"
    outcome: positive
    metric: "under_trained_token_detection"
    delta: "Demonstrated automated black-box/white-box detection of under-trained tokens across open-weight frontier LLMs via unembedding/embedding norm, mean-cosine indicators, and logit-probing verification"
    notes: "Released open-source detector repository (cohere-ai/magikarp)."
    source_url: "https://arxiv.org/abs/2405.05417"
    locator: "Section 3-5"
  - source_label: "GlitchMiner (2024)"
    date: "2024-10"
    scale:
      params_total: "open-weight LLMs"
    outcome: positive
    metric: "glitch_token_mining_efficiency"
    delta: "Gradient-based discrete optimization mined glitch tokens automatically by maximizing predictive entropy anomalies without exhaustive vocab probing"
    notes: "Complements static weight-geometry detectors like Magikarp."
    source_url: "https://arxiv.org/abs/2410.15052"
    locator: "Section 3-4"
assumptions:
  relies_on:
    - "Access to embedding/unembedding matrices (white-box) or logit outputs (grey-box) for automated verification"
    - "Pinned tokenizer regex definition and library version across pre-training, post-training, and serving"
  why_it_stalled: "Teams commonly treat the tokenizer as a frozen utility trained once on a quick sample corpus and rarely re-audit token frequency histograms or regex behavior after filtering changes or library upgrades."
sources:
  - title: "SolidGoldMagikarp (plus, prompt generation)"
    url: "https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation"
    kind: blog
  - title: "Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models"
    url: "https://arxiv.org/abs/2405.05417"
    kind: paper
  - title: "cohere-ai/magikarp: Automated Under-Trained Token Detection"
    url: "https://github.com/cohere-ai/magikarp"
    kind: repository
  - title: "Mining Glitch Tokens in Large Language Models via Gradient-based Discrete Optimization (GlitchMiner)"
    url: "https://arxiv.org/abs/2410.15052"
    kind: paper
---

## Problem & Motivation

Two silent tokenizer bugs routinely corrupt otherwise healthy frontier pre-training runs:

1. **Under-trained ("glitch") tokens:** The tokenizer is trained on a corpus snapshot (often including un-deduplicated Reddit handles, raw HTML boilerplate, or foreign scraper artifacts). Later, deduplication and quality filters purge those exact strings from the pre-training mix—leaving hundreds of vocabulary rows with near-zero positive gradient updates. Under AdamW, untouched rows either stay near random init or decay toward zero norm (when weight decay is mistakenly enabled on embeddings), forming degenerate directions that yield bizarre repetitions, refusals, or runaway logits whenever users paste those strings.
2. **Pre-tokenization regex drift:** Upgrades to `tokenizers`, `transformers`, or `regex` libraries—or subtle differences in save/reload serialization (e.g., `\p{M}` combining-mark handling or digit-splitting rules)—silently alter how text is split *before* BPE merges run. Serving then emits token sequences that rarely or never occurred during pre-training, mimicking glitch-token failures even on ordinary prose.

## Mechanism & Clean-Room Architecture

A complete hygiene pipeline runs **two gates**: (a) a pre-training frequency/reachability audit before burning GPU hours, and (b) a post-training geometric + behavioral audit (`Magikarp`-style) plus regex parity checks before release.

- **Geometric indicators (white-box):** Under-trained rows cluster tightly near the mean unembedding vector (or collapse toward zero norm under WD) and exhibit anomalously high cosine similarity with the average unused/rare row, or very low L2 norm relative to median trained tokens.
- **Unreachable BPE slot check:** Re-encode each vocabulary token string with the tokenizer itself; any non-special token `t` where `encode(decode([t])) != [t]` is unreachable under canonical encoding (an intermediate artifact that can never appear naturally in text).
- **Cross-version regex fingerprint:** Hash tokenized outputs of a fixed multilingual/code/Unicode golden test suite across every pipeline stage (data sharding, SFT, vLLM/SGLang serving).

```python
import torch

def audit_embedding_rows(unembed: torch.Tensor, vocab_tokens: list[bytes], roundtrip_ok: list[bool], top_k: int = 200) -> dict:
    # unembed: [V, d] FP32 tensor (lm_head.weight or tied wte.weight)
    w = unembed.float()
    norms = w.norm(dim=-1)
    # Cosine similarity to the mean vector flags collapsed/untrained isotropic cluster
    mean_dir = w.mean(dim=0, keepdim=True)
    cos_to_mean = torch.nn.functional.cosine_similarity(w, mean_dir.expand_as(w), dim=-1)

    unreachable = [i for i, ok in enumerate(roundtrip_ok) if not ok]
    low_norm_ids = torch.argsort(norms)[:top_k].tolist()
    high_cos_ids = torch.argsort(cos_to_mean, descending=True)[:top_k].tolist()

    return {
        "unreachable_count": len(unreachable),
        "median_norm": float(norms.median().item()),
        "p01_norm": float(torch.quantile(norms, 0.01).item()),
        "candidate_low_norm": low_norm_ids[:50],
        "candidate_high_cos_to_mean": high_cos_ids[:50],
    }
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Weight decay turns rare tokens into holes:** Applying decoupled weight decay directly to `wte`/`lm_head` aggressively shrinks zero-frequency rows toward the origin (documented in OLMo 2). Pair with `no_decay_embeddings` (see `fp32-precision-islands-and-wd-masks`) and monitor per-row norm quantiles.
- **Unreachable "intermediate" BPE tokens aren't always bugs, but special slots must be:** Merging `a+b -> ab` and `ab+c -> abc` leaves `ab` unreachable if `abc` always wins, or rare if `ab` never stands alone. However, reserved special tokens (`<|fim_prefix|>`, tool tags) must never be caught in normal regex merges.
- **Cosine-to-mean threshold varies by tied vs. untied heads:** Tied models mix input-frequency geometry with unembedding repulsion; untied `lm_head` matrices expose negative-only frequency drift much more sharply, making Magikarp-style unembedding cosine indicators stronger.
- **Regex drift hides in serialization:** Saving a fast tokenizer via one framework and loading it in a custom Rust/Python serving runtime can drop or reorder regex flags (`IGNORE_CASE`, Unicode property classes) without throwing an exception. Always assert token-ID equality on a committed golden test corpus in CI.
- **Never delete rows post-hoc without re-indexing:** Dropping glitch rows shifts token IDs and breaks checkpoints; prefer masking them out at the logit layer during serving or training with clean tokenizer inputs from day zero.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Corpus-frequency audit threshold | Flag tokens with `< 100` occurrences in pre-training sample | Medium | Prune or re-train tokenizer on *filtered* corpus before locking shards |
| Golden regex suite size | `>= 500` adversarial strings (Unicode, combining marks, digits, code) | High | Run on every container/library bump in CI |
| Embedding weight decay | `0.0` (exempt embeddings & norms from WD) | High | Prevents untouched rows collapsing to origin |
| Verification probe budget | Top 1–2% lowest-norm / highest-cosine rows via repeat-after-me prompt | Low | Separates benign rare tokens from behavioral glitch tokens |

## 100-Step Smoke Test

- After building pre-training shards (before step 0), compute the exact token-ID histogram over the first `100M` tokens; inspect the count of zero-occurrence non-special IDs.
- Run a golden regex parity check comparing your offline shard tokenizer against the exact loader used by evaluation and serving stacks; assert **0** token-ID mismatches.
- After training (or at every 10% checkpoint), log `p01_norm / median_norm` and `max(cos_to_mean)` on `lm_head.weight` to catch runaway rare-row decay early.

## When NOT to Use

- Not applicable to fixed byte-level / patch-level models (`byte-latent-and-dynamic-patching`) with a 256-entry vocabulary where every byte appears frequently—though golden pre-processing parity tests still apply.
- Behavioral glitch-token probing is unnecessary on intermediate research ablations that will never be served, though running the cheap `100M`-token frequency histogram before launching is always worthwhile.
