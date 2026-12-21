---
id: bigram-hash-sign-trick
name: "Rademacher Sign-Trick Compression for Hashed Bigram/N-Gram Tables"
category: memory-and-scaling
modalities:
  - text
era: 2026
summary: "Applies the classic Chen et al. (2015) hashing trick to compressed hashed bigram/n-gram embedding tables by multiplying each bigram's retrieved vector by a fixed pseudo-random +/-1 sign, keeping self-terms exact (s^2 = +1) while turning hash collisions into zero-mean cross-talk noise."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - Bigram Hash Sign Trick
  - Rademacher Hashing Trick
  - Signed N-Gram Hash
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - smear-gate-embedding-mixing
  conflicts_with: []
  evolved_from:
    - engram-and-hashed-ngram-memory
observations:
  - source_label: "modded-nanogpt PR #299 (Record #83, @TrianX)"
    date: "2026-05"
    scale:
      params_total: "~124M GPT-2 speedrun scale"
      precision: "bf16"
    outcome: positive
    metric: "speedrun_time_to_3_28_val_loss"
    delta: "Total PR #299 gain of -0.96s (~0.5s attributed to the sign trick alone, p = 0.0024; unverified against live PR body) by multiplying colliding bigram hash lookups by deterministic pseudo-random +/-1 signs"
    notes: "Direct adaptation of Chen et al. (2015) signed hashing trick to compressed V^2 bigram lookup tables; Record #83 (~1.328 min / ~79.7s, May 20, 2026)."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/299"
    locator: "PR #299 description & ablation table"
assumptions:
  relies_on:
    - "Compressing V^2 token pairs (e.g. 50K^2 = 2.5B) into a small table guarantees dozens of unrelated bigrams collide on every row."
    - "Deterministic +/-1 sign flipping cancels interfering collision gradients in expectation while preserving each bigram's own gradient (since s_j^2 = +1)."
  why_it_stalled: "Mainly relevant once models incorporate aggressive hashed n-gram/bigram lookup tables (`engram-and-hashed-ngram-memory`); standard LLMs without n-gram tables have no hash collisions to mitigate."
sources:
  - title: "modded-nanogpt PR #299 (Bigram hash sign trick, Record #83, @TrianX)"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/299"
    kind: pull_request
---

## Problem & Motivation

Adding a trainable bigram (or n-gram) embedding lookup table to a Transformer (`engram-and-hashed-ngram-memory`) saves early attention heads from memorizing common two-token phrases. However, a full unigram-squared table has `V^2` entries (`50,257^2 ≈ 2.5 billion` rows!)—far too big to store directly.

Standard hash compression maps `(t_{i-1}, t_i)` into `M` rows (e.g., `M = 200K – 1M`). Because thousands of bigrams collide on every row `h`, **all colliding bigrams share the exact same vector `E[h]`** and average destructively—two unrelated bigrams (`"of the"` and `"malloc ("`) get stuck pulling `E[h]` in identical directions!

## Mechanism & Clean-Room Architecture

The **Rademacher sign trick** (adapted from Chen et al., 2015, *Compressing Neural Networks with the Hashing Trick*) attaches a **second independent deterministic hash** producing a sign `s(t_{i-1}, t_i) in {-1, +1}` (or even per-dimension/multi-head signs!).

- **Lookup:** `e_j = s_j * E[h_j]`
- **Gradient update:** Because `dL / dE[h_j] = s_j * (dL / de_j)`:
  - When bigram `j` reads back its own row later, `s_j * s_j = +1` — **its own signal recovers cleanly with the exact right sign!**
  - When an unrelated colliding bigram `k` reads row `h_j`, its sign `s_k` is independent of `s_j`, so `E[s_k * s_j] = 0` — **collisions cancel out as zero-mean noise instead of coherent destructive bias!**

Cost: **zero extra parameters**, a couple of integer bitwise XOR/multiply ops on token IDs, and one cheap sign multiplication!

```python
import torch
import torch.nn as nn


class SignedBigramHashEmbedding(nn.Module):
    """Hashed bigram lookup table with deterministic Rademacher (+/-1) sign trick."""

    def __init__(self, num_buckets: int, embed_dim: int, p1: int = 36313, p2: int = 27191, p_sign: int = 65537):
        super().__init__()
        self.num_buckets = num_buckets
        self.p1 = p1
        self.p2 = p2
        self.p_sign = p_sign
        self.table = nn.Embedding(num_buckets, embed_dim)
        nn.init.normal_(self.table.weight, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: [B, T] int64
        prev_ids = torch.zeros_like(token_ids)
        prev_ids[:, 1:] = token_ids[:, :-1]

        # Independent deterministic hashes for bucket index and +/-1 sign.
        # Use a SplitMix64-style bit-avalanche finalizer so sign bits are strictly
        # uncorrelated with low bits of mix_idx (even when num_buckets is divisible by 4).
        mix_idx = (prev_ids * self.p1) ^ (token_ids * self.p2)
        bucket = mix_idx.remainder(self.num_buckets)

        z = (prev_ids * self.p_sign) ^ (token_ids * 1315423911)
        z = (z ^ (z >> 30)) * (-4658895280553007687)  # 0xbf58476d1ce4e5b9 in signed int64
        z = (z ^ (z >> 27)) * (-7723592293110705685)  # 0x94d049bb133111eb in signed int64
        z = z ^ (z >> 31)
        sign = torch.where((z & 1) == 0, 1.0, -1.0).to(self.table.weight.dtype)

        return self.table(bucket) * sign.unsqueeze(-1)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **CRITICAL: Use *independent* hash functions for `bucket` and `sign`!** If `sign` is simply `(bucket & 1)` (derived from the bucket index itself), colliding bigrams get the **exact same sign**, completely breaking the trick! Always mix `prev_ids` and `token_ids` independently with separate coprime multipliers/shifts.
- **Avoid Python `%` negative-index issues / int32 overflow:** Perform token-ID hash mixing in `int64` and use `.remainder(num_buckets)` (or bitwise `& (num_buckets - 1)` when `num_buckets` is a power of 2—watch low-bit correlation!) so negative wrapped integers never trigger out-of-bounds CUDA gathers.
- **Multi-table or multi-head sign hashing:** Applying independent signs across `K` small tables (or `H` embedding chunks) suppresses collision variance by an extra factor of `1 / sqrt(K)`.
- **BOS / padding boundary hygiene:** Zero out or mask position `0` (and document-start tokens in packed sequences!) so a fake `(0, first_tok)` bigram never leaks across packed document boundaries.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `num_buckets` | `100K – 10M+` | Trade-off vs memory | Collision density per row |
| `sign_hash` | Independent `int64` mix | Strictly uncorrelated with `bucket` | Turns bias into zero-mean noise |
| `doc_mask` | Zero at doc starts | Mandatory with packing | Prevents cross-document bigram leakage |
| `table_wd` | `0.0` (or tiny) | Standard for sparse lookups | Prevents shrinking rare bigram rows |

## 100-Step Smoke Test

1. Hash 10,000 colliding bigram pairs mapping to the **same** bucket `h` and verify `mean(sign)` is close to `0.0` (`|mean| < 0.05`)—proving the sign hash is uncorrelated with the bucket hash.
2. Confirm position `0` and packed document-start tokens produce zero cross-document bigram mixing.
3. Verify step-time overhead vs unsigned bigram hash is negligible (`< 0.5%`).

## When NOT to Use

- **When `num_buckets` is nearly lossless (no collisions):** If you hash very few distinct observed bigrams into a giant table with near-zero collisions, signing adds tiny bit ops with nothing to cancel.
- **Dense models without hashed n-gram lookup tables:** Applies specifically to collision-compressed hash embeddings (`engram-and-hashed-ngram-memory`).
