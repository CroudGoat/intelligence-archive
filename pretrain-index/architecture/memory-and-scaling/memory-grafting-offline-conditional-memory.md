---
id: memory-grafting-offline-conditional-memory
name: "Memory Grafting (Offline Conditional N-Gram Memory from Frozen Models)"
category: memory-and-scaling
modalities:
  - text
era: 2026
summary: "Replaces from-scratch learning of massive Engram lookup tables with offline-extracted hidden states from a frozen pretrained grafting model indexed by exact longest-match n-gram suffix lookup (O(1) expected), adapted via lightweight projections/gates with a hash-based Engram fallback."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - Memory Grafting
  - Offline Conditional Memory
secondary_categories: []
scale_regimes:
  - small-mid
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
blast_radius: data-pipeline
symptoms_addressed:
  - late-stage-plateau
  - slow-convergence
edges:
  requires:
    - engram-and-hashed-ngram-memory
  synergizes_with: []
  conflicts_with: []
  evolved_from:
    - engram-and-hashed-ngram-memory
observations:
  - source_label: "Memory Grafting (Cheng et al., 2026)"
    date: "2026-05"
    scale:
      params_total: "2.8B and 0.92B recipients (grafted from frozen models incl. Qwen3.5-35B-A3B)"
      precision: "bf16"
    outcome: positive
    metric: "avg_benchmark_score"
    delta: "At 2.8B matched budget: avg benchmark 51.95 (MoE) / 52.43 (vanilla Engram) -> 53.86 (Memory Grafting); at 0.92B all grafting models beat baselines, strongest with Qwen3.5-35B-A3B"
    notes: "Runs the grafting model strictly offline over frequent local n-grams; exact longest-match suffix lookup is O(1) expected time with respect to bank size, with hash-based Engram fallback for unmatched contexts."
    source_url: "https://arxiv.org/abs/2605.20948"
    locator: "Abstract, submitted 2026-05-20"
assumptions:
  relies_on:
    - "A strong pretrained teacher/grafting model can be run offline once to populate high-quality latent representations for frequent local n-grams."
    - "Exact longest-match suffix lookup + lightweight adapter gates preserve capacity gains without updating giant lookup embeddings during pre-training."
  why_it_stalled: "Requires building and serving a large offline conditional memory bank and matching tokenizer boundaries; tested up to 2.8B recipients so far."
sources:
  - title: "Memory Grafting: Scaling Language Model Pre-training via Offline Conditional Memory"
    url: "https://arxiv.org/abs/2605.20948"
    kind: paper
---

## Mechanism

Conditional memory architectures such as `engram-and-hashed-ngram-memory` decouple static factual/lexical capacity from active FLOPs using giant n-gram lookup tables, but learning those tables **from scratch** during pre-training consumes significant optimization budget and can remain under-trained for rare phrases.

**Memory Grafting** reuses a **frozen pretrained grafting model** strictly offline to construct the conditional memory bank:

1. **Offline bank construction:** Collect frequent local n-grams from the pre-training corpus, pass them through the frozen grafting model **once offline**, and store each n-gram's **final-token hidden representation** in a keyed lookup bank.
2. **Exact longest-match suffix lookup (`O(1)` expected):** During recipient pre-training and inference, look up the longest matching suffix ending at token position $t$ using a hash-table suffix index (`O(1)` expected lookup independent of total bank size).
3. **Lightweight adaptation + Engram fallback:** Project and gate the retrieved frozen latent state into the recipient's residual stream via small trainable adapters; whenever no n-gram matches in the offline bank, fall back to a trainable hash-based Engram entry so coverage remains 100%.

Because the grafting model never executes online during training or serving, Memory Grafting injects frontier latent capacity (e.g., from `Qwen3.5-35B-A3B`) at minimal compute overhead.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn

class MemoryGraftingAdapter(nn.Module):
    """Minimal adapter injecting frozen offline n-gram states with fallback."""

    def __init__(self, d_graft: int, d_model: int, fallback_buckets: int = 1024):
        super().__init__()
        self.proj = nn.Linear(d_graft, d_model, bias=False)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.fallback = nn.Embedding(fallback_buckets, d_graft)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)  # Gentle initial injection

    def forward(
        self,
        h: torch.Tensor,              # [B, T, d_model] recipient hidden state
        graft_vec: torch.Tensor,      # [B, T, d_graft] offline lookup (zeros on miss)
        hit_mask: torch.Tensor,       # [B, T] bool: True where exact suffix hit
        fallback_ids: torch.Tensor,   # [B, T] hash bucket ids for Engram fallback
    ) -> torch.Tensor:
        fb = self.fallback(fallback_ids).to(graft_vec.dtype)
        mem_raw = torch.where(hit_mask.unsqueeze(-1), graft_vec, fb)
        mem = self.proj(mem_raw)
        g = torch.sigmoid(self.gate(torch.cat([h, mem], dim=-1)))
        return h + g * mem
```

## Hyperparameter Knobs & Safe Defaults

- **Grafting model quality:** Stronger grafting models yield stronger recipients (`Qwen3.5-35B-A3B` outperformed smaller variants at `0.92B` scale).
- **Gate initialization:** Initialize adapter gate bias negative (e.g., `-2.0`) so the recipient starts cleanly from its normal residual stream and ramps in grafted memories smoothly.
- **Fallback coverage:** Always keep a trainable hash-based Engram fallback active for rare or out-of-bank contexts.

## 100-Step Smoke Test

- Verify **exact lookup hit rate** over a sample training batch (healthy coverage on frequent n-grams while fallback handles unseen suffixes without NaN/zero-division).
- Confirm gate activation mean rises smoothly away from its initial bias and that disabling grafted states at step 100 measurably increases validation loss on frequent lexical contexts.
- Assert **zero gradients** flow to the offline memory bank tensors (only the lightweight adapter and fallback table receive updates).

## Tradeoffs, Failure Modes & Scale Behavior

- **Storage & I/O:** Storing float16/bf16 final-token hidden states for millions of frequent n-grams requires fast CPU/NVMe/host-memory prefetching aligned with data loading.
- **Cross-tokenizer alignment:** Using a grafting model with a different tokenizer requires aligning byte/string suffix keys offline before indexing.
- **Scale horizon:** Verified against MoE and vanilla Engram under matched budgets at `0.92B` and `2.8B` (`51.95` MoE / `52.43` Engram → `53.86` avg benchmark); frontier `10B–100B+` validation remains open.
