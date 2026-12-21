---
id: embedding-untie-and-sparse-row-updates
name: Mid-Run Embedding/lm_head Untying & Sparse Row-Wise Embedding Updates
category: tokenization
modalities:
  - text
  - multimodal
era: 2026
summary: "Practitioner techniques optimizing the two massive V × d vocabulary tables: sharing embeddings early and untying lm_head at ~2/3 of training for free capacity specialization, plus updating only batch-touched embedding rows sparsely to slash AdamW bandwidth and inter-GPU All-Reduce traffic."
optimizes:
  - systems-throughput
  - sample-efficiency
evidence_tier: T4_practitioner_lore
aliases:
  - Mid-Run Untying
  - Sparse Row-Wise Embedding Adam
  - Embedding Gradient Accumulation
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off: []
blast_radius: optimizer-loop
symptoms_addressed:
  - low-mfu
  - slow-convergence
edges:
  requires:
    - bpe-and-vocab-scaling
  synergizes_with:
    - fused-chunked-cross-entropy
    - engram-and-hashed-ngram-memory
    - adamw-decoupled
  conflicts_with: []
  evolved_from:
    - bpe-and-vocab-scaling
observations:
  - source_label: "modded-nanogpt 2025-2026 Speedrun Techniques (Mid-Run Untying + Sparse Row Updates)"
    date: "2026-06"
    scale:
      params_total: "124M (50K vocab + 84.6M hashed n-gram table)"
      tokens: "<330M"
      precision: "bf16/fp8"
    outcome: positive
    metric: "wall_clock_and_val_loss"
    delta: "Untying embed and lm_head at ~2/3 of training + accumulating embed/lm_head grads for 2-4 steps + sparse row-wise updates (touching only active rows, beta1=0, scalar per-row v) cut step overhead and improved final validation loss"
    notes: "Tagged T4 practitioner lore because exact controlled ablations at 7B-70B scale are scarce, though standard large LLMs (Llama 3 8B+, DeepSeek-V3) already untie from step 0 while small LLMs (<3B) often tie from step 0."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Token embeddings `W_emb` and output unembedding `W_lm` (`[V, d]`, e.g., `128K × 4096 = 524M` parameters each!) behave completely differently from hidden Transformer matrices:
1. **Early Tie → Late Untie (Best of Both Worlds for `< 3B` models):** Tying `W_lm = W_emb` early accelerates representation bootstrap because every token receives dense `lm_head` softmax gradients on every step even when it doesn't appear as an input token! However, late in training input semantics and output next-token geometry diverge—**cloning and untying `W_lm` from `W_emb` at ~60–70% of training** lets both specialize cleanly during cooldown without paying early cold-start drag!
2. **Sparse Row-Wise Updates (Critical for Huge Vocabs & `engram-and-hashed-ngram-memory`):** In a single step, only a small fraction of rows in a `256K` vocab or `84M`-row n-gram table appear in the batch. Running dense AdamW sweeps and weight-decays **every single untouched row** every step! Tracking only `unique(input_ids)` touched rows (`beta1 = 0`, 1 scalar second moment per row, exchanged sparsely across GPUs every `k = 2–4` steps) slashes embedding optimizer memory and communication dramatically.

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def untie_lm_head_mid_run(embed_weight: torch.nn.Parameter, lm_head: torch.nn.Linear):
    # Call once at ~66% of training (remember to register the new parameter with the AdamW optimizer!)
    lm_head.weight = torch.nn.Parameter(embed_weight.detach().clone())
```

## Hyperparameter Knobs & Safe Defaults

- **Model size rule:** Below `~3B`, start tied and optionally untie at `~66%` (before WSD cooldown); above `~7B`, untie from step 0 (`W_emb` and `W_lm` are `< 8%` of total params).
- **Separate Embedding LR:** Even when using `muon-optimizer` on hidden matrices, embeddings and `lm_head` MUST use `adamw-decoupled` with their own tuned LR (often `10×–20×` higher in speedrun setups when initialized small, or `1× base_lr` in standard `mup-and-completep`).

## 100-Step Smoke Test

- Right after mid-run untying, verify `id(embed.weight) != id(lm_head.weight)` AND confirm `lm_head.weight` is present in `optimizer.param_groups` (forgetting to add the newly cloned Parameter to the optimizer silently freezes `lm_head` for the rest of training!).

## Tradeoffs, Failure Modes & Scale Behavior

- Untying adds `V * d` extra parameters (`~0.5B` for `V=128K, d=4096`) to model checkpoints and serving HBM, which matters on edge `1B` models (e.g., Llama 3.2 1B/3B and Gemma 2/3 stay tied to save ~250M–500M inference params).
