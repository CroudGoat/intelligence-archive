# NanoGPT n-gram precompute: what is actually cached

This is an original corrective research note about n-gram precomputation in the **modded-nanogpt speedrun**. The central finding is that there is **no dataset-wide, off-clock n-gram precomputation or pretrained infini-gram table**. The speedrun learns its hashed n-gram embedding table during the timed run.

## Direct evidence

A direct comment by **devenpzak** (contributor) on PR #360 states **“Nothing is precomputed”** and explains that the table is initialized to zero and learned entirely inside the timed run: <https://github.com/KellerJordan/modded-nanogpt/pull/360#issuecomment-5490848031>.

Exact source pins inspected:

- Repository: [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), `master` commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71` (MIT, ©2024 Keller Jordan).
- Record #62 / PR #201: merge `93f0e6b9373b0791f7893c953a14ce35002e978e`, head `b2e8f82f0432618ae12ad33ebc6af68e815e1c32`.
- Record #92 / PR #360 (ANVIL2): merge `f9b6266f0b0aa3f4316b86394bce9304c84afdf8`, head `4f5270e5753b432a10d012bef3b2c4ca2d933707`.
- Refactored n-gram files: commit `f380c1f009def747c8843a5c2894b28ac72cf50b`.
- Sparse bigram gradient communications: commit `b893aedac55bf27757eca60792fa23b9678a452d`.

## What is actually precomputed

1. **Per-batch CPU hashing.** Record #62’s data-loader computes bigram hashes on the CPU during each iteration and transfers them to the GPU with `non_blocking=True`. This is per-batch preparation, not a pretrained table.
2. **Cycle-level row-list preparation.** Later code builds sorted-unique row IDs for an update cycle on a host prep thread, using future batches from `ScheduledBatches`. Pinned upload rings and the three row-pull stages—request, exchange IDs, and start fetch—prepare a compact row cache before the cycle runs.
3. **On-clock table learning.** The sharded n-gram table and separate 8,192-row ±1 sign pool are zero-initialized and trained with sparse Adam during the timed run. Warmup ends with a model/optimizer reset, and the trainer asserts and restores the zero shard.

The row cache avoids refetching rows whose values cannot change between update events. It does not make the embedding table pretrained or off-clock.

## What is not precomputed

- There is no dataset-wide n-gram embedding table trained before the timed run and no pretrained infini-gram model.
- The separately built `_ptp_table_fill()` is a prefix-token/vocabulary table constructed inside the timed region; it is not an n-gram table.
- Runtime row caching and host-side hash/list preparation must not be described as off-clock n-gram pretraining.

## Independent local checks

A standalone NumPy model of the documented hash and reset logic produced:

- 100,000 random bigrams: **99,889 unique rows**, 111 collisions (0.111%).
- 100,000 random trigrams: **99,858 unique rows**, 142 collisions (0.142%).
- Per-document reset checks produced the reserved bigram row `42,301,439` and reserved trigram rows `84,602,879` at each document start.
- A four-sequence cycle of 6,144 token positions produced **12,276 row reads but only 9,199 unique rows**, a **1.334× read reduction** from cycle-level deduplication.

These are standalone models of the hash and reset logic, not execution of the full trainer and not proof of generalization or of the authors’ complete training dynamics.

## Verification and rights limits

- The speedrun repository is **MIT** licensed, ©2024 Keller Jordan. DeepSeek Engram’s repository is **Apache-2.0**, but contains only a standalone demonstration with mocked components and no full trainer, tests, datasets, or trained checkpoints; it downloads the DeepSeek-V3 tokenizer with `trust_remote_code=True`.
- No full speedrun or Engram reproduction was performed here. The patched FlashAttention repository returned 404, although the record README supplies a Hugging Face artifact revision and hash-verification recipe.
- Record results bundle multiple changes. The n-gram ablation’s +7.05 s is normalized from mostly two-leg measurements using 164 ms/millinat; it is not a pure measured saving. One raw log is missing, with its metrics disclosed as ledger-only.
- This note is newly written archive metadata under **MITNC-1.0**. It does not vendor or relicense upstream code, data, logs, weights, figures, or prompts. Preserve the repository attribution, exact commits, and the author’s direct comment.
