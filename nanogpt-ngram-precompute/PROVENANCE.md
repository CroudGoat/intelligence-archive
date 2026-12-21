# Provenance — NanoGPT n-gram precompute

## Source and exact pins

- **Repository:** [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), `master` commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71`, MIT ©2024 Keller Jordan.
- **Record #62 / PR #201:** merge `93f0e6b9373b0791f7893c953a14ce35002e978e`, head `b2e8f82f0432618ae12ad33ebc6af68e815e1c32`.
- **Record #92 / PR #360 (ANVIL2):** merge `f9b6266f0b0aa3f4316b86394bce9304c84afdf8`, head `4f5270e5753b432a10d012bef3b2c4ca2d933707`.
- **Refactored n-gram files:** commit `f380c1f009def747c8843a5c2894b28ac72cf50b`.
- **Sparse bigram gradient communications:** commit `b893aedac55bf27757eca60792fa23b9678a452d`.
- **Direct PR #360 comment by devenpzak (contributor):** <https://github.com/KellerJordan/modded-nanogpt/pull/360#issuecomment-5490848031> (“Nothing is precomputed”; table learned entirely inside the timed run).

## Verification performed

- Inspected `ngram_table.py`, `perf/kernels/ngram_embed.py`, `perf/kernels/ngram_adam.py`, `perf/row_prefetch.py`, `sharded_rows.py`, the record #62 README, the sparse-bigram README, and the ANVIL2 README/statistics.
- Confirmed devenpzak’s direct PR #360 comment that the table is zero-initialized and learned entirely inside the timed run, with warmup reset and zero-shard assertions.
- Confirmed the three distinct mechanisms: per-batch CPU bigram hashing, cycle-level sorted-unique row-list preparation, and post-update row-cache filling. The full table is not precomputed off-clock.
- Recomputed record #62’s six-log mean as 98.4295 s and loss 3.2775667, and the ANVIL2 18-run means as 39.913722 s and 3.277311111, consistent with the published rounded values. One raw log is missing and is disclosed as ledger-only.
- Ran standalone NumPy hash/collision and document-reset checks: 100,000 bigrams had 99,889 unique rows (111 collisions), 100,000 trigrams had 99,858 unique rows (142 collisions), reserved document-start rows matched the documented constants, and a 6,144-position cycle had 12,276 row reads versus 9,199 unique rows (1.334× reduction).

## Reproducibility and verification limits

- No full speedrun, distributed training run, or Engram reproduction was performed. The patched FlashAttention GitHub repository returned 404; the record README provides a Hugging Face artifact revision and hash-verification recipe instead.
- Record #62 bundles bigram embedding, another bug fix, a step-count reduction, and a cooldown change, so it is not an isolated bigram effect. The ANVIL2 n-gram ablation is normalized from mostly two-leg measurements using 164 ms/millinat, not a pure measured saving.
- The standalone NumPy checks model hash/reset logic only. They do not execute the full trainer, prove collision behavior at scale, or establish generalization.
- The separately built `_ptp_table_fill()` is a prefix-token/vocabulary table built inside the timed region, not an n-gram table.
- DeepSeek Engram is a standalone demonstration with mocked components and no full trainer, tests, datasets, or trained checkpoints; it downloads the DeepSeek-V3 tokenizer with `trust_remote_code=True`.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested deeper research on n-gram and memory embeddings and PRs. This original corrective research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written corrective prose, source pins, and local analysis records only. It does not vendor or relicense upstream code, data, logs, weights, figures, or prompts.
- **Upstream rights:** `modded-nanogpt` remains under **MIT** ©2024 Keller Jordan. DeepSeek Engram remains under **Apache-2.0** with its own notices. Preserve all applicable attribution and license notices.
- **Attribution:** cite KellerJordan/modded-nanogpt at the commits above, the record #62 and #92 documentation, and devenpzak’s PR #360 comment.
- **Verification boundary:** the corrective conclusion is based on devenpzak’s direct PR #360 comment and source inspection. No full speedrun or independent benchmark reproduction was performed.
