# Provenance — COUNT offline n-gram precompute

## Source and exact pins

- **Paper:** [arXiv:2610.20456v1](https://arxiv.org/abs/2610.20456), submitted **14 October 2026 16:38:19 UTC**, DOI `10.48550/arXiv.2610.20456`, **CC BY 4.0**.
- **Authors:** Ian Magnusson, Noah A. Smith, Pang Wei Koh (University of Washington; Noah A. Smith also Allen Institute for AI).
- **Repository:** [IanMagnusson/COUNT](https://github.com/IanMagnusson/COUNT), commit `31fd41ef4be88327d656af48463883628ceb8598`, **Apache-2.0**.
- **Initial code release:** `b2ac1d04f5bde297c682ec02cd8f6d74e096ff8a`; the current pin updates the README only.
- **Hugging Face tables:** [count-ngram-tables](https://huggingface.co/datasets/IanMagnusson/count-ngram-tables/tree/5a284fd648f90a45add297fe077233721796e062), with build manifests and `SHA-256SUMS`:
  - 17 GB table: `e32a6f3a4e59dbcc87db79d0b6544b8006f7f0feaa17ecff261c30bf4b893ea4`
  - 797 GB table: `cb0a92b1cbd6adb7464f0974c1a8f3acc3d2967922afe16c08528d5bcc8e6833`
- **Checkpoints:** [COUNT](https://huggingface.co/IanMagnusson/count-checkpoints-count/tree/b3522bbbe693069f55ed61582701d2cc35f88807), [learned n-gram baseline](https://huggingface.co/IanMagnusson/count-checkpoints-learned-ngram/tree/f73f004dc4aa20346d40d82b2ca11f8217eb76e5), [standard transformer](https://huggingface.co/IanMagnusson/count-checkpoints-standard-transformer/tree/748e5de4cb046bb9963c37bb7133ea6b0802eac3).

## Verification performed

- Inspected the arXiv abstract and HTML full text, repository README, license, requirements, tests, `model.py`, and `count_embedding_test.py`.
- Confirmed offline counting through order 6, stupid-backoff scoring, packed top-K continuations with 8-bit scores, host-mmap’ed tables, causal-history lookup, score-weighted output-head averaging, and inference-time table swapping.
- Inspected tests covering brute-force counts, partition/worker invariance, byte-identical simple versus optimized count/scoring/packing, causal/EOS boundaries, lookup-oracle comparisons, equation/gradient checks, and metric aggregation.
- Inspected Hugging Face table manifests and `SHA-256SUMS` and checkpoint identifiers. Did **not** execute the full test suite, training, or verification of multi-hundred-GB hashes.
- Confirmed in `model.py` that `CountNgramEmbedding` creates `self.output_norm = nn.LayerNorm(d_model)`, and in `count_embedding_test.py` that the test optimizes and checks `output_norm.weight` and `output_norm.bias`.

## Reproducibility and verification limits

- The repository explicitly is **not the paper’s optimized throughput runtime**: it uses main-process lookup before each forward pass rather than data-loader workers, and learned n-gram embeddings use a dense optimizer rather than sparse row-wise updates.
- Released learned checkpoints use sparse optimizer state and cannot be resumed in this code. The 190M COUNT checkpoints are reproductions, not the original reported weights.
- COUNT adds no learned **n-gram count table**, but amplification still adds trainable LayerNorm weight and bias (**2 × d_model parameters**). The compared baseline is unamplified. The paper’s unqualified “adds no learned parameters” claim must not be repeated.
- TABLES are separately **ODC-BY**, not CC BY. Underlying Dolma, data, and tokenizer terms remain separate.
- No full test suite, training run, or multi-hundred-GB hash verification was performed for this note.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested deeper research on n-gram and memory embeddings and PRs. This original research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written explanatory prose and provenance metadata only. It does not vendor or relicense upstream code, tables, weights, figures, datasets, or result artifacts.
- **Upstream rights:** the paper, code, and checkpoints are **Apache-2.0** as applicable, but **TABLES are separately ODC-BY**. Underlying Dolma, data, and tokenizer terms remain separate. Preserve all applicable attribution and license notices.
- **Attribution:** cite Ian Magnusson, Noah A. Smith, and Pang Wei Koh, *The COUNT: Counting N-grams Unlocks Scaling on Host Memory and Training-Free Adaptation*, arXiv:2610.20456v1, CC BY 4.0, and IanMagnusson/COUNT at the pinned commit and Hugging Face artifact revisions.
- **Verification boundary:** this is a source-verified research note, not an independent implementation or benchmark reproduction. Author-reported quality and throughput claims are distinguished from local source and arithmetic checks.
