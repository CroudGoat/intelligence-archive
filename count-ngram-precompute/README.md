# COUNT: Offline n-gram count tables for host-memory language models

This is an original research note about **“The COUNT: Counting N-grams Unlocks Scaling on Host Memory and Training-Free Adaptation”** by Ian Magnusson, Noah A. Smith, and Pang Wei Koh. The primary paper is [arXiv:2610.20456v1](https://arxiv.org/abs/2610.20456), submitted 14 October 2026 and available under **CC BY 4.0**. The accompanying repository is [IanMagnusson/COUNT](https://github.com/IanMagnusson/COUNT), pinned at commit `31fd41ef4be88327d656af48463883628ceb8598` and licensed under Apache-2.0; the initial code release was `b2ac1d04f5bde297c682ec02cd8f6d74e096ff8a`, and the current pin updates the README only.

## Method

Before OLMo-core training, COUNT counts token n-grams through order 6 offline, applies stupid-backoff scores, and packs top-K continuations plus 8-bit scores into a host-mmap’ed table. During training and inference, exact causal-history lookup selects the longest matching orders, and COUNT forms a score-weighted average of the language model’s own output-head rows, added to the token embedding. Alternate domain-specific or smaller tables can be swapped at inference without retraining.

This is genuine offline precomputation, unlike nanoGPT’s learned on-clock hashed table plus runtime row cache.

## Reported results

These are author-reported claims, not independently reproduced measurements:

- A 1B model with a **797 GB** table reaches the validation loss of a standard transformer trained with **57% more compute** (repository headline). The paper abstract reports **46–89% more compute** for the same language-modeling loss and **6–56% more compute** for downstream task loss.
- The flagship 797 GB table serves the 370M, 600M, 760M, and 1B backbones; the 60M, 100M, and 190M backbones use a 17.1 GB table built with tighter count thresholds.
- Domain-specific tables are 83.398 GB for math, 81.723 GB for biomedical, and 80.151 GB for law, compared with 797.487 GB for the original general-domain table. Smaller general tables of 459.222, 142.037, 68.458, and 17.114 GB were also evaluated.
- Throughput retains **93.1–97.8%** of standard-transformer training throughput, **95.5–95.8%** for prompt prefill, and **95.9–96.7%** for autoregressive decoding. Inference-time host offloading of learned embedding rows retains **95.9–96.0%** of prefill throughput and **93.9–96.0%** of decode throughput.

## Reproducibility evidence and limitations

- Tests include brute-force counts, partition/worker invariance, byte-identical simple versus optimized count/scoring/packing, causal/EOS boundaries, lookup-oracle comparisons, equation/gradient checks, and metric aggregation.
- Hugging Face tables include build manifests and `SHA-256SUMS`:
  - 17 GB table: `e32a6f3a4e59dbcc87db79d0b6544b8006f7f0feaa17ecff261c30bf4b893ea4`
  - 797 GB table: `cb0a92b1cbd6adb7464f0974c1a8f3acc3d2967922afe16c08528d5bcc8e6833` Checkpoints are COUNT `b3522bbbe693069f55ed61582701d2cc35f88807`, learned `f73f004dc4aa20346d40d82b2ca11f8217eb76e5`, and standard `748e5de4cb046bb9963c37bb7133ea6b0802eac3`.
- The repository explicitly is **not the paper’s optimized throughput runtime**: it uses main-process lookup before each forward pass rather than data-loader workers, and learned n-gram embeddings use a dense optimizer rather than sparse row-wise updates.
- Released learned checkpoints use sparse optimizer state and cannot be resumed in this code. The 190M COUNT checkpoints are reproductions, not the original reported weights.
- I did not execute the full test suite, training, or verification of multi-hundred-GB hashes.
- **Important correction:** COUNT adds no learned **n-gram count table**, but amplification still adds trainable LayerNorm weight and bias (**2 × d_model parameters**). The pinned `CountNgramEmbedding` creates `self.output_norm = nn.LayerNorm(d_model)`, and `count_embedding_test.py` explicitly optimizes and checks those parameters. The compared baseline is unamplified. Do not repeat the paper’s unqualified “adds no learned parameters” claim.

## License and attribution

The paper, code, and checkpoints are **Apache-2.0** as applicable, but **TABLES are separately ODC-BY**, not CC BY. Underlying Dolma, data, and tokenizer terms remain separate. This note is newly written archive metadata under **MITNC-1.0**. It does not vendor or relicense upstream code, tables, weights, figures, or result artifacts. Preserve the authors, arXiv identifier, repository commit, Hugging Face table/checkpoint pins, and all applicable license notices.
