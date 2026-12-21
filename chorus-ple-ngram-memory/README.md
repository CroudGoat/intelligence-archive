# Chorus-PLE and n-gram memory embeddings: a critical comparison

This is an original critical research note about **Chorus-PLE** and related n-gram/memory-embedding methods. It distinguishes reported claims from source-verified behavior and does not treat a simplified implementation as a faithful reproduction of the referenced methods.

## Primary sources and exact pins

- **DeepSeek Engram paper:** [arXiv:2601.07372v2](https://arxiv.org/abs/2601.07372v2), **CC BY 4.0**. Official repository: [deepseek-ai/Engram](https://github.com/deepseek-ai/Engram/tree/fb7f84a21f91223715394a33a1dc24bbfb7f788e), **Apache-2.0**, with no `NOTICE` file.
- **Chorus-grad GitHub:** [wdlctc/chorus-grad](https://github.com/wdlctc/chorus-grad/tree/31537025d012c60a9193e387844e9653491a4cdb), commit `31537025d012c60a9193e387844e9653491a4cdb`; GitHub reports **no license**, and the pinned tree has no `LICENSE`, `NOTICE`, or third-party notices.
- **Separate Chorus-grad Hugging Face distribution:** [wdlctc/chorus-grad](https://huggingface.co/wdlctc/chorus-grad/tree/55ae62a8f51c7501f6bdc18ba493eba0269b5c0e), SHA `55ae62a8f51c7501f6bdc18ba493eba0269b5c0e`, whose README line 2 explicitly declares `license: apache-2.0`, and whose normalized source hash matches GitHub at `1a3de4c6a191d31499552731dfd909067ff5dd5d4258d26cde05bbda86a57fc1`; it contains byte-identical `src/embeddings.py`, `src/model.py`, and `src/heads.py` plus 330M/1B checkpoints. This grant is limited to the Hugging Face distribution and does not automatically cover GitHub-only paper/logs/assets or third-party tokenizer/data terms.
- **TN-gram:** [arXiv:2606.08347](https://arxiv.org/abs/2606.08347), arXiv perpetual non-exclusive license.
- **FactorEngram:** [arXiv:2609.35578](https://arxiv.org/abs/2609.35578), **CC BY 4.0**, with no official implementation linked.
- **Chorus paper/code:** [arXiv:2611.23386v3](https://arxiv.org/abs/2611.23386v3), **CC BY-NC-SA 4.0**; [dualverse-ai/chorus](https://github.com/dualverse-ai/chorus/tree/57c4de435014e93710404d680b4a0012e93e0659), **Apache-2.0** with `NOTICE.md` and MIT texts for nanochat/Parameter Golf.
- **NGramStore:** current [initial-d/ngram-store](https://github.com/initial-d/ngram-store/tree/3948f8d77cc204580e0630a7470f28d37c196b6b) has an MIT grant with third-party caveats; historical upload `51a63f43ad98a35b786667605b8176322b7aafe5` had no `LICENSE` or `PATENTS`.

## What Chorus-PLE actually implements

At commit `31537025…`, `src/embeddings.py` constructs one 256-dimensional vector: a 64-dimensional unigram, a 64-dimensional bigram computed as `cp_curr[x_t] * cp_prev[x_{t-1}]`, and four 32-dimensional hashed heads (two bigram and two trigram). The same prefetched vector is reused by odd-layer adapters. This is a **synthesis/simplification**, not a faithful implementation of full TN-gram, FactorEngram, Chorus, or official Engram:

- It has only a rank-one pairwise CP interaction, not full TN-gram sharing across orders with order-absorption vectors, normalization, and per-order scales.
- It does not implement FactorEngram’s shared dictionary coefficients, L1 sparsity, and dictionary-based gating/reconstruction.
- It simplifies Chorus’s refinement, input injection, hidden-state rescaling, and projection.
- Its `engram_deepseek` mode omits official tokenizer compression, per-layer seeded multipliers, distinct prime capacities, mHC branches, signed-square-root gates, and dilation 3. Injection occurs after attention and MLP, whereas official Engram describes integration before attention.

## Critical findings

1. **“Prime-sized (S odd)” is inaccurate.** The code merely increments an even table size to odd. Archived configurations give `S = 226341` and `S = 1096419`, both divisible by 3. Composite sizes do not themselves prove bad hashing, but the prime claim is false and no collision analysis is supplied.
2. **Literal “match total parameters identically” is unsupported.** PLE / Engram / Chorus-38M have `total_train` values **182,283,008 / 182,679,040 / 184,245,632**, active served values **143,649,536 / 144,048,896 / 145,615,616**, and adapters **1,179,648 / 1,579,008 / 3,145,728**. Sparse tables are nearly matched at approximately 38.63M, but totals are not identical.
3. **Host offload/zero GPU HBM is not implemented.** `src/embeddings.py:362-363` says prefetch **“simulates single async DRAM prefetch.”** Tables remain ordinary `nn.Embedding` modules, and `eval_paper_suite.py:60-62` loads the full model then calls `model.to(device)` with default CUDA, moving sparse tables to GPU. No serving DRAM/NVMe offload path was found. Report only that parameters are **classified as offloadable in accounting**.
4. **“Zero overhead” means zero extra LM-head matmuls, not zero total inference cost.** Hash lookups, concatenation, and odd-layer q/k/v/out adapter matrix multiplications remain.
5. **Reproduction artifacts are incomplete.** The pinned GitHub tree lacks training shards, trained checkpoints, `eval_reference/`, and `external/`. `eval_paper_suite.py` requires missing `paper_eval_reference.py`, cached downstream items, and optionally `external/onona_arch`; it also imports `tiktoken`, absent from `requirements.txt`. Figure generation requires `matplotlib`, also absent from the two-item requirements file. Hugging Face supplies 330M/1B weights, but not the 142M phase-3 checkpoints.
6. **The official Engram demo is not a full reproduction stack.** Attention/MoE/mHC components are mocked, and there is no full trainer, tests, datasets, or trained checkpoints. The demo downloads the DeepSeek-V3 tokenizer with `trust_remote_code=True`; its last code commit predates paper v2. The paper’s 27B results should be cited as author-reported, not independently reproduced from this repository.
7. **NGramStore is a different research line.** It concerns exact trie-backed lexical identities followed by post-training compaction, not DeepSeek’s hashed token-level conditional memory. Its own `docs/guides/engram_storage.md` says the inspected legacy callback uses a norm-ratio heuristic rather than the paper’s cosine criterion and that large-corpus savings and downstream quality require separate reproduction. Current root licensing is MIT with Facebook/Yimin Du notices; FastText-derived headers claim a BSD-style license and a `PATENTS` file, but the pinned tree has no `PATENTS`; bundled `mylib` headers/binaries expose no clear copyright/license notices. AG News and other evidence artifacts have separate terms.

Archived metrics are internally consistent in places: final metrics round to the paper’s `3.0166` and `3.0077`, and all eight task accuracies recompute to stored averages `45.17`, `45.19`, and `45.28`. This is consistency checking, **not independent H100 reproduction**.

## License and attribution boundaries

- The Hugging Face Chorus distribution at SHA `55ae62a8f51c7501f6bdc18ba493eba0269b5c0e` explicitly declares **Apache-2.0** and contains byte-identical `src/embeddings.py`, `src/model.py`, and `src/heads.py` plus 330M/1B checkpoints. That grant is limited to the Hugging Face distribution and does not automatically cover GitHub-only paper/logs/assets or third-party tokenizer/data terms.
- Official Engram and dualverse Chorus are **Apache-2.0** and require retained license and modification notices. TN-gram is non-exclusive; FactorEngram is **CC BY 4.0**; the Chorus paper is **CC BY-NC-SA 4.0**. NGramStore needs separate FastText, DATrie/`mylib`, binary, dataset, and evidence-artifact review.
- This note is newly written archive metadata under **MITNC-1.0**. It does not vendor or relicense upstream code, assets, figures, logs, datasets, weights, or substantial paper text. Preserve all applicable attribution and license notices.
