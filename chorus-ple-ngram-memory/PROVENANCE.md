# Provenance — Chorus-PLE and n-gram memory embeddings

## Source and exact pins

- **DeepSeek Engram paper:** [arXiv:2601.07372v2](https://arxiv.org/abs/2601.07372v2), **CC BY 4.0**.
- **Official Engram repository:** [deepseek-ai/Engram](https://github.com/deepseek-ai/Engram/tree/fb7f84a21f91223715394a33a1dc24bbfb7f788e), commit `fb7f84a21f91223715394a33a1dc24bbfb7f788e`, **Apache-2.0**, no `NOTICE` file.
- **Chorus-grad GitHub:** [wdlctc/chorus-grad](https://github.com/wdlctc/chorus-grad/tree/31537025d012c60a9193e387844e9653491a4cdb), commit `31537025d012c60a9193e387844e9653491a4cdb`; GitHub reports **no license**, and the pinned tree has no `LICENSE`, `NOTICE`, or third-party notices.
- **Chorus-grad Hugging Face distribution:** [wdlctc/chorus-grad](https://huggingface.co/wdlctc/chorus-grad/tree/55ae62a8f51c7501f6bdc18ba493eba0269b5c0e), SHA `55ae62a8f51c7501f6bdc18ba493eba0269b5c0e`, whose README line 2 explicitly declares `license: apache-2.0`, and whose normalized source hash matches GitHub at `1a3de4c6a191d31499552731dfd909067ff5dd5d4258d26cde05bbda86a57fc1`; it contains byte-identical `src/embeddings.py`, `src/model.py`, and `src/heads.py` plus 330M/1B checkpoints. The grant is limited to the Hugging Face distribution.
- **TN-gram:** [arXiv:2606.08347](https://arxiv.org/abs/2606.08347), arXiv perpetual non-exclusive license.
- **FactorEngram:** [arXiv:2609.35578](https://arxiv.org/abs/2609.35578), **CC BY 4.0**, no official implementation linked.
- **Chorus paper/code:** [arXiv:2611.23386v3](https://arxiv.org/abs/2611.23386v3), **CC BY-NC-SA 4.0**; [dualverse-ai/chorus](https://github.com/dualverse-ai/chorus/tree/57c4de435014e93710404d680b4a0012e93e0659), **Apache-2.0** with `NOTICE.md` and MIT texts for nanochat/Parameter Golf.
- **NGramStore:** current [initial-d/ngram-store](https://github.com/initial-d/ngram-store/tree/3948f8d77cc204580e0630a7470f28d37c196b6b), MIT with third-party caveats; historical upload `51a63f43ad98a35b786667605b8176322b7aafe5` had no `LICENSE` or `PATENTS`.

## Verification performed

- Inspected the official Engram demo and Chorus-grad embedding/model/evaluation files, archived configurations, README, requirements, tests, and license metadata.
- Independently checked the Hugging Face README’s `license: apache-2.0` declaration and confirmed that normalized `src/embeddings.py` SHA-256 matches GitHub at `1a3de4c6a191d31499552731dfd909067ff5dd5d4258d26cde05bbda86a57fc1`.
- Confirmed that Chorus-PLE constructs a 256-dimensional vector from a 64-dimensional unigram, a 64-dimensional bigram CP product, and four 32-dimensional hashed heads, reused by odd-layer adapters. This is a simplified surrogate, not a faithful implementation of full TN-gram, FactorEngram, Chorus, or official Engram.
- Recomputed archived table sizes `226341` and `1096419`, both divisible by 3, contradicting the “prime-sized (S odd)” claim. Composite sizes do not themselves prove bad hashing, but no collision analysis is supplied.
- Recomputed `total_train` values **182,283,008 / 182,679,040 / 184,245,632**, active served values **143,649,536 / 144,048,896 / 145,615,616**, and adapters **1,179,648 / 1,579,008 / 3,145,728**, contradicting literal identical-total-parameter wording.
- Confirmed that prefetch is described as **“simulates single async DRAM prefetch”**, tables remain ordinary `nn.Embedding` modules, and evaluation calls `model.to(device)` with default CUDA. No serving DRAM/NVMe offload path was found.
- Confirmed missing training shards, trained checkpoints, `eval_reference/`, and `external/`; missing `paper_eval_reference.py`, cached downstream items, optional `external/onona_arch`, `tiktoken`, and `matplotlib`. Hugging Face supplies 330M/1B weights but not 142M phase-3 checkpoints.
- Recomputed final metrics rounding to `3.0166` and `3.0077` and all eight task averages `45.17`, `45.19`, and `45.28`. This is consistency checking, not independent H100 reproduction.
- Inspected NGramStore’s historical and current license/header notices and `docs/guides/engram_storage.md`, which says the inspected legacy callback uses a norm-ratio heuristic rather than the paper’s cosine criterion and that large-corpus results need separate reproduction.

## Reproducibility and verification limits

- Chorus-PLE is a simplified surrogate, not a faithful implementation of full TN-gram, FactorEngram, Chorus, or official Engram. Injection occurs after attention and MLP, whereas official Engram describes integration before attention.
- The prime-table claim is false, but composite sizes do not themselves prove bad hashing; no collision analysis is supplied.
- Host offload/zero GPU HBM is not implemented. Only parameters classified as offloadable in accounting should be reported; zero-GPU-HBM/async host prefetch must not be repeated as verified behavior.
- “Zero overhead” means zero extra LM-head matmuls, not zero total inference cost: hash lookups, concatenation, and odd-layer adapter matrix multiplications remain.
- Tests are smoke forward/backward/gradient/export tests only, with no known-answer hash, primality, or collision tests. Required training/data/evaluation artifacts and dependencies are incomplete.
- The official Engram demo mocks attention/MoE/mHC components and has no full trainer, tests, datasets, or trained checkpoints. Its 27B results are author-reported, not independently reproduced.
- NGramStore is a different research line: exact trie-backed lexical identities followed by post-training compaction. Its legacy callback does not implement the paper’s cosine criterion, and large-corpus results need separate reproduction.
- The Hugging Face Apache-2.0 grant is limited to that distribution and does not automatically cover GitHub-only paper/logs/assets or third-party tokenizer/data terms. NGramStore’s FastText-derived headers claim a BSD-style license and `PATENTS`, but the pinned tree lacks `PATENTS`; bundled `mylib` headers/binaries expose no clear notices.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested deeper research on n-gram and memory embeddings and PRs. This original critical research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written critical analysis and provenance metadata only. It does not vendor or relicense upstream code, assets, figures, logs, datasets, weights, or substantial paper text.
- **Upstream rights:** official Engram and dualverse Chorus are **Apache-2.0** and require retained license and modification notices. The Chorus-grad Hugging Face distribution separately declares **Apache-2.0**, limited to that distribution. TN-gram is non-exclusive; FactorEngram is **CC BY 4.0**; the Chorus paper is **CC BY-NC-SA 4.0**. NGramStore requires separate FastText, DATrie/`mylib`, binary, dataset, and evidence-artifact review. Preserve all applicable attribution and license notices.
- **Attribution:** cite DeepSeek Engram at `fb7f84a21f91223715394a33a1dc24bbfb7f788e`, Chorus-grad at `31537025d012c60a9193e387844e9653491a4cdb`, the Hugging Face distribution at `55ae62a8f51c7501f6bdc18ba493eba0269b5c0e`, and the related TN-gram, FactorEngram, Chorus, and NGramStore sources listed above.
- **Verification boundary:** this is a source-verified critical comparison, not an independent implementation or benchmark reproduction. No training, test suite, or full evaluation was executed.
