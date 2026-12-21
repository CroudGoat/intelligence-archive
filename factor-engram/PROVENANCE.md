# Provenance — FactorEngram

## Source and exact pins

- **Primary paper:** [arXiv:2609.35578v1](https://arxiv.org/abs/2609.35578v1), submitted **2026-09-28 16:35:18 UTC**.
- **PDF:** <https://arxiv.org/pdf/2609.35578v1>
- **HTML:** <https://arxiv.org/html/2609.35578v1>
- **TeX source:** <https://arxiv.org/src/2609.35578v1>
- **DOI:** <https://doi.org/10.48550/arXiv.2609.35578>
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Observed integrity hashes:** PDF SHA-256 `69117f35bdbec12a86483eac0cc0823963c5bd6401399180383834f8f44a3350`; source tar.gz SHA-256 `bb68ae2739a063f368130e8355a6fa628d2ae92197600c79cd315dda9954193e`.
- **Authors:** Bowen Yang, Jingbo Zhou, Qinghong Miao, Hua Wu. Affiliation is Baidu’s Large Model Frontier Research Department; Yang also lists Nanyang Technological University. Zhou and Wu are corresponding authors.
- **Status:** v1 preprint; the arXiv record does not establish acceptance or peer review.

## Verification performed

- Inspected the arXiv abstract, HTML full text, and TeX source, including the method, main results, ablations, experimental configuration, and comments about code availability.
- Recomputed the displayed result tables and deltas, including `49.82 − 48.10 = 1.72`, `49.82 − 48.94 = 0.88`, and the PIQA/BoolQ comparisons at 340M.
- Checked public repository and Hugging Face indexes for an official FactorEngram implementation, dataset, checkpoints, or release link; none were found in the inspected sources. This is not proof that an unlinked or private release does not exist.
- Did not execute model training, decoding, or the paper’s experimental suites.

## Reproducibility and verification limits

- No official FactorEngram repository, dataset, checkpoints, or release link was found in the paper/source or inspected public indexes. GitHub exact-repository and Baidu-user searches returned zero; Hugging Face model/dataset metadata searches returned zero, and the Hugging Face papers page shows zero models/datasets/Spaces citing the paper.
- Third-party artifacts `ctrltokyo/privacy-filter-ane-engram` and `alexandernicholson/pf` mention a hybrid `FactorEngramGate` for a PII screener, but they are not author-linked official FactorEngram code and are not a faithful full implementation of the paper’s coefficient-dictionary/L1 pipeline. Their Apache-2.0 license does not cover the paper.
- The arXiv TeX contains only a commented-out future-availability sentence and commented TODO/reproducibility material. The published configuration lacks tokenizer identity, seeds, hardware, checkpoint selection, exact hash/head/table accounting, dataset snapshot/filtering, and detailed NIAH/evaluation versions. The insertion-depth sweep is figure-only.
- Table 7’s averages recompute only by including LAMBADA accuracy as an eighth downstream task, although §4.1 lists seven downstream tasks.
- The stated 340M average improvement over Transformer is **1.76 percentage points**, but displayed values give `49.82 − 48.10 = 1.72` points.
- FactorEngram versus Engram+unigram is stated as **+0.92 points**, but Table 2 gives `49.82 − 48.94 = 0.88` points.
- Broad “all evaluation metrics” wording conflicts with detailed results: at 340M, FactorEngram trails Engram on PIQA (**68.06 vs 68.23**) and BoolQ (**59.42 vs 61.62**); at 1B its average is slightly below Engram.
- Table 6 reports a 1B backbone plus 2B lookup parameters but a total of **3.9B**; the simple sum is 3.0B, and the source TODO leaves exact table/head accounting unresolved.
- Hashed coefficient tables still have collisions; a shared dictionary is not collision removal.
- Only two scales and 8K context are evaluated, with no reported variance/significance or independent reproduction.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested deeper weight-space-programming and memory-embedding research and PRs. This original research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written critical analysis and provenance metadata only. It does not vendor or relicense the paper, figures, tables, code, datasets, weights, or other assets.
- **Upstream rights:** the paper remains under **CC BY 4.0**. Preserve the authors, title, exact v1 identifier and DOI, and the CC BY 4.0 license notice. Do not relicense or vendor upstream material.
- **Attribution:** cite Bowen Yang, Jingbo Zhou, Qinghong Miao, and Hua Wu, *FactorEngram: Factorized N-gram Memory with Basis-Level Gating for Language Models*, arXiv:2609.35578v1, CC BY 4.0.
- **Verification boundary:** this is a source-verified critical note, not an independent implementation or benchmark reproduction. Author-reported metrics are distinguished from independent arithmetic checks.
