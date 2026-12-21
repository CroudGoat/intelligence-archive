# FactorEngram: Factorized N-gram Memory with Basis-Level Gating

This is an original research note about **“FactorEngram: Factorized N-gram Memory with Basis-Level Gating for Language Models”** by Bowen Yang, Jingbo Zhou, Qinghong Miao, and Hua Wu. The primary source is [arXiv:2609.35578v1](https://arxiv.org/abs/2609.35578v1), submitted 28 September 2026, available under **CC BY 4.0**. It is a v1 preprint, not evidence of acceptance or peer review.

## Method

FactorEngram uses direct unigram lookup and hashed bigram/trigram lookup to retrieve coefficients over a shared learned dictionary. A projected/RMSNorm-normalized hidden state produces per-basis sigmoid gates; gated coefficients are reconstructed through the dictionary, projected, passed through a causal convolution, and residually inserted before attention at layers 10 and 12 by default. Training jointly optimizes next-token NLL plus an L1 coefficient penalty.

## Reported results

The following values are from the paper’s main results (author-reported, not independently reproduced). Columns are WikiText PPL, LAMBADA PPL, average downstream accuracy, and NIAH-1/2/3 accuracy.

| Scale/model | WikiText PPL | LAMBADA PPL | Avg. downstream | NIAH-1/2/3 |
|---|---:|---:|---:|---:|
| 340M Transformer | 23.19 | 24.90 | 48.10 | 44.2/47.7/22.1 |
| 340M Engram | 22.29 | 23.94 | 49.06 | 69.8/37.6/15.0 |
| 340M FactorEngram | **21.29** | **21.69** | **49.82** | **70.6/79.1/58.3** |
| 1B Transformer | 15.57 | 11.73 | 55.61 | 47.5/72.8/25.7 |
| 1B Engram | 15.60 | 11.83 | 55.81 | 45.8/75.2/16.6 |
| 1B FactorEngram | **15.57** | **11.39** | 55.80 | **72.0/84.5/44.2** |

The 340M models use 30B tokens and the 1B models 120B tokens, with 8K context. The 1B FactorEngram average is slightly **below Engram**, and its WikiText result is only a tie at reported precision.

## Critical inconsistencies and limitations

- Table 7’s averages recompute only when **LAMBADA accuracy is included as an eighth downstream task**, although §4.1 lists seven downstream tasks.
- The stated 340M average improvement over Transformer is **1.76 percentage points**, but displayed values give `49.82 − 48.10 = 1.72` points.
- FactorEngram versus Engram+unigram is stated as **+0.92 points**, but Table 2 gives `49.82 − 48.94 = 0.88` points.
- Broad “all evaluation metrics” wording conflicts with detailed results: at 340M, FactorEngram trails Engram on PIQA (**68.06 vs 68.23**) and BoolQ (**59.42 vs 61.62**); at 1B its average is slightly below Engram.
- Table 6 reports a 1B backbone plus 2B lookup parameters but a total of **3.9B**; the simple sum is 3.0B, and the source TODO leaves exact table/head accounting unresolved.
- Hashed coefficient tables still have collisions; a shared dictionary is not collision removal.
- Only two scales and 8K context are evaluated, with no reported variance/significance or independent reproduction.
- No official FactorEngram implementation, dataset, checkpoints, or release link was found in the paper/source or inspected public indexes. GitHub exact-repository and Baidu-user searches returned zero; Hugging Face model/dataset metadata searches returned zero, and the Hugging Face papers page shows zero models/datasets/Spaces citing the paper. This is not proof that an unlinked or private release does not exist.
- Third-party artifacts `ctrltokyo/privacy-filter-ane-engram` and `alexandernicholson/pf` mention a hybrid `FactorEngramGate` for a PII screener, but they are not author-linked official FactorEngram code and are not a faithful full implementation of the paper’s coefficient-dictionary/L1 pipeline. Their Apache-2.0 license does not cover the paper.
- The arXiv TeX contains only a commented-out future-availability sentence and commented TODO/reproducibility material. The published configuration lacks tokenizer identity, seeds, hardware, checkpoint selection, exact hash/head/table accounting, dataset snapshot/filtering, and detailed NIAH/evaluation versions. The insertion-depth sweep is figure-only.

## License and attribution

The paper is **CC BY 4.0**. This note is newly written archive metadata under **MITNC-1.0**. It does not relicense or vendor the paper, figures, tables, code, datasets, weights, or other assets. Preserve the authors, title, exact v1 identifier and DOI, and the CC BY 4.0 license notice. Distinguish author-reported metrics from independent arithmetic checks.
