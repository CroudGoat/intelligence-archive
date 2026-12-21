# Provenance — linear-attention-foundations

Original research synthesis and original toy code prepared on **2026-12-21**. The supplied archive checkout was inspected read-only at commit `124b653a2f84495d8a0f58dc4a9707856666239f` (`origin/main`); no files in that checkout were changed. The archive license text identifies **MIT + NO CLAUDE License (MITNC-1.0)**, SPDX `LicenseRef-MITNC-1.0`. The supplied contribution-rights template was read, and its authorization sentence was adapted for this new contribution as stated at the end.

This contribution contains original explanatory prose, short attributed mathematical equations, and an original standard-library recurrence example with tests. It does not vendor upstream source code, datasets, weights, checkpoints, figures, result files, or model artifacts. Links below are for attribution and further reading; they do not imply that third-party material is relicensed by the archive.

## Primary source pins and license verification

The versioned abstract pages were fetched on 2026-12-21. Unversioned abstract pages were also checked for all eight papers and identified the same pinned versions at that time. For each pinned abstract page, the license target was inspected in the page's `abs-license` element, not inferred from a repository badge or general arXiv policy.

| ID | Paper and exact pinned version | Displayed license target |
|---|---|---|
| S1 | Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret, *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, **arXiv:2006.16236v3** | [arXiv non-exclusive distribution 1.0](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| S2 | Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber, *Linear Transformers Are Secretly Fast Weight Programmers*, **arXiv:2102.11174v3** | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| S3 | Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim, *Gated Linear Attention Transformers with Hardware-Efficient Training*, **arXiv:2312.06635v6** | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| S4 | Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim, *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*, **arXiv:2406.06484v6** | [CC0 1.0](http://creativecommons.org/publicdomain/zero/1.0/) |
| S5 | Songlin Yang, Jan Kautz, and Ali Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, **arXiv:2412.06464v3** | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| S6 | Maximilian Beck, Korbinian Pöppel, Markus Spanring, Andreas Auer, Oleksandra Prudnikova, Michael Kopp, Günter Klambauer, Johannes Brandstetter, and Sepp Hochreiter, *xLSTM: Extended Long Short-Term Memory*, **arXiv:2405.04517v2** | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| S7 | Albert Gu and Tri Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, **arXiv:2312.00752v2** | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| S8 | Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, and Furu Wei, *Retentive Network: A Successor to Transformer for Large Language Models*, **arXiv:2307.08621v4** | [arXiv non-exclusive distribution 1.0](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |

### Submission-history dates

Dates below are UTC dates from the versioned abstract-page submission histories. The pinned version is bold; intermediate versions are listed to make the pin auditable rather than to imply that every version was read.

| ID | Version history checked |
|---|---|
| S1 | v1 2020-06-29; v2 2020-06-30; **v3 2020-08-31** |
| S2 | v1 2021-02-22; v2 2021-02-23; **v3 2021-06-09** |
| S3 | v1 2023-12-11; v2 2023-12-12; v3 2023-12-24; v4 2024-02-15; v5 2024-06-05; **v6 2024-08-27** |
| S4 | v1 2024-06-10; v2 2024-08-26; v3 2024-10-31; v4 2024-11-05; v5 2024-11-25; **v6 2025-01-15** |
| S5 | v1 2024-12-09; v2 2025-03-05; **v3 2025-03-06** |
| S6 | v1 2024-05-07; **v2 2024-12-06** |
| S7 | v1 2023-12-01; **v2 2024-05-31** |
| S8 | v1 2023-07-17; v2 2023-07-19; v3 2023-07-25; **v4 2023-08-09** |

The corresponding versioned HTML links used for equation inspection are:

- S1: [2006.16236v3 HTML](https://arxiv.org/html/2006.16236v3)
- S2: [2102.11174v3 HTML](https://arxiv.org/html/2102.11174v3)
- S3: [2312.06635v6 HTML](https://arxiv.org/html/2312.06635v6)
- S4: [2406.06484v6 HTML](https://arxiv.org/html/2406.06484v6)
- S5: [2412.06464v3 HTML](https://arxiv.org/html/2412.06464v3)
- S6: [2405.04517v2 HTML](https://arxiv.org/html/2405.04517v2)
- S7: [2312.00752v2 HTML](https://arxiv.org/html/2312.00752v2)
- S8: [2307.08621v4 HTML](https://arxiv.org/html/2307.08621v4)

## Equation and source verification

Targeted MathML `annotation` entries were extracted from the versioned HTML. Where the HTML conversion was difficult to read, the corresponding versioned TeX source was inspected in memory; no source archive was saved or vendored. The following records distinguish those checks from claims that an entire paper was manually proofread.

| ID | Material checked and method | Verification limit |
|---|---|---|
| S1 | Feature-map definition, normalized causal expression, associativity identity, and recurrent/algorithm forms in versioned HTML MathML | HTML-only equation check; no claim of a full PDF/source comparison |
| S2 | Fast-weight additive update, delta-like write/remove form, beta interpolation, and ELU+1 feature map in versioned HTML MathML | HTML-only equation check; the note does not assert exact equivalence between every Schlag and later DeltaNet parameterization |
| S3 | General GLA gate, adopted `G_t = α_tᵀ1` recurrence (`eq:gla-simple`), transposed column-state form, and parallel/chunkwise discussion in versioned HTML plus `sections/method.tex` | Source and HTML checked for the core equations; no upstream implementation run |
| S4 | DeltaNet rank-one update (`eq:delta_KU`), pseudo-value representation, unit-key stability and SiLU/L2-normalization discussion, and chunkwise forms in versioned HTML plus `sections/method.tex` | Source and HTML checked for the core equations; no benchmark or code execution |
| S5 | Gated delta rule (`eq:gated_delta_rule`), readout, causal parallel mask, online-learning discussion, special-case algebra, and model normalization in versioned HTML plus `main.tex` | Source and HTML checked; the note's warning about the current write term is an algebraic reading, not a quoted result |
| S6 | mLSTM matrix state, normalizer, clamped read, projections, and gate structure (`eq:mlstm_recurrent_begin`) in versioned HTML and `xlstm.tex` | The HTML contains complex conversion markup; the core equations were cross-checked against TeX. No figure or full section was copied |
| S7 | SSM recurrence and selective/discretization equations in versioned HTML MathML | HTML-only equation check; no claim that every Mamba variant has the same parameterization |
| S8 | Retention recurrence and decay-aware causal mask in versioned HTML MathML | HTML-only equation check; no source-code or benchmark verification |

The README's common column-state equations are explicitly identified as transpositions where necessary. In particular, GLA's row-state `Diag(α_t) S` becomes `S Diag(α_t)` after transposition; this is not a new gating mechanism. The note also distinguishes the GDN write `β_t v_t k_tᵀ` from the old-state decay: setting `α_t` near zero does not remove that write term.

## Search and selection record

Searches were performed on 2026-12-21 using the arXiv API and versioned arXiv pages. They were targeted literature discovery, not a systematic priority review.

- `ti:"Gated Delta Network"` returned six records and located S5 (`2412.06464v3`).
- `ti:"Gated Linear Attention"` returned eleven records and located S3 (`2312.06635v6`).
- `ti:"Linear Transformers Are Secretly Fast Weight Programmers"` returned one record, S2 (`2102.11174v3`).
- `ti:"delta rule"` located S4 and S5; `all:"DeltaNet"` and `all:"Gated DeltaNet"` were then used to identify related variants for exclusion from the core comparison.
- `all:"linear attention"` was a broad relevance query; its results were not treated as an exhaustive taxonomy.
- `all:"RecurrentGemma"` located [arXiv:2404.07839v2](https://arxiv.org/abs/2404.07839v2) ([HTML](https://arxiv.org/html/2404.07839v2)); `ti:"Recurrent Gemma"` returned no result because of the spacing in the title query. This related lead is **not** one of the eight primary sources: its architecture section defers exact Griffin details to another paper, and mLSTM is covered directly by S6. Its versioned abstract displayed [arXiv non-exclusive distribution 1.0](http://arxiv.org/licenses/nonexclusive-distrib/1.0/). No claim from that related lead is used in the README.
- An initial `id_list=2006.16236,2102.11174,2412.06041,2405.04517,2403.08932` metadata check returned S1, S2, and S6 plus two unrelated records (`2412.06041` and `2403.08932`). The unrelated records were rejected and are not cited.
- S6–S8 were also checked by direct identifier lookups (`2405.04517`, `2312.00752`, and `2307.08621`), followed by versioned HTML and, for S6, TeX inspection.
- Unversioned abstract pages for S1–S8 were checked after the targeted searches. A final aggregate API request received HTTP 429; individual abstract/HTML/source requests succeeded, so the version check is not represented as an exhaustive API audit.
- General web-search attempts for a related RecurrentGemma lead encountered challenge pages or irrelevant content and were not used as evidence. The arXiv abstract, HTML, and TeX records are the evidence base.

No upstream repository was cloned, no upstream implementation was executed, and no code, dataset, checkpoint, weight, figure, or result artifact was copied into this contribution.

## Original example and test record

[recurrence_example.py](recurrence_example.py) and [test_recurrence_example.py](test_recurrence_example.py) were written for this contribution. They use only Python's standard library (`math` and `unittest` in the tests). The implementation is an original small algebraic example, not a transcription of an upstream repository.

Environment: **Python 3.13.17**. No packages were installed and no downloads were needed for the tests.

From this topic directory, the following commands were run:

```sh
python -B recurrence_example.py
python -B -m unittest discover -s . -p "test_*.py" -v
```

Observed example output:

```text
additive read: [6.0, 8.0]
delta read: [3.5, 5.0]
ELU+1 samples: [0.36787944117144233, 1.0, 3.0]
```

Abbreviated unittest result (module/class prefixes and elapsed time omitted):

```text
test_additive_update_matches_direct_outer_product_sum ... ok
test_delta_update_corrects_the_old_read ... ok
test_feature_map_is_positive_and_matches_elu_definition ... ok
test_gated_additive_decay_and_write_are_separate ... ok
test_gated_delta_matches_explicit_matrix_equation ... ok
test_zero_beta_has_no_write_and_validation_is_explicit ... ok

Ran 6 tests
OK
```

These are correctness checks, not performance measurements. The tests verify the toy feature map, additive outer-product accumulation, separate decay/write gates, a manually calculated delta correction, an explicit matrix-equation cross-check, and validation/zero-write behavior. They do not test a complete language model, a paper implementation, numerical benchmarks, or production serving.

## Verification limits and non-claims

- This is a selected eight-source map, not a systematic literature review. It does not prove that no earlier, later, or differently named work is relevant.
- arXiv HTML is experimental. Targeted MathML annotations and, where stated, TeX source were checked; no claim is made that every equation, table, figure, or proof in every paper was manually verified.
- No PDF visual comparison, upstream code execution, model training, checkpoint evaluation, serving benchmark, or independent empirical replication was performed.
- Numerical quality, retrieval, length-extrapolation, and throughput claims in the papers remain authors' reports tied to their configurations. The README intentionally does not turn them into a universal leaderboard. Complexity formulas are qualified analytical statements, not measured speedups.
- The toy example tests only its own algebra. It does not implement feature-map normalization in full, GLA's complete block, DeltaNet's chunkwise algorithm, GDN's complete model, mLSTM's complete xLSTM block, or any trained system.
- License targets were verified as displayed metadata, not as a legal opinion about every use. CC BY, CC0, and arXiv non-exclusive notices are recorded separately; arXiv open access is not treated as a general reuse license. Third-party rights remain with the upstream authors.
- For S1 and S8, whose abstract pages display non-exclusive distribution notices, this contribution uses only short attributed equations and original synthesis; it does not redistribute full paper text or figures.
- The archive base and rights template were used only as supplied context. No archive checkout, Git ref, or pull request was modified; all contribution files are under this topic folder.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this contribution contains original explanatory prose, short attributed mathematical equations, and an original standard-library recurrence example with tests. No upstream source code, datasets, weights, checkpoints, figures, result files, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version pins, and license notices in this file and in the linked upstream materials.
