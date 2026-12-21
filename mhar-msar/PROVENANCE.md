# Provenance and verification record

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer authorized this new
  original MHAR/MSAR research contribution for contribution under the archive's
  **MITNC-1.0** license. This authorization applies to the original prose,
  original notation and equations, and the original standard-library example
  and tests in this directory.
- **Included material:** original explanatory prose, original mathematical
  notation, links and short attributed factual/numerical references, the
  original files `examples/depth_mix.py` and `examples/test_depth_mix.py`, and
  [NOTICE.md](NOTICE.md), a verbatim copy of the archive license at baseline
  commit `1a4bad084ef81408efe9285ea57f7fa086e55203` (SHA-256
  `695d0b6adac688d3474c6cdc69afed3bb32561dbcef7294e2788256578be7927`).
- **Excluded material:** no upstream source code, substantial paper text,
  figures, datasets, weights, checkpoints, or model artifacts are vendored.
  Upstream files were inspected only for research and license verification.
- **Third-party rights:** linked papers, repositories, model cards, datasets,
  and other assets remain under their original terms. MITNC-1.0 does not
  relicense them. ArXiv open access is not treated as a reuse license.
- **Attribution:** exact paper versions, repository/asset pins, and license
  notices are preserved below and in the linked upstream materials. The archive-level
  rights template was adapted to this new original contribution and its
  2026-12-21 authorization date.

## Baseline and research boundary

- Baseline ref inspected during research: `origin/main` at commit
  `1a4bad084ef81408efe9285ea57f7fa086e55203` (dedicated integration worktree;
  historical record).
- The dedicated integration worktree was inspected read-only. No baseline files, Git state,
  pull requests, or sibling directories were changed. This does not assert the state of the separate `intelligence-archive` checkout.
- Research and file writes were confined to this contribution directory.
- The source register contains twelve primary papers. Rejected same-acronym
  leads are listed separately and are not used for technical claims.

## Primary-paper versions and paper terms

The license column describes the paper as displayed on its versioned arXiv
page or HTML rendering. It does not describe a repository, model card, dataset,
or asset associated with the paper.

| ID | Exact title and pinned version | Paper terms verified | Verification link |
| --- | --- | --- | --- |
| S1 | _Deep Residual Learning for Image Recognition_; **1512.03385v1**, 2015-12-10 | arXiv perpetual non-exclusive license; no CC reuse grant inferred | [abstract](https://arxiv.org/abs/1512.03385v1), [HTML](https://arxiv.org/html/1512.03385v1) |
| S2 | _Attention Is All You Need_; **1706.03762v7**, 2023-08-02 | arXiv perpetual non-exclusive license; a separate limited notice permits reproduction of tables and figures solely for journalistic or scholarly use with attribution. No such figures or tables are reproduced here | [abstract](https://arxiv.org/abs/1706.03762v7), [HTML](https://arxiv.org/html/1706.03762v7) |
| S3 | _Densely Connected Convolutional Networks_; **1608.06993v5**, 2018-01-28 | arXiv perpetual non-exclusive license | [abstract](https://arxiv.org/abs/1608.06993v5), [HTML](https://arxiv.org/html/1608.06993v5) |
| S4 | _DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging_; **2402.02622v2**, 2024-03-21 | arXiv perpetual non-exclusive license | [abstract](https://arxiv.org/abs/2402.02622v2), [HTML](https://arxiv.org/html/2402.02622v2) |
| S5 | _Hyper-Connections_; **2409.19606v3**, 2025-03-18 | arXiv perpetual non-exclusive license | [abstract](https://arxiv.org/abs/2409.19606v3), [HTML](https://arxiv.org/html/2409.19606v3) |
| S6 | _mHC: Manifold-Constrained Hyper-Connections_; **2512.24880v2**, 2026-01-05 | arXiv perpetual non-exclusive license | [abstract](https://arxiv.org/abs/2512.24880v2), [HTML](https://arxiv.org/html/2512.24880v2) |
| S7 | _Attention Residuals_; **2603.15031v1**, 2026-03-16 | **CC BY-NC-ND 4.0**; [license link](https://creativecommons.org/licenses/by-nc-nd/4.0/) | [abstract](https://arxiv.org/abs/2603.15031v1), [HTML](https://arxiv.org/html/2603.15031v1) (conversion incomplete), [PDF](https://arxiv.org/pdf/2603.15031v1) |
| S8 | _Delta Attention Residuals_; **2605.18855v1**, 2026-05-13 | **CC BY 4.0**; [license link](https://creativecommons.org/licenses/by/4.0/) | [abstract](https://arxiv.org/abs/2605.18855v1), [HTML](https://arxiv.org/html/2605.18855v1) |
| S9 | _Multi-Head Attention Residuals_; **2607.27230v2**, 2026-07-31 | **CC BY 4.0**; [license link](https://creativecommons.org/licenses/by/4.0/) | [abstract](https://arxiv.org/abs/2607.27230v2), [HTML](https://arxiv.org/html/2607.27230v2) |
| S10 | _Multi-Stream Attention Residuals_; **2610.13630v1**, 2026-10-09 | **CC BY 4.0**; [license link](https://creativecommons.org/licenses/by/4.0/) | [abstract](https://arxiv.org/abs/2610.13630v1), [HTML](https://arxiv.org/html/2610.13630v1) |
| S11 | _MUDDFormer: Breaking Residual Bottlenecks in Transformers via Multiway Dynamic Dense Connections_; **2502.12170v2**, 2025-05-28 | **CC BY 4.0**; [license link](https://creativecommons.org/licenses/by/4.0/) | [abstract](https://arxiv.org/abs/2502.12170v2), [HTML](https://arxiv.org/html/2502.12170v2) |
| S12 | _Residual Stream Duality in Modern Transformer Architectures_; **2603.16039v2**, 2026-05-14 | arXiv perpetual non-exclusive license | [abstract](https://arxiv.org/abs/2603.16039v2), [HTML](https://arxiv.org/html/2603.16039v2) |

The version dates above come from the version histories on the abstract pages.
The HTML license labels were checked on the pinned versions, rather than
inferring terms from arXiv availability.

For S1–S6 and S12, the displayed license target was the [arXiv perpetual non-exclusive license](http://arxiv.org/licenses/nonexclusive-distrib/1.0/). This is recorded separately from any repository license.

## Repository and asset pins

Each GitHub pin below was obtained with `git ls-remote` for the named branch
and then checked with the GitHub recursive-tree API at that commit. The recursive
trees were not truncated. Raw files at the same commit were used for license
and README checks. Pins identify a snapshot; they do not imply that the branch
will remain unchanged.

| Repository or asset | Exact pin and branch | Files inspected | License and use finding |
| --- | --- | --- | --- |
| [wdlctc/delta-attention-residuals-code](https://github.com/wdlctc/delta-attention-residuals-code/tree/fc11c3e570f44c4d566afac4d7a6eeb372e9aa5c) | `fc11c3e570f44c4d566afac4d7a6eeb372e9aa5c`, `main` | Recursive tree; `README.md`; modeling and training/evaluation file names | No `LICENSE` file in the recursive tree or at the pinned root URL. The README says “MIT,” but that is only a README declaration. The paper [S8] is CC BY 4.0. Code was inspected statically, not copied or run. |
| [MoonshotAI/Attention-Residuals](https://github.com/MoonshotAI/Attention-Residuals/tree/85e22310fe5ee860b4a023de312d791de8a5a5e6) | `85e22310fe5ee860b4a023de312d791de8a5a5e6`, `master` | Recursive tree; `README.md`; asset listing | The tree contains the report, README, and figure assets, but no complete/run-ready implementation and no `LICENSE` file; the README contains pseudocode and a results table. The paper [S7] is CC BY-NC-ND 4.0; repository assets have no separate license grant inspected. |
| [epfml/DenseFormer](https://github.com/epfml/DenseFormer/tree/c99a623bdb5f6611bf0d37e964c67ecbf15c3c19) | `c99a623bdb5f6611bf0d37e964c67ecbf15c3c19`, `main` | Recursive tree; actual `LICENSE`; `README.md`; package file listing | Actual `LICENSE` is **Apache License 2.0**. This is a repository/code license, separate from the arXiv non-exclusive paper terms for [S4]. No upstream code is vendored here. |
| [Caiyun-AI/MUDDFormer](https://github.com/Caiyun-AI/MUDDFormer/tree/b6262d18ac575351bed24f992d838e4caa31197d) | `b6262d18ac575351bed24f992d838e4caa31197d`, `main` | Recursive tree; actual `LICENSE`; root, PyTorch, and JAX READMEs | Actual `LICENSE` is **MIT License**, with `Copyright (c) 2025 Caiyun-AI`. The paper [S11] is separately CC BY 4.0. Repository code and paper/assets are not treated as one license. |
| [jianke0604/MSAR](https://github.com/jianke0604/MSAR/tree/b4146055fde73cd81caddf667800f5af1af71b10) | `b4146055fde73cd81caddf667800f5af1af71b10`, `main` | Recursive tree; root `README.md`; `CITATION.cff`; `assets/README.md`; asset and paper listings | The pinned tree contains report/PDF and figure assets, README, citation metadata, and `.gitignore`, but no source files and no `LICENSE`, `LICENSE.md`, or `LICENSE.txt`. The asset README describes figure provenance without a separate license grant. Paper [S10] is CC BY 4.0; no repository-wide or asset-specific reuse terms are inferred. |
| [yifanzhang-pro/residual-stream-duality](https://github.com/yifanzhang-pro/residual-stream-duality/tree/3bb8583af46909a5a3f32bfa7da64ce1cd66871c) | `3bb8583af46909a5a3f32bfa7da64ce1cd66871c`, `master` | Recursive tree; actual `LICENSE`; `README.md`; project asset listing | Actual `LICENSE` is **Apache License 2.0**, with `Copyright 2026 Yifan Zhang`. The arXiv paper [S12] separately displays the arXiv non-exclusive license; the repository license is not used to relicense the paper or its figure. |

The actual license files inspected are linked here: [DenseFormer LICENSE](https://github.com/epfml/DenseFormer/blob/c99a623bdb5f6611bf0d37e964c67ecbf15c3c19/LICENSE), [MUDDFormer LICENSE](https://github.com/Caiyun-AI/MUDDFormer/blob/b6262d18ac575351bed24f992d838e4caa31197d/LICENSE), and [Residual Stream Duality LICENSE](https://github.com/yifanzhang-pro/residual-stream-duality/blob/3bb8583af46909a5a3f32bfa7da64ce1cd66871c/LICENSE). For repositories marked as missing a license, the pinned tree links above and raw `LICENSE` requests at the same commits were checked.

### Hugging Face model and card checks

The MHAR v2 HTML links to model artifacts, not to a complete source repository.
The following metadata and raw text files were inspected without downloading
weights or executing custom code:

| Asset | Exact revision checked | Finding |
| --- | --- | --- |
| [wdlctc/marin-8b-cpt-mhar-delta](https://huggingface.co/wdlctc/marin-8b-cpt-mhar-delta/tree/c8cf5381ac0024f4c7d47de4fb7243dd2642fedc) | `c8cf5381ac0024f4c7d47de4fb7243dd2642fedc` | Card declares `license: apache-2.0`; configuration selects `delta_mh`, eight heads, eight blocks, and a null source. A custom modeling file is listed. Raw `LICENSE` and `LICENSE.md` at the pinned revision return 404; no actual license file was found in the sibling list. The declaration is not treated as a verified license file for code or weights. |
| [wdlctc/marin-8b-cpt-plain-lr4e4](https://huggingface.co/wdlctc/marin-8b-cpt-plain-lr4e4/tree/4f3ecad1c6eff55c042ee04775a4094c32bab882) | `4f3ecad1c6eff55c042ee04775a4094c32bab882` | Schedule-matched control card declares Apache-2.0. No actual `LICENSE` file was found at the pinned revision. |
| [marin-community/marin-8b-base](https://huggingface.co/marin-community/marin-8b-base/tree/76e5e2e7a9f73df0800ec68e2127b9d70bb6e297), `phoenix` revision | `76e5e2e7a9f73df0800ec68e2127b9d70bb6e297` | Card declares Apache-2.0 for code and model and lists training datasets. Raw `LICENSE` at this revision returns 404. Dataset notices are separate from the model/card declaration; see the flags below. |

Related MUDDFormer model cards were also checked as asset leads:
`Caiyun-AI/MUDDFormer-2.8B` at
`f6626e7184e89323e09df6fb72a0c239812c1b97`,
`Caiyun-AI/MUDDPythia-1.4B` at
`3c241c89b82542a5d2250aea181beae64327a973`, and
`Caiyun-AI/MUDDPythia-2.8B` at
`d42522ecfeb4b281216cb4f6db13905b0044fe77`. Their metadata declares MIT, but
their sibling lists do not include a `LICENSE` file. No model artifact was
vendored or used for a numerical claim here.

## Searches and verification log

- **arXiv API acronym searches (2026-12-21):** `all:MHAR` returned four records;
  `all:MSAR` returned twelve. The relevant records were _Multi-Head Attention
  Residuals_ (`2607.27230`) and _Multi-Stream Attention Residuals_
  (`2610.13630`). The other records were examined as possible acronym collisions. The rejected-leads table records selected matches, not every keyword result. Additional keyword matches included `2409.14953v1`, `2005.01497v1`, `2511.00844v1`, `2110.13769v3`, `2403.14281v1`, `2611.09205v1`, and `2609.30855v1`; they were not established as exact acronym uses and are listed under rejected leads.
- **Related-paper discovery:** versioned HTML bibliographies for MHAR, MSAR,
  and related reports were inspected. These supplied the exact identifiers for
  AttnRes (`2603.15031`), Delta Attention Residuals (`2605.18855`), DenseFormer
  (`2402.02622`), Hyper-Connections (`2409.19606`), mHC (`2512.24880`),
  MUDDFormer (`2502.12170`), and Residual Stream Duality (`2603.16039`).
- **Full text:** method sections and bibliographies were inspected in versioned
  HTML for the residual-attention and related method papers where conversion
  is usable; abstract, version, and license pages were checked for all twelve.
  The AttnRes HTML conversion is incomplete, so its 21-page versioned PDF was
  read with a standard PDF text extractor. The incomplete HTML conversion is
  not treated as full-text verification.
- **Rate limits and search engines:** a batched arXiv title-query attempt
  received HTTP 429, and an initial GitHub repository-search request received
  HTTP 403. Direct versioned abstract pages and direct GitHub tree endpoints
  subsequently succeeded. General web-search results were noisy or presented a
  bot challenge and were not used as evidence.
- **Repository verification:** `git ls-remote` supplied the branch HEAD pins;
  recursive GitHub trees and raw pinned files supplied file and license checks.
  No upstream repository was cloned into the contribution directory.
- **Model-artifact verification:** Hugging Face API metadata, revision
  resolution for `phoenix`, raw cards, configuration, and sibling lists were
  checked. No weight file was downloaded and no upstream custom model was run.
- **Original tests:** only the new standard-library toy and its tests were
  executed. No upstream training, inference, benchmark, or checkpoint test was
  performed.

## Rejected and ambiguous leads

These leads were rejected because their primary sources describe different
methods or tasks. They are not alternative expansions of the MHAR/MSAR methods
in this contribution.

| Acronym | Rejected primary lead | Why it was rejected |
| --- | --- | --- |
| MHAR | _From CNNs to Transformers in Multimodal Human Action Recognition: A Survey_, [2405.15813v1](https://arxiv.org/abs/2405.15813v1). The abstract expands MHAR as **Multimodal Human Action Recognition**. | Human-action recognition is a different task and has no residual depth-attention mechanism. |
| MHAR | _Novel Matrix Hit and Run for Sampling Polytopes and Its GPU Implementation_, [2104.07097v1](https://arxiv.org/abs/2104.07097v1). The abstract expands MHAR as **Matrix Hit and Run**. | This is a polytope-sampling algorithm, not a Transformer residual method. |
| MHAR | _MAiVAR-T: Multimodal Audio-image and Video Action Recognizer using Transformers_, [2308.03741v1](https://arxiv.org/abs/2308.03741v1). It also uses multimodal human action recognition terminology. | It belongs to the unrelated action-recognition family, not MHAR residual attention. |
| MSAR | _MSAR: Next-Scale Autoregressive Forecasting for Time Series via Modular Multi-Scale Decoupling_, [2611.20714v1](https://arxiv.org/abs/2611.20714v1). Its abstract expands MSAR as **Modular Scale-wise Autoregressive Framework**. | This is temporal forecasting with scale-wise decoupling, not multi-stream depth attention. Its linked `Oryxo/MSAR` repository was not used or pinned for this contribution. |
| MSAR | _A Markov-Switching Model Approach to Heart Sound Segmentation and Classification_, [1809.03395v1](https://arxiv.org/abs/1809.03395v1). It uses **Markov switching autoregressive model (MSAR)**. | This is a signal-modeling/state-space method, not residual attention. |
| MSAR | _Interactive Context-Aware Network for RGB-T Salient Object Detection_, [2211.06097v1](https://arxiv.org/abs/2211.06097v1). It names a **Multi-Scale Attention Reinforcement (MSAR)** block. | This is a vision feature-fusion block, not Multi-Stream Attention Residuals. |
| MSAR | _High-Dimensional Spatial Autoregression with Latent Factors by Diversified Projections_, [2509.00742v1](https://arxiv.org/abs/2509.00742v1). It uses **multivariate spatial autoregression (MSAR)**. | This is a spatial-statistics model, not the Transformer residual method. |

Two implementation-name cautions also apply:

- The Delta code repository is linked by [S8]. MHAR v2 does not link it as the
  official from-scratch MHAR repository, so this note does not make that
  attribution.
- The Delta repository README uses an extended subtitle for its project, while
  the arXiv record's exact title is _Delta Attention Residuals_. The arXiv title
  and version are used in the source register.

## Numerical-claim policy

- Every numerical research result in `README.md` is tied to a source ID and a
  model, corpus, or ablation setting. The text labels those values as
  author-reported and not independently reproduced.
- Loss, perplexity, accuracy, throughput, memory, parameter, FLOP, and
  iso-loss-compute figures are not treated as interchangeable. In particular,
  MSAR's iso-loss compute speedup is a fitted training-compute comparison, not
  a wall-clock inference speedup.
- No numerical result was invented to fill a gap. Where a paper does not
  specify a cache format, latency result, license file, or implementation, this
  record says so rather than inferring one.
- The original toy's deterministic outputs are test fixtures for the new code,
  not empirical claims about MHAR or MSAR.

## Rights review flags for the main agent

1. **NC/ND — Attention Residuals [S7]:** the pinned paper is labeled **CC BY-NC-ND 4.0**. The maintainer elected on 2026-12-21 to retain the original paraphrased AttnRes discussion with an explicit caveat. This is not legal clearance: downstream noncommercial and no-derivatives restrictions and adaptation permissions require separate review. This contribution uses original prose and links and does not reproduce its figures, tables, or code. MITNC-1.0 does not override the paper's terms.
2. **Older arXiv non-exclusive terms:** S1–S6 and S12 display the arXiv
   perpetual non-exclusive license. No Creative Commons adaptation permission
   is inferred. S2 has a separate limited table/figure notice for journalistic
   or scholarly use with attribution; no S2 table or figure is reproduced.
3. **Missing repository license files:** the pinned Delta, AttnRes, and MSAR
   repositories have no actual `LICENSE` file. The Delta README's “MIT” text
   is not treated as an inspected license file. The MSAR asset README describes
   figure provenance but grants no separate repository-wide terms. No upstream
   code or figures are included here.
4. **Hugging Face declarations versus files:** the MHAR delta/control cards and
   the Marin base card declare Apache-2.0, but the checked pinned revisions do
   not contain an actual `LICENSE` file. The scope of that declaration for custom
   code, weights, and assets needs review before reuse; this contribution does
   not rely on it. MUDDFormer model-card MIT declarations are likewise
   distinguished from the absence of a model-level license file.
5. **CC BY-SA:** the pinned Marin base card contains a CC BY-SA 4.0 dataset
   notice. Separately, [marin-community/wikipedia-markdown](https://huggingface.co/datasets/marin-community/wikipedia-markdown/tree/4c6c554cca365a075834805cc0d15d11cbdc7aaa)
   at revision `4c6c554cca365a075834805cc0d15d11cbdc7aaa` has a pinned raw
   card declaring **CC BY-SA 4.0** and says conversion tools are Apache-2.0;
   its raw `LICENSE` at that revision returns 404. No Wikipedia-derived text
   or dataset is included in this contribution. Any future adaptation or
   redistribution of such material requires attribution and share-alike review.
6. **CC BY-NC-SA:** no CC BY-NC-SA license was found in the checked primary
   paper and repository license set. If a future linked asset uses that
   license, its noncommercial and share-alike adaptation terms require review;
   no such asset is included here.
7. **Additional dataset notice:** [marin-community/ar5iv-warning-markdown](https://huggingface.co/datasets/marin-community/ar5iv-warning-markdown/tree/12b51d7eda6d0c867988231ac28187e4643ccced)
   at revision `12b51d7eda6d0c867988231ac28187e4643ccced` has a pinned raw
   card labeling its content **C-UDA-1.0** and saying it mirrors upstream Ar5iv
   licenses; its raw `LICENSE` at that revision returns 404. This is another
   reason not to infer dataset or training-data rights from a model card. No
   Ar5iv-derived dataset is included here.
8. **Repository licenses are scoped:** DenseFormer's Apache-2.0, MUDDFormer's
   MIT, and Residual Stream Duality's Apache-2.0 `LICENSE` files were inspected
   directly. They apply to their respective repository works; they do not
   relicense the corresponding arXiv papers or third-party assets.
9. **Dataset-card conflict:** The pinned Marin base card's dataset section lists five “new datasets” and then says “The first three … The fourth is licensed under CC-BY-SA 4.0.” In that context the fourth is `ar5iv-warning-markdown`, whose own pinned card declares **C-UDA-1.0**. This is an unresolved conflict between the base-card statement and the dataset's own card; the governing license is not chosen here and requires maintainer/legal review. The base card lists many other training datasets without corresponding pinned license reviews, so this is not exhaustive.

## Validation and test results

- From this contribution directory, the command
  `python -B -m unittest discover -s examples -p "test_*.py" -v` ran **6 tests**
  and reported **OK** (six passed, no failures or errors).
- `python -B examples/depth_mix.py` completed and printed the expected toy route,
  causal view, and block summaries. The example uses only the Python standard
  library.
- Documentation checks for trailing whitespace, local absolute paths, local
  file URI links, unfinished-status labels, and relative-link existence passed
  with no errors (`ERRORS 0`). HEAD checks of the 60 unique external Markdown
  links returned HTTP 200 for all 60 (58 in the batch check and the two dataset
  links checked separately); this checks link existence, not the substance of
  the linked material.
- Baseline verification: `origin/main` resolved to
  `1a4bad084ef81408efe9285ea57f7fa086e55203`, and the baseline `git status
  --short` was empty when inspected. No PR or merge was created.

## Verification limits and unresolved items

- Large-scale training and downstream results are author-reported and were not
  independently reproduced. No model weights, datasets, or upstream checkpoints
  were downloaded. The MHAR appendix also reports no explicit held-out split;
  its validation stream uses a different shuffle order and can overlap training.
- The AttnRes HTML conversion is incomplete; PDF text and the pinned repository
  README were used instead. This is a verification limit, not a claim that the
  HTML contains the full report.
- MHAR v2 does not provide a complete from-scratch repository link in the
  inspected HTML. The custom Hugging Face artifact was inspected statically;
  its decoding behavior and numerical equivalence were not executed or audited.
- The MSAR pinned repository has no complete/run-ready implementation. Its cache and
  scheduling descriptions are therefore assessed from the paper, not from a
  runnable reference implementation.
- Repository and model-card pins can change on their branches. The exact commit
  or revision strings above are the verification snapshot; later changes were
  not tracked.
- License observations are provenance checks, not legal advice. NC/ND, CC
  BY-SA, CC BY-NC-SA, missing-license, model-weight, and dataset questions remain
  for main-agent or legal review as identified above.
- No exhaustive web index or authenticated code search was available. Rejected
  leads are recorded rather than filled in by guessing.

## Archive license notice

The archive's MITNC-1.0 license, including Section 1 notice/flow-down and Section 2 NO CLAUDE exclusion/reservation, is included in [NOTICE.md](NOTICE.md). The notice does not by itself determine whether AI-assisted contribution or distribution is within the license scope; that requires separate maintainer review.

## Archive license notice

The archive's MITNC-1.0 license, including Section 1 notice/flow-down and Section 2 NO CLAUDE exclusion/reservation, is included in [NOTICE.md](NOTICE.md).
