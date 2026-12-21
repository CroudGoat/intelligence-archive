# Provenance and verification record

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized for contribution under the archive's **MITNC-1.0** license, SPDX identifier `LicenseRef-MITNC-1.0`.
- **Scope:** the contribution uses newly written explanatory prose, notation, an original standard-library file `residual_routes.py`, and [NOTICE.md](NOTICE.md), a verbatim copy of the archive license at baseline commit `1a4bad084ef81408efe9285ea57f7fa086e55203` (SHA-256 `695d0b6adac688d3474c6cdc69afed3bb32561dbcef7294e2788256578be7927`). No upstream artifacts are vendored. This describes the contribution's files and does not constitute a legal determination that every explanation is non-derived or that all adaptation permissions are resolved.
- **Upstream rights:** linked papers, repositories, datasets, tokenizers, checkpoints, and other assets remain under their own terms. MITNC-1.0 does not relicense them. arXiv open access is not treated as a public reuse license.
- **Attribution:** exact paper versions, repository commits, and license-file findings are preserved below and in the linked upstream materials.
- **Archive license notice:** the archive's MITNC-1.0 license, including Section 1 notice/flow-down and Section 2 NO CLAUDE exclusion/reservation, is included in [NOTICE.md](NOTICE.md). The notice does not by itself determine whether AI-assisted contribution or distribution is within the license scope; that requires separate maintainer review.
- **Baseline:** the archive baseline was verified read-only as `origin/main` at `1a4bad084ef81408efe9285ea57f7fa086e55203`. No archive checkout, git metadata, branch, or pull request was changed.

## Versioned primary sources and paper notices

The paper notice below was read from the versioned arXiv abstract page. It describes the paper, not the license of any repository, dataset, checkpoint, or other asset.

| ID | Exact title and version | Paper notice inspected | Use in this contribution |
|---|---|---|---|
| S1 | [Attention Residuals — arXiv:2603.15031v1](https://arxiv.org/abs/2603.15031v1) | CC BY-NC-ND 4.0 | Canonical AttnRes and Block AttnRes mechanism, infrastructure, and evaluations. |
| S2 | [BARFI-Q: Quantum-Enhanced Block Attention Residual Fusion Framework for Multivariate Time-Series Forecasting in Atom Interferometry — arXiv:2605.05394v1](https://arxiv.org/abs/2605.05394v1) | CC0 1.0 | Verified BAR naming collision and distinct pooled/projection-based mechanism. |
| S3 | [Value Residual Learning — arXiv:2410.17897v5](https://arxiv.org/abs/2410.17897v5) | arXiv nonexclusive distribution 1.0 | ResFormer, SVFormer, value residuals, training, inference, and evaluations. |
| S4 | [DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging — arXiv:2402.02622v2](https://arxiv.org/abs/2402.02622v2) | arXiv nonexclusive distribution 1.0 | Input-independent depth averaging and DWA variants. |
| S5 | [When Does Routing Become Interpretable? Causal Probes on Block Attention Residuals — arXiv:2606.13168v1](https://arxiv.org/abs/2606.13168v1) | arXiv nonexclusive distribution 1.0 | Causal counterevidence concerning routing weights. |
| S6 | [Dataset-Dependent Effects of Cross-Depth Aggregation and Soft-Routed Experts in EEG Foundation Model Fine-Tuning — arXiv:2609.17886v1](https://arxiv.org/abs/2609.17886v1) | arXiv nonexclusive distribution 1.0 | Dataset-dependent outcomes and systems overhead. |
| S7 | [HAARES Half-Split Residual Basis Routing for Deep Transformers — arXiv:2606.06564v3](https://arxiv.org/abs/2606.06564v3) | CC BY-SA 4.0 | Block-compression limitations, depth dependence, overhead, and evaluation caveats. |
| S8 | [Role-Decoupled Attention Residuals: Separating Matching and Content Retrieval Across Depth — arXiv:2608.01075v1](https://arxiv.org/abs/2608.01075v1) | CC BY 4.0 | Shared-Q/K/V constraint, exact recovery, paired results, and backend caveats. |
| S9 | [DepthBench: Measuring How Residual Connections Enable More Computational Depth — arXiv:2609.32534v1](https://arxiv.org/abs/2609.32534v1) | arXiv nonexclusive distribution 1.0 | Controlled depth/width evaluation and Block AttnRes hidden-cost analysis. |
| S10 | [Deep Residual Learning for Image Recognition — arXiv:1512.03385v1](https://arxiv.org/abs/1512.03385v1) | arXiv nonexclusive distribution 1.0 | Residual-learning motivation and identity shortcuts. |
| S11 | [Attention Is All You Need — arXiv:1706.03762v7](https://arxiv.org/abs/1706.03762v7) | arXiv nonexclusive distribution 1.0 | Token attention and Transformer block organization. |
| S12 | [On Layer Normalization in the Transformer Architecture — arXiv:2002.04745v2](https://arxiv.org/abs/2002.04745v2) | arXiv nonexclusive distribution 1.0 | Pre-LN/Post-LN organization and optimization analysis. |

### License texts inspected

- [CC BY-NC-ND 4.0 legal code](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode): Section 2 limits reproduction and sharing to NonCommercial purposes and does not permit sharing Adapted Material; Section 3 also states that there is no permission to share Adapted Material.
- [CC BY-SA 4.0 legal code](https://creativecommons.org/licenses/by-sa/4.0/legalcode): Section 3(b) requires an adapter license with the same license elements or a BY-SA-compatible license when sharing Adapted Material.
- [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode): adaptation and sharing are permitted subject to attribution and the other license conditions.
- [CC0 1.0 legal code](https://creativecommons.org/publicdomain/zero/1.0/legalcode): records a broad waiver to the extent permitted by law, while preserving third-party and other rights limitations.
- [arXiv nonexclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/): the submitter grants arXiv a perpetual, non-exclusive license to distribute the article. This is not a general public reuse license.

## Rejected leads and unresolved mappings

### ResFormer name collisions

1. [ResFormer: Scaling ViTs with Multi-Resolution Training — arXiv:2212.00776v2](https://arxiv.org/abs/2212.00776v2) has a **CC BY 4.0** paper notice. Its mechanism trains replicated images at multiple resolutions with scale consistency and global-local positional embeddings. It does not implement the value residual in S3 and was rejected for the residual-stream mapping.
2. [ResFormer: All-Time Reservoir Memory for Long Sequence Classification — arXiv:2509.24074v1](https://arxiv.org/abs/2509.24074v1) has an **arXiv nonexclusive distribution 1.0** notice. It combines reservoir computing with a Transformer front end for sequence classification. It was rejected for the value-residual mapping.
3. Other repositories and papers use ResFormer for medical-image blocks or unrelated models. They were not treated as evidence for S3 without a matching mechanism. No ambiguous expansion was inferred.

### BAR and exact-name searches

- The canonical S1 source uses **Block AttnRes** and does not define BAR. S2 explicitly defines **BAR = Block Attention Residual**, so BAR is a genuine collision rather than a harmless abbreviation.
- S2 describes Block Attention Residual Fusion with Quantum feature enhancement. The inspected v1 source does not unambiguously expand the standalone “I” in BARFI-Q. That mapping remains **unresolved**; no expansion is guessed.
- Metadata search for the exact phrase `Block Attention Res` returned no arXiv API results. Full-text and source inspection produced noisy hits that did not establish the requested acronym and were rejected. This is not treated as proof that no such usage exists anywhere.
- Convolutional Block Attention Module and residual convolutional block-attention variants were not mapped to AttnRes. Their channel/spatial feature recalibration is a different mechanism.

### Incorrect identifiers rejected during verification

- `2312.11805` is **Gemini: A Family of Highly Capable Multimodal Models**, not DenseFormer. The correct DenseFormer paper is S4, `2402.02622v2`.
- `2002.04683` is **Learning with Out-of-Distribution Data for Audio Classification**, not the layer-normalization paper. The correct paper is S12, `2002.04745v2`.
- `2002.04683v2` returned no valid versioned abstract page and was not used.

## Repository commits and actual license files

Commits below were obtained from repository metadata/API responses or `git ls-remote`, then used to inspect the complete tree or raw files at that commit. Branch names are not used as a substitute for the pins.

| Repository and pinned commit | Verification and license finding |
|---|---|
| [MoonshotAI/Attention-Residuals — 85e22310fe5ee860b4a023de312d791de8a5a5e6](https://github.com/MoonshotAI/Attention-Residuals/tree/85e22310fe5ee860b4a023de312d791de8a5a5e6) | Complete recursive tree inspected. Root contains the paper PDF, README, and assets; no LICENSE or NOTICE exists at the pin. The README includes pseudocode. No code license is inferred. |
| [wdlctc/open-attention-residuals — 83d2b8de82c2fbb981c7decca67d13d9db348da6](https://github.com/wdlctc/open-attention-residuals/tree/83d2b8de82c2fbb981c7decca67d13d9db348da6) | Complete recursive tree inspected. No LICENSE or NOTICE exists at the pin. The README says “open-source,” but that word is not a license grant. External Hugging Face checkpoint terms were not reviewed. |
| [Zcchill/Value-Residual-Learning — b7d8873683d68f81caa10f3b004b1904d74ff9e5](https://github.com/Zcchill/Value-Residual-Learning/tree/b7d8873683d68f81caa10f3b004b1904d74ff9e5) | [Root LICENSE](https://github.com/Zcchill/Value-Residual-Learning/blob/b7d8873683d68f81caa10f3b004b1904d74ff9e5/LICENSE) inspected: MIT License, copyright 2024 Zcchill. The README calls the repository official and links S3. |
| [epfml/DenseFormer — c99a623bdb5f6611bf0d37e964c67ecbf15c3c19](https://github.com/epfml/DenseFormer/tree/c99a623bdb5f6611bf0d37e964c67ecbf15c3c19) | [Raw root LICENSE](https://raw.githubusercontent.com/epfml/DenseFormer/c99a623bdb5f6611bf0d37e964c67ecbf15c3c19/LICENSE) returned HTTP 200 and contains Apache License 2.0. S4 links this repository. |
| [keyu-wang-2002/DepthBench — 988b2e1ff826670b4a422b1646ae4e46390db161](https://github.com/keyu-wang-2002/DepthBench/tree/988b2e1ff826670b4a422b1646ae4e46390db161) | Complete recursive tree inspected. No root LICENSE or NOTICE exists. The only license-notice path is [pretrain/OLMo-core/LICENSE](https://raw.githubusercontent.com/keyu-wang-2002/DepthBench/988b2e1ff826670b4a422b1646ae4e46390db161/pretrain/OLMo-core/LICENSE), Apache 2.0. It does not automatically cover DepthBench's own files. |
| [ruitian12/resformer — 33e2c09f6c2cfca264644f0948783ad33c8c8e64](https://github.com/ruitian12/resformer/tree/33e2c09f6c2cfca264644f0948783ad33c8c8e64) | [Root LICENSE](https://github.com/ruitian12/resformer/blob/33e2c09f6c2cfca264644f0948783ad33c8c8e64/LICENSE) is MIT, copyright 2023 Rui Tian. [image_classification/LICENSE](https://github.com/ruitian12/resformer/blob/33e2c09f6c2cfca264644f0948783ad33c8c8e64/image_classification/LICENSE) is Apache 2.0 with a Facebook copyright appendix. The mixed notices require scope review. |

No immutable implementation repository was verified for S2, S6, S7, or S8 in the inspected paper sources. S5 links an anonymous file-sharing project, which was not treated as an immutable pin; S5 also explicitly cites the pinned `wdlctc` codebase. S8 mentions an Overleaf project for tables and figure generation, not a verified code repository.

## Paper, code, and asset terms are separate

| Material | Terms found | Terms not inferred |
|---|---|---|
| S1 paper and canonical repository | Paper: CC BY-NC-ND 4.0. Repository at the pin: no license file. | No MIT, Apache, CC BY, or other code license is inferred from the README or from the archive's license. |
| S2 paper | CC0 1.0 applies to the paper notice. | No repository, dataset, image, or other third-party asset license is inferred. No implementation pin was verified. |
| S3 paper and `Zcchill` repository | Paper: arXiv nonexclusive distribution. Repository root code license: MIT. | Linked SlimPajama data, RedPajama tokenizer, external models, and other linked assets are not covered by the repository's MIT file and were not license-reviewed. |
| S4 paper and `epfml` repository | Paper: arXiv nonexclusive distribution. Repository root code license: Apache 2.0. | No paper reuse license or external dataset license is inferred from the Apache code file. |
| S5 paper and `wdlctc` repository | Paper: arXiv nonexclusive distribution. Repository at the pin: no license file. | The README's “open-source” wording is not treated as permission. External checkpoints and data are separate. |
| S7 paper | CC BY-SA 4.0. | No implementation license or permission to relicense adapted material under MITNC-1.0 is inferred. |
| S8 paper | CC BY 4.0. | Overleaf tables/figures and any external assets are not relicensed by this contribution. |
| S9 paper and DepthBench repository | Paper: arXiv nonexclusive distribution. DepthBench root: no license file. Nested OLMo-core subtree: Apache 2.0. | The nested Apache file does not automatically license DepthBench root code, assets, or external checkpoints. Hugging Face checkpoint terms were not reviewed. |
| Vision ResFormer paper and repository | Paper: CC BY 4.0. Root code license: MIT. `image_classification`: Apache 2.0. | The repository is not described as uniformly MIT. External model-zoo links and their terms were not reviewed. |

No upstream paper PDF, TeX source, figure, CSV, dataset, tokenizer, checkpoint, weight file, or other artifact is included in this contribution. Such material was inspected only as needed for verification and was not vendored.

## Search and verification log

- arXiv API metadata queries at the research time returned: `all:"Block Attention Res"` with 0 results, `all:ResFormer` with 5 results, `all:AttnRes` with 18 results, and `all:"block attention residual"` with 7 results. Metadata search alone was not treated as exhaustive.
- arXiv full-text/classic search was used for `Block AttnRes`, `Block Attention Residuals`, and BAR-related phrases. Result snippets and the actual S1/S2 TeX sources were inspected to establish names and mechanisms rather than relying on snippets.
- OpenAlex title search resolved S4 to `2402.02622` and S12 to `2002.04745`. The incorrect identifiers listed above were rejected instead of guessed.
- GitHub repository metadata, commit APIs, recursive trees, raw license files, and `git ls-remote` were used for the pins. GitHub search API rate limiting prevented an exhaustive repository/code search.
- Sourcegraph searches timed out with a backend-missing warning. grep.app presented a security checkpoint. DuckDuckGo presented a bot challenge. Bing returned irrelevant results. Google presented a challenge. Semantic Scholar returned HTTP 429. These failures are not used as negative evidence.
- Creative Commons legal-code pages were fetched successfully with a browser user agent. The arXiv nonexclusive-distribution text was fetched directly and inspected.
- All empirical numerical results in `README.md` are tied to a cited paper version and qualified as author-reported results. Implementation facts, test counts, source identifiers, and commit hashes are recorded separately. No empirical result was invented or independently reproduced.

## Rights caveats and adaptation notes

1. **CC BY-NC-ND — S1.** The maintainer elected on 2026-12-21 to retain the original paraphrased AttnRes discussion with an explicit **CC BY-NC-ND 4.0** caveat. This is not legal clearance; downstream noncommercial and no-derivatives restrictions and adaptation permissions require separate review.
2. **CC BY-SA — S7.** The maintainer elected on 2026-12-21 to retain the original paraphrased HAARES discussion with an explicit **CC BY-SA 4.0** caveat. Downstream adaptation or sharing may carry ShareAlike obligations, and MITNC-1.0 is not assumed to satisfy them; further reuse requires separate review.
3. **CC BY-NC-SA.** No CC BY-NC-SA notice was found among the 12 primary papers inspected. If another source is added later, its NC and ShareAlike conditions must be checked separately rather than assumed away.
4. **Nonexclusive arXiv notices.** S3, S4, S5, S6, S9, S10, S11, S12, and the rejected reservoir ResFormer collision do not receive a general public adaptation license from the arXiv notice. Newly written explanatory prose is used, and no substantial upstream text is copied; this is not a legal determination of non-derivation.
5. **Missing repository licenses.** The canonical AttnRes and `wdlctc` repositories have no license file at their inspected pins. Their code must not be copied or relicensed under MITNC-1.0. MIT and Apache findings apply only to the specific repository files and scopes identified above.

## Verification limits

- No model was trained, no benchmark was rerun, and no upstream test suite was executed. Reported numerical claims remain the authors' claims.
- Repository inspection establishes existence, pins, and license notices, not implementation correctness or completeness. The canonical AttnRes repository's inspected root contains pseudocode/assets rather than a verified full training package.
- External dataset, tokenizer, model-zoo, and checkpoint terms were not comprehensively reviewed. Links to those assets do not imply permission to download or redistribute them.
- Search-engine failures and rate limits mean the acronym search is not a proof of global uniqueness. Unresolved mappings are explicitly retained rather than filled by inference.
- Pins and license findings reflect the research check on 2026-12-21. Later commits or asset terms may differ.
- The rights notes record the maintainer's retention decisions and remaining downstream review needs; they are not legal advice.

## Test results

- `python -B residual_routes.py` completed successfully with Python 3.13.17: **7 tests run, OK** (final reported runtime: 0.001 seconds).
- The tests cover stable softmax, uniform-average versus sum behavior, RMS normalization including zero-vector behavior, source preference, caller-supplied block source lists, independent value coefficients, and empty-route rejection.
- The example uses only the Python standard library and contains no upstream code, data, weights, or checkpoints.
- The archive validator checked local Markdown links, local-path/draft hygiene, Python syntax, and artifact presence. Separate checks confirmed no trailing whitespace, the 12-source register, 12 versioned primary arXiv links, and all seven unit tests. HTTP reachability was not rechecked by that validator.
