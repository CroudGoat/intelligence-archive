# Provenance — FlashLinearAttention, DeltaNet, and GDN

Original research synthesis prepared on **2026-12-21**. This file records exact source versions, commit pins, license verification, searches, verification limits, and example tests. It does not report upstream training, inference, or benchmark replication.

## Archive context and contribution scope

- The archive base inspected read-only was `origin/main` at commit `124b653a2f84495d8a0f58dc4a9707856666239f`. No archive checkout, Git ref, pull request, or unrelated directory was modified.
- The contribution is original prose and an original standard-library recurrence demo. No upstream source code, substantial upstream prose, figures, datasets, weights, checkpoints, or model artifacts are vendored.
- Short mathematical statements are paraphrased or restated with attribution. Repository and paper links identify the inspected material; they do not imply relicensing.

## Primary papers: exact versions and paper licenses

Each license below was read from the cited arXiv abstract page's **abs-license** link on 2026-12-21. ArXiv open access is not treated as a reuse license. These paper licenses do not relicense code, datasets, checkpoints, or other linked assets.

| ID | Paper and authors | Exact arXiv version and date | Displayed paper license | Claims checked |
|---|---|---|---|---|
| P1 | Schlag, Irie, and Schmidhuber, [*Linear Transformers Are Secretly Fast Weight Programmers*](https://arxiv.org/abs/2102.11174v3) | **v3**, 2021-06-09 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Fast-weight-programmer interpretation and delta-rule-like memory correction |
| P2 | Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim, [*Gated Linear Attention Transformers with Hardware-Efficient Training*](https://arxiv.org/abs/2312.06635v6) | **v6**, 2024-08-27 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Recurrent/parallel/chunkwise forms, I/O awareness, FlashLinearAttention, and GLA |
| P3 | Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim, [*Parallelizing Linear Transformers with the Delta Rule over Sequence Length*](https://arxiv.org/abs/2406.06484v6) | **v6**, 2025-01-15 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | DeltaNet recurrence, generalized Householder transitions, WY representation, and chunkwise parallel form |
| P4 | Tri Dao and Albert Gu, [*Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*](https://arxiv.org/abs/2405.21060v1) | **v1**, 2024-05-31 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Semiseparable matrices, state-space duality, and Mamba-2 relationship |
| P5 | Albert Gu and Tri Dao, [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752v2) | **v2**, 2024-05-31 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Selective SSM context and official repository linkage |
| P6 | Songlin Yang, Jan Kautz, and Ali Hatamizadeh, [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464v3) | **v3**, 2025-03-06 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Gated delta rule (Section 3.1, Equation 10), readout convention, extended-WY chunkwise training, and code linkage |
| P7 | Kimi Team, [*Kimi Linear: An Expressive, Efficient Attention Architecture*](https://arxiv.org/abs/2510.26692v2) | **v2**, 2025-11-01 | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) | KDA's relationship to Gated DeltaNet, FLA operator linkage, and release/checkpoint linkage |

Notable distinctions verified directly:

- P3's **CC0** paper notice and R1's **MIT** code notice are separate determinations.
- P7's **CC BY-NC-ND** paper notice and R5/R1's **MIT** repository/code notices are separate determinations.
- P6's **CC BY** paper notice does not relax R2's custom non-commercial code license.

### Rights caveat — Kimi Linear

The maintainer elected on 2026-12-21 to retain the original paraphrased KDA methodological discussion with an explicit caveat. P7 displays **CC BY-NC-ND 4.0**. This is not a legal clearance or a conclusion that downstream adaptation is permitted: NC/ND terms may restrict commercial use and derivative sharing, and the archive's MITNC-1.0 license does not relicense the paper. Any reuse of that methodological content beyond the retained original synthesis requires separate NC/ND rights review. No verbatim paper text, figures, checkpoints, datasets, or model artifacts are vendored.

## Repositories: exact pins and actual license verification

The named license files were fetched at the listed commits and read in full. SHA-256 values below are hashes of the raw response bytes at those commits; they are verification identifiers, not substitute license texts. GitHub license metadata was not used as a substitute for reading the files.

| ID | Repository, version, and full commit | Actual pinned license and SHA-256 | Official status and inspected implementation |
|---|---|---|---|
| R1 | [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention/tree/dcca11b5a9cff951bf189f5fc9e3460b0e82861d), **v0.6.2** tag commit `dcca11b5a9cff951bf189f5fc9e3460b0e82861d`, committed 2026-12-18T08:17:33Z | **MIT**, `Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li`; [pinned LICENSE](https://github.com/fla-org/flash-linear-attention/blob/dcca11b5a9cff951bf189f5fc9e3460b0e82861d/LICENSE); SHA-256 `41a83c8187efc1e3ccc21909e806a9e52338e69448554d9754706c3d1cd610e7` | Maintainer/project toolkit. P2 and P3 link to the project; the legacy `sustcsonglin/flash-linear-attention` URL redirects to this repository. Inspected DeltaNet/GDN layers, naive/chunk/fused-recurrent operators, installation metadata, and tests |
| R2 | [NVlabs/GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet/tree/b53d6d3a161267432a79c1c04af69fa52bddc921), commit `b53d6d3a161267432a79c1c04af69fa52bddc921`, committed 2026-03-13T21:53:31Z; no release tag was listed | **Nvidia Source Code License-NC**, `Copyright (c) 2024, NVIDIA Corporation. All rights reserved`; [pinned LICENSE](https://github.com/NVlabs/GatedDeltaNet/blob/b53d6d3a161267432a79c1c04af69fa52bddc921/LICENSE); SHA-256 `c5d7a204c10f9daa0991eb55cee7e434a34a59de379ffe6ceb29a2b10e413053` | Official GDN paper repository linked from P6. Section 3.3 limits use to non-commercial research/evaluation and includes redistribution, patent-claim, and termination terms. The pinned README says this repository provides code only and does not release pretrained weights |
| R3 | [state-spaces/mamba](https://github.com/state-spaces/mamba/tree/a14b1dff0454a3bc27d9eb31355dc01e4b2490ec), **v2.3.2.post1** tag commit `a14b1dff0454a3bc27d9eb31355dc01e4b2490ec`, committed 2026-05-09T11:41:53Z | **Apache License 2.0**; [pinned LICENSE](https://github.com/state-spaces/mamba/blob/a14b1dff0454a3bc27d9eb31355dc01e4b2490ec/LICENSE); SHA-256 `760939b000194d04548ede6a857bbe735d1695d8422ec85955c8e2bd7f4b95c5`; appendix notice names Tri Dao and Albert Gu, 2023 | Official repository linked by both P4 and P5. Inspected Mamba-2, minimal SSD, selective-scan interface, package version `2.3.2.post1`, and license |
| R4 | [SeanTater/opengdn](https://github.com/SeanTater/opengdn/tree/14adf7c6974dda3e130559ea8cd155aff5756d28), **v0.1.0** tag commit `14adf7c6974dda3e130559ea8cd155aff5756d28`, committed 2026-08-04T01:37:00Z | **MIT**, `Copyright (c) 2026 OpenGDN contributors`; [pinned LICENSE](https://github.com/SeanTater/opengdn/blob/14adf7c6974dda3e130559ea8cd155aff5756d28/LICENSE); SHA-256 `433753d9ac12777f672890a80049e58ee3e3883409f845eb394ba5fc66a42dd6` | Third-party implementation under a personal account, not a paper-author or project-organization release. Package version `0.1.0`; inspected reference, chunkwise, and optional Triton descriptions and the NOTICE |
| R5 | [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear/tree/8c1d85eb6b5f8fcefb15758691b0ce50b0827ce3), commit `8c1d85eb6b5f8fcefb15758691b0ce50b0827ce3` on `master`, committed 2025-11-17T17:36:48+08:00 | **MIT**, `Copyright (c) 2025 Moonshot AI`; [pinned LICENSE](https://github.com/MoonshotAI/Kimi-Linear/blob/8c1d85eb6b5f8fcefb15758691b0ce50b0827ce3/LICENSE); SHA-256 `20f48681e4fb70b2787b752fd6fb887be60332731441818458ed0baf09d8264b` | Official KDA paper-linked release/pointer repository linked from P7. The pinned tree contains `LICENSE`, `README.md`, `tech_report.pdf`, and `figures`; it does not contain the Python KDA kernel itself. The README links the FLA KDA operator and external Hugging Face checkpoints |

### Implementation-status details

- **FLA:** at R1, `fla.__version__` is `0.6.2`. The model table links GLA, DeltaNet, Gated DeltaNet, Mamba-2, and KDA to paper and code locations. The operator tree contains separate DeltaNet and gated-delta-rule reference, chunk, and fused-recurrent paths. Tests at the pin cover reference/fused comparisons and the rule that evaluation with gradients must not select the forward-only recurrent path. Their presence is not a test result from this contribution.
- **NVIDIA GDN:** R2 and R1 are different code distributions with different licenses. R2's pinned README directs users to FLA for additional functionality and says FLA kernels are preferred for performance; that upstream preference was not benchmarked here. R2's statement about not releasing pretrained weights is limited to that repository and does not prove that no checkpoints exist elsewhere.
- **Mamba:** R3's own README links both P4 and P5 and identifies Mamba-2 and SSD entry points. Its Apache license does not by itself clear any separately hosted data or model artifact.
- **OpenGDN:** R4 describes itself as correctness-first and documents an exact PyTorch path, a chunkwise path, and an optional Triton path. Its README also says that it deliberately chooses documented alpha/beta defaults where the paper omits the exact Mamba-2 alpha parameterization. Those choices and all correctness/performance claims remain unverified here.
- **KDA:** R5 is a release and pointer repository, not the location of the Python KDA implementation. The actual KDA operator is separately linked to R1. External checkpoints and their model cards/licenses were not inspected and are not covered by this contribution's license determination.

## Claim-to-source verification notes

- **FlashLinearAttention:** P2 Sections 2–4 were checked for recurrent, parallel, and chunkwise forms; the hardware discussion emphasizes memory movement, arithmetic intensity, and tensor-core use. The README does not repeat P2's experimental speed or quality numbers.
- **DeltaNet:** P3 Section 2.2 and the chunkwise derivation were checked. R1's pinned `fla/ops/delta_rule/README.md` was also read for the WY formulation. The value-by-key orientation used in the original demo is explicit; transposed implementations require layout conversion.
- **GDN:** P6 Section 3.1 Equation 10 and Section 3.3 were checked. The demo implements the cited scalar-decay equation and post-update readout \(o_t=S_tq_t\). It does not claim to specify later fine-grained gate variants.
- **SSD/Mamba:** P4's structured-matrix/SSD sections and R3's Mamba-2/SSD entry points were checked. The topic treats SSD as related algorithmic machinery rather than equivalence among all listed architectures.
- **KDA:** P7 and R5 were checked for the GDN relationship and release/operator/checkpoint links. No upstream quality or throughput claim is repeated as an independently established result.
- **Third-party code:** R4 is used as evidence of its own documented implementation and license status, not as evidence of official authorship or validated parity.

## Searches performed

Research and license checks were performed on 2026-12-21 using the following targeted methods:

1. **arXiv metadata, abstract, and HTML searches:** queries included `all:"FlashLinearAttention"`, `all:"gated delta network"`, `all:"DeltaNet"`, `ti:DeltaNet`, and an attempted `all:"delta rule" AND all:"linear attention"` search. Direct identifier metadata and versioned abstract/HTML pages were then checked for every cited paper. Initial identifier guesses were title-checked and excluded; no source was cited from an unverified identifier.
2. **GitHub repository and web searches:** queries included `flashlinearattention`, `"gated delta network"`, `"DeltaNet" linear attention`, and `"Gated Linear Attention Transformers"`. Repository metadata, tags, commit pages, trees, and raw files were inspected for the selected projects.
3. **Canonical repository resolution:** the legacy `sustcsonglin/flash-linear-attention` URL was verified to redirect to `fla-org/flash-linear-attention`. An initially guessed `flashlinearattention/fla` address returned HTTP 404 and was excluded. Current FLA links were cross-checked against P2/P3, R2's README, and R1's own model table.
4. **Official-linkage checks:** paper code links, repository READMEs, author/project organization, and cross-links were compared. R4 was classified as third-party from its distinct personal-account authorship and absence of paper-author/project-organization linkage.
5. **License verification:** actual `LICENSE` files were read at the five repository commits, with raw-byte SHA-256 hashes recorded above. Paper licenses were separately read from arXiv abstract-page license links.
6. **Network limitations:** GitHub API and arXiv API rate limits were encountered during exploration. Raw commit-pinned URLs and GitHub HTML commit/tree pages were used to cross-check the affected records, including R5's full commit ID and date. No rate-limited error page was treated as source evidence.
7. **Scope limit:** this was a targeted ecosystem and implementation map, not a systematic literature review, citation-index analysis, or proof of priority.

## Verification limits and unresolved items

- No upstream package was installed or executed. No upstream unit test, GPU kernel, training run, inference run, or benchmark was run for this contribution.
- No dataset, weight, checkpoint, figure, or model artifact was downloaded for inclusion or vendored. External model cards, dataset terms, and checkpoint licenses were not inspected.
- Upstream numerical results were not independently replicated. The README intentionally omits upstream performance numbers; the only reported numerical outputs are the original demo's exact local test results below.
- Commit pins identify inspected revisions. They do not assert that a branch is unchanged, that a release remains the latest version, or that all dependencies are compatible with later releases.
- **FLA packaging needs environment-level confirmation.** R1's `INSTALL.md` names two PyPI packages, `fla-core` and `flash-linear-attention`. The inspected root `pyproject.toml` describes `flash-linear-attention`, requires Python >=3.10, lists `transformers>=5.6.2,<6`, `einops`, and `packaging` as base dependencies, and places `torch`/`triton` in backend extras. The tag's root tree has no separate `fla-core/` directory. Package-index metadata for `fla-core` was not resolved here.
- **Release instructions are not interchangeable.** R5's pinned README recommends Python >=3.10, `torch>=2.6`, and `fla-core>=0.4.0`; R1's v0.6.2 metadata has a different package/backend layout and `torch>=2.7.0` in the CUDA/CPU extras. A coherent resolved environment must therefore be recorded for any actual reproduction.
- R4's self-described correctness, fallback equivalence, and performance remain upstream claims. Its documented parameterization choices are a reproducibility caveat, not an independently confirmed discrepancy.
- arXiv HTML is experimental. Equations and sections were checked there and, where relevant, against R1's pinned operator documentation; no PDF or substantial paper text was copied.
- License summaries are source-verification notes, not legal advice or a conclusion that differently licensed code distributions are interchangeable.

## Original example and test results

[`examples/delta_recurrence_demo.py`](examples/delta_recurrence_demo.py) is original standard-library Python. It uses `fractions.Fraction` and lists, requires no third-party package, and needs no installation or download when run.

Validation was run on **2026-12-21** with **Python 3.13.17** from the topic directory:

```sh
python examples/delta_recurrence_demo.py
python -O examples/delta_recurrence_demo.py
```

Both runs passed with identical output:

```text
DeltaNet scalar readouts: 1, 5/2
Gated DeltaNet scalar readouts: 1, 9/4
PASS: exact direct/error equivalence, scalar states, and streamed continuation
```

The checks cover:

- exact equality between the explicit transition-matrix update and the prediction-error update for two-dimensional states with decay values one and one-half;
- expected scalar DeltaNet and gated-DeltaNet states and post-update readouts;
- streamed output and final-state continuation for both DeltaNet and GDN; and
- explicit `require` checks, which remain active under Python's `-O` optimized mode.

These tests establish only the implemented exact algebra and streaming bookkeeping. They do **not** test chunkwise WY parallelization, autograd, variable-length batches, convolution history, reduced-precision kernels, fused kernels, gradients, or performance.

## Documentation validation

Validation performed on 2026-12-21:

- the demo commands above passed in normal and `-O` modes;
- a standard-library check verified that local Markdown link targets exist and that all non-external links are relative;
- a case-insensitive scan found no local research paths, local file-URL links, or the checked unfinished-work/task markers in `README.md` or this file;
- the source map contains the intended 12 primary sources (P1–P7 and R1–R5); and
- no upstream test result is claimed.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized by the maintainer for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and an original standard-library recurrence demo with attribution. No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
