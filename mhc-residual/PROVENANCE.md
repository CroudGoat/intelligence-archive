# Provenance, verification, and rights

## 1. Scope and baseline

- Contribution date: 2026-12-21.
- Baseline inspected read-only: the `deep-integration` archive at `origin/main`, commit `1a4bad084ef81408efe9285ea57f7fa086e55203`. The baseline `LICENSE` was inspected and identifies the archive convention as MITNC-1.0 (`LicenseRef-MITNC-1.0`). No baseline checkout, local git state, pull request, or sibling content was modified.
- No additional subagents were started for this work.
- The contribution consists of [README.md](README.md), this file, the original [example_mhc_math.py](example_mhc_math.py), and [NOTICE.md](NOTICE.md), a verbatim copy of the archive license at baseline commit `1a4bad084ef81408efe9285ea57f7fa086e55203` (SHA-256 `695d0b6adac688d3474c6cdc69afed3bb32561dbcef7294e2788256578be7927`). Research sources were inspected online or in memory; no upstream artifacts are vendored. This file inventory does not constitute a legal determination of non-derivation or adaptation clearance.
- The maintainer authorization for this new original research contribution is dated 2026-12-21, as specified for this contribution. It is not an assertion of rights in any third-party material.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized by the maintainer for contribution under the archive's MITNC-1.0 license.

### Original contribution

Newly written explanatory prose and the original standard-library example/test are contributed under the archive's MITNC-1.0 convention, within the authorization described above. The archive license does not relicense linked papers, repositories, datasets, images, models, or other third-party materials. ArXiv open access and an arXiv non-exclusive distribution notice are not treated as Creative Commons or public-domain reuse licenses.

- Attribution: preserve the source links, version/commit pins, and license notices recorded here and in the linked upstream materials.

### Paper and asset terms found

- Nine core papers carry an arXiv perpetual non-exclusive license: S1, S2, S3, S4, S5, S6, S7, S8, and S9. Their actual arXiv license links were inspected. No substantial article text or figures are included in this contribution.
- S10, *On residual network depth*, v2, carries **CC BY 4.0** (`http://creativecommons.org/licenses/by/4.0/`). Attribution must include the license notice/link and indicate changes where applicable. This note uses newly written explanatory prose and retains the source link; no article text or figures are vendored.
- S11, *Revisiting Residual Connections: Orthogonal Updates for Stable and Efficient Deep Networks*, v5, carries **CC BY-SA 4.0** (`http://creativecommons.org/licenses/by-sa/4.0/`). The maintainer elected on 2026-12-21 to retain the newly written explanatory orthogonal residual-update discussion with an explicit caveat. This is not legal clearance or a determination that the discussion is independent of or adapted from the paper: downstream ShareAlike and adaptation rights require separate review. No article text or figures are vendored. MITNC-1.0 must not be applied to the upstream paper.
- No CC BY-NC, CC BY-ND, or CC BY-NC-SA terms were found in the checked core set. This is a bounded check, not a claim about every lead, dependency, image, dataset, or model linked by those papers. Any exclusion of future NC material is a contribution policy, not the meaning of archive MITNC-1.0, which is the custom No Claude exclusion and expressly permits selling copies subject to its exclusions.
- Repository licenses below apply to the inspected code snapshots, not automatically to linked assets or third-party snippets. No third-party asset is included in this contribution.

### Repositories without a root license file

The following pinned snapshots had no root `LICENSE` file in the inspected directory listing. They are recorded as rejected for code or asset reuse, not silently treated as public domain:

- `yixuan/mHC-proj`, commit `b85c9ab2a45410bc5afe272dbf67dda461dd9834`: root listing contained `.gitignore`, `README.md`, `benchmark`, `mhc_proj`, `pyproject.toml`, `setup.py`, and `src`; no `LICENSE` was present.
- `aHapBean/SimpleHC`, commit `67d0f9e587da6e694d8e771008bbb03a0699ed08`: root listing contained only `README.md`, `assets`, and `paper`; no `LICENSE` was present. The README says training code and efficient kernels may be released later. At this pin there was no implementation to audit, and no report image or paper asset was reused.
- `BootsofLagrangian/ortho-residual`, commit `9dc256fbcbd96e9c544288e19d1b96adea869fb7`: root listing contained `.gitignore`, `README.md`, `configs`, `connect`, `data`, `extract_features.py`, `img`, `models`, `pyproject.toml`, `requirements.txt`, `scripts`, `src`, `train_classifier.py`, and `utils`; no `LICENSE` was present. The README links a pretrained Hugging Face model and contains data/model/image directories. No weights or assets were downloaded or reused. The README reports a `+4.3%p` ViT-B gain, whereas arXiv v5 reports `+3.78` percentage points; the versioned paper is used for the numerical claim in [README.md](README.md), and the discrepancy is not resolved by guessing.

### Third-party notice and asset cautions

- The `tokenbender` mHC README acknowledges code snippets from nanoGPT and `lucidrains/hyper-connections`. Its Apache-2.0 repository license does not by itself clear every third-party snippet or asset. No code from it is reused here.
- The `lucidrains/hyper-connections` root contains `hyper-connections.png`; its separate asset terms were not cleared. The image is not included.
- The `bzhangGo/rmsnorm` README links datasets and pretrained models. Those external terms were not audited, and no such assets are included.
- The SimpleHC and orthogonal-update repositories with no root license file remain a main-agent review item for any future attempt to reuse their reports, images, code, or models.

## 3. Core source register

All eleven versioned abstract pages and all eleven versioned HTML pages returned HTTP 200 during verification on 2026-12-21. The links below are the exact versions used for the technical claims. Paper license names and URIs were read from the corresponding arXiv abstract/HTML license notices.

### S1 — mHC

- **Exact title and authors:** Zhenda Xie et al., *mHC: Manifold-Constrained Hyper-Connections*.
- **Version:** v2; submitted 2025-12-31, last revised 2026-01-05.
- **Links:** [abstract](https://arxiv.org/abs/2512.24880v2) · [HTML](https://arxiv.org/html/2512.24880v2).
- **Paper terms:** arXiv perpetual non-exclusive license, `http://arxiv.org/licenses/nonexclusive-distrib/1.0/`.
- **Inspection:** the v2 TeX source and HTML were checked for the title, acronym expansion, HC update, flattened-state gate parameterization and initialization, Sinkhorn iteration, doubly stochastic constraint, systems design, and experiments. No mHC project code link was identified in the paper source or article body; external tool references and arXiv footer links were not treated as an official mHC repository.

### S2 — Hyper-Connections

- **Exact title and authors:** Defa Zhu et al., *Hyper-Connections*.
- **Version:** v3; submitted 2024-09-29, last revised 2025-03-18.
- **Links:** [abstract](https://arxiv.org/abs/2409.19606v3) · [HTML](https://arxiv.org/html/2409.19606v3).
- **Paper terms:** arXiv perpetual non-exclusive license, `http://arxiv.org/licenses/nonexclusive-distrib/1.0/`.
- **Inspection:** static and dynamic HC equations, normalization/`tanh` parameterization, initialization (including the ICLR source's output-module √n standard-deviation scaling), OLMo/OLMoE evaluation protocols, and the authors' volatility caveat were checked.

### S3 — SimpleHC and HC design counterevidence

- **Exact title and authors:** Xiangdong Zhang et al., *On the Design of Hyper-Connections: Simplification, Stability, and Scalability*.
- **Version:** v1; submitted 2026-11-04.
- **Links:** [abstract](https://arxiv.org/abs/2611.05984v1) · [HTML](https://arxiv.org/html/2611.05984v1).
- **Paper terms:** arXiv perpetual non-exclusive license, `http://arxiv.org/licenses/nonexclusive-distrib/1.0/`.
- **Inspection:** identity-transition and shared-state constructions, 15B/30B experiments, efficiency protocol, stress test, and the appendix caveats about sampled coefficients and FFN outliers were checked. The paper's repository link was inspected separately as described above.

### S4 — ResNet foundation

- **Exact title and authors:** Kaiming He et al., *Deep Residual Learning for Image Recognition*.
- **Version:** v1; submitted 2015-12-10.
- **Links:** [abstract](https://arxiv.org/abs/1512.03385v1) · [HTML](https://arxiv.org/html/1512.03385v1).
- **Paper terms:** arXiv perpetual non-exclusive license, `http://arxiv.org/licenses/nonexclusive-distrib/1.0/`.
- **Inspection:** the v1 TeX source and abstract were checked for the residual-learning formulation, identity shortcuts, and historical deep-image evaluation. No claim is made that this paper proves modern Transformer stability.

### S5 — Identity mappings

- **Exact title and authors:** Kaiming He et al., *Identity Mappings in Deep Residual Networks*.
- **Version:** v3; submitted 2016-03-16, last revised 2016-07-25.
- **Links:** [abstract](https://arxiv.org/abs/1603.05027v3) · [HTML](https://arxiv.org/html/1603.05027v3).
- **Paper terms:** arXiv perpetual non-exclusive license, `http://arxiv.org/licenses/nonexclusive-distrib/1.0/`.
- **Inspection:** identity skip/after-activation conditions, scaled-shortcut products, pre-activation construction, and CIFAR/ImageNet ablations were checked.

### S6 — Pre-LN and Post-LN

- **Exact title and authors:** Ruibin Xiong et al., *On Layer Normalization in the Transformer Architecture*.
- **Version:** v2; submitted 2020-02-12, last revised 2020-06-29.
- **Links:** [abstract](https://arxiv.org/abs/2002.04745v2) · [HTML](https://arxiv.org/html/2002.04745v2).
- **Paper terms:** arXiv perpetual non-exclusive license, `http://arxiv.org/licenses/nonexclusive-distrib/1.0/`.
- **Inspection:** the Post-LN/Pre-LN formulations, mean-field gradient analysis at initialization, warm-up experiments, and machine-translation/BERT evaluations were checked. The theoretical statements are reported with their assumptions rather than generalized to all Transformers.

### S7 — Fixup initialization

- **Exact title and authors:** Hongyi Zhang, Yann N. Dauphin, and Tengyu Ma, *Fixup Initialization: Residual Learning Without Normalization*.
- **Version:** v2; submitted 2019-01-27, last revised 2019-03-12.
- **Links:** [abstract](https://arxiv.org/abs/1901.09321v2) · [HTML](https://arxiv.org/html/1901.09321v2).
- **Paper terms:** arXiv perpetual non-exclusive license, `http://arxiv.org/licenses/nonexclusive-distrib/1.0/`.
- **Inspection:** the activation/gradient-norm analysis, branch scaling `L^(-1/(2m-2))`, zero initialization, scalar multiplier/bias construction, and image/translation experiments were checked.

### S8 — RMSNorm

- **Exact title and authors:** Biao Zhang and Rico Sennrich, *Root Mean Square Layer Normalization*.
- **Version:** v1; submitted 2019-10-16.
- **Links:** [abstract](https://arxiv.org/abs/1910.07467v1) · [HTML](https://arxiv.org/html/1910.07467v1).
- **Paper terms:** arXiv perpetual non-exclusive license, `http://arxiv.org/licenses/nonexclusive-distrib/1.0/`.
- **Inspection:** the RMS statistic, recentering distinction, rescaling invariance, gradient discussion, and reference-code link were checked. The equation in [README.md](README.md) is independently typeset and notes implementation epsilon separately.

### S9 — Dynamical isometry

- **Exact title and authors:** Advait Gadhikar and Rebekka Burkholz, *Dynamical Isometry for Residual Networks*.
- **Version:** v1; submitted 2022-10-05.
- **Links:** [abstract](https://arxiv.org/abs/2210.02411v1) · [HTML](https://arxiv.org/html/2210.02411v1).
- **Paper terms:** arXiv perpetual non-exclusive license, `http://arxiv.org/licenses/nonexclusive-distrib/1.0/`.
- **Inspection:** the residual/skip balancing construction, finite ReLU dynamical-isometry claims, and CIFAR/TinyImageNet experiments were checked. Results are not transferred to trained Transformers or to mHC.

### S10 — Residual-depth scaling

- **Exact title and authors:** Benoit Dherin and Michael Munn, *On residual network depth*.
- **Version:** v2; submitted 2025-10-03, last revised 2025-10-07.
- **Links:** [abstract](https://arxiv.org/abs/2510.03470v2) · [HTML](https://arxiv.org/html/2510.03470v2).
- **Paper terms:** **CC BY 4.0**, `http://creativecommons.org/licenses/by/4.0/`.
- **Inspection:** the simplified residual tower, path expansion, `1/n` and `1/√n` discussions, and CIFAR depth/scaling experiments were checked. The authors' combinatorial-explosion interpretation is treated as a model-specific claim, not as a general proof for arbitrary networks.

### S11 — Orthogonal residual updates

- **Exact title and authors:** Giyeong Oh et al., *Revisiting Residual Connections: Orthogonal Updates for Stable and Efficient Deep Networks*.
- **Version:** v5; submitted 2025-05-17, last revised 2026-01-10.
- **Links:** [abstract](https://arxiv.org/abs/2505.11881v5) · [HTML](https://arxiv.org/html/2505.11881v5).
- **Paper terms:** **CC BY-SA 4.0**, `http://creativecommons.org/licenses/by-sa/4.0/`.
- **Inspection:** the parallel/orthogonal decomposition, feature-wise/global projection, stability epsilon, image-classification protocol, and explicit scale limitations were checked. The linked repository's different README number and missing root license are recorded above.

## 4. Repository pins and actual license-file checks

Pins below were verified on 2026-12-21 using the GitHub API where available and read-only `git ls-remote` queries. Raw files were fetched at the commit pins, not inferred from a branch's current license badge. No upstream repository was cloned or executed for this contribution.

| Repository and pinned snapshot | Actual license and file inspection | Use in this contribution |
|---|---|---|
| [DeepSeek TileKernels](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18), commit `370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18` | `git ls-remote` returned this HEAD/main commit. The pinned `LICENSE` was fetched and is **MIT**, copyright 2026 DeepSeek. The pinned `pyproject.toml` also says `license = "MIT"`. The pinned mHC directory listing was inspected and includes Sinkhorn forward/backward and multilayer-recomputation files. | Implementation lead only; no code run or copied. The paper does not identify this commit as its official training repository. |
| [tokenbender mHC prototype](https://github.com/tokenbender/mHC-manifold-constrained-hyper-connections/tree/ad20d0d8db4d6fc7e8d9b148281167141da20d47), commit `ad20d0d8db4d6fc7e8d9b148281167141da20d47` | API and `git ls-remote` agreed on the pin. The pinned `LICENSE` was fetched and is **Apache License 2.0**. The pinned README calls the work a research prototype, says it is not the paper's systems optimizations, and acknowledges snippets from other projects. | Third-party implementation lead; not represented as official. File-level notices would need review before future code reuse. |
| [lucidrains HC library](https://github.com/lucidrains/hyper-connections/tree/e89e30357d1f79945b0d3558e6721451ff68789a), commit `e89e30357d1f79945b0d3558e6721451ff68789a` | API and `git ls-remote` agreed on the pin. The pinned `LICENSE` was fetched and is **MIT**, copyright 2024 Phil Wang. The root listing includes `hyper-connections.png`. | Third-party HC implementation lead; the image asset was not cleared or included. |
| [bzhangGo RMSNorm](https://github.com/bzhangGo/rmsnorm/tree/2e726f1a3f106bb719056422f4f9b6aca03d3ce6), commit `2e726f1a3f106bb719056422f4f9b6aca03d3ce6` | `git ls-remote` returned this HEAD/master commit. The pinned `LICENSE` was fetched and is **BSD 3-Clause**, copyright 2019 Biao Zhang. | Reference-code lead only. Linked datasets, models, and other external assets were not audited or included. |

The following pinned snapshots were also inspected but are not recommended for reuse because their root listings lacked a license file:

- [yixuan/mHC-proj](https://github.com/yixuan/mHC-proj/tree/b85c9ab2a45410bc5afe272dbf67dda461dd9834), commit `b85c9ab2a45410bc5afe272dbf67dda461dd9834`.
- [aHapBean/SimpleHC](https://github.com/aHapBean/SimpleHC/tree/67d0f9e587da6e694d8e771008bbb03a0699ed08), commit `67d0f9e587da6e694d8e771008bbb03a0699ed08`.
- [BootsofLagrangian/ortho-residual](https://github.com/BootsofLagrangian/ortho-residual/tree/9dc256fbcbd96e9c544288e19d1b96adea869fb7), commit `9dc256fbcbd96e9c544288e19d1b96adea869fb7`.

## 5. Searches, rejected leads, and verification limits

### Searches performed

- On 2026-12-21, the arXiv API endpoint `https://export.arxiv.org/api/query?search_query=all:mHC&max_results=5` returned the original mHC paper plus unrelated biomedical and application-specific records. Title searches for `Hyper-Connections`, `SkipInit`, and `Root Mean Square Layer Normalization` were also used to establish exact titles and identifiers.
- Direct arXiv abstract and HTML requests were made for every source ID in the register, including explicit version suffixes. Paper TeX sources were inspected in memory for S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, and S11; abstracts and HTML supplied the remaining checks.
- GitHub repository searches attempted `mHC DeepSeek`, `"Hyper-Connections"`, `mHC user:deepseek-ai`, and `mHC user:yixuan`. Search results were treated only as leads. TileKernels was independently checked through its repository metadata, raw pinned files, and `git ls-remote`; no repository was inferred to be the paper's official implementation merely from a search result.
- Some arXiv API and GitHub API requests returned HTTP 429 or 403 during the search pass. Direct versioned arXiv pages, raw pinned files, repository directory listings, and `git ls-remote` were used instead. This is a verification limit, not a reason to fill missing identifiers by guesswork.

### Rejected or excluded leads

- `arXiv:2409.18592v2` is *From One to the Power of Many: Invariance to Multi-LiDAR Perception from Single-Sensor Datasets*, not *Hyper-Connections*. It was rejected as an HC identifier.
- `arXiv:2004.03288v1` is *Nearly optimal scaling in the SR decomposition*, not SkipInit. It was rejected as a SkipInit identifier.
- `arXiv:2001.07310v1` is *Molecular Dynamics Simulations of NMR Relaxation and Diffusion of Heptane Confined in a Polymer Matrix*, not RMSNorm. It was rejected as an RMSNorm identifier.
- `arXiv:2004.02913v3` is *Speaker-change Aware CRF for Dialogue Act Classification*, not SkipInit. It was rejected as a SkipInit identifier.
- `arXiv:2005.08292v2` is *Central diagonal sections of the n-cube*, not a normalization paper. It was rejected as a Sandwich/normalization lead.
- [arXiv:q-bio/0609017v1](https://arxiv.org/abs/q-bio/0609017v1), *Expression of MHC II genes*, is a biomedical paper whose abstract expands MHC as major histocompatibility complex (MHC). It is used only to disambiguate the unrelated uppercase acronym, not as a residual-stream source.
- `arXiv:2605.08300v1`, *mHC-SSM: Manifold-Constrained Hyper-Connections for State Space Language Models with Stream-Specialized Adapters*, and `arXiv:2603.03418v1`, *mHC-HSI: Clustering-Guided Hyper-Connection Mamba for Hyperspectral Image Classification*, are application-specific derivative works. They are excluded from the eleven-source core rather than confused with the original mHC paper.
- No original SkipInit record was verified in this search pass. SkipInit is mentioned only as discussed by verified sources S9 and S10; no identifier or mechanism was guessed. ResiDual and AltUp appear as comparison names in S2 but were not independently audited and are not core sources.

### Technical verification limits

- No model training, upstream repository test suite, backward pass, distributed run, or independent reproduction was performed. Every empirical result in [README.md](README.md) is attributed to its cited version and qualified by setup.
- The exact official mHC training commit and configurations were not identified from the v2 paper. TileKernels is a current implementation lead, not proof of the paper's original training stack. An exact reproduction would require an author-supplied or otherwise verified commit, configuration, dependency set, and evaluation logs.
- The original toy checks cover well-conditioned positive matrices only. They do not test large logits, low-precision arithmetic, epsilon behavior, gradients through Sinkhorn iterations, adversarial matrices, or the full HC/mHC block.
- The SimpleHC stress result is one combined stress setting, not a controlled refutation of mHC under the original paper's protocol. The authors' own diagnostics also distinguish sampled coefficients from full-network Jacobians and identify possible FFN-outlier causes.
- The S11 CC BY-SA discussion is retained with an explicit caveat; the retention decision does not determine independence or adaptation, and any further derivative reuse requires separate rights review. Repositories without root license files remain excluded from code or asset reuse.

## 6. Tests and validation

### Original standard-library test

Run from this contribution directory with `python -B example_mhc_math.py` or `python -B -m unittest example_mhc_math.py`.

- The example printed a projected 2×2 matrix whose row sums and column sums were both `[1.0, 1.0]` at the displayed precision.
- Four tests ran successfully: projected-matrix unit sums, composition closure, exact-matrix non-expansiveness on a column, and invalid-input rejection. Both invocation methods ended with `Ran 4 tests` and `OK`.
- Validation used Python 3.13.17. The test file imports only `math` and `unittest`. It uses 500 or 1000 iterations for its well-conditioned toy matrices; this is intentionally different from the paper's reported 20-iteration experimental setting and is not a claim of exact finite-iteration projection. The toy uses row-then-column normalization, opposite to the order described in README, and is not paper-faithful.

### Documentation and repository checks

- Documentation hygiene checks passed for filesystem paths, local URLs, whitespace, and link scope.
- All eleven core versioned abstract and HTML links returned HTTP 200. Repository commit pins were checked; the four pinned license files in the table were fetched and checked, and the no-license root listings were inspected separately.
- The baseline archive remained at commit `1a4bad084ef81408efe9285ea57f7fa086e55203` with no reported changes when rechecked after writing this contribution.

## Archive license notice

The archive's MITNC-1.0 license, including Section 1 notice/flow-down and Section 2 NO CLAUDE exclusion/reservation, is included in [NOTICE.md](NOTICE.md). The notice does not by itself determine whether AI-assisted contribution or distribution is within the license scope; that requires separate maintainer review.
