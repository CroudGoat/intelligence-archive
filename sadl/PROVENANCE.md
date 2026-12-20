# Provenance — SADL

## Source basis

- Primary sources: the SADL paper and official project materials, researched on **2026-12-20**.
- Scope: JEPA representation collapse and SADL.
- This is an original synthesis for the archive topic. It does not copy upstream implementation code.
- `examples/supply_demand_gate_demo.py` is **original archive code** written for this folder. It uses deterministic synthetic matrices/vectors and standard-library Python only.
- No upstream code, datasets, weights, checkpoints, or model artifacts are vendored. No upstream repository files were modified by this contribution.

## Exact sources and version pins

| Claim area | Exact primary source | Version / pin and use |
|---|---|---|
| Paper identity, equations, mechanisms, limitations, and experimental tables | Junhan Sun et al., *SADL: On the Demand-Supply Geometry of Representation Collapse*, arXiv:2611.21596 | **v2, revised 2026-12-17**, 49 pages including appendices. Versioned abstract: <https://arxiv.org/abs/2611.21596v2>. DOI: <https://doi.org/10.48550/arXiv.2611.21596>. |
| Full paper text and equation/table references | arXiv experimental HTML **v2** | <https://arxiv.org/html/2611.21596v2>. The primary report states that this full text was inspected; equation and table references in this folder are to v2. |
| Full paper source and version comparison | arXiv TeX source **v2** | <https://arxiv.org/src/2611.21596v2>. The primary report states that v2 source was inspected and directly diffed against v1. |
| Initial version metadata | arXiv **v1** | <https://arxiv.org/abs/2611.21596v1>; submitted 2026-11-16 according to the primary report. |
| Official project ecosystem | SADL project page | <https://zju3dv.github.io/SADL/>. The primary report states that this page links the official code repository. |
| Official implementation and static inspection | `zju3dv/SADL` | Inspected HEAD: <https://github.com/zju3dv/SADL/tree/193a50621ddfc47a5a5f07c5a93c700b2b22fefc>, commit `193a50621ddfc47a5a5f07c5a93c700b2b22fefc`, dated 2026-12-19 and therefore after paper v2. Repository root: <https://github.com/zju3dv/SADL>. The primary report also identifies initial release commit `90214cd` (short ID as recorded there). |
| Released checkpoints/data landing page | Hugging Face `DavidSunok/SADL` | <https://huggingface.co/DavidSunok/SADL>. The primary report records the model-card/license statements, but no immutable Hugging Face revision commit was recorded; none is invented here. No artifact was downloaded or vendored for this folder. |

The acronym is disambiguated in the primary report. This folder concerns only Supply And Demand Loss, arXiv:2611.21596.

## Verification depth: full text versus abstract/metadata

The following describes the verification recorded in the primary research report; this folder does not claim to have repeated upstream training or GPU work.

| Material | Depth actually recorded | Boundary |
|---|---|---|
| Paper v2 HTML and TeX source | **Full text/source inspected** by the primary report; equations, appendices, algorithms, and tables used. | A direct v1/v2 TeX diff was recorded. This folder relies on that report rather than asserting a fresh diff was run. |
| arXiv abstract and version metadata | Abstract/version metadata inspected for identifiers, submission/revision dates, categories, comments, and license link. | The primary report also states that the v2 abstract, HTML, and source contain no official project/code URL. |
| Official repository | README and static source inspection, including `regularizers.py` and release configuration; pinned HEAD recorded. | Static inspection found no `nn.Parameter` in SADL's reference, but **no full PyTorch parameter-count test** was run. Official PyTorch tests were not rerun. |
| Hugging Face model card | Card/metadata inspected for released-weight and upstream-license statements. | No checkpoint, dataset, simulator asset, or model artifact was executed, downloaded, or vendored for this folder; no immutable revision was recorded. |
| LeWM/INTACT and image experiments | Paper tables and protocols read in full text. | **All numerical training results are author-reported.** No model training, GPU benchmark, official run, or third-party GPU log was rerun for this folder. |
| Replication search | Targeted arXiv and GitHub searches performed on 2026-12-20 as recorded in the primary report. | No exact independent replication of the LeWM/INTACT or four-image headline numbers was found. This was targeted, not a systematic literature review; related third-party results use different data/protocols and are not equivalent replication. |
| Archive example | Original standard-library implementation executed offline on 2026-12-20; separate direct NumPy equation cross-check described below. | Validates selected small algebra/numerics only, not training trajectories, success rates, ranks, image accuracies, runtime, or upstream code equivalence. |

## Claim status: author-reported benchmarks versus checked algebra

### Author-reported, not independently reproduced

Every collapse percentage/count, effective-rank value, control success rate, image accuracy, paired gain, seed-improvement count, ablation outcome, capacity-audit count, and runtime/memory statement in `README.md` is **author-reported**. In particular, the “50% to 0%” wording refers to the paper's specific 5/10 versus 0/10 ten-seed diagnostic, not a universal rate. No exact independent replication of those headline experiments was performed for this archive contribution.

### Algebra and numerical checks

- The primary report records a **separate NumPy implementation** checking BatchNorm common-shift invariance (maximum absolute error \(4.44\times10^{-16}\)), excitation scale/orthogonal invariance (about \(10^{-15}\)), transmission scale invariance and the isotropic identity-channel value (\(3.33\times10^{-16}\)), and positive/zero one-sided gate behavior. Those checks validate basic algebra only; this folder did not rerun those exact checks or any upstream training tests.
- For this folder, `examples/supply_demand_gate_demo.py` was run successfully with:

  ```bash
  py -3 examples/supply_demand_gate_demo.py
  ```

  Its synthetic seed-42 run checked common-shift BatchNorm invariance (maximum absolute error `1.776e-15`), zero excitation for a constant matrix, capacity ranges, an active supply deficit, exactly zero penalty at and above demand, and the scalar derivative sign. The run printed `k_exc=0.000658289`, `k_tr=0.998918731`, `q=0.988223535`, and `S=53.472712769`; these are synthetic demonstration values, **not experimental results**.
- A separate verification command compared the example's standard-library excitation and transmission functions with a direct NumPy evaluation of the published equations on seed-7 random matrices. Excitation gave `0.9116887711480506` in both implementations and transmission gave `0.3909492950433026` in both (printed error `0.0`; assertions used tolerance `1e-8`). NumPy was used only for this external check and is **not** a dependency of the offline example.
- No check here validates the paper's empirical collapse mechanism in LeWM/INTACT, its image benchmarks, or exact equivalence to the official implementation.

## Upstream license and artifact limitations

- The arXiv page links the **non-exclusive distribution license 1.0** for the paper, not a Creative Commons license. arXiv distribution/open access is not treated as a general open-reuse license.
- The official GitHub code is recorded as **MIT-licensed** (copyright 2026 Junhan Sun, Hao Zhao, Guofeng Zhang), with an upstream LeWM MIT notice for derived files.
- The Hugging Face model card marks released weights MIT and points to upstream dataset licenses. Separately, the GitHub `NOTICE.md` says datasets, simulator assets, and checkpoints are not relicensed by that repository. Upstream terms therefore still matter; an MIT code or weight label must not be extrapolated to all datasets or artifacts.
- All upstream materials are linked, not vendored. Their licenses are not replaced by the archive license. The example is original archive code and does not incorporate upstream code, data, weights, checkpoints, or model artifacts.

## Example files and verification scope

- `README.md`: original topic synthesis with explicit author-reported/algebra evidence labels.
- `PROVENANCE.md`: this source, verification, license, and rights record.
- `examples/supply_demand_gate_demo.py`: **original archive code**, standard-library-only, offline, synthetic-data demonstration of excitation, transmission, demand, supply, the one-sided gate, and algebraic stop-gradient routing. Its toy unit-scale demand loss is not an upstream Demand Regularizer, and the script does not perform autodiff or model training.

## Required rights section

The following section is the archive's standard contribution-rights wording:

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
