# Provenance — `language-model-training/nanogpt-slowrun`

Corrected rewrite of PR #6. Original synthesis; no upstream code, datasets, weights, or model artifacts are vendored.

## Sources

| Claim area | Primary source | Pinned reference / license |
|---|---|---|
| Benchmark definition, four tracks, baseline, and record tables | qlabs-eng/slowrun `README.md` | Commit `ee822184ef48d5dc7390f717fe61ae4df32f0526` (2026-11-16), https://github.com/qlabs-eng/slowrun/tree/ee822184ef48d5dc7390f717fe61ae4df32f0526 — MIT, Copyright (c) 2025 Q Labs |
| Baseline methodology: optimizer selection, scaling, and regularization | Same pinned README, “Initial Baseline Approach” | Same commit |
| Data-constrained pretraining background | Kim et al., “Pre-training under infinite compute” | https://arxiv.org/abs/2509.14786 — cited upstream; arXiv access is not treated as a reuse license |
| Unlimited record #12 provenance limitation | Upstream record link to `not-nonymous/slowrun` | The fork license contains placeholder `Copyright (c) 2025 [Your Name or Organization]`; no fork artifact is included or relied upon |

## Verification notes

- The pinned upstream README and its main-repository script links were checked on 2026-12-20. Track bests transcribed: Limited #21 = 3.183 (2026-09-05), Tiny #15 = 3.295 (2026-09-05), Two-hour #6 = 3.139 (2026-07-02), and Unlimited #12 = 2.987 (2026-05-28) **with the fork caveat above**.
- Record #11 (3.001) has a main-repository script link in the pinned table; it is identified as the latest such entry, not as an independently reproduced result.
- No training was run for this archive. All numerical results are upstream-reported.
- The full Q Labs MIT notice is included in `../THIRD_PARTY_NOTICES.md`.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and links. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file, `../THIRD_PARTY_NOTICES.md`, and the linked upstream materials.
