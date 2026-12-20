# Provenance — `nanogpt-slowrun`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Benchmark definition (100M FineWeb tokens, infinite compute, lowest val loss), four tracks, baseline (2.7B, Muon, dropout 0.1, wd 1.6, ~47 min, 3.402), record tables | qlabs-eng/slowrun `README.md` | <https://github.com/qlabs-eng/slowrun/tree/ee822184ef48d5dc7390f717fe61ae4df32f0526> (commit `ee822184ef48d5dc7390f717fe61ae4df32f0526`, 2026-11-16; MIT) |
| Baseline methodology (optimizer selection, scaling, regularization) | qlabs-eng/slowrun `README.md`, "Initial Baseline Approach" | Same pinned commit |
| Data-constrained pretraining background | Kim et al., "Pre-training under infinite compute", arXiv:2509.14786 | <https://arxiv.org/abs/2509.14786> (cited upstream) |

## Verification notes

- Track bests transcribed from the upstream README record tables
  (Limited #21: 3.183, 2026-09-05; Unlimited #12: 2.987, 2026-05-28;
  Tiny #15: 3.295, 2026-09-05; Two-hour #6: 3.139, 2026-07-02).
- No training was run for this archive; all numbers are
  upstream-reported.
- Upstream license: MIT.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected provenance update are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and links. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
