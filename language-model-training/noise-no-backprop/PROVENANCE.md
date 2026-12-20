# Provenance — `language-model-training/noise-no-backprop`

Corrected rewrite of PR #8 (formerly `noise-no-backprop-benchmark`). Original synthesis; no upstream code, datasets, weights, or model artifacts are vendored.

## Sources

| Claim area | Primary source | Pinned reference / license |
|---|---|---|
| Benchmark definition, 37.7M model, 30M FineWeb tokens, one-epoch rule, validation score, tracks, records, and backprop references | qlabs-eng/noise `README.md` | Commit `6e7b5a92b7d05243fe1f49c306cc419ba850aeba` (2026-12-16), https://github.com/qlabs-eng/noise/tree/6e7b5a92b7d05243fe1f49c306cc419ba850aeba — MIT, Copyright (c) 2026 qlabs-eng |
| DUST relationship and context | qlabs-eng/noise introduction; qlabs-eng/dust | https://github.com/qlabs-eng/dust/tree/b20f7c03eac630b6441ba6f254128c1761dc45ad — MIT |
| Individual record implementations | Commit-pinned script links in the upstream record tables | Example: Track 2 #11 uses `004483b48a94e1c6517fb966dd26f065ad27634e`; links remain upstream, not vendored |

## Verification notes

- The pinned upstream README and its record-script links were checked on 2026-12-20. Listed records: Track 1 #4 = 3.300/43 min; Track 2 #11 = 0.88 s with validation loss 3.488; Track 3 #5 = 3.211/2 h 57 min.
- The forward-only rule in this rewrite is paraphrased rather than copied. The full qlabs-eng MIT notice is included in `../THIRD_PARTY_NOTICES.md`.
- The fixed-model backprop comparison is restricted to **Track 1**. Track 3 frees the architecture, so its 3.211 result is not a same-model comparison to the 3.419/3.340 references; Track 2 is a timing track and is likewise not included in that comparison.
- No training was run for this archive. All numerical results are upstream-reported.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and links. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file, `../THIRD_PARTY_NOTICES.md`, and the linked upstream materials.
