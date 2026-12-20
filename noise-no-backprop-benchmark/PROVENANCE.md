# Provenance — `noise-no-backprop-benchmark`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Benchmark definition (37.7M model, 30M FineWeb tokens, one epoch, score on 1,114,112 val predictions), no-backprop rule, tracks, record tables, backprop baselines | qlabs-eng/noise `README.md` | <https://github.com/qlabs-eng/noise/tree/6e7b5a92b7d05243fe1f49c306cc419ba850aeba> (commit `6e7b5a92b7d05243fe1f49c306cc419ba850aeba`, 2026-12-16; MIT) |
| DUST relationship and context | qlabs-eng/noise `README.md` intro; qlabs-eng/dust | <https://github.com/qlabs-eng/dust/tree/b20f7c03eac630b6441ba6f254128c1761dc45ad> (MIT) |

## Verification notes

- Record tables transcribed from the upstream README at
  verification (Track 1 #4: 3.300, 43 min; Track 2 #11: 0.88 s,
  3.488; Track 3 #5: 3.211, 2 h 57 min).
- Script links in the upstream tables are pinned by commit hash
  (e.g. Track 2 #11: `004483b48a94e1c6517fb966dd26f065ad27634e`).
- Record descriptions are upstream shorthand; this folder does not
  expand abbreviations ("Boost", "Cut", "Gluon") beyond what the
  README states.
- No training was run for this archive. Upstream license: MIT.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected provenance update are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and links. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
