# Provenance — `noise-no-backprop-benchmark`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Benchmark definition (37.7M model, 30M FineWeb tokens, one epoch, score on 1,114,112 val predictions), no-backprop rule, tracks, record tables, backprop baselines | qlabs-eng/noise `README.md` | <https://github.com/qlabs-eng/noise> (MIT, per repo API; pushed 2026-12-17) |
| DUST relationship and context | qlabs-eng/noise `README.md` intro; qlabs-eng/dust | <https://github.com/qlabs-eng/dust> |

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
