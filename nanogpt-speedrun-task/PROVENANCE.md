# Provenance — `nanogpt-speedrun-task`

All claims in `README.md` were verified against primary, openly available
sources on **2026-12-20**. No upstream code was copied into this folder;
the archive text is an original synthesis.

## Sources

| Claim area | Primary source | Pinned reference | License |
|---|---|---|---|
| Speedrun task definition, rules, timing change, track tables, record #92 | KellerJordan/modded-nanogpt `README.md` | Commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71` (2026-09-28) | MIT © 2024 Keller Jordan |
| Current-record statistics (39.914 ± 0.120 s; val loss 3.27731 ± 0.00099; 18 runs; p = 9.4e-10) | KellerJordan/modded-nanogpt PR #360, "New Record: 0.665 minutes (39.9 seconds): ANVIL2 …" | Merged 2026-09-28; merge commit `f9b6266f0b0aa3f4316b86394bce9304c84afdf8`; head `4f5270e5753b432a10d012bef3b2c4ca2d933707` | MIT (repo license) |
| nanoGPT identity and defaults | karpathy/nanoGPT | HEAD `3adf61e154c3fe3fca428ad6bc3818b27a3b8291` (2025-11-12) | MIT © 2022 Andrej Karpathy |
| 3.28 target origin (GPT-2 small, ~45 min) | karpathy/llm.c discussion #481 | <https://github.com/karpathy/llm.c/discussions/481> | — (discussion; `llm.c` is MIT) |
| Dataset: FineWeb `sample-10BT` (not FineWeb-Edu), GPT-2 BPE, val = first 10,485,760 tokens | modded-nanogpt `data/fineweb.py`, `data/cached_fineweb10B.py`, `track_1_short/config.py` (inspected read-only) | Commit `4ea6b93…` above | MIT |
| FineWeb dataset paper | Penedo et al., "The FineWeb Datasets", arXiv:2406.17557 | <https://arxiv.org/abs/2406.17557> | arXiv (open access) |

## Verification notes and corrections

- The speedrun uses **plain FineWeb `sample-10BT`**, not FineWeb-Edu. A
  `cached_finewebedu10B.py` script exists upstream but is referenced by no
  current trainer or config.
- Hardware is **8× NVIDIA H100**, not a single GPU; there is no current
  "10-minute" target — the target is a loss threshold (3.28), and the
  current record is under one minute.
- nanoGPT itself trains on **OpenWebText** (Shakespeare is a toy example);
  the FineWeb data enters only with the speedrun.
- The 1.5B scaling claim in the README is reported here as upstream's
  claim only. No training was run for this archive (no H100 available);
  record logs were read, not reproduced.

## Licensing note for the archive

Upstream repositories above are MIT-licensed. This folder contains no
copied code, only original prose and links. Upstream code remains under
its original MIT licenses and should be fetched from the upstream
repositories. This folder itself is contributed under the archive's
MITNC-1.0 license.
