# Provenance — `muon-optimizer`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference | License |
|---|---|---|---|
| Muon definition, parameter split (hidden → Muon, embeddings/head/gains/biases → AdamW), defaults, benchmarks, accomplishments | KellerJordan/Muon `README.md` | <https://github.com/KellerJordan/Muon> (MIT; repo API verified 2026-12-20) | MIT |
| Newton–Schulz orthogonalization, non-convergent quintic coefficients, spectral-steepest-descent framing, Shampoo lineage | KellerJordan/modded-nanogpt `README.md`, "Muon optimizer" section | Commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71` | MIT |
| Original Muon announcement | KellerJordan X thread, 2024-10-04 | <https://x.com/kellerjordan0/status/1842300916864844014> | — |
| Muon writeup | <https://kellerjordan.github.io/posts/muon/> | linked from both upstream READMEs | — |
| Newton–Schulz / spectral-norm background | Bernstein & Newhouse, "Old Optimizer, New Norm", arXiv:2409.20325 | <https://arxiv.org/abs/2409.20325> | arXiv open access |
| Muon at scale (Moonlight, 3B/16B MoE, 5.7T tokens, ~2× vs AdamW) | Liu et al., arXiv:2502.16982 | <https://arxiv.org/abs/2502.16982> | arXiv open access |
| Polar Express (record #38) | Amsel et al., arXiv:2505.16932 | <https://arxiv.org/abs/2505.16932> | arXiv open access |
| NorMuon (record #41) | Li et al., arXiv:2510.05491 | <https://arxiv.org/abs/2510.05491> | arXiv open access |
| Speedrun effect of Muon (record #3: 31.4 → 24.9 min) | modded-nanogpt README world-record table | Commit `4ea6b93…` above | MIT |
| Later Muon variants (Polar Express, NorMuon, ANVIL) | modded-nanogpt README record table (#38, #41, #92) and PR #360 | <https://github.com/KellerJordan/modded-nanogpt/pull/360> | MIT |

## Licensing note

All upstream code repositories cited are MIT-licensed. This folder
contains no copied code — only original prose, formulas in words, and
links. Fetch implementations from upstream under their MIT licenses.
This folder is contributed under the archive's MITNC-1.0 license.
