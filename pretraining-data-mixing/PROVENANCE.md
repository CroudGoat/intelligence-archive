# Provenance — `pretraining-data-mixing`

## Source basis and verification scope

- Corrected from [PR #16](https://github.com/empero-org/intelligence-archive/pull/16), `refs/pull/16/head`, commit [`5fc68c00dcf0afb4d467bbe0d6a50b3e9b647fa3`](https://github.com/empero-org/intelligence-archive/commit/5fc68c00dcf0afb4d467bbe0d6a50b3e9b647fa3), path `pretraining-data-sanitization-mixing/README.md`.
- On 2026-12-20, the arXiv abstract/version pages and selected full-text HTML for the four papers below were checked. No training runs were reproduced.
- **Authors' claim (abstract only; not reproduced)** identifies numerical results taken from an abstract. Full-paper details are attributed to the authors and are not independently reproduced archive results.

## Sources and pins

| Claim area | Primary source | Exact link / version pin |
|---|---|---|
| DoReMi Group-DRO mixture search and proxy-scale caveat | Xie et al., arXiv:2305.10429 | <https://arxiv.org/abs/2305.10429v4> |
| Data Mixing Laws fitted form and small-scale limitations | Ye et al., arXiv:2403.16952 | <https://arxiv.org/abs/2403.16952v2> |
| RegMix regression, 1M-parameter proxies, mixture effects | Qian Liu et al., arXiv:2407.01492 | <https://arxiv.org/abs/2407.01492v2>; [repository commit `dd9d1c3b2d7c1756b1a90f0ad7603068e9856cc6`](https://github.com/sail-sg/regmix/tree/dd9d1c3b2d7c1756b1a90f0ad7603068e9856cc6) |
| SlimPajama-DC preprocessing, global MinHashLSH, DC-1–DC-7 comparisons | Shen et al., arXiv:2309.10818 | <https://arxiv.org/abs/2309.10818v3> |
| FineWeb per-crawl versus global deduplication comparison | Penedo et al., arXiv:2406.17557 | <https://arxiv.org/abs/2406.17557v2>; full discussion cross-linked to [pretraining-data-sanitization](../pretraining-data-sanitization/README.md) rather than duplicated |

## Verification notes and unresolved sources

- The source contribution records two corrected arXiv IDs: DoReMi is **2305.10429**, not 2305.10425 (SLiC-HF); Data Mixing Laws is **2403.16952**, not 2403.16973 (VoiceCraft).
- RegMix's 1M value refers to **parameters per proxy model**, not tokens; each of the 512 proxy models was trained for 1B tokens.
- Author labels were checked against arXiv metadata: Ye et al. for Data Mixing Laws, Qian Liu et al. for RegMix, and Shen et al. for SlimPajama-DC.
- The SlimPajama-627B-DC Hugging Face dataset API returned HTTP 401 during this pass. No dataset revision, card license, or dataset contents were verified; only paper-level claims are included, and no dataset is vendored.
- Transfer beyond the reported proxy/model/data scales remains unresolved. The papers' own caveats about proxy choice, domain definition, fitted form, and small-to-large-scale transfer are preserved in the README.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
