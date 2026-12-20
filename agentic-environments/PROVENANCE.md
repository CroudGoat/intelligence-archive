# Provenance — `agentic-environments`

## Source basis and verification scope

- Corrected from [PR #17](https://github.com/empero-org/intelligence-archive/pull/17), `refs/pull/17/head`, commit [`737c9e1184140049dff5576084a1a3952281a703`](https://github.com/empero-org/intelligence-archive/commit/737c9e1184140049dff5576084a1a3952281a703), path `rl-task-generation/README.md`.
- On 2026-12-20, arXiv abstract/version pages and selected pinned repository/project pages were checked. No agents, environments, or benchmarks were rerun.
- **Authors' claim (abstract only; not reproduced)** identifies performance figures and benchmark descriptions taken from an abstract. These are historical results for the pinned versions, not current leaderboard claims.

## Sources and pins

| Claim area | Primary source | Exact link / version pin |
|---|---|---|
| SWE-bench real issues, 1.96% result, Verified subset, Docker harness | Jimenez et al., arXiv:2310.06770; repository README | <https://arxiv.org/abs/2310.06770v3>; [README at commit `02e7a74ffd0b707aab73d203fe87bdc7c76afc8e`](https://github.com/SWE-bench/SWE-bench/blob/02e7a74ffd0b707aab73d203fe87bdc7c76afc8e/README.md) |
| SWE-Gym training instances and agent/verifier results | arXiv:2412.21139 | <https://arxiv.org/abs/2412.21139v2>; [repository commit `005c2fbeda594d329f53770707b2ae7832aa6ac8`](https://github.com/SWE-Gym/SWE-Gym/tree/005c2fbeda594d329f53770707b2ae7832aa6ac8) |
| SWE-smith synthetic task generation and scale | arXiv:2504.21798 | <https://arxiv.org/abs/2504.21798v2>; [project site](https://swesmith.com/); [repository commit `9b74ac08118a85c39c356802f7961893af73e07f`](https://github.com/SWE-bench/SWE-smith/tree/9b74ac08118a85c39c356802f7961893af73e07f) |
| WebArena environment, 812 tasks, and success rates | arXiv:2307.13854 | <https://arxiv.org/abs/2307.13854v4> |
| OSWorld real-computer tasks and success rates | arXiv:2404.07972 | <https://arxiv.org/abs/2404.07972v2>; [repository commit `ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42`](https://github.com/xlang-ai/OSWorld/tree/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42) |
| AgentBench eight interactive evaluation environments | arXiv:2308.03688 | <https://arxiv.org/abs/2308.03688v3>; [repository commit `d1e4a10db08c87075c78972e48ecc182be03e2d5`](https://github.com/THUDM/AgentBench/tree/d1e4a10db08c87075c78972e48ecc182be03e2d5) |

Verifiable-reward and synthetic-task sources are cross-linked in [rl-task-generation/PROVENANCE.md](../rl-task-generation/PROVENANCE.md). The general contamination survey moved to [pretraining-data-sanitization/PROVENANCE.md](../pretraining-data-sanitization/PROVENANCE.md).

## Verification notes and unresolved sources

- All performance numbers in the README are labeled as abstract-only authors' claims. The SWE-bench Verified-500 and Docker details come from the pinned README, not the abstract.
- WebArena's self-hosted/four-domain description and 812-task count were checked in the pinned full paper; its 14.41%/78.24% scores are abstract-only authors' claims.
- SWE-Gym and SWE-smith abstracts demonstrate training-data scale, **not measured synthetic-versus-real distribution shift**. No such shift is claimed here.
- SWE-Lancer was excluded because its primary source could not be verified in the original source pass; no guessed arXiv ID is retained.
- General contamination and decontamination methods are discussed only in the sanitization folder to avoid duplication.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
