# Provenance — serving-economics

Corrected contribution for PR #22. Source ref: `refs/pull/22/head` = `a02bd7e68fe8b998fb728e64c4d75abb87cb1f37`; original files were `frontier-serving-economics/README.md` and `frontier-serving-economics/PROVENANCE.md`. Audit and pin checks: **2026-12-20**. The rewrite is economics-only and does not carry forward the original hardware-topology or FP8-compute sections.

## Claim sources and exact pins

| Claim area | Primary source and pin | Use and limitation |
|---|---|---|
| DistServe goodput/disaggregation | arXiv:2401.09670 **v3**: <https://arxiv.org/abs/2401.09670v3> | Paper-reported up-to-7.4× request rate or 12.6× tighter SLOs in its evaluation; not a portable multiplier. |
| Splitwise cost/throughput/disaggregation | arXiv:2311.18677 **v2**: <https://arxiv.org/abs/2311.18677v2> | Paper-reported 1.4× throughput at 20% lower cost in its evaluation; not a general price or capacity guarantee. |
| FlexGen weight offload | arXiv:2303.06865 **v2**: <https://arxiv.org/abs/2303.06865v2> | Offload mechanism and latency-sensitive batch context; no universal interactive-throughput claim. |
| LMCache KV reuse/offload | arXiv:2510.09665 **v2**: <https://arxiv.org/abs/2510.09665v2> | Mechanism and workload dependence; vendor-affiliated best-case claims are not generalized. |
| Mooncake KV-centric disaggregation | arXiv:2407.00079 **v5**: <https://arxiv.org/abs/2407.00079v5> | Simulated and production results remain separately labelled; no unverified marketing number is used. |
| DeepSeek-V3 training cost | arXiv:2412.19437 **v2**, §3.2: <https://arxiv.org/abs/2412.19437v2> | 2.788M H800 GPU-hours and $5.576M at the paper's assumed $2/H800-hour are training costs, excluding prior research/ablation; not inference pricing. |

## Dated pricing URL and verification

- **Primary URL:** <https://claude.com/pricing> (canonical page; the former Anthropic pricing URL redirects here).
- **Retrieved:** **2026-12-20**.
- **Verification:** the canonical page was checked on 2026-12-20; no local snapshot is vendored.
- **Reference:** the canonical URL and retrieval date above identify the point-in-time source.
- The retrieved page supports Sonnet 5.5 input `$2.00`/cache-read `$0.10` per million tokens (20× lower), Opus 5.5 input `$4.00`/cache-read `$0.20` (20× lower), and Haiku 5.5 at ≤100K input `$0.10`/cache-read `$0.01` (10× lower). Output and cache-write rates are reproduced in the README. The page states that the shown prompt-caching pricing reflects a five-minute TTL and that prices may change.
- The price ratios are simple rate quotients, not claims about total request cost, throughput, or cache-hit probability.

## DeepSeek pricing and quarantined claims

- The original PR's numeric DeepSeek Flash/V4-Pro prices and cache-hit figures were **not used**. On 2026-12-20, `https://api.deepseek.com/` returned HTTP 401 and `https://platform.deepseek.com/` returned HTTP 403 to the audit client. No dated primary snapshot was available in the audited material.
- Explicitly quarantined pending exact primary evidence: NVIDIA 30×/25×/50× inference or energy claims; FP4 quality claims; SemiAnalysis/InferenceX per-token costs quoted through a vendor FAQ; current H100/GB200/NVLink/Quantum-X800/AMD specification tables; unverified RoCE bandwidth; and any 2T-class production tokens/s or goodput claim.
- LMCache/Mooncake self-reported best-case gains are not treated as independent production economics. Paper-specific results must retain their workload and simulation/production labels.

## Source terms and reuse boundaries

- The **Splitwise arXiv v2 paper** is **CC BY-NC-SA 4.0**: <https://creativecommons.org/licenses/by-nc-sa/4.0/>. It is non-permissive for commercial reuse and has share-alike obligations for adaptations. This contribution cites and summarizes facts/ideas with attribution; it does not republish the paper text or vendor code.
- The **DistServe arXiv v3 paper** is **CC BY-SA 4.0**: <https://creativecommons.org/licenses/by-sa/4.0/>. Share-alike obligations apply to adaptations; no paper text or code is vendored.
- DeepSeek model artifacts have separate custom terms (DeepSeek License Agreement v1.0); Qwen/Kimi cards and checkpoints can have custom or gated terms. The pricing page is a vendor factual source, not a license grant. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.

## Unresolved source issues

- A dated, exact primary DeepSeek pricing snapshot is still needed before any DeepSeek numeric price can be restored.
- Current hardware specifications, RoCE bandwidth, vendor marketing multipliers, FP4 quality, and InferenceX cost figures remain unverified and quarantined.
- No verified 2T-class production cost/goodput benchmark was found. LMCache/Mooncake results require workload-specific primary evidence and, for production claims, independent validation.
- The Anthropic pricing page is a point-in-time source; future prices require a new dated check.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
