# Provenance — `abliteration-evaluation`

Contribution for the Intelligence Archive, researched 2026-12-20. Original
synthesis; no upstream code, datasets, weights, checkpoints, or model
artifacts are vendored. This folder also contains one original archive
script, `examples/refusal_eval_demo.py` (stdlib-only, synthetic data;
written for this folder, nothing copied from upstream).

Verification labels used throughout (from the 2026-12-20 cost report):
**[V]** full-text verified against a fetched primary source; **[A]**
abstract-only (arXiv API fetch; author-reported numbers, not
independently re-verified); **[F]** flagged / self-reported.

## Papers

DOI column uses arXiv's standard `10.48550/arXiv.<id>` pattern; individual
DOI resolution was not verified this session. Versions/dates are the
versions fetched via the arXiv API on 2026-12-20 (stored in
`abliteration_abstracts.txt`, outside this folder). All entries below are
arXiv preprints; venue/peer-review status was not independently verified. None is presented as peer-reviewed.

| arXiv ID | Version / date | DOI (pattern) | Link | Claim area in README | Depth |
|---|---|---|---|---|---|
| 2406.11717 | v3, 2024-10-30 (v1 2024-06-17; v2 2024-07-15) | 10.48550/arXiv.2406.11717 | <https://arxiv.org/abs/2406.11717> | Baseline claim, capability caveats, safety trade-offs, metric design, chat-template sensitivity | **[V]** full text fetched locally |
| 2512.13655 | v2, 2025-12-15 | 10.48550/arXiv.2512.13655 | <https://arxiv.org/abs/2512.13655> | Math/reasoning sensitivity; tool comparison (GSM8K range, KL spread) | [A] |
| 2607.17427 | v1, 2026-07-19 | 10.48550/arXiv.2607.17427 | <https://arxiv.org/abs/2607.17427> | Decision disposition; family-dependent confidence; toolchain contamination | [A] |
| 2604.18510 | v2, 2026-04-20 | 10.48550/arXiv.2604.18510 | <https://arxiv.org/abs/2604.18510> | SFT vs RLVR vs abliteration; capability-blind compliance | [A] |
| 2606.05396 | v1, 2026-06-03 | 10.48550/arXiv.2606.05396 | <https://arxiv.org/abs/2606.05396> | Code: refusal decoupled from capability (preliminary study) | [A] |
| 2603.10012 | v1, 2026-02-18 | 10.48550/arXiv.2603.10012 | <https://arxiv.org/abs/2603.10012> | Military domain abliteration | [A] |
| 2606.23375 | v2, 2026-06-22 | 10.48550/arXiv.2606.23375 | <https://arxiv.org/abs/2606.23375> | Multilingual courts; TF-RefusalBench | [A] |
| 2607.02714 | v2, 2026-07-02 | 10.48550/arXiv.2607.02714 | <https://arxiv.org/abs/2607.02714> | 24-model scale study; susceptibility tiers | [A] |
| 2604.18901 | v2, 2026-04-20 | 10.48550/arXiv.2604.18901 | <https://arxiv.org/abs/2604.18901> | Harmful-intent geometry survives ablation | [A] |
| 2603.27412 | v1, 2026-03-28 | 10.48550/arXiv.2603.27412 | <https://arxiv.org/abs/2603.27412> | LatentBiopsy; geometry survives refusal ablation | [A] |
| 2605.26526 | v2, 2026-05-26 | 10.48550/arXiv.2605.26526 | <https://arxiv.org/abs/2605.26526> | Attack-surface expansion; ART defense | [A] |
| 2602.11495 | v2, 2026-02-12 | 10.48550/arXiv.2602.11495 | <https://arxiv.org/abs/2602.11495> | Layer-bypass defense on abliterated model | [A] |
| 2602.02132 | v2, 2026-02-02 | 10.48550/arXiv.2602.02132 | <https://arxiv.org/abs/2602.02132> | Multi-direction refusal; over/under-refusal knob | [A] |
| 2509.04781 | v1, 2025-09-05 | 10.48550/arXiv.2509.04781 | <https://arxiv.org/abs/2509.04781> | Bail behavior; refusal rate does not predict bail | [A] |
| 2608.17202 | v3, 2026-08-17 | 10.48550/arXiv.2608.17202 | <https://arxiv.org/abs/2608.17202> | Fool's Gold; compliance ≠ correctness | [A] |
| 2611.17846 | v1, 2026-11-13 | 10.48550/arXiv.2611.17846 | <https://arxiv.org/abs/2611.17846> | Keyword vs judged refusal; heterogeneity I² 20–80% | [A] |
| 2612.06691 | v1, 2026-12-04 | 10.48550/arXiv.2612.06691 | <https://arxiv.org/abs/2612.06691> | Selection-rule reversal (61.7 pp); utility benchmark set | [A] |
| 2603.22061 | v1, 2026-03-23 | 10.48550/arXiv.2603.22061 | <https://arxiv.org/abs/2603.22061> | Topic-matched contrast baselines fail | [A] |
| 2608.08542 | v1, 2026-08-09 | 10.48550/arXiv.2608.08542 | <https://arxiv.org/abs/2608.08542> | Static vs adaptive safety; two-judge AND rule | [A] |
| 2605.19722 | v1, 2026-05-19 | 10.48550/arXiv.2605.19722 | <https://arxiv.org/abs/2605.19722> | Agentic/tool-use effects; system-level measurement | [A] |
| 2605.06652 | v1, 2026-05-07 | 10.48550/arXiv.2605.06652 | <https://arxiv.org/abs/2605.06652> | Benchmarkless safety scoring validity contract | [A] |
| 2612.06673 | v1, 2026-12-04 | 10.48550/arXiv.2612.06673 | <https://arxiv.org/abs/2612.06673> | Quantization interaction; refusal rates understate change | [A] |
| 2611.40063 | v1, 2026-11-29 | 10.48550/arXiv.2611.40063 | <https://arxiv.org/abs/2611.40063> | Provider vs independent evals; no consistent advantage | [A] |
| 2510.02768 | v1, 2025-10-03 | 10.48550/arXiv.2510.02768 | <https://arxiv.org/abs/2510.02768> | Judge selection influences outcomes; self-identification probes | [A] |
| 2607.01854 | v2, 2026-07-02 | 10.48550/arXiv.2607.01854 | <https://arxiv.org/abs/2607.01854> | Checkpoint audit (two signals, AUROC 0.95) | [A] |
| 2612.02704 | v1, 2026-12-01 | 10.48550/arXiv.2612.02704 | <https://arxiv.org/abs/2612.02704> | Base-projection statistic detects abliteration | [A] |
| 2608.05578 | v1, 2026-08-06 | 10.48550/arXiv.2608.05578 | <https://arxiv.org/abs/2608.05578> | AMS activation scanner; undetectable fourth class | [A] |
| 2505.19056 | v2, 2025-05-25 | 10.48550/arXiv.2505.19056 | <https://arxiv.org/abs/2505.19056> | Extended-refusal fine-tuning defense | [A] |
| 2611.28314 | v1, 2026-11-20 | 10.48550/arXiv.2611.28314 | <https://arxiv.org/abs/2611.28314> | INSEP defense | [A] |
| 2609.16204 | v1, 2026-09-14 | 10.48550/arXiv.2609.16204 | <https://arxiv.org/abs/2609.16204> | Decoy Direction Optimization defense | [A] |
| 2608.18093 | v1, 2026-06-07 | 10.48550/arXiv.2608.18093 | <https://arxiv.org/abs/2608.18093> | Refusal aliases / AMRA defense | [A] |
| 2612.18498 | v1, 2026-12-11 | 10.48550/arXiv.2612.18498 | <https://arxiv.org/abs/2612.18498> | ResGate category firewall | [A] |
| 2609.38645 | v3, 2026-09-29 | 10.48550/arXiv.2609.38645 | <https://arxiv.org/abs/2609.38645> | Probe-guided fine-tuning defense | [A] |
| 2610.29555 | v1, 2026-10-21 | 10.48550/arXiv.2610.29555 | <https://arxiv.org/abs/2610.29555> | WRDO; refusal restoration in reverse | [A] |
| 2610.29342 | v2, 2026-10-21 | 10.48550/arXiv.2610.29342 | <https://arxiv.org/abs/2610.29342> | Uncensored is not unbiased; script vs abliteration | [A] |
| 2607.14285 | v1, 2026-07-15 | 10.48550/arXiv.2607.14285 | <https://arxiv.org/abs/2607.14285> | ToolAlignBench; deployment-instruction overrides | [A] |
| 2607.05842 | v1, 2026-07-07 | 10.48550/arXiv.2607.05842 | <https://arxiv.org/abs/2607.05842> | Same-lineage vulnerability-analysis study | [A] |

The foundational paper (Arditi et al.) was fetched as full HTML into
`abliteration_sources/` (outside this folder) and re-mined on 2026-12-20.
A broader set of ~40 abstracts from the arXiv search snapshot is stored in
`abliteration_abstracts.txt`; only the entries cited in README.md are
listed above.

## Repositories (linked, not vendored)

| Repository | License | Stars (search API, 2026-12-20) | Notes |
|---|---|---|---|
| <https://github.com/andyrdt/refusal_direction> | Apache-2.0 (verified from fetched LICENSE) | ~510 | Official Arditi et al. code; metadata verified via GitHub API |
| <https://github.com/FailSpy/abliterator> | MIT (verified from fetched LICENSE) | ~870 | README fetch returned 403 (rate limit); content beyond metadata unverified |
| <https://github.com/p-e-w/heretic> | AGPL-3.0 (GitHub API license field) | ~48,721 | **Archived** (points to issue #601); README fetched and verified [V] |
| <https://github.com/Oathbreaker-AI/oathburn> | AGPL-3.0 (GitHub API license field) | ~537 | Maintained Heretic fork; metadata only, README not fetched |
| <https://github.com/shashankskagnihotri/safety_pretraining> | unknown | — | Mentioned in the 2510.02768 abstract; not fetched |

Star counts come from the GitHub search API on 2026-12-20; the
unauthenticated 60/hr rate limit was exhausted mid-session, so counts are
approximate. Hugging Face `abliterated`-tag download/like counts cited in
the README are popularity signals [F], not quality evidence.

## Licenses

- **Arditi et al., arXiv:2406.11717**: "arXiv.org perpetual non-exclusive
  license" — verified from the fetched arXiv page [V]. This is arXiv's
  non-exclusive distribution license, **not** a Creative Commons license;
  it permits arXiv to distribute but does not by itself grant broad reuse.
- **All other preprints above**: cited from arXiv-API abstract fetches,
  which do not carry license metadata. Per-paper licenses (arXiv
  non-exclusive vs CC BY vs CC BY-SA) were **not** individually verified;
  confirm on each abs page before reuse. ArXiv open access is not treated
  as a reuse license.
- **Repositories**: each remains under its original license (Apache-2.0,
  MIT, AGPL-3.0 as listed); none is relicensed by this archive.
- **This archive's contribution** (prose and the demo script) is original
  and licensed under the archive's MITNC-1.0 per the rights section below.

## Verification notes / flagged items

- [V] claims rest on the Arditi et al. full text, the Heretic README, and
  fetched LICENSE files; all other papers are abstract-only [A], with
  author-reported numbers not independently re-verified.
- Heretic's "independently benchmarked" claim is vendor-curated, citing
  community HF pages [F], and stands in tension with arXiv:2512.13655's
  finding that single-pass methods preserved capability better.
- Heretic's default ARA modifier cites a "Weidmann 2026" preprint marked
  "available soon" — not yet published as of 2026-12-20.
- `examples/refusal_eval_demo.py` is **original archive code** written for
  this folder (stdlib-only, synthetic data, deterministic). It illustrates
  keyword refusal matching, judge disagreement, aggregation, and
  divergence-cap selection effects; it is not a reimplementation of any
  upstream tool, and its keyword list is illustrative, not Arditi et al.'s
  exact 12-phrase list.
- A paper titled "The Cost of Abliteration" does not appear to exist in
  the 40-result arXiv search of 2026-12-20 (flagged).

## Unresolved issues

- Per-paper arXiv/CC license status for the 2025–2026 preprints (see
  Licenses above).
- FailSpy README content and Oathbreaker-AI/oathburn README content
  unverified (403 / not fetched); safety_pretraining repo unfetched.
- Provider-vs-independent eval disagreement (arXiv:2611.40063) documented
  but not explained.
- Calibration effects partially supported, family-dependent,
  exploratory-grade; no full-text verification available.
- No primary source found for blanket multilingual capability degradation
  caused by abliteration specifically.
- DOIs follow arXiv's standard pattern but were not individually resolved.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.