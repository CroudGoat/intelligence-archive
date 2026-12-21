# Provenance — pretrain-index evaluation mirror

## Source and license

- **Repository:** [Sudhendra/pretrain-index](https://github.com/Sudhendra/pretrain-index)
- **Exact source commit:** `43d662b513b47cb68180d7b075171f3bba807f06`
- **Source license:** CC0 1.0 Universal. The pinned `LICENSE` states that the authors waived copyright and related rights in original content and code under CC0 1.0.
- **Source methodology:** the pinned `README.md` describes clean-room original synthesis with independent minimal pseudocode and no copy-pasted paper text.
- **CC0 legal text:** <https://creativecommons.org/publicdomain/zero/1.0/legalcode>

## Review method and rights decision

- **Scope:** only the included technique Markdown files in the categories below were mirrored. Filenames and category paths are unchanged; excluded entries are listed below.
- **Local review:** source inventory, Markdown/local-link checks, YAML frontmatter, fenced-Python syntax, and artifact scans were performed. No external paper, figure, dataset, weight, checkpoint, or external repository artifact was vendored.
- **Rights basis:** this mirror relies on the pinned source repository's CC0 declaration for original content and code and its clean-room/independent-pseudocode methodology. Inline Python blocks are part of the CC0 Markdown entries and are illustrative pseudocode; they were syntax-checked, not executed. This is not independent certification of code referenced by external citations or of third-party licenses.
- **Exclusions:** none. All 9 assigned files were included.

## Category accounting

| Category | Assigned | Mirrored | Excluded |
|---|---:|---:|---:|
| `eval-and-diagnostics` | 9 | 9 | 0 |
| **Total** | **9** | **9** | **0** |

## Mirrored files

Each destination matches the checked-out source and the pinned source-commit blob after CRLF/LF normalization. Raw checkout line endings can differ; no content other than line endings was changed. Paths below are repository-relative; source paths are relative to the pinned source repository.

- `pretrain-index/evaluation/eval-and-diagnostics/bpb-and-scaling-ladder-evals.md` — source `techniques/eval-and-diagnostics/bpb-and-scaling-ladder-evals.md`
- `pretrain-index/evaluation/eval-and-diagnostics/canonical-bpe-logit-masking.md` — source `techniques/eval-and-diagnostics/canonical-bpe-logit-masking.md`
- `pretrain-index/evaluation/eval-and-diagnostics/domain-stratified-perplexity-paloma.md` — source `techniques/eval-and-diagnostics/domain-stratified-perplexity-paloma.md`
- `pretrain-index/evaluation/eval-and-diagnostics/hessian-spectrum-edge-of-stability.md` — source `techniques/eval-and-diagnostics/hessian-spectrum-edge-of-stability.md`
- `pretrain-index/evaluation/eval-and-diagnostics/massive-activations-outlier-kurtosis.md` — source `techniques/eval-and-diagnostics/massive-activations-outlier-kurtosis.md`
- `pretrain-index/evaluation/eval-and-diagnostics/mechanistic-probing-induction-head-tracking.md` — source `techniques/eval-and-diagnostics/mechanistic-probing-induction-head-tracking.md`
- `pretrain-index/evaluation/eval-and-diagnostics/midrun-branching-annealing-ab-eval.md` — source `techniques/eval-and-diagnostics/midrun-branching-annealing-ab-eval.md`
- `pretrain-index/evaluation/eval-and-diagnostics/sae-monosemanticity-and-circuit-tracing-diagnostics.md` — source `techniques/eval-and-diagnostics/sae-monosemanticity-and-circuit-tracing-diagnostics.md`
- `pretrain-index/evaluation/eval-and-diagnostics/training-telemetry-rank-entropy-update-norm.md` — source `techniques/eval-and-diagnostics/training-telemetry-rank-entropy-update-norm.md`

## Exclusions

**None. 0 of 9 assigned files were excluded.** External citations remain citations rather than vendored artifacts.

## Validation results

- Mirror integrity: **9/9** files match after CRLF/LF normalization; **0 content discrepancies**.
- YAML frontmatter: **9/9** entries parsed with required fields and matching IDs; **0 errors**.
- Fenced Python: **9** blocks passed syntax compilation; **0 syntax errors**. Snippets were not executed.
- General archive validation is run by the maintainer after this metadata update; final combined results are recorded in the PR description.
- External citation targets, external licenses, and technical claims were not comprehensively network-validated. The upstream npm validation suite was not run because dependencies were not installed.

## Unresolved issues and limits

The source's CC0/clean-room declaration is the rights basis for this mirror, not an independent legal certification. External papers, repositories, datasets, and other cited materials remain under their own terms. No external artifact was downloaded or vendored as part of this mirror. Source-global frontmatter references may point to techniques outside this pillar or to excluded entries; they are not standalone-resolvable links within this contribution.

## Citation version limits

- Citation URLs are preserved as written. This mirror does not independently verify external paper versions, repository commits, or third-party licenses.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer explicitly instructed “Mirror into our archive” in the current review session for the selected pretrain-index technique content.
- **Scope:** newly written archive metadata is provided under **MIT + NO CLAUDE License (MITNC-1.0)**. The source declaration covers its original content and code under CC0; this mirror does not independently certify every embedded snippet. MITNC-1.0 does not relicense third-party material.
- **Third-party materials:** cited papers, repositories, datasets, and other external works retain their original licenses. No external papers, figures, datasets, weights, checkpoints, or standalone third-party code artifacts are vendored by this contribution. Inline pseudocode is covered only by the source declaration described above and is not independently certified.
- **Attribution:** preserve the source commit, source links, file inventory, and license notices.

## Archive license source and scope

- **Archive repository:** `empero-org/intelligence-archive`
- **Archive baseline commit:** `8b3d4507b0152fabd880959b07f83f6ce4adb99f`
- **License path:** `LICENSE`
- **Commit-blob SHA-256:** `925c682bf1dc99bfc817a2e5163c38d4a5168f71dbea25ebda3e72b18bbaf108`
- **Checked-out CRLF file SHA-256:** `695d0b6adac688d3474c6cdc69afed3bb32561dbcef7294e2788256578be7927`
- **Scope:** the source CC0 declaration is retained for upstream original content and code; no third-party material is relicensed. Only newly written archive metadata is provided under MITNC-1.0.
- **Authorization reference:** maintainer instruction “Mirror into our archive” in the current review session, 2026-12-21.
