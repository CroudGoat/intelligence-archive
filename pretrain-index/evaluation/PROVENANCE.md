# Provenance

## Source and license

- **Source repository:** Sudhendra/pretrain-index (`https://github.com/Sudhendra/pretrain-index/tree/43d662b513b47cb68180d7b075171f3bba807f06`, treated as read-only).
- **Exact source commit:** `43d662b513b47cb68180d7b075171f3bba807f06` (verified with `git rev-parse HEAD`).
- **Source license:** [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/); full legal code: <https://creativecommons.org/publicdomain/zero/1.0/legalcode>.
- **License basis:** the source `LICENSE` dedicates original repository content and code to CC0 1.0, and the source `README.md` describes the technique corpus as clean-room original synthesis with independent minimal pseudocode and no copy-pasted paper text.
- **Mirror destination:** `pretrain-index/evaluation/eval-and-diagnostics/` beneath this mirror root.
- **Archive notice:** `NOTICE.md` contains the source CC0 notice and the complete MITNC-1.0 notice/flow-down copied from `empero-org/intelligence-archive at commit 8b3d4507b0152fabd880959b07f83f6ce4adb99f (LICENSE, SHA-256 925c682bf1dc99bfc817a2e5163c38d4a5168f71dbea25ebda3e72b18bbaf108)`.

## Review method

Every one of the 9 assigned `techniques/eval-and-diagnostics/*.md` files was reviewed, including its YAML frontmatter, prose, citations, and code fences. Automated scans also checked for Markdown/HTML images, local and asset links, embedded data, license/copyright markers, and third-party-code attribution. Files that mention external repositories or implementations were checked at the code-block level: the included pseudocode is presented as clean-room/minimal sketches, while external papers and implementations are cited rather than copied. No separate figures, datasets, weights, checkpoints, papers, or code artifacts were present in the assigned source directory, and no non-Markdown artifacts were copied.

Mentions of checkpoints, weights, datasets, or external papers in the prose are technical references only; no such external artifacts are included in this contribution.

## Mirrored files

### `eval-and-diagnostics` (9)

- `pretrain-index/evaluation/eval-and-diagnostics/bpb-and-scaling-ladder-evals.md`
- `pretrain-index/evaluation/eval-and-diagnostics/canonical-bpe-logit-masking.md`
- `pretrain-index/evaluation/eval-and-diagnostics/domain-stratified-perplexity-paloma.md`
- `pretrain-index/evaluation/eval-and-diagnostics/hessian-spectrum-edge-of-stability.md`
- `pretrain-index/evaluation/eval-and-diagnostics/massive-activations-outlier-kurtosis.md`
- `pretrain-index/evaluation/eval-and-diagnostics/mechanistic-probing-induction-head-tracking.md`
- `pretrain-index/evaluation/eval-and-diagnostics/midrun-branching-annealing-ab-eval.md`
- `pretrain-index/evaluation/eval-and-diagnostics/sae-monosemanticity-and-circuit-tracing-diagnostics.md`
- `pretrain-index/evaluation/eval-and-diagnostics/training-telemetry-rank-entropy-update-norm.md`

## Exclusions

**None (0 of 9 source files excluded).** All 9 reviewed files were accepted as safe original CC0 based on local review and the repository's CC0 declaration; external code originality and license review remains outside this contribution's scope Markdown and were mirrored. No external paper, figure, dataset, weight, checkpoint, or third-party code artifact was copied. There are therefore no file-specific exclusion reasons to record.

## Validation results

- Source commit and clean source worktree verified; the source worktree remained clean during final validation with optional Git locks disabled.
- **9/9** mirrored files are raw-identical to checked-out files and commit-identical after CRLF/LF normalization their source files by direct byte and SHA-256 comparison.
- **9/9** YAML frontmatter blocks parsed successfully with the already-installed PyYAML 6.0.4; required core fields, unique IDs, filename/ID agreement, and category agreement passed.
- **9/9** files retained an explicit clean-room marker in their heading or pseudocode documentation; all code fences were balanced.
- Local-link validation found **2 valid local links in the archive documents** and **0 broken local links**.
- Asset scan found **0 embedded images/figures and 0 local asset links**; the mirror category contains exactly the 9 listed Markdown files and no extra technique artifacts.
- The CC0 source notice and complete archive MITNC-1.0 license/flow-down were found in `NOTICE.md` (whitespace-normalized comparison).
- No dependencies were installed and no artifacts or external sources were downloaded.
- **Unresolved issues:** local mirror, YAML, and link checks passed; external citation targets and technical claims were not network-validated. External citation targets and technical claims were not network-validated, as required by the no-download constraint.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized by the maintainer for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes newly written explanatory prose and mirrored CC0 technique entries with attribution. No standalone upstream source files, datasets, weights, checkpoints, figures, or model artifacts are vendored. CC0 Markdown may contain code/pseudocode snippets; external code originality and license review remains outside this contribution's scope.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.

## Mirror scope notes

- **Line-ending note:** mirrored files are raw-identical to checked-out files and commit-identical after CRLF/LF normalization.
- **Graph reference scope:** technique frontmatter may reference techniques outside the mirrored pillar. Those targets are source-global references to the full pretrain-index corpus at the pinned commit, not standalone-resolvable mirrors within this pillar.

## Archive license source and scope

- **Archive repository:** empero-org/intelligence-archive
- **Archive baseline commit:** `8b3d4507b0152fabd880959b07f83f6ce4adb99f`
- **License path:** `LICENSE`
- **License SHA-256:** `925c682bf1dc99bfc817a2e5163c38d4a5168f71dbea25ebda3e72b18bbaf108`
- **Scope:** upstream mirrored technique entries remain CC0. Only newly written archive metadata is provided under MITNC-1.0; empero-org/intelligence-archive at commit 8b3d4507b0152fabd880959b07f83f6ce4adb99f (LICENSE, SHA-256 925c682bf1dc99bfc817a2e5163c38d4a5168f71dbea25ebda3e72b18bbaf108) does not relicense the CC0 payload or third-party materials.
- **Authorization reference:** maintainer instruction to mirror selected pretrain-index content into empero-org/intelligence-archive, 2026-12-21.

## Final mirror validation

- `python validate_mirror.py .`: `MIRRORED_TECHNIQUE_FILES 9; ERRORS 0`.
- `python validate_deep_research.py .`: `BROKEN_LOCAL_LINKS 0`, `LOCAL_OR_DRAFT_HYGIENE 0`, `MISSING_RIGHTS 0`, `MODEL_OR_BINARY_ARTIFACTS 0`.
- `CSV_MISSING` is an archive-wide finding and is separate from mirror validation.

## External verification limits

- External papers, repositories, datasets, and source bodies were not downloaded. Copied-paper-text absence, third-party code originality, external licenses, technical claims, and source locators cannot be independently certified. Local scans found no obvious copied-from markers, abstract headings, blockquotes, license headers, or artifact loaders, but this is not plagiarism verification. Maintainer authorization and historical clean-state claims remain externally unverified; current source HEAD and cleanliness were verified.
