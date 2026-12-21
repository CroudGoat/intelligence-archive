# Provenance — scaling pillar mirror

## Source, commit, and scope

- Repository: **Sudhendra/pretrain-index**.
- Read-only source clone: `https://github.com/Sudhendra/pretrain-index/tree/43d662b513b47cb68180d7b075171f3bba807f06`.
- Exact source commit: **`43d662b513b47cb68180d7b075171f3bba807f06`**.
- The source `HEAD` matched this commit, and the reviewed paths had no working-tree diff at that commit.
- Assigned categories only: `techniques/scaling-laws/*.md` and `techniques/model-growth-transfer/*.md`.
- Destination root: `pretrain-index/scaling/`.
- Review result: **26 files reviewed, 26 mirrored, 0 excluded** (13 per category).

## CC0 license basis

The source repository's `LICENSE` at the pinned commit states:

> To the extent possible under law, the authors of pretrain-index have waived
> all copyright and related or neighboring rights to original content and code
> in this repository under the CC0 1.0 Universal Public Domain Dedication.

The full [CC0 1.0 Universal legal text](https://creativecommons.org/publicdomain/zero/1.0/legalcode) is the license reference. The source `README.md` also states that original prose, schemas, and code are CC0 and that cited papers, repositories, and external material remain under their respective licenses.

Each mirrored file is an original clean-room Markdown entry with independent pseudocode. External papers and repositories are cited in YAML metadata; they are not vendored, copied, or relicensed. The archive-specific README, provenance, notice, and license files are separate from the CC0 mirrored entries; see [NOTICE.md](NOTICE.md) and [LICENSE](LICENSE).

## Safety and license review

Every assigned Markdown file was inspected. The review covered third-party code, figures, datasets, weights, checkpoints, copied paper text, and per-file license notices.

| Check | Result |
|---|---|
| Third-party code | Code fences were reviewed as original clean-room pseudocode. No external source-code file or non-permissive code was copied. Repository links in `broken-neural-scaling-laws.md` and `hypercloning-width-expansion.md` are citations only; no repository code is included. |
| Figures | No Markdown image references, HTML image references, or image files were found in the assigned files. No figures were copied. |
| Datasets | Dataset names and citation URLs may appear in prose/frontmatter, but no dataset artifact is included. |
| Weights and checkpoints | These are discussed only as technical concepts. No weight, checkpoint, configuration, or binary model artifact is included. |
| Copied paper text | The entries contain original synthesis, titles, citations, and short technical terms; no external paper file or substantial verbatim paper passage was found. |
| Licenses | The repository-level CC0 dedication covers the original entries. No per-file contrary license notice was found. Third-party cited works remain under their own licenses and are not relicensed. |

The Apache-2.0 note in `cascade-distillation-multi-hop-pruning.md` concerns an external model release named in an observation; no such model release is mirrored. The category directories contain only the 26 reviewed Markdown files.

## Mirrored file list

Each destination below corresponds raw-identical to checked-out files and commit-identical after CRLF/LF normalization to `techniques/<category>/<filename>` in source commit `43d662b513b47cb68180d7b075171f3bba807f06`.

### `scaling-laws` (13)

- `pretrain-index/scaling/scaling-laws/broken-neural-scaling-laws.md`
- `pretrain-index/scaling/scaling-laws/chinchilla-isoflop-scaling.md`
- `pretrain-index/scaling/scaling-laws/data-constrained-epoch-scaling.md`
- `pretrain-index/scaling/scaling-laws/data-mixing-scaling-laws.md`
- `pretrain-index/scaling/scaling-laws/hyperparameter-scaling-laws-step-law.md`
- `pretrain-index/scaling/scaling-laws/moe-granularity-scaling-laws.md`
- `pretrain-index/scaling/scaling-laws/observational-and-downstream-scaling-laws.md`
- `pretrain-index/scaling/scaling-laws/overtraining-inference-optimal-scaling.md`
- `pretrain-index/scaling/scaling-laws/plasticity-loss-in-extended-pretraining.md`
- `pretrain-index/scaling/scaling-laws/precision-aware-scaling-laws.md`
- `pretrain-index/scaling/scaling-laws/rope-and-long-context-scaling-laws.md`
- `pretrain-index/scaling/scaling-laws/synthetic-rewriting-and-token-effectiveness-scaling.md`
- `pretrain-index/scaling/scaling-laws/test-time-and-speculative-scaling-laws.md`

### `model-growth-transfer` (13)

- `pretrain-index/scaling/model-growth-transfer/branch-train-merge-and-mix.md`
- `pretrain-index/scaling/model-growth-transfer/cascade-distillation-multi-hop-pruning.md`
- `pretrain-index/scaling/model-growth-transfer/dense-to-moe-upcycling.md`
- `pretrain-index/scaling/model-growth-transfer/drop-upcycling-moe.md`
- `pretrain-index/scaling/model-growth-transfer/hypercloning-width-expansion.md`
- `pretrain-index/scaling/model-growth-transfer/ligo-linear-growth-operator.md`
- `pretrain-index/scaling/model-growth-transfer/minitron-structured-pruning-distillation.md`
- `pretrain-index/scaling/model-growth-transfer/nested-elastic-supernet-pretraining.md`
- `pretrain-index/scaling/model-growth-transfer/pretraining-checkpoint-merging-and-lmc.md`
- `pretrain-index/scaling/model-growth-transfer/pretraining-logit-distillation.md`
- `pretrain-index/scaling/model-growth-transfer/progressive-depth-width-growth.md`
- `pretrain-index/scaling/model-growth-transfer/puzzle-minipuzzle-blockwise-nas.md`
- `pretrain-index/scaling/model-growth-transfer/solar-depth-up-scaling.md`

## Exclusions

**None.** Zero of the 26 assigned files were excluded. Every reviewed file passed the originality, CC0, and artifact-safety checks described above. No unsafe file required exclusion, and no external paper, figure, dataset, weight, checkpoint, or non-permissive code was copied. Files outside the two assigned categories were out of scope rather than safety exclusions.

## Validation results

- **Commit and source integrity:** source `HEAD` is `43d662b513b47cb68180d7b075171f3bba807f06`; `git status --porcelain=v1` was empty after the mirror operation, and the reviewed paths matched the pinned commit.
- **Byte identity:** all 26 destination files were compared with `git show 43d662b513b47cb68180d7b075171f3bba807f06:<source-path>`; all matched after CRLF/LF normalization.
- **YAML/frontmatter:** PyYAML 6.0.4 parsed all 26 frontmatter blocks. All eight required fields (`id`, `name`, `category`, `modalities`, `era`, `summary`, `optimizes`, `evidence_tier`) are present; every `id` matches its filename and every `category` matches its directory.
- **Observation metadata:** all 50 observations have non-empty `source_url` and `locator` fields and HTTP(S) source URLs.
- **Artifact scan:** searches for image, paper, dataset, and model-artifact file references returned no matches in the assigned Markdown files; the category directories contain only Markdown files.
- **Local links:** all relative Markdown links in this contribution, including the category directories and notice/license links, were checked and resolve locally. External URLs were not fetched.
- **Scope:** no dependencies were installed, no artifacts were downloaded, and no source-clone, archive-checkout, git-state, PR, or other-directory files were modified.

## Unresolved issues and limits

- External citation URLs and the licenses of cited third-party works were not fetched or audited, as required by the no-download constraint. They remain separate upstream materials; any future reuse of those materials needs its own license review.
- Scientific claims and pseudocode were not executed or independently reproduced; this mirror performs static provenance and safety review only.
- No known local mirror integrity issue remains; external citation and third-party license review remains outside this contribution's scope.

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

- `python validate_mirror.py .`: `MIRRORED_TECHNIQUE_FILES 26; ERRORS 0`.
- `python validate_deep_research.py .`: `BROKEN_LOCAL_LINKS 0`, `LOCAL_OR_DRAFT_HYGIENE 0`, `MISSING_RIGHTS 0`, `MODEL_OR_BINARY_ARTIFACTS 0`.
- `CSV_MISSING` is an archive-wide finding and is separate from mirror validation.

## External verification limits

- External papers, repositories, datasets, and source bodies were not downloaded. Copied-paper-text absence, third-party code originality, external licenses, technical claims, and source locators cannot be independently certified. Local scans found no obvious copied-from markers, abstract headings, blockquotes, license headers, or artifact loaders, but this is not plagiarism verification. Maintainer authorization and historical clean-state claims remain externally unverified; current source HEAD and cleanliness were verified.
