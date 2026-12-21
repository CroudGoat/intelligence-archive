# Provenance — precision / low-precision-training

## Source and license

- **Source repository:** `Sudhendra/pretrain-index`
- **Exact source commit:** `43d662b513b47cb68180d7b075171f3bba807f06`
- **Source scope:** every `techniques/low-precision-training/*.md` file at that commit (17 files).
- **Source license:** **CC0 1.0 Universal**. The source `LICENSE` states that the authors waive copyright and related rights in original content and code to the extent possible under law. Full legal text: [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/legalcode).
- **Maintainer authorization:** The source authors' CC0 dedication is the reuse authorization relied on for the original Markdown and inline clean-room pseudocode; no separate maintainer grant or third-party artifact is asserted.

## Inspection and exclusions

All 17 source files were read in full. Each was checked for third-party code, figures, datasets, weights, checkpoints, copied paper text, and unclear licenses. The source README describes the corpus as clean-room original synthesis with independent minimal pseudocode, and the per-file inspection found inline clean-room pseudocode rather than vendored third-party code. External paper, repository, and documentation URLs are citations only; their targets were not downloaded or copied.

**Exclusions: none (0 of 17).** No file contained an embedded external paper, figure, dataset, binary weight/checkpoint, copied paper passage, or unclear non-permissive code artifact requiring exclusion. Descriptive references to weights, checkpoints, or datasets in the prose were not treated as artifacts and no such artifacts were included.

## Mirrored file list (17)

Each link below is the preserved-filename copy under `pretrain-index/precision/low-precision-training/`; the corresponding source is `techniques/low-precision-training/` at the exact commit above.

| Mirrored file | Source file |
|---|---|
| [bf16-cross-entropy-training-cast.md](low-precision-training/bf16-cross-entropy-training-cast.md) | `techniques/low-precision-training/bf16-cross-entropy-training-cast.md` |
| [bf16-master-weights-stochastic-rounding.md](low-precision-training/bf16-master-weights-stochastic-rounding.md) | `techniques/low-precision-training/bf16-master-weights-stochastic-rounding.md` |
| [bitnet-158-qat-from-scratch.md](low-precision-training/bitnet-158-qat-from-scratch.md) | `techniques/low-precision-training/bitnet-158-qat-from-scratch.md` |
| [coat-fp8-optimizer-activation-compression.md](low-precision-training/coat-fp8-optimizer-activation-compression.md) | `techniques/low-precision-training/coat-fp8-optimizer-activation-compression.md` |
| [format-aware-fusion-fp4.md](low-precision-training/format-aware-fusion-fp4.md) | `techniques/low-precision-training/format-aware-fusion-fp4.md` |
| [fp8-blockwise-training.md](low-precision-training/fp8-blockwise-training.md) | `techniques/low-precision-training/fp8-blockwise-training.md` |
| [fp8-delayed-vs-current-scaling-recipes.md](low-precision-training/fp8-delayed-vs-current-scaling-recipes.md) | `techniques/low-precision-training/fp8-delayed-vs-current-scaling-recipes.md` |
| [full-stack-fp4-lora-svd.md](low-precision-training/full-stack-fp4-lora-svd.md) | `techniques/low-precision-training/full-stack-fp4-lora-svd.md` |
| [int8-switchback-jetfire-training.md](low-precision-training/int8-switchback-jetfire-training.md) | `techniques/low-precision-training/int8-switchback-jetfire-training.md` |
| [kahan-summation-bf16-training.md](low-precision-training/kahan-summation-bf16-training.md) | `techniques/low-precision-training/kahan-summation-bf16-training.md` |
| [late-stage-qat-paretoq-cooldown.md](low-precision-training/late-stage-qat-paretoq-cooldown.md) | `techniques/low-precision-training/late-stage-qat-paretoq-cooldown.md` |
| [mxfp8-microscaling-pretraining.md](low-precision-training/mxfp8-microscaling-pretraining.md) | `techniques/low-precision-training/mxfp8-microscaling-pretraining.md` |
| [nvfp4-fp4-pretraining.md](low-precision-training/nvfp4-fp4-pretraining.md) | `techniques/low-precision-training/nvfp4-fp4-pretraining.md` |
| [quest-and-quartet-unbiased-low-bit-training.md](low-precision-training/quest-and-quartet-unbiased-low-bit-training.md) | `techniques/low-precision-training/quest-and-quartet-unbiased-low-bit-training.md` |
| [smooth-swiglu-fp8-outlier-mitigation.md](low-precision-training/smooth-swiglu-fp8-outlier-mitigation.md) | `techniques/low-precision-training/smooth-swiglu-fp8-outlier-mitigation.md` |
| [ufp4-uniform-fp4-shrinkage-bias.md](low-precision-training/ufp4-uniform-fp4-shrinkage-bias.md) | `techniques/low-precision-training/ufp4-uniform-fp4-shrinkage-bias.md` |
| [unit-scaling-low-precision.md](low-precision-training/unit-scaling-low-precision.md) | `techniques/low-precision-training/unit-scaling-low-precision.md` |

## Validation results

- **File-for-file mirror validation:** 17 mirrored technique files; raw-identical copies of checked-out files, with commit identity after CRLF/LF normalization, of the clean source working-tree files. After normalizing the source clone's CRLF working-tree line endings to LF, all 17 also match the blobs at the exact source commit.
- **YAML/frontmatter:** PyYAML parsed all 17 frontmatter blocks successfully. Required fields, filename/ID agreement, category, taxonomy enums, observation source URL/locator fields, source URLs, and balanced code fences were checked: **17/17 passed**.
- **Local links:** 20 local Markdown links checked; all resolved and **0 broken local links**. External URLs were not fetched, as required.
- **Artifact scan:** **0** prohibited artifact files found in the draft. A supplemental scan of all 17 source files found **0 embedded-asset markers**, **0 external artifact URLs**, and **0 copy/adaptation markers**; descriptive weight/checkpoint prose was reviewed manually.
- **NOTICE check:** the MITNC-1.0 text in `NOTICE.md` matches empero-org/intelligence-archive at commit 8b3d4507b0152fabd880959b07f83f6ce4adb99f (LICENSE, SHA-256 925c682bf1dc99bfc817a2e5163c38d4a5168f71dbea25ebda3e72b18bbaf108) after newline/trailing-whitespace normalization, and the CC0 notice/link are present.
- **Combined local validation:** **0 errors** from the mirror/file, frontmatter, link, and artifact checks.
- **Source cleanliness:** the source clone remained at the requested commit with no changes in the assigned category; no source, archive, git-state, or PR modifications were made.

## Unresolved validation limits

The upstream npm test suite and live external citation/source verification were not run: the task prohibited dependency installation, artifact downloads, and writes outside this contribution. Technical correctness of the cited experiments and the content at external URLs was therefore not independently revalidated; this contribution validates local copies, frontmatter, links, licenses, and artifact scope only.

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

- `python validate_mirror.py .`: `MIRRORED_TECHNIQUE_FILES 17; ERRORS 0`.
- `python validate_deep_research.py .`: `BROKEN_LOCAL_LINKS 0`, `LOCAL_OR_DRAFT_HYGIENE 0`, `MISSING_RIGHTS 0`, `MODEL_OR_BINARY_ARTIFACTS 0`.
- `CSV_MISSING` is an archive-wide finding and is separate from mirror validation.

## External verification limits

- External papers, repositories, datasets, and source bodies were not downloaded. Copied-paper-text absence, third-party code originality, external licenses, technical claims, and source locators cannot be independently certified. Local scans found no obvious copied-from markers, abstract headings, blockquotes, license headers, or artifact loaders, but this is not plagiarism verification. Maintainer authorization and historical clean-state claims remain externally unverified; current source HEAD and cleanliness were verified.
