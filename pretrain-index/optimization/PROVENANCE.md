# Provenance

## Source and license

- **Source repository:** Sudhendra/pretrain-index (`https://github.com/Sudhendra/pretrain-index/tree/43d662b513b47cb68180d7b075171f3bba807f06`, read-only during this task).
- **Exact source commit:** `43d662b513b47cb68180d7b075171f3bba807f06` (verified with `git rev-parse HEAD`).
- **Source license:** [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/); full legal code: <https://creativecommons.org/publicdomain/zero/1.0/legalcode>.
- **License basis:** the source `LICENSE` dedicates original repository content and code to CC0 1.0, and the source `README.md` describes the technique corpus as clean-room original synthesis with independent minimal pseudocode and no copy-pasted paper text.
- **Mirror destination:** `pretrain-index/optimization/<category>/` beneath this mirror root.

## Review method

Every one of the 55 assigned `techniques/<category>/*.md` files was reviewed, including its YAML frontmatter, prose, citations, and code fences. Automated scans also checked for Markdown/HTML images, local and asset links, embedded data, license/copyright markers, and third-party-code attribution. Files that mention external repositories or implementations were checked at the code-block level: the included pseudocode is presented as clean-room/minimal sketches, while external papers and implementations are cited rather than copied. No separate figures, datasets, weights, checkpoints, papers, or code artifacts were present in the assigned source directories, and no non-Markdown artifacts were copied.

## Mirrored files

### `objectives-losses` (15)

- `pretrain-index/optimization/objectives-losses/bidirectional-mlm-pretraining.md`
- `pretrain-index/optimization/objectives-losses/eslm-entropy-risk-token-selection.md`
- `pretrain-index/optimization/objectives-losses/goldfish-loss-memorization-mitigation.md`
- `pretrain-index/optimization/objectives-losses/llm-jepa-and-concept-lm-objectives.md`
- `pretrain-index/optimization/objectives-losses/masked-diffusion-lm-pretraining.md`
- `pretrain-index/optimization/objectives-losses/multi-token-prediction.md`
- `pretrain-index/optimization/objectives-losses/prefix-lm-and-unilm-masking.md`
- `pretrain-index/optimization/objectives-losses/prefix-token-prediction-aux-loss.md`
- `pretrain-index/optimization/objectives-losses/rho1-selective-token-loss.md`
- `pretrain-index/optimization/objectives-losses/rlp-and-quiet-star-reasoning-pretraining.md`
- `pretrain-index/optimization/objectives-losses/soft-mtp-kl-gradient-recovery.md`
- `pretrain-index/optimization/objectives-losses/span-corruption-and-ul2-denoising.md`
- `pretrain-index/optimization/objectives-losses/token-sum-gradient-accumulation-fix.md`
- `pretrain-index/optimization/objectives-losses/token-superposition-training.md`
- `pretrain-index/optimization/objectives-losses/z-loss.md`

### `optimizers` (24)

- `pretrain-index/optimization/optimizers/adafactor-factored-moments.md`
- `pretrain-index/optimization/optimizers/adamw-decoupled.md`
- `pretrain-index/optimization/optimizers/ademamix-dual-ema-momentum.md`
- `pretrain-index/optimization/optimizers/anvil-twin-rail-optimizer.md`
- `pretrain-index/optimization/optimizers/cautious-optimizers-sign-masking.md`
- `pretrain-index/optimization/optimizers/cautious-weight-decay.md`
- `pretrain-index/optimization/optimizers/dion-and-dion2-distributed-orthonormalized.md`
- `pretrain-index/optimization/optimizers/dion3-nordion2-full-stack-orthogonal.md`
- `pretrain-index/optimization/optimizers/galore-and-apollo-low-rank-optimizers.md`
- `pretrain-index/optimization/optimizers/lars-and-lamb-layerwise-adaptive.md`
- `pretrain-index/optimization/optimizers/lion-sign-momentum.md`
- `pretrain-index/optimization/optimizers/meqmuon-matrix-equilibrating-muon.md`
- `pretrain-index/optimization/optimizers/muon-optimizer.md`
- `pretrain-index/optimization/optimizers/muon-rms-matching-and-split-qkv.md`
- `pretrain-index/optimization/optimizers/per-head-muon-orthogonalization.md`
- `pretrain-index/optimization/optimizers/polar-express-and-normuon.md`
- `pretrain-index/optimization/optimizers/psgd-kron-lie-group-preconditioner.md`
- `pretrain-index/optimization/optimizers/qk-clip-muonclip.md`
- `pretrain-index/optimization/optimizers/schedule-free-optimization.md`
- `pretrain-index/optimization/optimizers/scion-norm-constrained-lmo.md`
- `pretrain-index/optimization/optimizers/sgd-momentum-and-nesterov.md`
- `pretrain-index/optimization/optimizers/shampoo-and-soap-preconditioning.md`
- `pretrain-index/optimization/optimizers/sophia-second-order-hessian.md`
- `pretrain-index/optimization/optimizers/soren-sigmoid-spectral-reshaping.md`

### `schedules-batching` (8)

- `pretrain-index/optimization/schedules-batching/checkpoint-averaging-wsm.md`
- `pretrain-index/optimization/schedules-batching/cosine-lr-schedule.md`
- `pretrain-index/optimization/schedules-batching/critical-batch-size-and-batch-warmup.md`
- `pretrain-index/optimization/schedules-batching/linear-decay-to-zero-and-rsqrt-schedules.md`
- `pretrain-index/optimization/schedules-batching/multi-power-law-lr-schedule.md`
- `pretrain-index/optimization/schedules-batching/power-function-and-post-hoc-ema.md`
- `pretrain-index/optimization/schedules-batching/weight-decay-ema-timescale-scaling.md`
- `pretrain-index/optimization/schedules-batching/wsd-schedule.md`

### `training-stability` (8)

- `pretrain-index/optimization/training-stability/adam-beta2-095-eps-tuning.md`
- `pretrain-index/optimization/training-stability/adaptive-grad-clipping-zclip.md`
- `pretrain-index/optimization/training-stability/batch-skipping-and-checkpoint-rollback.md`
- `pretrain-index/optimization/training-stability/dropout-vs-single-epoch-pretraining.md`
- `pretrain-index/optimization/training-stability/embedding-gradient-shrinking.md`
- `pretrain-index/optimization/training-stability/fp32-precision-islands-and-wd-masks.md`
- `pretrain-index/optimization/training-stability/small-scale-instability-proxies-and-spike-forensics.md`
- `pretrain-index/optimization/training-stability/unitwise-adaptive-grad-clipping-agc.md`

## Exclusions

**None (0 of 55 source files excluded).** All 55 reviewed files were accepted as safe original CC0 based on local review and the repository's CC0 declaration; external code originality and license review remains outside this contribution's scope Markdown and were mirrored. No external paper, figure, dataset, weight, checkpoint, or third-party code artifact was copied.

## Validation results

- Source commit and initially clean source worktree verified; source worktree rechecked clean after copying.
- **55/55** mirrored files are raw-identical to checked-out source files and commit-identical after CRLF/LF normalization by SHA-256 comparison.
- **55/55** YAML frontmatter blocks parsed successfully with the already-installed PyYAML 6.0.4; required core fields, unique IDs, filename/ID agreement, and category agreement passed.
- **55/55** files retained an explicit clean-room marker in their heading or pseudocode documentation.
- Local-link validation found **0 relative links in the 55 technique files** and **2 valid local links in the archive documents**.
- Asset scan found **0 embedded images/figures and 0 local asset links**; the mirror contains exactly the 55 listed Markdown files and no extra technique artifacts.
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

- `python validate_mirror.py .`: `MIRRORED_TECHNIQUE_FILES 55; ERRORS 0`.
- `python validate_deep_research.py .`: `BROKEN_LOCAL_LINKS 0`, `LOCAL_OR_DRAFT_HYGIENE 0`, `MISSING_RIGHTS 0`, `MODEL_OR_BINARY_ARTIFACTS 0`.
- `CSV_MISSING` is an archive-wide finding and is separate from mirror validation.

## External verification limits

- External papers, repositories, datasets, and source bodies were not downloaded. Copied-paper-text absence, third-party code originality, external licenses, technical claims, and source locators cannot be independently certified. Local scans found no obvious copied-from markers, abstract headings, blockquotes, license headers, or artifact loaders, but this is not plagiarism verification. Maintainer authorization and historical clean-state claims remain externally unverified; current source HEAD and cleanliness were verified.
