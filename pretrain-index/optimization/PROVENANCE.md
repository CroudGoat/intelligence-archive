# Provenance — pretrain-index optimization mirror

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
- **Exclusions:** 14 assigned files were excluded for the confirmed reasons listed below; the remaining 41 files were included.

## Category accounting

| Category | Assigned | Mirrored | Excluded |
|---|---:|---:|---:|
| `objectives-losses` | 15 | 8 | 7 |
| `optimizers` | 24 | 18 | 6 |
| `schedules-batching` | 8 | 7 | 1 |
| `training-stability` | 8 | 8 | 0 |
| **Total** | **55** | **41** | **14** |

## Mirrored files

Each destination matches the checked-out source and the pinned source-commit blob after CRLF/LF normalization. Raw checkout line endings can differ; no content other than line endings was changed. Paths below are repository-relative; source paths are relative to the pinned source repository.

- `pretrain-index/optimization/objectives-losses/eslm-entropy-risk-token-selection.md` — source `techniques/objectives-losses/eslm-entropy-risk-token-selection.md`
- `pretrain-index/optimization/objectives-losses/goldfish-loss-memorization-mitigation.md` — source `techniques/objectives-losses/goldfish-loss-memorization-mitigation.md`
- `pretrain-index/optimization/objectives-losses/llm-jepa-and-concept-lm-objectives.md` — source `techniques/objectives-losses/llm-jepa-and-concept-lm-objectives.md`
- `pretrain-index/optimization/objectives-losses/multi-token-prediction.md` — source `techniques/objectives-losses/multi-token-prediction.md`
- `pretrain-index/optimization/objectives-losses/prefix-lm-and-unilm-masking.md` — source `techniques/objectives-losses/prefix-lm-and-unilm-masking.md`
- `pretrain-index/optimization/objectives-losses/rlp-and-quiet-star-reasoning-pretraining.md` — source `techniques/objectives-losses/rlp-and-quiet-star-reasoning-pretraining.md`
- `pretrain-index/optimization/objectives-losses/token-sum-gradient-accumulation-fix.md` — source `techniques/objectives-losses/token-sum-gradient-accumulation-fix.md`
- `pretrain-index/optimization/objectives-losses/z-loss.md` — source `techniques/objectives-losses/z-loss.md`
- `pretrain-index/optimization/optimizers/adafactor-factored-moments.md` — source `techniques/optimizers/adafactor-factored-moments.md`
- `pretrain-index/optimization/optimizers/adamw-decoupled.md` — source `techniques/optimizers/adamw-decoupled.md`
- `pretrain-index/optimization/optimizers/ademamix-dual-ema-momentum.md` — source `techniques/optimizers/ademamix-dual-ema-momentum.md`
- `pretrain-index/optimization/optimizers/anvil-twin-rail-optimizer.md` — source `techniques/optimizers/anvil-twin-rail-optimizer.md`
- `pretrain-index/optimization/optimizers/cautious-optimizers-sign-masking.md` — source `techniques/optimizers/cautious-optimizers-sign-masking.md`
- `pretrain-index/optimization/optimizers/cautious-weight-decay.md` — source `techniques/optimizers/cautious-weight-decay.md`
- `pretrain-index/optimization/optimizers/dion-and-dion2-distributed-orthonormalized.md` — source `techniques/optimizers/dion-and-dion2-distributed-orthonormalized.md`
- `pretrain-index/optimization/optimizers/dion3-nordion2-full-stack-orthogonal.md` — source `techniques/optimizers/dion3-nordion2-full-stack-orthogonal.md`
- `pretrain-index/optimization/optimizers/galore-and-apollo-low-rank-optimizers.md` — source `techniques/optimizers/galore-and-apollo-low-rank-optimizers.md`
- `pretrain-index/optimization/optimizers/lion-sign-momentum.md` — source `techniques/optimizers/lion-sign-momentum.md`
- `pretrain-index/optimization/optimizers/muon-rms-matching-and-split-qkv.md` — source `techniques/optimizers/muon-rms-matching-and-split-qkv.md`
- `pretrain-index/optimization/optimizers/per-head-muon-orthogonalization.md` — source `techniques/optimizers/per-head-muon-orthogonalization.md`
- `pretrain-index/optimization/optimizers/polar-express-and-normuon.md` — source `techniques/optimizers/polar-express-and-normuon.md`
- `pretrain-index/optimization/optimizers/psgd-kron-lie-group-preconditioner.md` — source `techniques/optimizers/psgd-kron-lie-group-preconditioner.md`
- `pretrain-index/optimization/optimizers/schedule-free-optimization.md` — source `techniques/optimizers/schedule-free-optimization.md`
- `pretrain-index/optimization/optimizers/sgd-momentum-and-nesterov.md` — source `techniques/optimizers/sgd-momentum-and-nesterov.md`
- `pretrain-index/optimization/optimizers/shampoo-and-soap-preconditioning.md` — source `techniques/optimizers/shampoo-and-soap-preconditioning.md`
- `pretrain-index/optimization/optimizers/sophia-second-order-hessian.md` — source `techniques/optimizers/sophia-second-order-hessian.md`
- `pretrain-index/optimization/schedules-batching/checkpoint-averaging-wsm.md` — source `techniques/schedules-batching/checkpoint-averaging-wsm.md`
- `pretrain-index/optimization/schedules-batching/cosine-lr-schedule.md` — source `techniques/schedules-batching/cosine-lr-schedule.md`
- `pretrain-index/optimization/schedules-batching/critical-batch-size-and-batch-warmup.md` — source `techniques/schedules-batching/critical-batch-size-and-batch-warmup.md`
- `pretrain-index/optimization/schedules-batching/linear-decay-to-zero-and-rsqrt-schedules.md` — source `techniques/schedules-batching/linear-decay-to-zero-and-rsqrt-schedules.md`
- `pretrain-index/optimization/schedules-batching/multi-power-law-lr-schedule.md` — source `techniques/schedules-batching/multi-power-law-lr-schedule.md`
- `pretrain-index/optimization/schedules-batching/power-function-and-post-hoc-ema.md` — source `techniques/schedules-batching/power-function-and-post-hoc-ema.md`
- `pretrain-index/optimization/schedules-batching/weight-decay-ema-timescale-scaling.md` — source `techniques/schedules-batching/weight-decay-ema-timescale-scaling.md`
- `pretrain-index/optimization/training-stability/adam-beta2-095-eps-tuning.md` — source `techniques/training-stability/adam-beta2-095-eps-tuning.md`
- `pretrain-index/optimization/training-stability/adaptive-grad-clipping-zclip.md` — source `techniques/training-stability/adaptive-grad-clipping-zclip.md`
- `pretrain-index/optimization/training-stability/batch-skipping-and-checkpoint-rollback.md` — source `techniques/training-stability/batch-skipping-and-checkpoint-rollback.md`
- `pretrain-index/optimization/training-stability/dropout-vs-single-epoch-pretraining.md` — source `techniques/training-stability/dropout-vs-single-epoch-pretraining.md`
- `pretrain-index/optimization/training-stability/embedding-gradient-shrinking.md` — source `techniques/training-stability/embedding-gradient-shrinking.md`
- `pretrain-index/optimization/training-stability/fp32-precision-islands-and-wd-masks.md` — source `techniques/training-stability/fp32-precision-islands-and-wd-masks.md`
- `pretrain-index/optimization/training-stability/small-scale-instability-proxies-and-spike-forensics.md` — source `techniques/training-stability/small-scale-instability-proxies-and-spike-forensics.md`
- `pretrain-index/optimization/training-stability/unitwise-adaptive-grad-clipping-agc.md` — source `techniques/training-stability/unitwise-adaptive-grad-clipping-agc.md`

## Exclusions

**14 of 55 assigned files were excluded.**

- `objectives-losses/bidirectional-mlm-pretraining.md` — Empty fallback mask can produce NaN cross-entropy for short/all-special inputs.
- `objectives-losses/masked-diffusion-lm-pretraining.md` — Citation, masking-probability, and objective/normalization claims are inconsistent.
- `objectives-losses/prefix-token-prediction-aux-loss.md` — Incorrect CE description and special-token exclusion is not implemented.
- `objectives-losses/rho1-selective-token-loss.md` — Incorrect percentage expression for a fractional retention value.
- `objectives-losses/soft-mtp-kl-gradient-recovery.md` — Unsupported shared-head gradient identity, detached CE gradient, and full-vocabulary memory contradicts the claims.
- `objectives-losses/span-corruption-and-ul2-denoising.md` — Empty and one-token inputs produce invalid sampling/dimensions.
- `objectives-losses/token-superposition-training.md` — Full vocabulary-sized logits/log-probabilities contradict the claimed memory complexity.
- `optimizers/lars-and-lamb-layerwise-adaptive.md` — Tensor alpha passed to Tensor.add_ and contradictory zero-weight trust-ratio behavior.
- `optimizers/meqmuon-matrix-equilibrating-muon.md` — Conceptual implementation omits cited paper selection/handling and explicitly leaves equations/results unverified.
- `optimizers/muon-optimizer.md` — Possible adaptation of MIT-licensed modded-nanogpt Newton–Schulz code; exclude pending rights/originality review.
- `optimizers/qk-clip-muonclip.md` — Default alpha and q_scale clamping conflict with the documented scaling behavior.
- `optimizers/scion-norm-constrained-lmo.md` — Claimed operator-norm bound does not follow from the shown operations.
- `optimizers/soren-sigmoid-spectral-reshaping.md` — Code implements a different spectral transformation and has an SVD-ordering error.
- `schedules-batching/wsd-schedule.md` — Documentation offers multiple decay modes but the function implements only one.

Excluded files were removed from the destination; the pinned source files were not modified.

## Validation results

- Mirror integrity: **41/41** files match after CRLF/LF normalization; **0 content discrepancies**.
- YAML frontmatter: **41/41** entries parsed with required fields and matching IDs; **0 errors**.
- Fenced Python: **42** blocks passed syntax compilation; **0 syntax errors**. Snippets were not executed.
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
