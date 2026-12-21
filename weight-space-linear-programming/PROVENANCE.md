# Provenance — weight-space linear programming

## Source and exact pins

- **Repository:** [nathanrs/weight-space-lp](https://github.com/nathanrs/weight-space-lp)
- **Commit inspected:** `a7de510b204cf5263780bf481198567225ded4c8` (2026-11-09, “Add MIT license”)
- **Repository license:** MIT, copyright Nathan Barry
- **Upstream foundation:** [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) and [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs)
- **Upstream log license:** CC BY 4.0; authored scripts are MIT; third-party benchmark data retain their own licenses
- **AI co-author notice:** upstream commits identify Claude Opus 5.5 as a co-author; this is recorded for maintainer rights review and is not a legal determination.

## Verification performed

- Inspected the repository README, write-up, reproduction guide, development sweep, benchmark tables, implementation plan, and compute-spend ledger.
- Inspected result JSON and recomputed the published aggregate accuracies, including MATH-500 base 7.0%, agent 50.9%, LP-agent 51.7%, and LP-heuristic 47.8%; and GSM8K base 14.1%, agent 68.2%, LP-agent 69.6%, and LP-heuristic 65.4%.
- Confirmed the rank-one edit formulation, LP objective and constraints, PDHG solver choice, baseline comparisons, and reported compute spend of approximately $63.
- Did not perform a full model training or decoding rerun and did not execute the project’s test suite.

## Reproducibility and verification limits

- No tests or CI workflow were identified. Fresh-clone instructions omit the pinned base-model download, and cloud installation steps are not fully pinned.
- The headline scope is narrow: one Qwen3.5-0.8B model, agent-selected layers 15 and 19, different paired sampling budgets, and no budget-matched end-to-end pipeline.
- Reported results are artifact-level evidence, not independently reproduced measurements. The steering-vector result suggests that a constant push may explain much of the fix, but does not independently validate the LP mechanism.
- AI co-authorship and the archive’s MITNC-1.0 exclusion require maintainer rights review; no legal clearance is asserted.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested deeper weight-space-programming research and PRs. This original research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written explanatory prose and provenance metadata only. It does not vendor or relicense repository code, logs, edits, checkpoints, datasets, or result artifacts.
- **Upstream rights:** repository code remains under **MIT**, upstream logs under **CC BY 4.0**, authored scripts under **MIT**, and third-party benchmark data under their own licenses. Preserve Nathan Barry’s attribution, the repository commit, upstream log links, and all applicable notices.
- **Attribution:** cite Nathan Barry, *weight-space-lp*, commit `a7de510b204cf5263780bf481198567225ded4c8`, and the upstream Sparks of Weight-Space Programming logs.
- **Verification boundary:** aggregate values were checked against result files, but no full model rerun or independent experimental reproduction was performed.
