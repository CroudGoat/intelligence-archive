# Provenance — Sparks of Weight-Space Programming

## Source and exact pins

- **Blog:** [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
- **Blog post commit inspected:** `9b97e85e351215ecd16e00f21726b8c7a02d87c6` (2026-12-03)
- **Initial blog import:** `07dbb12b9ac26864ea778ea8397d3504364661d9` (2026-10-29)
- **Logs repository:** [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs)
- **Logs root commit:** `4d09ba6d6a7e891dd8063974dfe81b3d78e3494f` (2026-10-29)
- **Authors:** Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab
- **AI co-author notice:** commit messages identify Claude Opus 5.5 as a co-author; this is recorded for maintainer rights review and is not a legal determination.

## Verification performed

- Inspected the blog metadata, logs README, repository license, experiment layout, and documented reproduction limitations.
- Confirmed the mixed license breakdown: logs/data/networks under CC BY 4.0, author scripts under MIT, MinAtar quoted source under GPL-3.0, and third-party benchmark content under its own terms.
- Confirmed that the release documents 1,125 tool-free turns and supplies exact edit diffs and rebuild scripts for several experiments.
- Did not execute the experiments or independently reproduce the reported results.

## Reproducibility and verification limits

- The release omits 17 GB of Gemma fine-tunes, intermediate activations and draft networks, the Experiment 3 Python corpus text, GPQA generation text, the Experiment 8 agent harness, and some IFEval/MMLU graders.
- GPU BF16 training is not bit-reproducible. The Python corpus rebuild is only partially identified: 81.5% exact and 18.5% unidentified.
- The blog HTML has no separate content-license notice, so blog prose was not copied into this note.
- AI co-authorship and the archive’s MITNC-1.0 exclusion require maintainer rights review; this note makes no legal determination.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested deeper weight-space-programming research and PRs. This original research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written explanatory prose and provenance metadata only. It does not vendor or relicense the blog, logs, code, weights, datasets, figures, prompts, or third-party benchmark content.
- **Upstream rights:** logs/data/networks remain under **CC BY 4.0**, author scripts under **MIT**, MinAtar quoted source under **GPL-3.0**, and third-party benchmark content under its own licenses. Preserve all applicable notices and attribution.
- **Attribution:** cite Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab, *Sparks of Weight-Space Programming*, with the blog and logs commits listed above.
- **Verification boundary:** the note summarizes documented artifacts and reported claims. It does not present them as independently reproduced measurements.
