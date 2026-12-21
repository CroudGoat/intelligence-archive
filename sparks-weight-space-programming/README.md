# Sparks of Weight-Space Programming

This is an original research note about the foundational **Sparks of Weight-Space Programming** work by Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab (MIT CSAIL). It examines how language-model agents can read and edit neural-network weights directly, with an emphasis on the released experiment logs rather than the blog prose.

## Sources and exact pins

- Blog: [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), published 2 November 2026; inspected blog-post commit `9b97e85e351215ecd16e00f21726b8c7a02d87c6` (3 December 2026), with initial import commit `07dbb12b9ac26864ea778ea8397d3504364661d9`.
- Logs: [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs), root commit `4d09ba6d6a7e891dd8063974dfe81b3d78e3494f` (29 October 2026).
- The commit messages identify Claude Opus 5.5 as a co-author. That fact is recorded for rights review; it is not a legal conclusion about ownership or license compatibility.

## Method and reported evidence

The experiments cover reading a network’s task or language, editing a failing network, writing networks from scratch, constructing a 1.5M-weight Go network, detecting sycophancy, and improving mathematical reasoning. The logs repository documents prompts, model responses, code execution, evaluations, and final networks or exact edit diffs. It reports **1,125 tool-free turns** in the released audit and provides sandbox and rebuild scripts for several experiments.

These are reported artifacts and claims, not independently reproduced results. The release explicitly omits some material needed for full reproduction, including 17 GB of Gemma fine-tunes, intermediate activations and draft networks, the Experiment 3 Python corpus text, GPQA generation text, the Experiment 8 agent harness, and some IFEval/MMLU graders. GPU BF16 training is not bit-reproducible, and the Python corpus rebuild is only partially identified (81.5% exact and 18.5% unidentified).

## License and rights boundaries

The logs repository uses a mixed license model: logs, data, and networks are **CC BY 4.0**; author-written Python and shell scripts are **MIT**; MinAtar source quoted in Experiment 5 prompts is **GPL-3.0**; and third-party benchmark or dataset content retains its own licenses. The blog HTML does not provide a separate content-license notice, so this note does not copy the blog text. The archive’s MITNC-1.0 terms also require separate review of the documented AI co-authorship; no legal clearance is asserted here.

This note is newly written archive metadata under **MITNC-1.0**. It does not vendor or relicense the blog, logs, code, weights, datasets, figures, prompts, or third-party benchmark content. Preserve the authors, source commits, license breakdown, and attribution to Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab.
