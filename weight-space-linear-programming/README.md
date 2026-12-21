# Weight-Space Linear Programming

This is an original research note about **weight-space-lp**, a project that formulates selection of neurons and edit strengths in a rank-one weight-space edit as a linear program. The source is [nathanrs/weight-space-lp](https://github.com/nathanrs/weight-space-lp), pinned at commit `a7de510b204cf5263780bf481198567225ded4c8` and licensed under MIT.

## Method

The project starts from a rank-one edit `ΔW = u vᵀ` in a language model’s MLP `down_proj` matrices. Given a loop direction `u` and cached activations labeled as looping or productive, it chooses neuron coefficients `v` by minimizing an L1 sparsity objective subject to constraints that push looping tokens away from `u` while limiting movement of productive tokens. A PDHG/PDLP-style solver is used instead of a slower dense HiGHS solve. The project compares an agent-provided direction with a heuristic direction derived from the model’s own traces and also evaluates a constant steering-vector baseline.

## Reported results

The write-up and result files report the following accuracies (percent):

| Evaluation | Base | Agent edit | LP, agent direction | LP, heuristic direction |
|---|---:|---:|---:|---:|
| Fresh practice (512 problems) | 12.1 | 53.3 | 56.6 | 54.9 |
| GSM8K test | 14.1 | 68.2 | 69.6 | 65.4 |
| MATH-500 | 7.0 | 50.9 | 51.7 | 47.8 |

The project reports that the LP matches the agent edit with 8× fewer changed weights, that the heuristic direction reaches about 93% of the agent’s result, and that a constant steering vector can reproduce much of the fix. These are reported results, not independently reproduced measurements. Raw result JSON was inspected and its published aggregates were found to match the stated accuracies.

## Verification and scope limits

- This was an artifact-level review, not a full model training or decoding rerun. No tests or CI workflow were identified.
- Fresh-clone instructions omit the pinned base-model download, and cloud installation steps are not fully pinned.
- The headline scope is narrow: one Qwen3.5-0.8B model, agent-selected layers 15 and 19, different paired sampling budgets, and no budget-matched end-to-end pipeline.
- The original logs and scripts have separate licenses, and third-party benchmark data retain their own terms. Commit messages also identify Claude Opus 5.5 as a co-author; that fact is flagged for maintainer rights review rather than treated as a legal conclusion.

## License and attribution

The repository code is **MIT** licensed, copyright Nathan Barry. The upstream logs are **CC BY 4.0**, their authored scripts are **MIT**, and third-party benchmark data retain their own licenses. This note is newly written archive metadata under **MITNC-1.0**. It does not vendor or relicense the code, logs, edits, checkpoints, datasets, or result artifacts. Preserve Nathan Barry’s attribution, the repository commit, the upstream log links, and all applicable license notices.
