# Provenance — looped weight-space programming

## Source and exact pin

- **Work:** “Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning”
- **Authors listed by the project:** Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan, and Claude Opus 5.5
- **Blog:** [LoopedWSP](https://mbzuai-oryx.github.io/LoopedWSP/), published 23 November 2026
- **Repository:** [mbzuai-oryx/LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP)
- **Repository commit:** `eaf9d7023ebcf00a848e05a754792b647ff801fb`
- **License:** MIT; the repository states that code, weights, text, figures, and animations are released under MIT

## Verification performed

- Inspected the repository README, weights guide, generic NumPy runner, license metadata, and repository tree.
- Ran small smoke tests against commit `eaf9d7023ebcf00a848e05a754792b647ff801fb`:
  - `parity 0110101`: output `0`, independently confirmed correct.
  - `chains "x3 = 7; x5 = x3 + 4; x9 = x5 - 2; ? x9"`: output `9`, independently confirmed correct.
  - `hanoi 3`: valid goal reached in 7 moves, matching the optimal `2^3 − 1` result.
  - `maze --random 5`: valid path, shortest-path, and dataset tie-break checks passed.
  - `checker 3`: valid goal reached in 15 moves, matching the optimal `(N+1)^2 − 1` result.
  - `boolean_expressions "( ( False ) ) or ( True ) is"`: output `True`.
  - `graph "0>1 1>2 2>3 5>0 ? 0 3"`: output `3`, independently confirmed by BFS.
- Did not run the full benchmark suites or independently reproduce the authors’ headline claims.
- No LoopedWSP arXiv paper was identified in the reviewed search. No CI workflow, dependency lockfile, complete evaluation logs, or weight-generation scripts were identified in the reviewed tree.

## Reproducibility and verification limits

- The smoke tests cover only small examples and do not establish the authors’ full benchmark claims, scaling behavior, or generalization.
- The repository provides runnable artifacts, but a complete evaluation bundle was not identified. The broader claims therefore remain authors’ claims rather than independently verified results.
- No model training or weight-generation process was run for this note.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested research and PRs on weight-space programming. This original research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written explanatory prose, smoke-test records, and provenance metadata only. It does not vendor upstream code, weights, prompts, figures, datasets, or blog text.
- **Upstream rights:** the upstream repository and blog remain under **MIT** with their notices. Preserve the authors’ names, repository URL, commit pin, and MIT license notice.
- **Attribution:** cite Elsayed et al., “Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning,” and mbzuai-oryx/LoopedWSP at the pinned commit.
- **Verification boundary:** the listed smoke tests were run locally; all broader experimental claims remain unverified and must not be presented as independently reproduced results.
