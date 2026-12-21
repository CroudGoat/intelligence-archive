# Looped Weight-Space Programming

This is an original research note about **“Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning”** by Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan, and Claude Opus 5.5. The source is the [LoopedWSP blog and repository](https://github.com/mbzuai-oryx/LoopedWSP), pinned at commit `eaf9d7023ebcf00a848e05a754792b647ff801fb` and released under the **MIT license**.

## Method and artifacts

The project describes hand-written, repeatedly applied transformer blocks for algorithmic tasks. The repository includes NumPy weight artifacts (`.npz` and shape/configuration JSON), a generic runner, prompts, and browser demos. The authors describe setting weights directly rather than training them with gradient descent.

The authors report successful results on selected maze, Sudoku, Tower of Hanoi, graph-search, parity, reasoning-chain, and BIG-Bench tasks. These are **authors’ claims**, not independently reproduced benchmark results. No LoopedWSP arXiv paper was identified in the reviewed search, and the reviewed tree did not include a complete CI/lockfile/evaluation-log bundle or weight-generation scripts.

## Local smoke tests

The following commands were run against commit `eaf9d7023ebcf00a848e05a754792b647ff801fb` using the repository’s NumPy runner:

- `python weights/run.py parity 0110101` → answer `0`; independent count confirmed correct.
- `python weights/run.py chains "x3 = 7; x5 = x3 + 4; x9 = x5 - 2; ? x9"` → answer `9`; independent evaluation confirmed correct.
- `python weights/run.py hanoi 3` → valid goal reached in **7 moves**, matching the optimal `2^3 − 1` result.
- `python weights/run.py maze --random 5` → valid path, shortest-path, and dataset tie-break checks all passed.
- `python weights/run.py checker 3` → valid goal reached in **15 moves**, matching the optimal `(N+1)^2 − 1` result.
- `python weights/run.py boolean_expressions "( ( False ) ) or ( True ) is"` → `True`.
- `python weights/run.py graph "0>1 1>2 2>3 5>0 ? 0 3"` → answer `3`; independent BFS confirmed correct.

These are small smoke tests only. They do not establish the authors’ full benchmark claims, scaling behavior, or generalization.

## Verification limits

- No full benchmark suite, training run, or independent reproduction of the authors’ headline results was performed.
- No CI workflow, dependency lockfile, complete evaluation logs, or weight-generation scripts were identified in the reviewed tree.
- The repository provides runnable artifacts, but the absence of a complete evaluation bundle means the broader claims remain unverified.

## License and attribution

The upstream repository and blog state that their code, weights, text, figures, and animations are released under the **MIT license**. This note is newly written archive metadata under **MITNC-1.0**. It does not relicense or vendor the upstream code, weights, prompts, figures, or text. Preserve the authors’ names, repository URL, commit pin, and MIT license notice.
