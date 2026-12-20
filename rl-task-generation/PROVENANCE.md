# Provenance — `rl-task-generation`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied. Claims were checked
against arXiv abstracts/API pages, a Hugging Face dataset card, or
a GitHub README. Numbers marked "authors' claim" are abstract-only.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| GRPO, MATH results | DeepSeekMath, arXiv:2402.03300 | <https://arxiv.org/abs/2402.03300> |
| Pure-RL reasoning claims | DeepSeek-R1, arXiv:2501.12948 | <https://arxiv.org/abs/2501.12948> |
| OpenMathInstruct-2 (14M pairs, diversity ablations) | arXiv:2410.01560 | <https://arxiv.org/abs/2410.01560> |
| NuminaMath-CoT (859,494 examples, pipeline) | Hugging Face dataset card | <https://huggingface.co/datasets/AI-MO/NuminaMath-CoT> (no arXiv paper found) |
| CodeRL (unit-test critic) | arXiv:2207.01780 | <https://arxiv.org/abs/2207.01780> |
| HumanEval / MBPP / miniF2F / Lean Workbook | arXiv:2107.03374; 2108.07732; 2109.00110; 2406.03847 | arXiv (open access) |
| STaR / ReST / Self-Instruct / Self-Rewarding | arXiv:2203.14465; 2308.08998; 2212.10560; 2401.10020 | arXiv (open access) |
| Absolute Zero / STP | arXiv:2505.03335; 2502.00212 | arXiv (open access) |
| SWE-bench (2,294 issues, 12 repos, 1.96%) | arXiv:2310.06770 + SWE-bench/SWE-bench README | <https://github.com/SWE-bench/SWE-bench> |
| SWE-Gym / SWE-smith | arXiv:2412.21139; 2504.21798 | arXiv (open access) |
| WebArena / OSWorld / AgentBench | arXiv:2307.13854; 2404.07972; 2308.03688 | arXiv (open access) |
| Reward overoptimization | Coste et al., arXiv:2310.02743 | <https://arxiv.org/abs/2310.02743> |
| Contamination survey | Cheng et al., arXiv:2502.14425 | <https://arxiv.org/abs/2502.14425> |
| miniF2F-v2 mismatch audit | arXiv:2511.03108 | <https://arxiv.org/abs/2511.03108> |

## Verification notes

- Excluded (unverified primary sources): APPS, ToolBench, R-Zero,
  TTRL, SWE-Lancer, R2E-Gym, τ-bench.
- Verifiable-reward-specific reward hacking: not verified.
- NuminaMath decontamination audit: not verified.
