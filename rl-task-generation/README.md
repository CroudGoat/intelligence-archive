# RL Task Generation — Verifiable Rewards, Synthetic Tasks, and Agentic Environments

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

Reinforcement learning for language models needs tasks with
rewards. When rewards are *verifiable* (a unit test passes, a proof
checks, an answer matches), tasks can be generated and graded
without human labeling — but the generated tasks' fidelity,
contamination, and reward-hacking resistance are empirical
questions, not guarantees. This folder collects what primary
sources document.

## Verifiable-reward RL: math, code, formal

- **DeepSeekMath** (arXiv:2402.03300): introduced **GRPO**;
  51.7% on MATH, 60.9% with 64-sample self-consistency.
- **DeepSeek-R1** (arXiv:2501.12948): "pure RL … obviating
  human-labeled reasoning trajectories"; claims superiority on
  verifiable math/coding/STEM tasks.
- **OpenMathInstruct-2** (arXiv:2410.01560): 14M pairs, ≈600K
  unique questions. Ablations: strong-teacher data beats
  weak-student data; verbose solutions hurt; **question diversity
  is crucial**. Note: this is SFT data, not an RL reward source.
- **NuminaMath-CoT** (Hugging Face dataset card): 859,494 train
  examples (cn_k12 276,591; synthetic_math 167,895; olympiads
  150,581 …) via OCR → segmentation → translation → CoT
  realignment. No arXiv paper was found (card links only a
  project PDF). Caution: Heimdall (arXiv:2504.10337) claims its
  verifier flagged "nearly half" of NuminaMath synthesis as
  flawed.
- **CodeRL** (arXiv:2207.01780): actor LM + critic predicting
  functional correctness from **unit tests**; regenerates using
  test/critic feedback.
- **Foundations, not generators**: HumanEval
  (arXiv:2107.03374) and MBPP (arXiv:2108.07732, 974 tasks) are
  execution-based evaluations; **miniF2F** (arXiv:2109.00110)
  has 488 formal Olympiad statements; **Lean Workbook**
  (arXiv:2406.03847) has ≈57K formal↔informal pairs via
  iterative generate-and-filter.

## Synthetic generators, self-play, auto-curriculum

- **STaR** (arXiv:2203.14465): generate rationales → rationalize
  with the correct answer → fine-tune only on verified-correct
  rationales → repeat.
- **ReST** (arXiv:2308.08998): offline grow-batch RL — but its
  experiments focus on machine translation, not math/code RLVR.
- **Self-Instruct** (arXiv:2212.10560): model generates
  instructions, filters, self-trains — **no verifier**.
- **Self-Rewarding** (arXiv:2401.10020): LLM-as-judge
  self-rewards in iterative DPO (non-verifiable reward).
- **Absolute Zero** (arXiv:2505.03335): a single model proposes
  tasks maximizing its own learning progress; a **code executor
  validates tasks and verifies answers**; zero external data
  (authors' SOTA claim).
- **STP** (arXiv:2502.00212): conjecturer trained on conjectures
  **barely provable** by the prover (auto-curriculum); 28.5% of
  LeanWorkbook vs. prior 13.2% expert iteration (authors' claim).

## Tool-use and agentic environments

- **SWE-bench** (arXiv:2310.06770): 2,294 real GitHub issues/PRs
  across 12 repos; best model at submission (Claude 2) scored
  1.96%. A human-confirmed 500-instance Verified subset and a
  Docker harness.
- **SWE-Gym** (arXiv:2412.21139): 2,438 instances with executable
  runtime + unit tests for *training* agents; 32.0% Verified /
  26.0% Lite with a trained verifier (authors' claim).
- **SWE-smith** (arXiv:2504.21798): synthetic generation — build
  an execution environment, synthesize tasks that **break
  existing tests**; 50K instances / 128 repos; 40.2% Pass@1 on
  SWE-bench Verified (authors' claim).
- **WebArena** (arXiv:2307.13854): self-hosted functional sites;
  GPT-4 agent 14.41% vs. human 78.24%. **OSWorld**
  (arXiv:2404.07972): 369 real-computer tasks; best model 12.24%
  vs. human >72.36%. **AgentBench** (arXiv:2308.03688): 8
  interactive environments, evaluation only.

## Pitfalls documented in primary sources

- **Reward overoptimization**: Coste et al. (arXiv:2310.02743) —
  learned proxy reward models overoptimize; ensemble conservative
  objectives mitigate it in a synthetic gold-reward setup. This is
  RLHF *proxy*-reward evidence; **verifiable-reward hacking was
  not verified** in this pass.
- **Contamination**: Cheng et al.'s survey (arXiv:2502.14425) —
  scraped training data overlaps benchmarks, inflating scores.
  NuminaMath's sources (olympiads, GSM8K/MATH) overlap standard
  benchmarks, but no decontamination audit was verified.
- **Task fidelity / distribution shift**: miniF2F-v2
  (arXiv:2511.03108) found formal/informal mismatches in **>half**
  of miniF2F, with an end-to-end pipeline at ≈36%. WebArena
  motivates itself via "simplified synthetic environments
  disconnect from the real world". SWE-smith/SWE-Gym abstracts
  show scale, **not** measured synthetic-vs-real shift.

## Caveats

- Numbers marked as authors' claims come from abstracts only and
  were not reproduced.
- Several popular names (APPS, ToolBench, R-Zero, TTRL,
  SWE-Lancer, R2E-Gym, τ-bench) were excluded: their primary
  sources could not be verified in this pass (ten initially
  guessed arXiv IDs returned unrelated papers).
