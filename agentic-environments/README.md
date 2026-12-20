# Agentic Environments

*Archive note: corrected contribution derived from PR #17 (`refs/pull/17/head`). Original prose; no upstream code, datasets, weights, or other artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact source and repository pins.*

This folder covers SWE-bench, SWE-Gym, SWE-smith, WebArena, OSWorld, and AgentBench. Verifiable-reward methods and synthetic task generators are in [rl-task-generation](../rl-task-generation/README.md); general contamination discussion is in [pretraining-data-sanitization](../pretraining-data-sanitization/README.md).

**Attribution convention:** performance figures below are **authors' claims from abstracts only and were not reproduced**. They describe the pinned paper versions, not current leaderboards.

## SWE-bench

- **Authors' claim (abstract only; not reproduced):** SWE-bench contains 2,294 real GitHub issues and corresponding pull requests across 12 Python repositories; the then-best Claude 2 model resolved 1.96%.
- The pinned repository README separately documents a 500-problem SWE-bench Verified subset whose problems were confirmed solvable by real software engineers, and a Docker-based reproducible evaluation harness. These two details come from the README, not the abstract.

## SWE-Gym

**Authors' claim (abstract only; not reproduced):** SWE-Gym contains 2,438 real-world Python training instances, each with a codebase, executable runtime, unit tests, and natural-language task. Training agents on it produced up to 19 percentage points of absolute resolve-rate gain; combining fine-tuned agents with inference-time trained verifiers produced 32.0% on SWE-bench Verified and 26.0% on Lite. The latter scores are not agent-only scores.

## SWE-smith

SWE-smith constructs an execution environment for a Python codebase and automatically synthesizes tasks that break existing tests.

**Authors' claim (abstract only; not reproduced):** the resulting dataset has 50K instances from 128 GitHub repositories, and SWE-agent-LM-32B achieved 40.2% Pass@1 on SWE-bench Verified. The abstract demonstrates scale, not measured synthetic-versus-real distribution shift.

## WebArena

The full paper describes a self-hostable environment with fully functional websites in four domains—e-commerce, social forums, collaborative development, and content management—and a benchmark of 812 long-horizon web tasks with programmatic correctness checks. Its motivation is the disconnect between simplified synthetic environments and real-world web use.

**Authors' claim (abstract only; not reproduced):** the best GPT-4-based agent achieved 14.41% end-to-end task success versus 78.24% for humans.

## OSWorld

**Authors' claim (abstract only; not reproduced):** OSWorld supports task setup, execution-based evaluation, and interactive learning on real computer environments across Ubuntu, Windows, and macOS. Its benchmark contains 369 tasks with initial-state configurations and custom evaluation scripts. The best model achieved 12.24% success while humans achieved over 72.36%; the authors identify GUI grounding and operational knowledge as major weaknesses.

## AgentBench

**Authors' description (abstract only; not independently verified):** AgentBench provides eight distinct interactive environments for evaluating LLM agents. It is an evaluation benchmark and integrated package, not a synthetic task-generation pipeline. The abstract highlights long-term reasoning, decision-making, and instruction-following failures.

## Caveats and related folders

SWE-Gym and SWE-smith are training-data/environment projects; SWE-bench, WebArena, OSWorld, and AgentBench are primarily evaluation projects. Execution-based success does not by itself prove task fidelity, real-world transfer, or freedom from contamination. See [rl-task-generation](../rl-task-generation/README.md) for reward and task-fidelity issues and [pretraining-data-sanitization](../pretraining-data-sanitization/README.md) for contamination methods and caveats.
