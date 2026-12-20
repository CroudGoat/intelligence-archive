# RL Task Generation

*Archive note: corrected contribution derived from PR #17 (`refs/pull/17/head`). Original prose; no upstream code, datasets, weights, or other artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact pins and verification limits.*

This folder covers verifiable-reward RL and synthetic task generation. **Self-Instruct and Self-Rewarding are explicitly non-verifiable** and are separated below. SWE/software/web/desktop agent environments are covered in [agentic-environments](../agentic-environments/README.md); general decontamination and contamination discussion is in [pretraining-data-sanitization](../pretraining-data-sanitization/README.md).

## Verifiable-reward RL and execution/formal foundations

- **DeepSeekMath / GRPO:** introduces Group Relative Policy Optimization. **Authors' claim (abstract only; not reproduced):** DeepSeekMath 7B scored 51.7% on MATH, and self-consistency over 64 samples scored 60.9%.
- **DeepSeek-R1:** **authors' claim (abstract only; not reproduced):** pure RL can obviate human-labeled reasoning trajectories and produce superior performance on verifiable mathematics, coding-competition, and STEM tasks relative to conventional supervised training on human demonstrations.
- **CodeRL:** uses a code-generating actor LM and a critic trained to predict functional correctness from unit tests; at inference, test/critic feedback can drive regeneration.
- **Execution and formal benchmarks:** HumanEval and MBPP provide execution-based code evaluation; MBPP contains 974 tasks, miniF2F contains 488 formal Olympiad statements, and Lean Workbook contains about 57K formal↔informal pairs produced through iterative generate-and-filter pipelines. These counts and descriptions are **authors' descriptions from the cited abstracts, not independently recounted**.

## Synthetic datasets and task generators

- **OpenMathInstruct-2:** **authors' claim (abstract only; not reproduced):** 14M question–solution pairs from about 600K unique questions; strong-teacher data outperformed equally sized weak-student data, excessive verbosity hurt, and question diversity was crucial. This is **SFT data, not an RL reward source**.
- **NuminaMath-CoT:** the pinned dataset card reports 859,494 training examples, including cn_k12 (276,591), synthetic_math (167,895), and olympiads (150,581). Its pipeline is OCR → segmentation into problem/solution pairs → translation into English → CoT realignment → final-answer formatting. **NuminaMath-CoT is Apache-2.0, and no dataset is vendored in this archive note.** No arXiv paper was identified in the source pass; the dataset card is the pinned source instead.
- **Heimdall caution:** **authors' claim (abstract only; not reproduced):** Heimdall's prototype verification pipeline flagged nearly half of NuminaMath synthesis as flawed. This is not an independent, dataset-wide audit and should not be treated as proof that every flagged record is wrong.
- **STaR:** generate rationales; when answers are wrong, regenerate with the correct answer; fine-tune only on rationales that ultimately produced correct answers; repeat.
- **ReST:** offline grow-batch RL with dataset reuse, but its experiments focus on machine translation rather than math/code RLVR.
- **Absolute Zero:** one model proposes tasks that maximize its own learning progress; a code executor validates proposed coding tasks and verifies answers, providing a verifiable reward without external task data. **Authors' claim (abstract only; not reproduced):** the resulting AZR system reports overall SOTA performance on coding and mathematical reasoning while using zero external data.
- **STP:** a conjecturer is trained on conjectures barely provable by the current prover, while the prover uses standard expert iteration. **Authors' claim (abstract only; not reproduced):** STP proves 28.5% of LeanWorkbook statements versus 13.2% for the prior expert-iteration result.

## Non-verifiable self-generation and self-rewarding

- **Self-Instruct — NON-VERIFIABLE:** generates instructions, inputs, and outputs, filters invalid or similar samples, and self-trains through instruction fine-tuning. It has no execution, formal-proof, or answer-equivalence verifier and is not RLVR.
- **Self-Rewarding — NON-VERIFIABLE:** uses LLM-as-a-Judge prompting so the model supplies its own rewards during iterative DPO. Model judgment is a non-verifiable reward signal, not an execution or formal check.

## Pitfalls and related folders

- **Proxy-reward overoptimization:** Coste et al. study learned RLHF proxy rewards and show that ensemble conservative objectives can mitigate overoptimization in a synthetic gold-reward setup. This is not direct evidence about hacking an execution- or proof-verifiable reward.
- **Task fidelity:** the miniF2F-v2 paper reports **authors' claims (abstract only; not reproduced)** that formal/informal mismatches affect more than half of miniF2F and that the best end-to-end pipeline reaches about 36%. A verifiable formal reward does not guarantee that the formal task matches the intended informal task.
- **Contamination:** no NuminaMath-CoT decontamination audit was verified. See [pretraining-data-sanitization](../pretraining-data-sanitization/README.md) for the general contamination discussion rather than duplicating it here.
- **Agentic tasks:** see [agentic-environments](../agentic-environments/README.md) for SWE-bench, SWE-Gym, SWE-smith, WebArena, OSWorld, and AgentBench. Verifiable execution signals still require task-fidelity and contamination checks.
