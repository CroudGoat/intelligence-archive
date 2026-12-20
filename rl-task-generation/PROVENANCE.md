# Provenance — `rl-task-generation`

## Source basis and verification scope

- Corrected from [PR #17](https://github.com/empero-org/intelligence-archive/pull/17), `refs/pull/17/head`, commit [`737c9e1184140049dff5576084a1a3952281a703`](https://github.com/empero-org/intelligence-archive/commit/737c9e1184140049dff5576084a1a3952281a703), path `rl-task-generation/README.md`.
- On 2026-12-20, the arXiv abstract/version pages and the pinned NuminaMath-CoT dataset card were checked. No models, tasks, verifiers, or datasets were rerun. Detailed method descriptions are attributed to the cited papers and carried forward from the source contribution.
- **Authors' claim (abstract only; not reproduced)** identifies results taken from an abstract. Benchmark counts described only in abstracts are likewise not independently recounted.

## Sources and pins

| Claim area | Primary source | Exact link / version pin |
|---|---|---|
| GRPO and DeepSeekMath results | DeepSeekMath, arXiv:2402.03300 | <https://arxiv.org/abs/2402.03300v3> |
| Pure-RL reasoning claims | DeepSeek-R1, arXiv:2501.12948 | <https://arxiv.org/abs/2501.12948v2> |
| OpenMathInstruct-2 scale and SFT ablations | arXiv:2410.01560; dataset card | <https://arxiv.org/abs/2410.01560v2>; <https://huggingface.co/datasets/nvidia/OpenMathInstruct-2/blob/469216e3f46f4dacf476b382e192485ea51a143e/README.md> |
| NuminaMath-CoT counts, pipeline, and license | AI-MO dataset card | <https://huggingface.co/datasets/AI-MO/NuminaMath-CoT/blob/9d8d210c9f6a36c8f3cd84045668c9b7800ef517/README.md>; [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| Heimdall NuminaMath verification warning | Heimdall, arXiv:2504.10337 | <https://arxiv.org/abs/2504.10337v2> |
| CodeRL unit-test critic | CodeRL, arXiv:2207.01780 | <https://arxiv.org/abs/2207.01780v3> |
| HumanEval / MBPP | arXiv:2107.03374; arXiv:2108.07732 | <https://arxiv.org/abs/2107.03374v2>; <https://arxiv.org/abs/2108.07732v1> |
| miniF2F / Lean Workbook | arXiv:2109.00110; arXiv:2406.03847 | <https://arxiv.org/abs/2109.00110v2>; <https://arxiv.org/abs/2406.03847v3>; [Lean Workbook card at `2e066e310b2c6d2c27616927ae131f82901c8f1c`](https://huggingface.co/datasets/InternLM/Lean-Workbook/blob/2e066e310b2c6d2c27616927ae131f82901c8f1c/README.md) |
| STaR / ReST | arXiv:2203.14465; arXiv:2308.08998 | <https://arxiv.org/abs/2203.14465v2>; <https://arxiv.org/abs/2308.08998v2> |
| Self-Instruct (**non-verifiable**) / Self-Rewarding (**non-verifiable**) | arXiv:2212.10560; arXiv:2401.10020 | <https://arxiv.org/abs/2212.10560v2>; [Self-Instruct commit `0b26ccaa415992100fa32df62d41b994cf928e23`](https://github.com/yizhongw/self-instruct/tree/0b26ccaa415992100fa32df62d41b994cf928e23); <https://arxiv.org/abs/2401.10020v3> |
| Absolute Zero verifiable code execution | Absolute Zero, arXiv:2505.03335 | <https://arxiv.org/abs/2505.03335v3> |
| STP auto-curriculum and formal provers | STP, arXiv:2502.00212 | <https://arxiv.org/abs/2502.00212v4>; [repository commit `2b5fe8b6dbc51afae00cba0a06e253270d7f04d4`](https://github.com/kfdong/STP/tree/2b5fe8b6dbc51afae00cba0a06e253270d7f04d4) |
| Proxy-reward overoptimization | Coste et al., arXiv:2310.02743 | <https://arxiv.org/abs/2310.02743v2> |
| miniF2F-v2 fidelity audit | arXiv:2511.03108 | <https://arxiv.org/abs/2511.03108v1> |

The general contamination survey formerly in this folder is now sourced in [pretraining-data-sanitization/PROVENANCE.md](../pretraining-data-sanitization/PROVENANCE.md). Agentic environments are sourced separately in [agentic-environments/PROVENANCE.md](../agentic-environments/PROVENANCE.md).

## Verification notes and unresolved sources

- The pinned NuminaMath-CoT card states `license: apache-2.0` and 859,494 training examples. **Apache-2.0 applies to the linked dataset; no NuminaMath-CoT dataset is vendored in this note.** No arXiv paper was identified in the source pass, so the card is the pin rather than an unversioned paper citation.
- Heimdall's “nearly half” statement is an abstract-only authors' claim about its prototype pipeline, not an independent dataset-wide audit.
- No NuminaMath-CoT decontamination audit was verified. Potential benchmark overlap remains unresolved; see the sanitization folder for general contamination methods.
- Verifiable-reward-specific reward hacking was not verified. Coste et al. concern learned RLHF **proxy** rewards, not a demonstration of execution/proof-reward hacking.
- Self-Instruct and Self-Rewarding are deliberately labeled **non-verifiable**; neither is presented as RLVR.
- APPS, ToolBench, R-Zero, TTRL, R2E-Gym, and τ-bench were excluded because their primary sources could not be verified in the source pass. SWE-Lancer is noted in the agentic provenance instead.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
