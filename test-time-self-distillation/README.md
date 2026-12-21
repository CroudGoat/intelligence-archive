# Test-Time Self-Distillation with Counterfactual Contexts

This is an original research note about **“Beam Search as Test-Time Self-Distillation via Counterfactual Contexts”** by Su Ee Tan, Xiaotong Ji, Rasul Tutunov, Haitham Bou-Ammar, and Matthieu Zimmer. The source of record is [arXiv:2609.37041v1](https://arxiv.org/abs/2609.37041), submitted 29 September 2026. The paper is available under **CC BY 4.0**.

## Scope and venue

The related X post is a pointer to the work, not the primary source. Its claim of ICLR acceptance was not independently verified. The arXiv record instead states **“Accepted at NeurIPS 2026 Workshop on Towards Test-Time Continual Learning Agents.”** This note therefore uses the arXiv venue and does not assert ICLR acceptance.

## Method

Self-Distillation Fine-Tuning (SDFT) normally requires gradient updates and expert demonstrations. The paper moves the idea to inference by replacing the demonstration with fixed positive and negative textual contexts. The log-odds ratio between candidate answers under those contexts supplies a reward signal. The optimal KL-regularized policy is a Gibbs reweighting of the base distribution; because that reweighting is global rather than independently factorizable per token, the paper approximates it with **contrastive beam search (CBS)**.

CBS does not require parameter updates, an external reward model, or training data at inference. It does require additional context-conditioned scoring: the paper notes two additional forward passes per beam relative to ordinary beam search, so accuracy gains should be weighed against inference cost.

## Reported results

The following values are from the paper’s Table 1 for **Qwen3.5-0.8B on MATH500** (pass@1 accuracy, reported as fractions):

| Method | Accuracy |
|---|---:|
| Base sampling, τ = 1.0 | 0.198 |
| Low-temperature sampling, τ = 0.25 | 0.342 |
| Standard beam search | 0.398 |
| Power sampling, τ = 0.25 | 0.430 |
| CBS, 1/α = 0.25 | **0.480** |
| CBS, 1/α = 0.7 | 0.436 |

Thus, the X post’s **19.8% → 48.0%** comparison and its **43.0%** competitor figure match the paper’s table. Across four models and three benchmarks (MATH500, HumanEval, and GPQA), the paper reports that CBS outperforms low-temperature sampling and standard beam search in all 12 settings, with gains of up to **13.8%** and **12.2%**, respectively. It is best or tied-best in 11 of 12 settings against power sampling, by up to **6.6%**.

The context ablation also reports that contrastive contexts improve MATH500 accuracy by **11.1%** over the empty-context condition and **12.9%** over the neutral-context condition, while the neutral context does not improve over empty context. These are the paper’s reported results, not independently reproduced measurements.

## Verification limits

- The title, authors, abstract, venue statement, license, and Table 1 values were checked against the arXiv abstract and HTML version 1. The OpenAlex record independently identifies the work as a CC BY preprint.
- No model training or decoding was rerun for this note, and no implementation bundle was identified in the reviewed arXiv HTML and links.
- The author reply references OpenReview forum `zYUHbTHUw6`; OpenReview and its API/PDF returned a browser challenge or HTTP 403 during review. Consequently, the separate ICLR-acceptance claim remains unverified.
- The paper itself notes that contexts are manually designed and that the preferred coefficient is model- and task-dependent. Inference overhead and benchmark-specific behavior should be considered when evaluating the method.

## License and attribution

The paper is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve the paper title, authors, arXiv identifier, and license notice when reusing its material. This archive note is newly written metadata under **MITNC-1.0**; it does not relicense the paper or the X post. No paper PDF, figures, source code, datasets, model weights, or checkpoints are vendored here.
