# Provenance — test-time self-distillation

## Source and exact pin

- **Paper:** “Beam Search as Test-Time Self-Distillation via Counterfactual Contexts”
- **Authors:** Su Ee Tan, Xiaotong Ji, Rasul Tutunov, Haitham Bou-Ammar, Matthieu Zimmer
- **Primary source:** [arXiv:2609.37041v1](https://arxiv.org/abs/2609.37041), submitted 29 September 2026
- **Paper license:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Additional metadata:** [OpenAlex W7214918552](https://openalex.org/W7214918552), which identifies the work as a CC BY preprint
- **X pointer:** [Haitham Bou Ammar’s post](https://x.com/hbouammar/status/2134965934439706861), used only to locate the work, not as evidence for its claims
- **Author-reply reference:** OpenReview forum `zYUHbTHUw6`; access was blocked by a browser challenge/HTTP 403 during review

## Verification performed

- Retrieved and inspected the arXiv abstract and HTML version 1, including the title, author list, abstract, venue statement, license, experimental protocol, and Table 1.
- Confirmed the paper’s reported Qwen3.5-0.8B MATH500 values: base sampling 0.198, power sampling 0.430, and CBS 0.480. These match the numerical claims in the X post.
- Confirmed the arXiv venue statement: **NeurIPS 2026 Workshop on Towards Test-Time Continual Learning Agents**. The separate ICLR-acceptance claim in the X post was not verified.
- Checked the arXiv HTML and visible links for implementation or artifact references; no implementation bundle was identified in the reviewed material.
- OpenReview forum, API, and PDF requests returned a browser challenge or HTTP 403. No independent OpenReview verification was possible.
- No models were trained or evaluated for this note, and no external benchmark results were independently reproduced.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested investigation of the linked posts and a PR if the material was suitable. This original research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written explanatory prose, a compact reported-results table, and provenance metadata. It does not vendor the paper PDF, figures, source code, datasets, model weights, checkpoints, or the X post.
- **Upstream rights:** the paper remains available under **CC BY 4.0**. Preserve attribution to the authors, the arXiv identifier, and the CC BY license link. The X post remains the author’s own material and is not republished here.
- **Attribution:** cite “Beam Search as Test-Time Self-Distillation via Counterfactual Contexts,” Su Ee Tan, Xiaotong Ji, Rasul Tutunov, Haitham Bou-Ammar, and Matthieu Zimmer, arXiv:2609.37041v1, CC BY 4.0.
- **Verification boundary:** reported experimental values are attributed to the paper and were not independently reproduced. The ICLR-acceptance statement and any implementation availability remain unverified.
