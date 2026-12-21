# Provenance — interpretable weight-space programming

## Source and exact pins

- **Paper:** “Interpretable weight-space programming builds transparent transformers and brain encoding models”
- **Authors:** Yash Mehta, Chandan Singh, Weijia Xu, Richard J. Antonello, Adeen Flinker, Nima Mesgarani, Michael F. Bonner, Nebojsa Jojic, Jianfeng Gao
- **Primary paper:** [arXiv:2611.18114v1](https://arxiv.org/abs/2611.18114), submitted 13 November 2026
- **Paper license:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Repository:** [csinva/weight-space-programming-autoresearch](https://github.com/csinva/weight-space-programming-autoresearch)
- **Repository commit:** `28ce33c495097c635143c1840e47b208a27ff84a`
- **Repository license:** MIT, with copyright notices for Chandan Singh and Yash Mehta

## Verification performed

- Inspected the arXiv abstract and metadata, including title, authors, abstract, submission date, and CC BY 4.0 license link.
- Inspected the repository README, experiments guide, license metadata, and repository tree for reproduction instructions and limitations.
- Confirmed that the repository documents agent-training and dataset limitations rather than presenting a fully self-contained reproduction environment.
- Did not execute the experimental suites or independently reproduce the paper’s results.

## Reproducibility and verification limits

- The transformer harness cannot stop the agent’s own Python from training; code, data-use, and transcript audits are post-hoc checks.
- ECoG patient data are absent. Vision experiments require prepared neural data/stimuli, external agent credentials, Linux/Bubblewrap, and dataset preparation.
- One story-listening result is not reproducible from the public release because its source text is absent.
- No CI workflow was identified in the reviewed tree, and no tests were run for this note.
- Reported algorithmic, NLP, electrophysiology, and fMRI results are attributed to the paper and were not independently reproduced.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested research and PRs on weight-space programming. This original research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written explanatory prose and provenance metadata only. It does not vendor upstream code, logs, datasets, weights, figures, or paper text.
- **Upstream rights:** the paper remains under **CC BY 4.0**, and the repository remains under **MIT** with its notices. Preserve the paper authors, arXiv identifier, CC BY link, repository URL, commit pin, and repository license notices.
- **Attribution:** cite Mehta et al., “Interpretable weight-space programming builds transparent transformers and brain encoding models,” arXiv:2611.18114v1, CC BY 4.0, and csinva/weight-space-programming-autoresearch at the pinned commit.
- **Verification boundary:** all experimental results are reported claims, not independently reproduced measurements. The agent-training and dataset limitations above must remain attached to any reuse of this note.
