# Interpretable Weight-Space Programming (iWSP)

This is an original research note about **“Interpretable weight-space programming builds transparent transformers and brain encoding models”** by Yash Mehta, Chandan Singh, Weijia Xu, Richard J. Antonello, Adeen Flinker, Nima Mesgarani, Michael F. Bonner, Nebojsa Jojic, and Jianfeng Gao. The primary paper is [arXiv:2611.18114v1](https://arxiv.org/abs/2611.18114), submitted 13 November 2026 and available under **CC BY 4.0**. The accompanying repository is [csinva/weight-space-programming-autoresearch](https://github.com/csinva/weight-space-programming-autoresearch), pinned at commit `28ce33c495097c635143c1840e47b208a27ff84a` and licensed under MIT.

## Method

iWSP uses an LLM agent to construct models by explicitly writing weights and features in code, without gradient-based training. The agent receives validation feedback and revises its hypotheses rather than optimizing weights with backpropagation. The paper evaluates algorithmic and NLP transformers as well as neural encoding models for electrophysiology and fMRI, and separately tests whether models can be reconstructed from short natural-language descriptions.

## Reported findings

These are the paper’s claims, not independently reproduced measurements:

- All 26 Opus runs reached 100% accuracy on hidden algorithmic task sets.
- The paper reports 87.3% on TREC and additional results on macaque electrophysiology, human fMRI, story-listening fMRI, and ECoG.
- In the readability evaluation, models rebuilt from descriptions of at most 200 words reached 100% hidden accuracy on all 13 algorithmic tasks; rebuilt NLP models lost about 1.4 points of hidden accuracy on average.

See the [paper](https://arxiv.org/abs/2611.18114) for the complete experimental tables and conditions.

## Reproducibility limits

- The transformer harness cannot prevent the agent’s own Python from performing training; the repository relies on post-hoc code, data-use, and transcript audits rather than a hard execution boundary.
- ECoG patient data are not included. Vision experiments require prepared neural data and stimuli, external agent credentials, Linux/Bubblewrap, and dataset preparation.
- One story-listening result is not reproducible from the public release because its source text is absent.
- No CI workflow was identified in the reviewed tree, and the test suites were not executed for this note.

## License and attribution

The paper is **CC BY 4.0**; the repository is **MIT** with its own copyright notices. This note is newly written archive metadata under **MITNC-1.0**. It does not relicense the paper, repository, logs, datasets, or model weights. No upstream code, logs, data, weights, or paper figures are vendored here. Preserve the paper authors, arXiv identifier, CC BY notice, and repository attribution.
