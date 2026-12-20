# Classic energy-based models for language

*Corrected contribution for PR #24, based on `refs/pull/24/head` and the verified EBM source audit. Original notes for the Intelligence Archive; no upstream code, datasets, weights, checkpoints, or model artifacts are vendored. EBFT is kept separately in `../energy-based-fine-tuning/`. See `PROVENANCE.md` for exact versions, licenses, and deferred items.*

## Scope and taxonomy

Classic sequence-level EBMs assign an energy to a whole sequence or candidate text and may be trained with contrastive or noise-contrastive estimation and sampled with MCMC, Langevin dynamics, or importance sampling. This folder distinguishes **generation/sampling** from **scoring/reranking/cloze modeling** and from **preference/reward modeling**. It does not treat EBFT's feature-matching fine-tuning as one of these classic training pipelines.

**License caution:** an arXiv non-exclusive record is not a Creative Commons reuse license. The exact arXiv, published-version, and code-license notes are kept in `PROVENANCE.md`.

## Generation and sampling

- **Residual EBMs for text — Bakhtin et al.** *Residual Energy-Based Models for Text* (Anton Bakhtin et al., [arXiv:2004.10188v2](https://arxiv.org/abs/2004.10188v2); [JMLR](https://jmlr.org/papers/v22/20-326.html)) studies a globally normalized, sequence-level energy/discriminator correction to an autoregressive language model. The related ICLR paper, *Residual Energy-Based Models for Text Generation* (Yuntian Deng et al., [arXiv:2004.11714v1](https://arxiv.org/abs/2004.11714v1)), describes training in the residual of a pretrained language model with noise-contrastive estimation and generation by importance sampling. The arXiv record notes substantial text overlap; these are related versions, not two independent methods.

- **COLD decoding.** *COLD Decoding: Energy-based Constrained Text Generation with Langevin Dynamics* (Lianhui Qin et al., [arXiv:2202.11705v3](https://arxiv.org/abs/2202.11705v3); [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/3e25d1aff47964c8409fd5c8dc0438d7-Abstract-Conference.html)) expresses constraints through an energy function and uses Langevin dynamics for constrained generation, including with off-the-shelf left-to-right language models without task-specific fine-tuning. **It is Qin et al., not Du et al.**

- **Mix and Match.** *Mix and Match: Learning-free Controllable Text Generation using Energy Language Models* (Fatemehsadat Mireshghallah et al., [arXiv:2203.13299v2](https://arxiv.org/abs/2203.13299v2); [ACL 2022](https://aclanthology.org/2022.acl-long.31/)) combines scores from pretrained black-box models for controllable generation without fine-tuning them, using Metropolis–Hastings sampling. It is a generation/control method, not merely a candidate reranker.

- **EDLM.** *Energy-Based Diffusion Language Models for Text Generation* (Minkai Xu et al., [arXiv:2410.21357v4](https://arxiv.org/abs/2410.21357v4); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/535baca36883a4e0450423b26b150a48-Abstract-Conference.html)) concerns energy-based diffusion language modeling for text generation. **It is Xu et al., not Du et al.**

- **Faithful MCMC.** *Principled Gradient-based Markov Chain Monte Carlo for Text Generation* (Li Du et al., [arXiv:2312.17710v1](https://arxiv.org/abs/2312.17710v1)) presents a principled gradient-based MCMC approach for text generation and addresses sampling from the intended distribution. This is a generation/sampling method, not a preference or reward model; no blanket faithfulness guarantee is inferred beyond the paper.

## Scoring, cloze, and reranking

- **Energy-based reranking.** *Energy-Based Reranking: Improving Neural Machine Translation Using Energy-Based Models* (Sumanta Bhattacharyya et al., [arXiv:2009.13267v4](https://arxiv.org/abs/2009.13267v4); [ACL-IJCNLP 2021](https://aclanthology.org/2021.acl-long.349/)) uses energy scores to rerank neural-machine-translation candidates. It is a scoring/reranking method, not a generative training recipe or a preference model.

- **Electric.** *Pre-Training Transformers as Energy-Based Cloze Models* (Kevin Clark et al., [arXiv:2012.08561v1](https://arxiv.org/abs/2012.08561v1); [EMNLP 2020](https://aclanthology.org/2020.emnlp-main.20/)) trains transformers as energy-based cloze models. It belongs with cloze/scoring/reranking work, **not** with preference/reward models; it should not be described as the same method as Hong et al. or EBRM.

## General background only

- **Dawid–LeCun EBM survey.** *Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence* (Anna Dawid and Yann LeCun, [arXiv:2306.02572v1](https://arxiv.org/abs/2306.02572v1); [DOI](https://doi.org/10.1088/1742-5468/ad292b)) is a **general latent-variable EBM survey**, not a text-specific survey and not evidence for a text-specific Dawid–LeCun citation.

## Deferred or unresolved items

- **Du–Mordatch text-specific mapping:** not verified. No intended text citation is assigned here; general Du–Mordatch candidates must not be guessed into that role.
- **Hong et al.:** *Energy-Based Preference Model Offers Better Offline Alignment than the Bradley-Terry Preference Model* (arXiv:2412.13862) is identified by the audit as **CC BY-NC-ND 4.0**. It is deferred because the published terms remain restrictive/unverified; no methodological note is included.
- **EBRM:** *Energy-Based Reward Models for Robust Language Model Alignment* (Lochab and Zhang, arXiv:2504.13134) is deferred. The arXiv record is non-exclusive, no root license was detected in the code repository, and the COLM landing page remains unresolved.

The audit's license distinctions apply to the specific versions and published pages listed in `PROVENANCE.md`; they are not transferred automatically between arXiv, publisher, and code versions.
