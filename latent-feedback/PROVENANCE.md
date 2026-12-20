# Provenance — `latent-feedback`

Consolidated original archive synthesis prepared on **2026-12-20**. No upstream source code, datasets, weights, checkpoints, figures, result files, or model artifacts are vendored. The papers and repositories below are linked for attribution and further reading; their rights remain under their original licenses. The Python toy module and tests are original contribution files from submission #35, with the requested second-step test assertion added during consolidation.

## Source submissions consolidated

All files changed by each source pull request were read in full. The three refs share base commit `967cd960970623ef6ca7e21725e869fd5a5addb2`; their topic-specific contents are consolidated without retaining duplicate overview sections.

| Source ref | Exact commit | Files used |
|---|---|---|
| `refs/pull/33/head` — overview | [`29980f69c41eef88228970d226bc2ed76dc180c7`](https://github.com/empero-org/intelligence-archive/commit/29980f69c41eef88228970d226bc2ed76dc180c7) | `latent-feedback/README.md`, `latent-feedback/PROVENANCE.md` |
| `refs/pull/34/head` — scaling and speculative decoding | [`d5b35f40348842a976120d0392e82608debf5b7a`](https://github.com/empero-org/intelligence-archive/commit/d5b35f40348842a976120d0392e82608debf5b7a) | `latent-feedback-scaling/README.md`, `latent-feedback-scaling/PROVENANCE.md` |
| `refs/pull/35/head` — implementation and toy code | [`a86b3d9d8c3a465aa9f69d5b411f957ca64f448a`](https://github.com/empero-org/intelligence-archive/commit/a86b3d9d8c3a465aa9f69d5b411f957ca64f448a) | `latent-feedback-implementation/README.md`, `latent-feedback-implementation/PROVENANCE.md`, `latent-feedback-implementation/latent_feedback.py`, `latent-feedback-implementation/test_latent_feedback.py`, `latent-feedback-implementation/requirements.txt` |

The original NumPy module and tests were moved under `examples/`. Commands now resolve paths from the consolidated topic directory, and `examples/requirements.txt` pins the tested NumPy version.

## Primary papers and exact version/license pins

Versioned abstract metadata and the license link displayed on each abstract page were rechecked on 2026-12-20. The source submissions' HTML/full-text verification notes are retained below. ArXiv open access itself is not treated as a reuse license.

| Claim area | Primary source | Exact version / license / verification |
|---|---|---|
| Full-bandwidth recurrence, GLU fusion, scheduled multi-pass training, and reported decoding cost | Xi Wang et al., *Full-bandwidth transformer* | [arXiv:2608.08888v2](https://arxiv.org/abs/2608.08888v2), submitted 2026-08-09; v2 dated 2026-10-01. The abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sections 3.1–3.2 and the experiments were checked in the HTML version by the source submission; this consolidation also rechecked the versioned HTML and its TeX MathML annotations for the recurrence and fusion equation. |
| Compute/data amplifier, additive feedback equation, model ladder, and reported savings | Benhao Huang et al., *Latent Feedback Is a Compute and Data Amplifier* | [arXiv:2611.20404v1](https://arxiv.org/abs/2611.20404v1), 2026-11-16. The abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The abstract and HTML sections on the recurrence, training, and scaling law were checked by the source submission; this consolidation rechecked the versioned abstract metadata/license and the additive recurrence's MathML annotation. |
| Speculative-decoding stand-ins and Feedback Shortcut | Benhao Huang, Xuezhe Ma, and Hector Liu, *Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers* | [arXiv:2611.28227v1](https://arxiv.org/abs/2611.28227v1), 2026-11-20. The abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The abstract and HTML sections on verification and correction were checked by the source submission. |
| Temporal residual, retrofit configuration, and hidden-reasoning experiment | Ziyang Cai, Xingyu Zhu, and Sanjeev Arora, *The Temporal Residual: Fast and Effective Retrofitting of Latent Feedback into Pretrained Language Models* | [arXiv:2611.29843v1](https://arxiv.org/abs/2611.29843v1), 2026-11-23. The abstract page displays the [arXiv non-exclusive distribution license 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/), not CC BY. The abstract and HTML sections 2 and 5–6 were checked by the source submission. |
| Attention Latent Feedback (ALF), cross-position read path, and reported MoE results | Xuyuan Xiong et al., *Attention Latent Feedback* | [arXiv:2611.31154v2](https://arxiv.org/abs/2611.31154v2), submitted 2026-11-23; v2 dated 2026-12-02. The abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The abstract and HTML results sections were checked by the source submission. |
| Feedback Transformer related work | Angela Fan, Thibaut Lavril, Edouard Grave, Armand Joulin, and Sainbayar Sukhbaatar, *Addressing Some Limitations of Transformers with Feedback Memory* | [arXiv:2002.09402v3](https://arxiv.org/abs/2002.09402v3), submitted 2020-02-21; v3 dated 2021-01-25. The abstract page displays the [arXiv non-exclusive distribution license 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/). The versioned abstract was checked for this consolidation's scoped related-work paragraph. |
| LRT related work | Zeyi Huang et al., *Latent Recurrent Transformer: Architecture Exploration, Training Strategies, and Scaling Behavior* | [arXiv:2605.26797v2](https://arxiv.org/abs/2605.26797v2), submitted 2026-05-26; v2 dated 2026-09-01. The abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The versioned abstract was checked for the one-forward-per-token decoding, interleaved parallel training, and reported scaling scope. |
| T²MLR related work | Ziyang Cai, Xingyu Zhu, Yihe Dong, Yinghui He, and Sanjeev Arora, *T²MLR: Transformer with Temporal Middle-Layer Recurrence* | [arXiv:2607.15178v2](https://arxiv.org/abs/2607.15178v2), submitted 2026-07-16; v2 dated 2026-07-17. The abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The versioned abstract was checked for the cached middle-layer representation, localized recurrence, and retrofit scope. |

## Implementation references and exact commit/license audit

Only links and attribution metadata are included here. No upstream implementation was executed or copied.

| Repository | Exact pin and license audit | Use and qualification |
|---|---|---|
| [xjxyys/ALF](https://github.com/xjxyys/ALF) | Commit [`384a7968b7cf7602af23a33ac26f344e81cde0b6`](https://github.com/xjxyys/ALF/tree/384a7968b7cf7602af23a33ac26f344e81cde0b6); pinned **LICENSE** is **MIT**, `Copyright (c) 2026 The Authors`. The pinned LICENSE was fetched and checked again on 2026-12-20. | Official JAX training/evaluation implementation named by the ALF paper. No code is copied here, and it is not represented as a drop-in implementation of every latent-feedback variant. |
| [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers) | Commit [`a6a46c6e02646129716da7da2542242ae0d969ca`](https://github.com/lucidrains/x-transformers/tree/a6a46c6e02646129716da7da2542242ae0d969ca); pinned **LICENSE** is **MIT**, `Copyright (c) 2020 Phil Wang`. At that commit, `x_transformers/full_bandwidth.py` has GitHub blob ID `5a2a8a928305b75b97862184f6a1f6f475340748` and size 17,715 bytes. The pinned LICENSE and file existence were checked on 2026-12-20. | Third-party implementation containing `x_transformers/full_bandwidth.py`; not represented as the paper authors' official code. No code is copied here. |
| [xidulu/Full-bandwidth-transformer](https://github.com/xidulu/Full-bandwidth-transformer) | `git ls-remote` resolved both `HEAD` and `refs/heads/master` to commit [`5ff05f5f8c37b2080104060ca04b70a0a862af6a`](https://github.com/xidulu/Full-bandwidth-transformer/tree/5ff05f5f8c37b2080104060ca04b70a0a862af6a) on 2026-12-20. The GitHub commit API records author/committer Xi Wang, timestamp `2026-10-03T15:20:16Z`, and message `add full dense transformer experiment`. The pinned [README](https://github.com/xidulu/Full-bandwidth-transformer/blob/5ff05f5f8c37b2080104060ca04b70a0a862af6a/README.md) (blob `d52f3b36003cd72b1e2c566b2c9cfe54b631a6f8`) identifies an “open sourced reproduction of Full-bandwidth transformer” for arXiv:2608.08888 based on Nanochat. The API marks the repository as a fork of `karpathy/nanochat`. The pinned [LICENSE](https://github.com/xidulu/Full-bandwidth-transformer/blob/5ff05f5f8c37b2080104060ca04b70a0a862af6a/LICENSE) (blob `72d95c190c0d14341d5b0720e28c88fb58690821`, 1,072 bytes) is **MIT License**, `Copyright (c) 2025 Andrej Karpathy`; the GitHub API also reports SPDX `MIT`. | Paper-linked implementation reference only. The fork relationship and copied Nanochat copyright notice are preserved rather than implying that the fork owner holds all upstream rights. Repository metadata, README, and LICENSE were audited; upstream source, datasets, result files, checkpoints, weights, and model artifacts were not vendored, and no upstream implementation was executed. |

## Toy code and dependency

| Item | Exact source/version/license and verification |
|---|---|
| Gated fusion equation used by `examples/latent_feedback.py` | Xi Wang et al., *Full-bandwidth transformer*, [arXiv:2608.08888v2](https://arxiv.org/abs/2608.08888v2), equation (4), CC BY 4.0 as pinned above. The HTML equation and surrounding explanation were checked by the source submission and the equation annotation was rechecked during consolidation. |
| Original toy recurrence and tests | Original code from `refs/pull/35/head`, moved to `examples/latent_feedback.py` and `examples/test_latent_feedback.py`. The recurrence test now asserts both manually calculated first and second steps. The Python implementation was written for the original contribution rather than copied from an upstream repository. |
| NumPy dependency | `examples/requirements.txt` contains `numpy==2.5.5`. NumPy is an external dependency and is not vendored; its upstream license and notices remain with the installed distribution. |

## Search and verification record

- ArXiv API searches in the source submissions on 2026-12-20 included `all:"latent feedback"`, `all:"latent-feedback"`, `all:"feedback in latent space"`, `all:"latent space feedback"`, title searches, and queries combined with `transformer`, `language`, and `pretraining`. GitHub repository and code searches included `latent-feedback`, `full-bandwidth transformer`, and `"Attention Latent Feedback"`.
- Those searches found the recent language-model cluster listed above and unrelated uses in control, communications, and robotics. They are **not a systematic priority review** and do not prove that no earlier or differently named work exists. The three explicitly requested related-work papers were separately checked by their versioned abstracts for this consolidation.
- Numerical results are reported as the authors' claims. No training run, checkpoint evaluation, upstream implementation run, or independent replication was performed for this archive contribution.
- The full-bandwidth GLU equation and the scaling paper's additive recurrence are different designs and are not substituted for one another. The related-work paragraph is deliberately limited to abstract-level architectural distinctions.

## Test record

From the consolidated latent-feedback/ directory:

```text
python -B examples/latent_feedback.py
state shape: (3, 4)
```

```text
python -B -m unittest discover -s examples -p "test_*.py" -v
test_fusion_matches_manual_equation ... ok
test_invalid_shapes_are_rejected ... ok
test_recurrence_matches_manual_first_and_second_steps ... ok
test_zero_previous_state_has_zero_value_path ... ok

Ran 4 tests
OK
```

(Abridged verbose output; timing omitted.)

Environment: **Python 3.13.17**, **NumPy 2.5.5**. The example produced a `(3, 4)` state array. All four discovered tests passed, including the manual second-step recurrence assertion. These checks validate the toy code only; no model training, benchmark, checkpoint loading, production-serving check, or upstream implementation was executed.

## Implementation caveats

- The sample implements the full-bandwidth GLU equation, not the scaling paper's additive recurrence, the temporal residual, ALF's cross-position attention read path, Feedback Transformer, LRT, or T²MLR.
- A zero initial hidden state keeps the minimal value pathway at zero. The demo therefore supplies a nonzero initial state; this is a toy-code limitation, not a claim about the papers' full model initialization.
- The linked ALF, x-transformers, and Full-bandwidth-transformer repositories remain under their own licenses and notices. Linking them does not relicense or vendor their code.
- No production serving compatibility, checkpoint compatibility, or benchmark result is asserted by the sample.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
