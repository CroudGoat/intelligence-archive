# Provenance — `looped-transformers`

Original consolidated archive synthesis prepared on **2026-12-20**. This file records sources, pins, licenses, and verification limits; it does not report new training or replication.

## Consolidation inputs

The complete topic files from both requested Git refs were used:

| Git ref | Exact commit | Topic files consolidated |
|---|---|---|
| `refs/pull/41/head` | `14c72abbf7f70e826d8de9e4d3ba7a06d0dc3851` | `looped-transformers/README.md` and `looped-transformers/PROVENANCE.md` |
| `refs/pull/42/head` | `cbd69a58e3517a466101d21492471fa0095addc0` | `looped-training-scaling/README.md` and `looped-training-scaling/PROVENANCE.md` |

The consolidated README merges the architecture overview, training/scaling, stability, critical/serving results, and evaluation guidance. This file is the single implementation/provenance register; repeated source text is not duplicated here.

## Primary sources and exact pins

Unless a row gives a more specific verification note, the abstract-page license and any listed HTML checks are carried forward from the two source submissions, which record checks on 2026-12-20.

| Claim area | Primary source | Exact version / license / verification |
|---|---|---|
| Recurrent depth and adaptive halting | Dehghani et al., *Universal Transformers* | [arXiv:1807.03819v3](https://arxiv.org/abs/1807.03819v3), v3 dated 2019-03-05. Abstract page displays **arXiv non-exclusive distribution**. |
| Feedback memory across positions and layers | Fan et al., *Addressing Some Limitations of Transformers with Feedback Memory* | [arXiv:2002.09402v3](https://arxiv.org/abs/2002.09402v3), v3 dated 2021-01-25. Abstract page displays **arXiv non-exclusive distribution**. |
| Looped transformers as programmable computers | Giannou et al., *Looped Transformers as Programmable Computers* | [arXiv:2301.13196v1](https://arxiv.org/abs/2301.13196v1), v1 dated 2023-01-30. Abstract page displays **arXiv non-exclusive distribution**. |
| Recurrent-depth architecture and test-time compute | Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | [arXiv:2502.05171v2](https://arxiv.org/abs/2502.05171v2), v2 dated 2025-02-17. Abstract page displays **arXiv non-exclusive distribution**. For this consolidation, HTML Section 3.1 was checked on 2026-12-20 and explicitly attributes the prelude/core-recurrent-block/coda organization to Geiping et al. |
| Ouro looped language models and depth allocation | Zhu et al., *Scaling Latent Reasoning via Looped Language Models* | [arXiv:2510.25741v6](https://arxiv.org/abs/2510.25741v6), v6 dated 2026-10-11. The abstract page displays **CC BY-SA 4.0**, with a link to [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/); this license link was re-checked on 2026-12-20. The v6 HTML URL returned HTTP 404, so experimental claims remain limited to the verified abstract record. |
| Iso-depth recurrence-equivalence law | Schwethelm et al., *How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models* | [arXiv:2604.21106v4](https://arxiv.org/abs/2604.21106v4), v4 dated 2026-10-28. Abstract page displays **CC BY 4.0**. Abstract and HTML methodology/results were checked in the source submissions. |
| Forward/backward loops and truncated BPTT | Xiong et al., *Truncate or Not? A Scaling Study of Looped Transformers with Truncated Backpropagation* | [arXiv:2610.26030v2](https://arxiv.org/abs/2610.26030v2), v2 dated 2026-10-20. Abstract page displays **CC BY 4.0**. Abstract and HTML sections 3–7 and appendices on FLOPs/training were checked in the source submissions. |
| Stable looped architecture and test-time scaling | Prairie et al., *Parcae: Scaling Laws For Stable Looped Language Models* | [arXiv:2604.12946v1](https://arxiv.org/abs/2604.12946v1), v1 dated 2026-04-14. Abstract page displays **CC BY 4.0**. Abstract and HTML stability/scaling sections were checked in the source submissions. |
| LRT architecture and interleaved parallel training | Huang et al., *Latent Recurrent Transformer: Architecture Exploration, Training Strategies, and Scaling Behavior* | [arXiv:2605.26797v2](https://arxiv.org/abs/2605.26797v2), v2 dated 2026-09-01. Abstract page displays **CC BY 4.0**. Abstract and HTML architecture/training/results sections were checked in the source submissions. |
| Temporal middle-layer recurrence | Cai et al., *T2MLR: Transformer with Temporal Middle-Layer Recurrence* | [arXiv:2607.15178v2](https://arxiv.org/abs/2607.15178v2), v2 dated 2026-07-17. Abstract page displays **CC BY 4.0**. |
| Retrofitted recurrence, initialization, curriculum, and data mixtures | McLeish et al., *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence* | [arXiv:2511.07384v1](https://arxiv.org/abs/2511.07384v1), v1 dated 2025-11-10. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML training sections were checked in the source submissions. |
| Looped latent reasoning and parallel supervision | Fan et al., *Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers* | [arXiv:2606.31779v2](https://arxiv.org/abs/2606.31779v2), v2 dated 2026-07-13. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML method/results sections were checked in the source submissions. |
| Parallel nonlinear-RNN training | Danieli et al., *ParaRNN: Unlocking Parallel Training of Nonlinear RNNs for Large Language Models* | [arXiv:2510.21450v2](https://arxiv.org/abs/2510.21450v2), v2 dated 2025-11-03. Abstract page displays **CC BY 4.0**. Abstract and HTML method/results sections were checked in the source submissions. This paper license is separate from the Apple code license below. |
| Selective latent iterations / Think-at-Hard | Fu et al., *Think-at-Hard: Dynamic Looped Transformers for Improved Reasoning* | [arXiv:2511.08577v4](https://arxiv.org/abs/2511.08577v4), v4 dated 2026-08-28. Abstract page displays **arXiv non-exclusive distribution**. Used for the implementation map and adaptive-depth context. |
| Full-bandwidth multi-pass latent feedback | Wang et al., *Full-bandwidth transformer* | [arXiv:2608.08888v2](https://arxiv.org/abs/2608.08888v2), v2 dated 2026-10-01. Abstract page displays **CC BY 4.0**. |
| Latent-feedback compute/data scaling | Huang et al., *Latent Feedback Is a Compute and Data Amplifier* | [arXiv:2611.20404v1](https://arxiv.org/abs/2611.20404v1), v1 dated 2026-11-16. Abstract page displays **CC BY 4.0**. |
| Attention Latent Feedback | Xiong et al., *Attention Latent Feedback* | [arXiv:2611.31154v2](https://arxiv.org/abs/2611.31154v2), v2 dated 2026-12-02. Abstract page displays **CC BY 4.0**. |
| Latent two-hop/compositionality critique | Chandradevan & Ghosh, *Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning* | [arXiv:2612.17704v1](https://arxiv.org/abs/2612.17704v1), v1 dated 2026-12-10. Abstract page displays **CC BY 4.0**. |
| Pruning costs in looped language models | Nain et al., *The Cost of Pruning Looped Language Models* | [arXiv:2612.20448v1](https://arxiv.org/abs/2612.20448v1), v1 dated 2026-12-13. Abstract page displays **arXiv non-exclusive distribution**. |
| Channel dominance and looped dynamics | Wang & Xu, *The Dynamics of Channel Dominance in Looped Transformers* | [arXiv:2612.21667v2](https://arxiv.org/abs/2612.21667v2), v2 dated 2026-12-17. Abstract page displays **arXiv non-exclusive distribution**. |
| Shallow-prefill KV reuse / SinkLoop | Zhang et al., *SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language Models* | [arXiv:2612.26528v2](https://arxiv.org/abs/2612.26528v2), v2 dated 2026-12-17. Abstract page displays **arXiv non-exclusive distribution**. Used for serving caveats and implementation provenance; this paper license is separate from the Apache-2.0 code license below. |

## Implementation references and license status

Every repository below is pinned to a full commit. On 2026-12-20, the named license file was read at that pin for this consolidation; GitHub license metadata was not treated as a substitute for the file. No upstream repository code is copied into this folder.

| Project | Repository and exact commit | License / verification note |
|---|---|---|
| Recurrent-depth pretraining | [seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining), `1ea7220ec7eb42d13e89db0663df254d0bcdc28e` | **Apache-2.0**; pinned `LICENSE` checked. Paper-linked pretraining/inference code. |
| Retrofitted recurrence | [mcleish7/retrofitting-recurrence](https://github.com/mcleish7/retrofitting-recurrence), `e21042a6f4708b9f1ad2ca1f767948debe5a9289` | **Apache-2.0**; pinned `LICENCE` (British spelling) checked. Paper-linked code. |
| Think-at-Hard | [thu-nics/TaH](https://github.com/thu-nics/TaH), `78ddf9a2c25713fced03a736c5746161f6ee590c` | **Apache-2.0**; pinned `LICENSE` checked. The repository description names an ICML'26 title, so precise paper-version correspondence still needs checking. |
| Iso-depth scaling | [kschwethelm/looped-lm-scaling](https://github.com/kschwethelm/looped-lm-scaling), `46d8cc8fc71b4181e5171e8b42d8e5273e4f6c9a` | **MIT**, `Copyright (c) 2026 Kristian Schwethelm`; pinned `LICENSE` checked. Paper-linked code. |
| LOTUS | [yingfan-bot/lotus](https://github.com/yingfan-bot/lotus), `eb77e2f7909c5006f58ff0ad7cd6629b942caa9e` | **MIT**, `Copyright (c) 2026 The Authors`; pinned `LICENSE` checked. Paper-linked code. |
| ParaRNN | [apple-aiml-research/ml-pararnn](https://github.com/apple-aiml-research/ml-pararnn), `513d75dade40843bb27ac4a521969997188b5459` | **Apple custom license; All Rights Reserved**, not MIT/Apache. The pinned [LICENSE](https://github.com/apple-aiml-research/ml-pararnn/blob/513d75dade40843bb27ac4a521969997188b5459/LICENSE) begins `Copyright (C) 2025 Apple Inc. All Rights Reserved.` and grants a personal, non-exclusive license subject to its notice and disclaimer. The pinned [README](https://github.com/apple-aiml-research/ml-pararnn/blob/513d75dade40843bb27ac4a521969997188b5459/README.md) identifies arXiv:2510.21450; the source submissions record that the paper's `apple/ml-pararnn` link redirects here. GitHub `NOASSERTION` metadata does not describe this custom license. |
| Parcae | [sandyresearch/parcae](https://github.com/sandyresearch/parcae), `4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062` | **MIT**, `Copyright (c) 2026 Hayden Prairie`; pinned `LICENSE` checked. **Official-linkage caveat resolved:** the pinned [README](https://github.com/sandyresearch/parcae/blob/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062/README.md) names *Parcae: Scaling Laws For Stable Looped Language Models* and its authors, links arXiv:2604.12946, gives the `SandyResearch/parcae` clone URL, and states that the `runs/` sweep scripts reproduce the paper's scaling-law experiments. The repository is therefore paper-linked by its own project README, not merely found through search. |
| SinkLoop | [Joey-Zhang04/SinkLoop](https://github.com/Joey-Zhang04/SinkLoop), `033e155f2f12bb2293e9cbef507699d61e4ee71f` | **Apache-2.0**, `Copyright 2026 SinkLoop Authors`. The pinned [LICENSE](https://github.com/Joey-Zhang04/SinkLoop/blob/033e155f2f12bb2293e9cbef507699d61e4ee71f/LICENSE) contains the Apache License Version 2.0 notice, and the pinned [README](https://github.com/Joey-Zhang04/SinkLoop/blob/033e155f2f12bb2293e9cbef507699d61e4ee71f/README.md) also states Apache 2.0. This actual-license check supersedes the source submissions' unresolved GitHub `NOASSERTION` caveat. No upstream checkpoint or other model artifact is vendored. |
| Attention Latent Feedback | [xjxyys/ALF](https://github.com/xjxyys/ALF), `384a7968b7cf7602af23a33ac26f344e81cde0b6` | **MIT**, `Copyright (c) 2026 The Authors`; pinned `LICENSE` checked. ALF authors' JAX implementation. |
| Third-party full-bandwidth implementation | [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers), `a6a46c6e02646129716da7da2542242ae0d969ca` | **MIT**, `Copyright (c) 2020 Phil Wang`; pinned `LICENSE` checked. Third-party implementation, not represented as the full-bandwidth paper authors' official release. |

Paper and repository licenses are separate: a paper's CC license does not relicense linked code, data, weights, or checkpoints, and a repository license does not relicense its paper. Commit pins identify inspected revisions; they do not assert current maintenance or that upstream code was executed for this contribution.

## Verification and interpretation notes

- ArXiv abstract/HTML pages and GitHub files were checked on 2026-12-20 as recorded above. ArXiv open access is not a reuse license, and GitHub license metadata is not a substitute for reading the actual license file.
- The Ouro correction is limited to the v6 abstract's displayed **CC BY-SA 4.0** license. Its HTML full text remains unavailable, so no unseen architecture or experimental details are asserted.
- The README retains the source submissions' qualifications: the scaling laws are not interchangeable, Xiong's truncation conclusion is conditional, Parcae/LRT evidence is setup-specific, and recent critique/serving papers are not universal verdicts.
- Searches covered looped/recurrent/latent-feedback transformer titles, bibliographies of the primary papers, arXiv records, and GitHub implementation links. This is a targeted map, not a systematic review or proof of priority.
- `examples/loop_recurrence_demo.py` is original standard-library Python, not upstream code. It was run with Python 3.13.17 on 2026-12-20; its assertions check that `(T,B)=(8,8)` costs 24 units and `(8,3)` costs 14 units, saving 10 relative to full BPTT. The units are simplified accounting, not measured FLOPs or latency.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
