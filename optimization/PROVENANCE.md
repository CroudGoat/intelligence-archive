# Provenance — optimization

Corrected consolidated rewrite of archive PRs #3, #7, #9, #11, #12, and #13. Sources were checked on **2026-12-20**. This contribution contains original prose and links only; no upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored.

## Archive inputs inspected read-only

The following `refs/pull/N/head` objects were read with `git show`; the archive repository was not checked out or modified.

| PR | Ref | Head commit | Original material |
|---:|---|---|---|
| #3 | `refs/pull/3/head` | `6c9ec051f3400216e62da971d424730cf1762e7c` | `muon-optimizer/README.md`, `PROVENANCE.md` |
| #7 | `refs/pull/7/head` | `e4591e40575cff76f53e02f98ee2d1f9fdcab807` | `dust-no-backprop-pretraining/README.md`, `PROVENANCE.md` |
| #9 | `refs/pull/9/head` | `ba7a0ce2891c9ff88ff0ff9676ef1446d12c80b9` | `zeroth-order-optimization/README.md`, `PROVENANCE.md` |
| #11 | `refs/pull/11/head` | `101b903c4c25569b18217f563ac892eee3f66161` | `optimizer-benchmark/README.md`, `PROVENANCE.md` |
| #12 | `refs/pull/12/head` | `39bec377b649c98c27e180324520b6876aafc4df` | `anvil-optimizer/README.md`, `PROVENANCE.md` |
| #13 | `refs/pull/13/head` | `c4b6f9cbd79784bded9d9986385a26d31a007af7` | `cifar10-benchmark/README.md`, `PROVENANCE.md` |

## Source, version, and license pins

### Muon, speedrun, and ANVIL

| Claim area | Primary source and exact pin | License / notice |
|---|---|---|
| Muon parameter coverage, including 4-D convolutional filters; defaults; Newton–Schulz implementation | [KellerJordan/Muon](https://github.com/KellerJordan/Muon), commit [`f98f1cacc0263b04290753e32be8d498c1efc806`](https://github.com/KellerJordan/Muon/tree/f98f1cacc0263b04290753e32be8d498c1efc806), `README.md` and `muon.py` | MIT; `Copyright (c) 2024 Keller Jordan` |
| Speedrun history, Muon provenance, CIFAR-10 context, and Track-3 baseline | [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), commit [`4ea6b937337a4889b8cfe3f38a93d120048d8f71`](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71), `README.md` and `records/track_3_optimization/` | MIT; `Copyright (c) 2024 Keller Jordan` |
| Original Muon announcement | Keller Jordan X thread, 2024-10-04, <https://x.com/kellerjordan0/status/1842300916864844014>; accessed 2026-12-20 | No reuse license asserted; linked only |
| Muon writeup | <https://kellerjordan.github.io/posts/muon/>; accessed 2026-12-20 | No reuse license asserted; linked only |
| Large-batch and muP evidence | Essential AI, “Practical Efficiency of Muon for Pretraining,” [arXiv:2505.02222v4](https://arxiv.org/html/2505.02222v4) | HTML version states **CC BY 4.0** |
| Moonlight scaling, weight decay, update scaling, distributed Muon | Liu et al., “Muon is Scalable for LLM Training,” [arXiv:2502.16982v1](https://arxiv.org/html/2502.16982v1) | HTML version states **CC BY-NC-ND 4.0**; no figures or substantial text copied |
| Newton–Schulz / spectral-norm background | Bernstein & Newhouse, “Old Optimizer, New Norm: An Anthology,” [arXiv:2409.20325v2](https://arxiv.org/html/2409.20325v2) | HTML version states **arXiv.org perpetual non-exclusive license** |
| Polar Express | “The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm,” [arXiv:2505.16932v5](https://arxiv.org/html/2505.16932v5) | HTML version states **arXiv.org perpetual non-exclusive license** |
| NorMuon | “NorMuon: Making Muon more efficient and scalable,” [arXiv:2510.05491v1](https://arxiv.org/html/2510.05491v1) | HTML version states **CC BY 4.0** |
| ANVIL2 record statistics, 1,194 steps, ablations, and optimizer code | Upstream PR #360, merged 2026-09-28; merge [`f9b6266f0b0aa3f4316b86394bce9304c84afdf8`](https://github.com/KellerJordan/modded-nanogpt/commit/f9b6266f0b0aa3f4316b86394bce9304c84afdf8), head `4f5270e5753b432a10d012bef3b2c4ca2d933707`; `records/track_1_short/2026-08-30_ANVIL2/README.md` and `train_gpt.py` | modded-nanogpt is MIT; PR #360 supersedes PR #349 |

### Zeroth-order methods

| Claim area | Primary source and exact pin | License / notice |
|---|---|---|
| SPSA/MeZO estimator, Gaussian versus inverse perturbation, memory and fine-tuning results | Malladi et al., [arXiv:2305.17333v3](https://arxiv.org/html/2305.17333v3) | HTML version states **arXiv.org perpetual non-exclusive license** |
| MeZO implementation and license | [princeton-nlp/MeZO](https://github.com/princeton-nlp/MeZO), commit [`552cb1b710767f9a6e1dc8f9645d7640376f9941`](https://github.com/princeton-nlp/MeZO/tree/552cb1b710767f9a6e1dc8f9645d7640376f9941) | **MIT**; `Copyright (c) 2021 Princeton Natural Language Processing` |
| MeZO-SVRG control variates, prompt-free fine-tuning, and reported efficiency | Gautam et al., [arXiv:2404.08080v1](https://arxiv.org/html/2404.08080v1) | HTML version states **CC BY 4.0** |
| MeZO-SVRG implementation and license | [amazon-science/mezo_svrg](https://github.com/amazon-science/mezo_svrg), commit [`002e156ba7efa0f4309a0c2c13f0c618b88c1830`](https://github.com/amazon-science/mezo_svrg/tree/002e156ba7efa0f4309a0c2c13f0c618b88c1830) | **Apache-2.0**; see the NOTICE and third-party notices below |
| EGGROLL mechanics, integer-RNN pretraining, and qualified RWKV-7/GRPO results | Sarkar et al., “Evolution Strategies at the Hyperscale,” [arXiv:2511.16652v2](https://arxiv.org/html/2511.16652v2) | HTML version states **CC BY 4.0** |
| Activation/node perturbation and activity-perturbed forward gradients | Dalm, van Gerven & Ahmad, “Node Perturbation Can Effectively Train Multi-Layer Neural Networks,” [arXiv:2310.00965v8](https://arxiv.org/html/2310.00965v8) | HTML version states **arXiv.org perpetual non-exclusive license** |
| SPSA perturbation-distribution background | Li, Xia & Xu, [arXiv:2203.03075v1](https://arxiv.org/html/2203.03075v1) | HTML version states **CC BY 4.0** |
| Non-Bernoulli SPSA perturbations | Xumeng Cao, [arXiv:1405.0769v1](https://arxiv.org/abs/1405.0769v1) | Abstract page only; arXiv open access is not treated as a reuse license |
| ZO variance and dimension dependence | Liu et al., “A Primer on Zeroth-Order Optimization in Signal Processing and Machine Learning,” [arXiv:2006.06224v2](https://arxiv.org/html/2006.06224v2) | HTML version states **arXiv.org perpetual non-exclusive license** |

### DUST

| Claim area | Primary source and exact pin | License / notice |
|---|---|---|
| DUST method, SGD/Adam results, fitted limits, scaling, and EGGROLL extrapolation | Dahal, Mandal, Gülbahar & Vegesna, “Dust: Pretraining Transformers Without Backpropagation,” [published HTML, October 2026](https://qlabs.sh/research/dust); checked 2026-12-20; content SHA-256 [`ce2911ff87b44e8d9b8deb3e9d77bb59ff17a4f4db41408915d22a6d462f26a1`](https://qlabs.sh/research/dust) | No license notice found on the page; linked and attributed only |
| Minimal implementation, model/data populations, fixed tokenizer, and dependencies | [qlabs-eng/dust](https://github.com/qlabs-eng/dust), commit [`b20f7c03eac630b6441ba6f254128c1761dc45ad`](https://github.com/qlabs-eng/dust/tree/b20f7c03eac630b6441ba6f254128c1761dc45ad); `requirements.txt`: `torch==2.10.0`, `tokenizers==0.23.1`, `datasets==4.8.4` | **MIT**; `Copyright (c) 2026 The DUST Authors` |

### Track 3 and CIFAR-10

| Claim area | Primary source and exact pin | License / notice |
|---|---|---|
| Track definition, fixed setup, result history, and baseline trainer | modded-nanogpt commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71`, `records/track_3_optimization/README.md` and `train_gpt_simple.py` | MIT; `Copyright (c) 2024 Keller Jordan` |
| Record #46, eight logs, Tail-EMA/raw results, and submission code | PR #328, merged 2026-06-21; valid merge [`aa72e21ceaa40f583af6df4b03593628e7d84777`](https://github.com/KellerJordan/modded-nanogpt/commit/aa72e21ceaa40f583af6df4b03593628e7d84777), head `a855e31119d7085f8478237942a442c999e29f73`; parents `7b447fb04a16aa12703d538cbc251a3e083e495a` and `a855e31119d7085f8478237942a442c999e29f73`; `records/track_3_optimization/results/20260619_cwd_rowfloor_tailema/` | modded-nanogpt is MIT; logs and source are linked, not vendored |
| Track-1 timing used only for the rough per-step comparison | ANVIL2 record README at merge `f9b6266f0b0aa3f4316b86394bce9304c84afdf8`: 39.914 s and 1,194 trained steps | modded-nanogpt is MIT |
| Airbench records, environment, Muon design context, and convolutional-filter update | [KellerJordan/cifar10-airbench](https://github.com/KellerJordan/cifar10-airbench), commit [`4c1b6d1e3889b037efadcfd5c0ea65b246592362`](https://github.com/KellerJordan/cifar10-airbench/tree/4c1b6d1e3889b037efadcfd5c0ea65b246592362), `README.md` and `airbench94_muon.py`; `torch==2.4.1` | **MIT**; `Copyright (c) 2024 Keller Jordan` |
| Separate faster CIFAR-10 claim | [hiverge/cifar10-speedrun](https://github.com/hiverge/cifar10-speedrun), commit [`06c60727547042c847d919c5848e807e8119d582`](https://github.com/hiverge/cifar10-speedrun/tree/06c60727547042c847d919c5848e807e8119d582), `README.md` | GitHub API reports MIT, but the pinned `LICENSE` begins `Copyright (c) 2018 The Python Packaging Authority`; README claim linked only, no code copied |

FineWeb and CIFAR-10 are named only as benchmark inputs. No dataset artifact is included, and no dataset license is asserted by this contribution.

## Verification details

### Track-3 log recomputation

The eight `A40_seed{0..7}_*.txt` logs in the record-#46 directory at merge `aa72e21ceaa40f583af6df4b03593628e7d84777` were parsed for `step`, `val_loss`, and `val_ema_loss`. For each requested step, the archive calculation used the arithmetic mean over all eight seeds and `(3.28 − mean) · √8`.

| Readout | Step | Recomputed mean | Recomputed statistic |
|---|---:|---:|---:|
| Tail-EMA | 2,685 | 3.278630 | 0.003875 |
| Tail-EMA | 2,690 | 3.27832875 | 0.00472701 |
| Raw | 2,690 | 3.2824275 | −0.00686601 |
| Raw | 2,730 | 3.27873625 | 0.00357442 |
| Raw | 2,735 | 3.278345 | 0.00468105 |

Seed 0 at step 2,690 is raw `3.28208` versus EMA `3.27795`. The recomputation checks the log arithmetic only; it does not rerun training or independently certify the upstream runs.

### Microbatch and arithmetic checks

- In the record script at merge `aa72e21ceaa40f583af6df4b03593628e7d84777`, [`batch_size` and `mbs`](https://github.com/KellerJordan/modded-nanogpt/blob/aa72e21ceaa40f583af6df4b03593628e7d84777/records/track_3_optimization/results/20260619_cwd_rowfloor_tailema/train_gpt.py#L715-L717) give 524,288 global tokens per optimizer step and 65,536 tokens per microbatch. There are eight global microbatches. With `world_size = 2`, each rank processes 262,144 tokens, hence **four backward calls per rank per recorded optimizer step**; with `world_size = 8`, it would be one per rank. The [microbatch loop and optimizer step](https://github.com/KellerJordan/modded-nanogpt/blob/aa72e21ceaa40f583af6df4b03593628e7d84777/records/track_3_optimization/results/20260619_cwd_rowfloor_tailema/train_gpt.py#L950-L964) confirm the calls precede `opt.step()`.
- Step reduction: `(3250 − 2690) / 3250 = 0.172307…`, reported as **17.2%**. The separate same-hardware A40 comparison in the record is 2,755 → 2,690 (65 steps).
- Rough wall-clock ratio: `39.914 / 1194 = 0.0334256 s/step`; `3.68 / 0.0334256 ≈ 110`. The numerator is the Track-3 log scale on 2×A40 and the denominator is the Track-1 record on 8×H100, so this is not a controlled same-hardware ratio.
- Muon code check: [`muon.py`](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py#L15-L40) asserts `G.ndim >= 2` and explicitly flattens 4-D updates “for the case of conv filters”; the [parameter grouping](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py#L152-L160) uses `p.ndim >= 2`.
- DUST Adam check: Figure 3 of the pinned DUST HTML reports DUST's fitted limit **5.248**, interval **5.168–5.304**, versus backprop **5.361**, and states that the estimate works with modern optimizers. This corrects the earlier categorical Adam caveat without turning the fitted limit into a measured infinite-population result.
- EGGROLL scope check: section 6.3 and the abstract of arXiv:2511.16652v2 support “competitive with GRPO” for specific post-training experiments, not universal RWKV-7 superiority or equivalence.

## Third-party notices

- **MIT repositories:** the pinned Muon, modded-nanogpt, and cifar10-airbench license files carry `Copyright (c) 2024 Keller Jordan`; qlabs-eng/dust carries `Copyright (c) 2026 The DUST Authors`; princeton-nlp/MeZO carries `Copyright (c) 2021 Princeton Natural Language Processing`. Their full permission and warranty notices remain at the pinned `LICENSE` files linked above.
- **Apache-2.0 / MeZO-SVRG:** the pinned [NOTICE](https://github.com/amazon-science/mezo_svrg/blob/002e156ba7efa0f4309a0c2c13f0c618b88c1830/NOTICE) says `Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.` The pinned [THIRD_PARTY_LICENSES](https://github.com/amazon-science/mezo_svrg/blob/002e156ba7efa0f4309a0c2c13f0c618b88c1830/THIRD_PARTY_LICENSES) additionally carries the MeZO MIT notice and Apache-2.0 notices for `modeling_opt.py` (`Copyright 2022 The Fairseq Authors and The HuggingFace Inc. team`) and `modeling_roberta.py` (`Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team`; `Copyright (c) 2018, NVIDIA CORPORATION`). No upstream files are vendored; these notices are preserved by exact link.
- **hiverge/cifar10-speedrun:** GitHub metadata reports MIT, while the pinned license text begins with the Python Packaging Authority copyright line quoted above. This contribution copies no code or figures from that repository. Any future code reuse should first resolve that notice discrepancy upstream.
- **Papers:** the source table records the license notice displayed on each pinned arXiv HTML version where available. ArXiv open access itself is not treated as a reuse license. No paper figures or substantial text are copied.

## Verification limits and unresolved issues

- Track 3's “one forward-backward pass per step” wording needs upstream clarification for the 2×A40 record configuration: the shipped code performs four microbatch backward calls per rank before each recorded optimizer step. This contribution makes that accounting explicit rather than declaring the result either compliant or invalid.
- ANVIL's map-derivation/envelope claims remain README-level. No standalone ANVIL paper or repository was found in the searched sources; this is not proof that none exists. One of the 18 certification legs is ledger-only.
- No optimizer training was rerun for this archive. MeZO, MeZO-SVRG, EGGROLL, DUST, Moonlight, ANVIL, Airbench, and hiverge results are attributed upstream claims. Only the Track-3 log statistics were recomputed.
- Spall's 1992/1998 SPSA papers and the classical lower-bound primaries were not fetched. Their details are cited through MeZO, Cao, and the ZO primer rather than presented as independently checked primary sources.
- The hiverge 94.02% / 1.98 s logs were not audited, the 96% CIFAR-10 global status remains unverified, and its license-notice discrepancy should be reviewed before any future code reuse.
- The systems cross-link is `../language-model-training/nanogpt-speedrun/README.md`, supplied by the separate speedrun rewrite in the nested training umbrella.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
