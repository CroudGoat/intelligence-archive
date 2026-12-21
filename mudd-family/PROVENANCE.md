# Provenance and verification record

## Contribution rights and reuse

- **Contribution date:** 2026-12-21.
- **Baseline:** `origin/main` at commit
  `1a4bad084ef81408efe9285ea57f7fa086e55203`. The baseline checkout was
  inspected read-only and remained at that commit with a clean status. No
  baseline checkout, Git ref, pull request, or sibling directory was modified.
- **Files in this contribution:** `README.md`, this `PROVENANCE.md`, the
  original standard-library files under `examples/`, and `NOTICE.md`, a verbatim
  copy of the archive license at baseline commit `1a4bad084ef81408efe9285ea57f7fa086e55203`
  (SHA-256 `695d0b6adac688d3474c6cdc69afed3bb32561dbcef7294e2788256578be7927`).
- **Original material:** newly written explanatory prose, equations, toy
  implementation, and tests were prepared for this contribution. No upstream
  artifacts are vendored. This is not a legal determination of non-derivation
  or adaptation clearance. Remote source and configuration text was inspected
  only to verify claims; it was not copied into this topic.
- **Maintainer authorization (2026-12-21):** this new original research
  contribution is authorized for contribution under the archive's MITNC-1.0
  license. The authorization covers the original contribution, not a
  relicensing of third-party papers, code, models, or data.

## Primary source register

Each row gives the exact version inspected, the versioned abstract and HTML
links, and the license displayed by that versioned arXiv abstract. “Nonexclusive”
means the arXiv non-exclusive distribution license 1.0, not a Creative Commons
open reuse license. HTML is experimental on arXiv; where a section was not
needed for a claim, the abstract was sufficient.

| # | Exact primary source and version | Versioned links | License and use in this note |
|---|---|---|---|
| 1 | Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan, *MUDDFormer: Breaking Residual Bottlenecks in Transformers via Multiway Dynamic Dense Connections*. v1 submitted 2025-02-13; **v2 revised 2025-05-28**. | [arXiv:2502.12170v2](https://arxiv.org/abs/2502.12170v2); [HTML v2](https://arxiv.org/html/2502.12170v2) | **CC BY 4.0**. Main mechanism, initialization, training, inference, evaluations, and ablations. Relevant HTML sections were checked. |
| 2 | Mario Prignano and colleagues, *Limite 1B - Violetto: Technical Report*. **v1 submitted 2026-10-14**. | [arXiv:2611.21646v1](https://arxiv.org/abs/2611.21646v1); [HTML v1](https://arxiv.org/html/2611.21646v1) | **CC BY 4.0**. The verified sparse-MUDD-style configuration, architecture, training/post-training, inference, evaluations, and limitations. The maintainer confirmed on 2026-12-21 that this is the intended “Limette 1” reference; the spelling difference is documented. The arXiv identifier prefix and submission date are distinct metadata: both the abstract and submission history report 2026-10-14, so the date is retained rather than inferred from the `2611` prefix. See the [submission-history section](https://arxiv.org/abs/2611.21646v1#submission-history). |
| 3 | Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan, *Improving Transformers with Dynamically Composable Multi-Head Attention*. v1 submitted 2024-05-14; **v2 revised 2024-06-04**. | [arXiv:2405.08553v2](https://arxiv.org/abs/2405.08553v2); [HTML v2](https://arxiv.org/html/2405.08553v2) | **CC BY 4.0**. Dynamically Composable Multi-Head Attention (DCMHA) expansion and the distinction between dynamic attention-matrix composition and MUDD residual aggregation. |
| 4 | Matteo Pagliardini, Amirkeivan Mohtashami, Francois Fleuret, Martin Jaggi, *DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging*. v1 submitted 2024-02-04; **v2 revised 2024-03-21**. | [arXiv:2402.02622v2](https://arxiv.org/abs/2402.02622v2); [HTML v2](https://arxiv.org/html/2402.02622v2) | **arXiv nonexclusive**. Static Depth-Weighted-Average baseline and its distinction from dynamic multiway MUDD. |
| 5 | Defa Zhu and colleagues, *Hyper-Connections*. v1 submitted 2024-09-29; **v3 revised 2025-03-18**. | [arXiv:2409.19606v3](https://arxiv.org/abs/2409.19606v3); [HTML v3](https://arxiv.org/html/2409.19606v3) | **arXiv nonexclusive**. Expanded residual streams and static/dynamic depth/width connections. |
| 6 | Zhenda Xie and colleagues, *mHC: Manifold-Constrained Hyper-Connections*. v1 submitted 2025-12-31; **v2 revised 2026-01-05**. | [arXiv:2512.24880v2](https://arxiv.org/abs/2512.24880v2); [HTML v2](https://arxiv.org/html/2512.24880v2) | **arXiv nonexclusive**. Manifold projection, identity/conservation, stability, and infrastructure counterpoints. |
| 7 | Kimi Team, *Attention Residuals*. **v1 submitted 2026-03-16**. | [arXiv:2603.15031v1](https://arxiv.org/abs/2603.15031v1); [HTML v1](https://arxiv.org/html/2603.15031v1); [PDF v1](https://arxiv.org/pdf/2603.15031v1) | **CC BY-NC-ND 4.0**. Softmax depth-wise selection and Block AttnRes. The HTML conversion appeared incomplete during inspection; the abstract and license metadata were checked, and the PDF link is supplied rather than claiming a full HTML review. |
| 8 | Yifan Zhang, *Residual Stream Duality in Modern Transformer Architectures*. v1 submitted 2026-03-17; **v2 revised 2026-05-14**. | [arXiv:2603.16039v2](https://arxiv.org/abs/2603.16039v2); [HTML v2](https://arxiv.org/html/2603.16039v2) | **arXiv nonexclusive**. Operator-level depth/sequence duality and the warning that systems behavior is not symmetric. Abstract checked. |
| 9 | Da Xiao and colleagues, *Rewirable Circuits in Transformers with Loom Attention*. v1 submitted 2026-11-23; v2 revised 2026-11-24; **v3 revised 2026-12-07**. | [arXiv:2611.30634v3](https://arxiv.org/abs/2611.30634v3); [HTML v3](https://arxiv.org/html/2611.30634v3) | **CC BY 4.0**. Loom/dual-stream alternative and comparison context. Abstract checked. |
| 10 | Jiasong Han and colleagues, *M3Former: Fine-Grained Cross-Layer Mixing for Transformers*. **v1 submitted 2026-11-02**. | [arXiv:2611.02436v1](https://arxiv.org/abs/2611.02436v1); [HTML v1](https://arxiv.org/html/2611.02436v1) | **CC BY 4.0**. Multi-Role Multi-Group Mixing Residual (M3), verified in the abstract; role/group/token granularity, and alternative counterevidence. |
| 11 | Jacob Tyo, Motolani Olarinre, Youngseog Chung, Zachary C. Lipton, *MUDD: A New Re-Identification Dataset with Efficient Annotation for Off-Road Racers in Extreme Conditions*. **v1 submitted 2023-11-14**. | [arXiv:2311.08488v1](https://arxiv.org/abs/2311.08488v1); [HTML v1](https://arxiv.org/html/2311.08488v1) | **CC BY 4.0**. Rejected name lead: the abstract expands the dataset as the Muddy Racer re-IDentification Dataset; it is not MUDDFormer. |
| 12 | Keigo Takeuchi, Shuhei Horio, *Iterative Multiuser Detection and Decoding with Spatially Coupled Interleaving*. **v1 submitted 2013-08-19**. | [arXiv:1308.3957v1](https://arxiv.org/abs/1308.3957v1); [HTML v1](https://arxiv.org/html/1308.3957v1) | **arXiv nonexclusive**. Rejected name lead: the abstract uses MUDD for multiuser detection and decoding, not Transformer residual connections. |

The 12-source register deliberately includes two rejected name leads. The other
10 sources are used for mechanism, implementation context, alternatives, or
counterevidence; they are not presented as a systematic literature review.

## Repository pins and actual license-file checks

The following commits were resolved with `git ls-remote` or the GitHub commit
API. The license files below were fetched at those exact commits, rather than
inferring a license from repository metadata alone.

| Repository and pin | Actual file inspected | Result and scope |
|---|---|---|
| `Caiyun-AI/MUDDFormer`, commit [`43400701dc77f9f666ea4223b7cfd3c64ad2f485`](https://github.com/Caiyun-AI/MUDDFormer/tree/43400701dc77f9f666ea4223b7cfd3c64ad2f485) | [`LICENSE`](https://github.com/Caiyun-AI/MUDDFormer/blob/43400701dc77f9f666ea4223b7cfd3c64ad2f485/LICENSE) | **MIT License**, `Copyright (c) 2025 Caiyun-AI`. Paper-era README identifies JAX training and PyTorch inference. |
| `Caiyun-AI/MUDDFormer`, commit [`b6262d18ac575351bed24f992d838e4caa31197d`](https://github.com/Caiyun-AI/MUDDFormer/tree/b6262d18ac575351bed24f992d838e4caa31197d) | [`LICENSE`](https://github.com/Caiyun-AI/MUDDFormer/blob/b6262d18ac575351bed24f992d838e4caa31197d/LICENSE) | **MIT License**, same copyright line. Current README additionally describes PyTorch DDP training and fused Triton support; those later features are not attributed to the 2025 paper snapshot. |
| `paradigma-inc/limite-violetto`, HEAD commit [`e3d88980b6eb6263b3e711cf51ba14e7590a3a88`](https://github.com/paradigma-inc/limite-violetto/tree/e3d88980b6eb6263b3e711cf51ba14e7590a3a88) | [`LICENSE`](https://github.com/paradigma-inc/limite-violetto/blob/e3d88980b6eb6263b3e711cf51ba14e7590a3a88/LICENSE) and [`licenses/belluxx-MIT.txt`](https://github.com/paradigma-inc/limite-violetto/blob/e3d88980b6eb6263b3e711cf51ba14e7590a3a88/licenses/belluxx-MIT.txt) | Root file is **Apache License 2.0**. The separate notice preserves **MIT License, Copyright (c) 2026 Belluxx** for the upstream Belluxx reference implementation; Paradigma's additions remain Apache-2.0 according to the notice. |
| `paradigma-inc/limite-violetto`, tag `v0.2.0`, peeled commit [`37bed41a5b147dcd658beee3ca3d592568a44e6a`](https://github.com/paradigma-inc/limite-violetto/tree/37bed41a5b147dcd658beee3ca3d592568a44e6a) | [`LICENSE`](https://github.com/paradigma-inc/limite-violetto/blob/37bed41a5b147dcd658beee3ca3d592568a44e6a/LICENSE) | **Apache License 2.0**, also checked at the tag. The tag is recorded separately from the later HEAD snapshot. |
| `epfml/DenseFormer`, commit [`c99a623bdb5f6611bf0d37e964c67ecbf15c3c19`](https://github.com/epfml/DenseFormer/tree/c99a623bdb5f6611bf0d37e964c67ecbf15c3c19) | [`LICENSE`](https://github.com/epfml/DenseFormer/blob/c99a623bdb5f6611bf0d37e964c67ecbf15c3c19/LICENSE) | **Apache License 2.0**. Reference implementation only; no code is copied here. |
| `Kingchet10/m3former`, commit [`7f4a764992669029087103cda72c5dc8a4081171`](https://github.com/Kingchet10/m3former/tree/7f4a764992669029087103cda72c5dc8a4081171) | [`LICENSE`](https://github.com/Kingchet10/m3former/blob/7f4a764992669029087103cda72c5dc8a4081171/LICENSE) | **Apache License 2.0**. The README points to separate third-party notices; those notices remain upstream and were not relicensed. |
| `Caiyun-AI/LoomFormer`, commit [`3e86f1f7564cda2878dc224f6908144c82ed1f0e`](https://github.com/Caiyun-AI/LoomFormer/tree/3e86f1f7564cda2878dc224f6908144c82ed1f0e) | [`LICENSE`](https://github.com/Caiyun-AI/LoomFormer/blob/3e86f1f7564cda2878dc224f6908144c82ed1f0e/LICENSE) | **Apache License 2.0**. Implementation reference only. |
| `Caiyun-AI/DCFormer`, commit [`df8671f23b4830cb3a254c23e5576d45141cfbd6`](https://github.com/Caiyun-AI/DCFormer/tree/df8671f23b4830cb3a254c23e5576d45141cfbd6) | [`LICENSE`](https://github.com/Caiyun-AI/DCFormer/blob/df8671f23b4830cb3a254c23e5576d45141cfbd6/LICENSE) | **MIT License**, `Copyright (c) 2024 Caiyun-AI`. Distinct from the later MUDDFormer repository's 2025 notice. |

No repository was cloned into this contribution. Remote archives were inspected
only in memory for targeted name and configuration checks. No weights or
checkpoints were downloaded, and no upstream assets are vendored; tokenizer,
figure, and test assets visible in those archives were not included here.

## Model asset pins and license distinctions

Hugging Face API metadata supplied the revisions below. The pinned file lists
were inspected for the presence or absence of a standalone license file, and
`config.json`/model-card text was checked where relevant. No safetensors or
other weights file was downloaded.

| Model asset | Exact revision | Card and file audit |
|---|---|---|
| `Caiyun-AI/MUDDFormer-2.8B` | `f6626e7184e89323e09df6fb72a0c239812c1b97` | Card declares **MIT**. Pinned files include model card, config, custom modeling code, tokenizer, and two safetensors shards, but **no standalone `LICENSE`**. The config has `dense=true`, `dynamic_dense=true`, `dense_type="qkvr"`, 32 layers, hidden size 2560, and `use_layer_cache=true`. The model card's requirements pin `torch==2.5.1`, `transformers==4.40.2`, and `einops==0.8.0`. |
| `Caiyun-AI/MUDDPythia-1.4B` | `3c241c89b82542a5d2250aea181beae64327a973` | Card declares **MIT**; no standalone `LICENSE` in the pinned file list. |
| `Caiyun-AI/MUDDPythia-2.8B` | `d42522ecfeb4b281216cb4f6db13905b0044fe77` | Card declares **MIT**; no standalone `LICENSE` in the pinned file list. |
| `paradigma-inc/limite-1b-violetto` | `190ee8d9c6777b7c5f8e7592cc00caf495a90ca7` | Card declares **Apache-2.0**; no standalone `LICENSE` in the pinned file list. Config confirms `mudd=true`, `mudd_at=[24,47]`, taps `[0,12,24]` and `[0,23,47]`, 48 layers, hidden size 1280, and `max_position_embeddings=131072`. Generation config declares temperature 0.6, top-p 0.95, and `use_cache=true`. |
| `paradigma-inc/limite-1b-base` | `6f0985b99349c6210f0134920bfed3a15b2646c3` | Card declares **Apache-2.0**; no standalone `LICENSE` in the pinned file list. |
| `paradigma-inc/limite-1b-base-soup` | `0b5c816b0ec65aee5f520e8e602048a26dbe6b9e` | Card declares **Apache-2.0**; no standalone `LICENSE` in the pinned file list. |
| `paradigma-inc/limite-1b-value-model` | `bb417c50f6cd222c0d4758737de486fde67635d6` | Card declares **Apache-2.0**; no standalone `LICENSE` in the pinned file list. |

A card's `license: mit` or `license: apache-2.0` tag is retained as model
metadata, but it is not represented as a separately inspected license file.
The actual repository license files above are distinct from model-card terms.
No claim is made that a model's weights, custom modeling code, tokenizer, or
training data all share one license.

## Dataset and evaluation-data terms

No dataset rows or evaluation artifacts are included in this contribution.
The following card-level checks are recorded to avoid accidentally transferring
a code or model license to data.

| Dataset or source | Exact pin and inspected terms | Verification limit / adaptation flag |
|---|---|---|
| `EleutherAI/pile` | API revision `148e1d5e8349977c76f673190424a2faf6980a1d`, last modified 2023-05-03. The card declares `license: other` and points to subset-specific licenses; the pinned file list contains the card and loading script, not a standalone license file. The separate [`EleutherAI/the-pile`](https://github.com/EleutherAI/the-pile/tree/df97f8651ae3da658b19659b3ceaa6a34b0fc014) repository at commit [`df97f8651ae3da658b19659b3ceaa6a34b0fc014`](https://github.com/EleutherAI/the-pile/tree/df97f8651ae3da658b19659b3ceaa6a34b0fc014) has a root [`LICENSE`](https://github.com/EleutherAI/the-pile/blob/df97f8651ae3da658b19659b3ceaa6a34b0fc014/LICENSE) **MIT License, Copyright (c) 2020 EleutherAI**, which covers repository code rather than establishing a blanket dataset license. | The Pile is multi-source. A blanket license cannot be inferred, and not all 22 subset licenses were audited. **Any CC BY-SA or CC BY-NC-SA subset requires maintainer review before adaptation or redistribution.** No Pile data is included here. |
| `kjj0/fineweb10B-gpt2` | API revision `889765ea1f903759787add96995d81171b632d0c`, last modified 2024-09-28. Card declares **MIT** and describes GPT-2 tokens generated with the modded-nanogpt/llm.c pipeline. The pinned list has the card and binary token shards, not a standalone license file. | The card's MIT tag does not prove the license of the underlying FineWeb text or of every upstream source. No token shards were downloaded. |
| `HuggingFaceFW/fineweb` (underlying FineWeb reference) | API revision `9bb295ddab0e05d785b879661af7260fed5140fc`, last modified 2025-07-11. The card declares **ODC-By 1.0** and also points to Common Crawl's terms. The ODC-By legal text was inspected. | ODC-By has attribution and database-license conditions; it is not CC BY-SA. The tokenized repository's MIT card must not be substituted for the underlying dataset terms. **Attribution, no-additional-restrictions, and Common Crawl/upstream-source terms require review before any data redistribution or derivative database release.** |
| ImageNet-1k and the mathematics benchmarks | Named only as evaluation datasets in the papers. | Their data files were not downloaded and their dataset licenses were not audited for this note. Do not infer permission to redistribute them from a paper, code, or model license. |

There is also a rights discrepancy worth preserving: the Pile datasheet
([arXiv:2201.07311v1](https://arxiv.org/abs/2201.07311v1)) describes an MIT
release, while the Hugging Face card declares `other` and subset-specific
terms. The datasheet also notes that some source documents are copyrighted.
The repository's MIT `LICENSE` covers code, not a blanket grant over every
source document. This note therefore does **not** treat the Pile as uniformly
MIT-licensed; subset- and source-level review remains necessary.

## Searches and rejected leads

The following searches were performed on 2026-12-21. Result counts are search
observations, not scientific measurements.

- ArXiv API queries included `all:"MUDD"`, `all:"MUDDFormer"`, and
  `all:"Limette"`. At query time, the first returned 50 metadata results, the
  second returned 3, and Limette returned 0. The MUDDFormer query identified
  2502.12170v2 and also later Loom/duality papers that mention it.
- ArXiv web full-text search used `searchtype=full_text`. `Limette` and the
  exact phrase `Limette 1` returned **No Results**. A broader `MUDD` full-text
  search returned 228 hits and `MUDDFormer` returned 50 hits at that time;
  these hits include unrelated uses of the acronym and later papers.
- Hugging Face model search `search=Limette` returned an empty list. The
  `Caiyun-AI` author listing contained seven models and no Limette asset. A
  broader `mudd` search found the three official MUDD assets plus unrelated
  names.
- GitHub repository search for `Limette` returned 16 results, none a verified
  MUDD model/configuration; the exact `Limette 1` repository search returned
  zero. The official MUDDFormer `main`, development branches, and pull refs
  were scanned in memory for `limette` in paths and common text files: `main`,
  `lsp/dev`, `mqy/dev`, and pull refs 1–4, 6, and 7; no hit was found. This was
  a targeted scan, not a proof about private repositories.
- OpenAlex searches for `Limette MUDD` returned zero. Its MUDDFormer results
  instead surfaced the related Loom, mHC, Attention Residuals, M3Former, and
  Limite papers used in the register.
- General web-search endpoints returned bot challenges, rate limits, or
  irrelevant localized results. Sourcegraph/grep.app and some GitHub API calls
  also encountered rate limits or access controls. Those channels were not
  used as evidence for a positive Limette identification. Raw pinned files,
  `git ls-remote`, arXiv pages, and Hugging Face APIs supplied the verified
  facts instead.

The rejected leads are therefore recorded explicitly: the computer-vision
MUDD dataset, the communications MUDD, DCFormer/DCMHA as a related but distinct
family. The maintainer confirmed that “Limette 1” refers to **Limite 1B -
Violetto**, whose simplified MUDD-style configuration is documented in this
contribution. No separate “Limette 1” source or evaluation is invented.

## Verification limits

- No training, fine-tuning, checkpoint loading, GPU inference, upstream test
  suite, or independent benchmark replication was run. All published numerical
  results remain attributed to their authors and protocols.
- Remote HTML was used to inspect equations and sections where available. The
  Attention Residuals HTML conversion was incomplete in this environment; its
  abstract, license, and PDF link were recorded instead of inventing section
  details.
- Repository inspections covered the pinned README, configuration, relevant
  modeling/cache code, and license files. They did not establish production
  compatibility with every Transformers, vLLM, CUDA, or hardware version.
- The current MUDDFormer repository changed after the paper. The paper-era and
  current commits are intentionally listed separately so later fused-kernel
  claims are not backdated.
- The Pile subset licenses, ImageNet terms, and individual mathematics dataset
  terms were not fully audited. Their artifacts are absent, but any future
  redistribution requires a separate dataset-rights review.
- The maintainer confirmed on 2026-12-21 that “Limette 1” refers to
  **Limite 1B - Violetto**. The spelling difference is documented rather than
  treated as a separate source.

## Original example and test record

Environment: **Python 3.13.17**, standard library only. Commands were run from
this topic directory with bytecode writing disabled for the demo and tests.

```text
python -B examples/mudd_math.py
dynamic weights: [0.8413447460685428, 0.8413447460685428, 1.6826894921370856]
weighted taps: [4.2067237303427145, 4.2067237303427145]
identity taps: [2.0, 2.0]
Limite taps at 24 and 47: [0, 12, 24] [0, 23, 47]
```

```text
python -B -m unittest discover -s examples -p "test_*.py" -v
test_dynamic_weight_and_aggregation_matches_manual_calculation ... ok
test_identity_initialization_selects_current_tap ... ok
test_invalid_shapes_are_rejected ... ok
test_limite_tap_lists ... ok
test_residual_update_applies_both_scales ... ok
test_rms_norm_uses_root_mean_square ... ok

Ran 6 tests

OK
```

A separate `py_compile` check of both original Python files also completed
successfully; its generated cache directory was removed. These checks validate
only the original toy mathematics and input validation, including row-vector matrix orientation, non-square matrix shapes, an independent known-value GELU assertion, dynamic zero-W2 identity initialization, and rejection of non-documented tap sites. They do not validate a
Transformer, a pretrained checkpoint, a serving engine, or a published result.
A read-only archive validation also reported three Markdown files (`README.md`, `PROVENANCE.md`, and `NOTICE.md`), zero broken links, zero prohibited local references, and the required rights statement.

## Rights review flags for the maintainer

1. **NC/ND — Attention Residuals:** the pinned paper is **CC BY-NC-ND 4.0**. The maintainer elected on 2026-12-21 to retain the original paraphrased AttnRes comparison with an explicit caveat. This is not legal clearance; downstream noncommercial, no-derivatives, and adaptation rights require separate review. This note uses newly written explanatory prose and links and does not copy its text or figures.
2. **ArXiv non-exclusive sources:** DenseFormer, Hyper-Connections, mHC,
   Residual Stream Duality, and the communications MUDD paper display arXiv's
   non-exclusive distribution license rather than CC BY. They are linked for
   attribution and independent analysis only; arXiv availability is not treated
   as permission to republish or adapt their content.
3. **Share-alike and noncommercial data terms:** no CC BY-SA or CC BY-NC-SA
   license was identified on the directly inspected paper/model cards. The
   Pile is multi-source and its subset licenses were not fully audited. Any
   CC BY-SA or CC BY-NC-SA subset, and any future use of such material,
   requires explicit share-alike/noncommercial adaptation review. FineWeb's
   ODC-By and Common Crawl terms also require separate attention; they are not
   interchangeable with MIT or Apache code terms.
4. **Paper/code/model separation:** CC BY 4.0 paper licenses, MIT/Apache
   repository licenses, model-card declarations, and dataset terms are kept in
   separate categories. A license on one does not relicense the others.
5. **Archive license scope:** MITNC-1.0 applies only to the authorized original
   contribution. It does not purport to relicense upstream papers, repositories,
   model weights, tokenizers, datasets, or third-party notices. The Belluxx MIT
   notice is preserved as a third-party notice, not replaced by archive terms.

## Confirmed source identification

- The maintainer confirmed on 2026-12-21 that “Limette 1 with MUDD” refers to
  **Limite 1B - Violetto**. The README's explicit simplified-mixer section is
  the relevant configuration; no separate “Limette 1” source is claimed.

## Rights and source notes
- Attention Residuals is retained with an explicit NC/ND caveat; any further derivative reuse requires separate rights review.
- If any dataset will later be vendored or redistributed, complete the subset-
  and source-level license review before doing so; this contribution includes
  no such dataset material.

## Archive license notice

The archive's MITNC-1.0 license, including Section 1 notice/flow-down and Section 2 NO CLAUDE exclusion/reservation, is included in [NOTICE.md](NOTICE.md). The notice does not by itself determine whether AI-assisted contribution or distribution is within the license scope; that requires separate maintainer review.
