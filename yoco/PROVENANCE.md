# Provenance — `yoco`

Original consolidated archive synthesis prepared on **2026-12-20**. No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored. No new training, checkpoint evaluation, or serving benchmark was performed for this contribution. The cache-arithmetic example is new, original, and standard-library only.

## Source submissions and consolidation

| Input ref | Exact commit | Files read in full |
|---|---|---|
| `refs/pull/43/head` | `4756ae53c038a753b371599a0d099d325fc0fc14` | `yoco/README.md`, `yoco/PROVENANCE.md` |
| `refs/pull/44/head` | `afe7d6001bc8e7e6fb376a274e4b46c7f5498064` | `yoco-evolutions/README.md`, `yoco-evolutions/PROVENANCE.md` |

Both refs have common base `896303045a46ec3ade5125803b264f66bef44747`; their diffs from that base add only the four files listed above. The consolidated folder merges their unique architecture, evolution, implementation, evaluation, and verification content and removes repeated material. Verification statements inherited from the source submissions refer to checks made on 2026-12-20; this rewrite additionally rechecked the archive refs, CLA's method text, FusedKV's paper license, the rights template, and the new example.

## Primary sources and exact pins

| Method / claim area | Primary source | Exact version / license / verification |
|---|---|---|
| Decoder–decoder architecture, self-decoder/cross-decoder equations, cache and prefill complexity, training/scaling/long-context and inference results | Yutao Sun et al., *You Only Cache Once: Decoder-Decoder Architectures for Language Models* | [arXiv:2405.05254v2](https://arxiv.org/abs/2405.05254v2), v2 dated 2024-05-09. The abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML sections 2–4 were checked in the source submission; the reported results text was rechecked during consolidation. |
| YOCO++ weighted KV residual connections and efficiency/quality results | You Wu et al., *YOCO++: Enhancing YOCO with KV Residual Connections for Efficient LLM Inference* | [arXiv:2604.13556v1](https://arxiv.org/abs/2604.13556v1), v1 dated 2026-04-15. Abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Abstract and HTML method/efficiency/results sections were checked in the source submission. |
| Universal YOCO recursion and depth scaling | Yutao Sun et al., *Universal YOCO for Efficient Depth Scaling* | [arXiv:2604.01220v1](https://arxiv.org/abs/2604.01220v1), v1 dated 2026-04-01. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML architecture/training/results sections were checked in the source submission. |
| CLSA shared routing and multi-layer distillation | Yutao Sun et al., *You Only Index Once: Cross-Layer Sparse Attention with Shared Routing* | [arXiv:2606.06467v1](https://arxiv.org/abs/2606.06467v1), v1 dated 2026-06-04. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML method/results sections were checked in the source submission. |
| HySparse2 two-level KV sharing and prefill early exit | Jianyu Wei et al., *HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing* | [arXiv:2609.26368v1](https://arxiv.org/abs/2609.26368v1), v1 dated 2026-09-22. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML architecture/evaluation sections were checked in the source submission. |
| FusedKV / FusedKV-Lite — citation and exclusion only | Hongzhan Lin et al., *Reconstructing KV Caches with Cross-layer Fusion for Enhanced Transformers* | [arXiv:2512.03870v3](https://arxiv.org/abs/2512.03870v3), v3 dated 2026-02-19; [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The version-pinned abstract page's license link was checked during consolidation, correcting the earlier “no CC/reuse license identified” note. Methodological and results content is excluded; see the review below. |
| SkipV1Former first-layer Value-head reuse and uptraining | Zhoutong Wu et al., *Improving Model Representation and Reducing KV Cache via Skip Connections with First Value Heads* | [arXiv:2510.16807v2](https://arxiv.org/abs/2510.16807v2), v2 dated 2025-10-23. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML architecture/extension/results sections were checked in the source submission. |
| SambaY decoder-hybrid-decoder and GMU memory sharing | Liliang Ren et al., *Decoder-Hybrid-Decoder Architecture for Efficient Reasoning with Long Generation* | [arXiv:2507.06607v3](https://arxiv.org/abs/2507.06607v3), v3 dated 2025-10-25. Abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Abstract and HTML architecture/scaling/serving sections were checked in the source submission. |
| RidgeFill training-free late-layer cache filling | Dylan Johnston and Robert P. Smith, *RidgeFill: Training-Free Late-Layer Cache Fill for Faster Prefill* | [arXiv:2611.09709v1](https://arxiv.org/abs/2611.09709v1), v1 dated 2026-11-06. Abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Abstract and HTML method/evaluation sections were checked in the source submission. |
| CLA adjacent-layer K/V sharing | William Brandon et al., *Reducing Transformer Key-Value Cache Size with Cross-Layer Attention* | [arXiv:2405.12981v1](https://arxiv.org/abs/2405.12981v1), v1 dated 2024-05-21. Abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Abstract and HTML sharing-factor sections 2.1–2.2 were checked during consolidation. |
| SwiftKV prefill transformation and distillation | Aurick Qiao et al., *SwiftKV: Fast Prefill-Optimized Inference with Knowledge-Preserving Model Transformation* | [arXiv:2410.03960v3](https://arxiv.org/abs/2410.03960v3), v3 dated 2025-06-02. Abstract page displays [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Abstract and HTML method/results sections were checked in the source submission. |

ArXiv open access or a non-exclusive distribution notice is not treated as a general reuse license. Related-method claims are attributed to their own pinned papers, not to the original YOCO paper.

## Implementation references and license status

| Project | Repository and commit pin | License / verification note |
|---|---|---|
| Original YOCO | [microsoft/unilm, `YOCO/`](https://github.com/microsoft/unilm/tree/f4f7b27aa08932ade248ab7a33aba7d444d3319e/YOCO), `f4f7b27aa08932ade248ab7a33aba7d444d3319e` | Full **MIT** license text checked, `Copyright (c) Microsoft Corporation`; path commit dated 2024-08-26. Repository HEAD at inspection was `51efcc539594757abf9801102c834a63406b5084`, but the path-specific pin is used for reproducibility. |
| YOCO++ and its LCKV dependency | [wuyou2002/YOCO-plus](https://github.com/wuyou2002/YOCO-plus/tree/5f284c86d7a1ae47a47c2ea6b3a1ac4a305ad9a3), `5f284c86d7a1ae47a47c2ea6b3a1ac4a305ad9a3`; [whyNLP/LCKV](https://github.com/whyNLP/LCKV/tree/dd21716b9295fb4dbe4af51ec3352a936b2b7df8), `dd21716b9295fb4dbe4af51ec3352a936b2b7df8` | No LICENSE file at the YOCO-plus pin (raw request returned 404); README says it is built on LCKV. Inspected LCKV metadata also had a null license. Upstream licenses remain unresolved. |
| FusedKV — exclusion only | [LivingFutureLab/FusedKV](https://github.com/LivingFutureLab/FusedKV/tree/8205410c61ed38107bf3147dc1960cd37d9b8fbf), `8205410c61ed38107bf3147dc1960cd37d9b8fbf` | README displays an MIT badge, but no LICENSE file exists at the pin (raw request returned 404) and GitHub metadata is null. The badge is not treated as a license; code rights remain unresolved and no code is used or vendored. |
| SkipV1Former | [Zhoutong-Wu/SkipV1Former](https://github.com/Zhoutong-Wu/SkipV1Former/tree/72fedeaa5540a1774a734d27fc6ec149698b54c5), `72fedeaa5540a1774a734d27fc6ec149698b54c5` | Full **Apache-2.0** license text checked despite `NOASSERTION` metadata. |
| SambaY / ArchScale | [microsoft/ArchScale](https://github.com/microsoft/ArchScale/tree/c2ec1d6903d248842cd1568cc76577e77c96feaa), `c2ec1d6903d248842cd1568cc76577e77c96feaa` | Full **MIT** license text checked, `Copyright (c) Microsoft Corporation`. |
| SwiftKV | [snowflakedb/arctictraining](https://github.com/snowflakedb/arctictraining/tree/ac49f99379b1b557a7fd2cf86f92653ce9be9f9a), `ac49f99379b1b557a7fd2cf86f92653ce9be9f9a` | **Apache-2.0** metadata; linked by SwiftKV. No full-license-text check is claimed for this entry. |
| RidgeFill serving fork | [Approximate-Science/llama.cpp-ridgefill](https://github.com/Approximate-Science/llama.cpp-ridgefill/tree/2bdbd045f63a9cb8b2b15ce7e49e3e8a7d479fd9), `2bdbd045f63a9cb8b2b15ce7e49e3e8a7d479fd9` | Full **MIT** license text checked (`Copyright (c) 2023-2026 The ggml authors`). |
| RidgeFill data/code | [Approximate-Science/ridgefill-data](https://github.com/Approximate-Science/ridgefill-data/tree/38f01e93b651b17917bbd32fe699410c2306970f), `38f01e93b651b17917bbd32fe699410c2306970f` | Full **Apache-2.0** license text checked. |

No official repository was verified for CLSA, HySparse2, or Universal YOCO in the checked paper HTML and GitHub searches. This is a search-qualified negative result, not proof that no code exists. Commit pins identify inspected revisions, not current maintenance status or executed benchmarks. Implementation links are reproducibility references, not endorsements or relicensing of upstream code.

## FusedKV rights review and exclusion

- **Paper license corrected:** the version-pinned arXiv abstract page for `2512.03870v3` links to **CC BY-NC-ND 4.0**. This supersedes the source submission's unresolved-paper-license statement.
- **NC review:** CC BY-NC-ND 4.0 limits use to noncommercial purposes, while MITNC-1.0 permits modification, sublicensing, and sale and does not impose a general noncommercial restriction. This folder therefore cannot establish a compatible downstream grant for the NC material merely by placing it in this archive.
- **ND review:** this folder also does not establish that the source submission's adapted methodological summary may be shared under the ND term. Conservatively, the methodological section and its reported results are omitted rather than relying on an unresolved derivative-work theory. This is a rights disposition for this folder, not a legal opinion.
- **Code rights:** the pinned repository's MIT badge, missing LICENSE file, and null metadata do not establish code-license rights. No upstream FusedKV source code, paper sections, figures, data, weights, or model artifacts are vendored.
- **Disposition:** only the bibliographic citation and this exclusion record remain in the README and this file. No FusedKV/FusedKV-Lite methodological section is included.

## Verification and interpretation notes

- The original `aka.ms/YOCO` link was followed to `microsoft/unilm/tree/master/YOCO`; the path-specific commit above was inspected rather than relying on an unversioned branch.
- CLA's corrected description was checked against arXiv HTML sections 2.1–2.2: some layers compute fresh K/V while others reuse earlier layers' K/V; CLA2/CLA3 share across consecutive-layer groups, with smaller remainder groups when necessary.
- SambaY's fitted irreducible-loss result and throughput claims are setup-specific; its scaling analysis also reports shared compute-efficiency exponents under μP++. Neither was independently replicated.
- YOCO++'s reported efficiency comparison includes additional cache-I/O discussion. Universal YOCO's global cache is independent of recursion count, but local efficient-attention state scales with iterations and window size. CLSA's speedup claims coexist with quality regressions in its own table. SkipV1Former's mesa-optimization discussion is motivation, not proof. RidgeFill's quality changes and intervals sometimes include zero; average token loss can hide filled-region errors.
- The original 1M-context, memory, latency, and throughput figures are authors' reports for their model, kernels, hardware, and baseline setup. Multi-needle results are retained to avoid turning single-needle success into a universal long-context claim.
- ArXiv abstract/HTML pages and GitHub metadata/license files were checked on 2026-12-20 as qualified above. GitHub metadata and badges are not substitutes for reading the actual license file.
- `python examples/yoco_cache_demo.py` was run with **Python 3.13.17**; its assertions passed. It printed toy fp16 cache sizes of **104.00 MiB** for the 26-layer standard case, **10.50 MiB** for the YOCO local-plus-one-global case, and **52.00 MiB** for CLA2 consecutive pairs. These are arithmetic checks, not model benchmarks.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
