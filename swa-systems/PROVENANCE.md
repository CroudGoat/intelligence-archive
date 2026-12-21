# Provenance — swa-systems

Original research synthesis and original analytical code prepared on **2026-12-21**. The supplied archive checkout was inspected read-only at commit `124b653a2f84495d8a0f58dc4a9707856666239f` (`origin/main`); no files in that checkout were changed. The archive license text identifies **MIT + NO CLAUDE License (MITNC-1.0)**, SPDX `LicenseRef-MITNC-1.0`. The supplied contribution-rights template was read, and its authorization sentence was adapted for this new contribution as stated at the end.

This contribution contains original explanatory prose and an original standard-library prefill/decode/KV-cache analytical example with tests. It does not vendor upstream source code, datasets, weights, checkpoints, figures, result files, or model artifacts. Links below are for attribution and further reading; they do not imply that third-party material is relicensed by the archive.

The core source set contains four systems papers and four pinned implementation repositories. Together with F1–F4 in the foundations provenance (swa-foundations/PROVENANCE.md), it covers 12 core primary sources.

## Primary paper pins and license verification

The versioned abstract pages were fetched on 2026-12-21. Unversioned abstract pages were also checked and identified the same current versions at that time. For each pinned abstract page, the license target was inspected in the page's `abs-license` element. These are **paper-page notices**, separate from repository and asset terms.

| ID | Paper and exact pinned version | Displayed paper-page license target |
|---|---|---|
| S1 | Tri Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, **arXiv:2205.14135v2**, revised 2022-06-23 | [arXiv non-exclusive distribution 1.0](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| S2 | Tri Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, **arXiv:2307.08691v1**, submitted 2023-07-17 | [arXiv non-exclusive distribution 1.0](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| S3 | Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, **arXiv:2309.06180v1**, submitted 2023-09-12 | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| S4 | Zihao Ye et al., *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*, **arXiv:2501.01005v2**, revised 2025-04-21 | [CC BY-SA 4.0](http://creativecommons.org/licenses/by-sa/4.0/) |

The corresponding versioned HTML links used for technical inspection are:

- S1: [2205.14135v2 HTML](https://arxiv.org/html/2205.14135v2)
- S2: [2307.08691v1 HTML](https://arxiv.org/html/2307.08691v1)
- S3: [2309.06180v1 HTML](https://arxiv.org/html/2309.06180v1)
- S4: [2501.01005v2 HTML](https://arxiv.org/html/2501.01005v2)

### Rights caveat — FlashInfer / S4

The maintainer elected on 2026-12-21 to retain the original paraphrased FlashInfer kernel and serving discussion with an explicit caveat. S4 displays **CC BY-SA 4.0**. This is not a legal determination that the adaptation is cleared: downstream adaptation or sharing may carry share-alike obligations, and the archive's MITNC-1.0 license does not relicense the paper. Any further reuse of the adapted methodological content requires separate rights review. No verbatim paper text, figures, code, checkpoints, datasets, or model artifacts are vendored.

## Submission-history verification

Dates below are UTC dates from the abstract-page submission histories. The pinned version is bold; earlier versions are listed to make the version check auditable rather than to imply that every version was read.

| ID | Version history checked |
|---|---|
| S1 | v1 2022-05-27; **v2 2022-06-23** |
| S2 | **v1 2023-07-17** |
| S3 | **v1 2023-09-12** |
| S4 | v1 2025-01-02; **v2 2025-04-21** |

FlashInfer was initially opened at v1 during research; the unversioned abstract page identified **v2** as current, and v2 HTML was then fetched and used. No claim relies on the earlier v1 text.

## Paper technical verification

The versioned HTML was converted to text with standard-library parsing for targeted searches. MathML `alttext` values were retained where present.

| ID | Material checked | Verification limit |
|---|---|---|
| S1 | Sections 3.1–3.3 and 4.3: exact tiling/recomputation, IO analysis, block-sparse extension, and runtime regime dependence | HTML-only targeted check; no CUDA implementation or benchmark was run |
| S2 | Sections 3.1–3.3 and 4: causal masking, GQA, parallelism, warp work partitioning, and empirical-validation scope | HTML-only targeted check; no end-to-end training was run |
| S3 | Sections 2–6: autoregressive serving, KV fragmentation, paged blocks, prefill/decode, sharing, and evaluation setup | HTML-only targeted check; no serving system was run and paper results were not replicated |
| S4 | Sections 2–4 and appendix G: prefill/decode operational intensity, customizable variants, paged formats, plan/run scheduling, CUDA Graph, and evaluation counterevidence | HTML-only targeted check; the paper's evaluation was not independently reproduced |

S4 section 4 states that its evaluation used FlashInfer v0.2, NVIDIA A100/H100 systems, CUDA 12.4, PyTorch 2.4.0, and FP16 storage/computation. Those details are **not** silently transferred to the separately inspected S6 repository tag `v0.2.8`; the paper and code snapshot are different evidence objects.

## Repository pins and license verification

Each tag-to-commit mapping was resolved with `git ls-remote` on 2026-12-21. Commit pages, GitHub HTML trees, and raw files at the resulting commit were then inspected. Root `LICENSE` files below were read directly; license identifiers were not inferred from badges.

| ID | Repository, tag, and commit | Root license actually inspected | Files inspected for technical claims |
|---|---|---|---|
| S5 | [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention/tree/060c9188beec3a8b62b33a3bfa6d5d2d44975fab), `v2.8.3`, `060c9188beec3a8b62b33a3bfa6d5d2d44975fab` | [BSD 3-Clause](https://github.com/Dao-AILab/flash-attention/blob/060c9188beec3a8b62b33a3bfa6d5d2d44975fab/LICENSE), copyright 2022 the respective contributors | `README.md`; `flash_attn/flash_attn_interface.py`; `csrc/flash_attn/flash_api.cpp`; `.gitmodules` |
| S6 | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer/tree/3f8317c67ac129facb8525b2fb581be42f634459), `v0.2.8`, `3f8317c67ac129facb8525b2fb581be42f634459` | [Apache License 2.0](https://github.com/flashinfer-ai/flashinfer/blob/3f8317c67ac129facb8525b2fb581be42f634459/LICENSE) | `README.md`; `flashinfer/decode.py`; `flashinfer/prefill.py`; `include/flashinfer/attention/prefill.cuh`; `include/flashinfer/attention/variants.cuh`; `include/flashinfer/attention/mask.cuh`; `.gitmodules` |
| S7 | [vllm-project/vllm](https://github.com/vllm-project/vllm/tree/f49777ba62b4926d0f8c100ab06edb03c5c10098), `v0.6.6`, `f49777ba62b4926d0f8c100ab06edb03c5c10098` | [Apache License 2.0](https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/LICENSE) | `README.md`; `vllm/config.py`; `vllm/attention/layer.py`; `vllm/attention/backends/flash_attn.py`; `vllm/attention/backends/flashinfer.py`; `vllm/core/block_manager.py`; `vllm/core/block/block_table.py` |
| S8 | [facebookresearch/xformers](https://github.com/facebookresearch/xformers/tree/56be3b5e7f390072a5a0e95e5e64916916dc9cd0), `v0.0.29`, `56be3b5e7f390072a5a0e95e5e64916916dc9cd0` | [BSD 3-Clause](https://github.com/facebookresearch/xformers/blob/56be3b5e7f390072a5a0e95e5e64916916dc9cd0/LICENSE), copyright Facebook, Inc. and its affiliates | `README.md`; `xformers/ops/fmha/attn_bias.py`; `xformers/ops/fmha/__init__.py`; `.gitmodules` |

The S5 and S8 root texts are BSD 3-Clause notices with source/binary notice conditions, a disclaimer, and a non-endorsement clause. The S6 and S7 root texts are the full Apache License 2.0 texts. These root notices do not relicense papers, submodules, dependencies, or assets.

### Submodule and third-party scope

The inspected `.gitmodules` files identify the following upstream components:

- S5: `csrc/cutlass` from NVIDIA/cutlass and `csrc/composable_kernel` from ROCm/composable_kernel.
- S6: `3rdparty/nvbench`, `3rdparty/googletest`, `3rdparty/cutlass`, `3rdparty/composable_kernels`, and `3rdparty/spdlog` from their respective upstream repositories.
- S8: `third_party/cutlass`, `third_party/flash-attention`, and `third_party/composable_kernel_tiled` from their respective upstream repositories. The S8 README also states that it includes code from triton-lang/kernels.

Their gitlink commits and every associated license/notice file were **not** exhaustively resolved or audited. A request for S7's `.gitmodules` at the pinned revision returned HTTP 404; that response is not treated as proof that S7 contains no third-party code. No upstream source or submodule content is vendored in this contribution, and no third-party component is relicensed by MITNC-1.0. A complete dependency license audit remains an explicit unresolved limit.

Mistral paper, repository, and model-asset rights are separated in the foundations provenance (swa-foundations/PROVENANCE.md). No model or dataset asset is included here.

## Search and selection record

Searches were performed on 2026-12-21 using direct arXiv abstract/HTML requests, `git ls-remote`, GitHub HTML trees, and raw files at commit pins. This was targeted implementation research, not a systematic review.

- Unversioned abstract pages for S1–S4 were checked for current versions, followed by exact versioned HTML requests.
- S1 searches included `linear`, `exact`, `block-sparse`, `HBM`, `quadratic`, and runtime/crossover terms.
- S2 searches included `parallelism`, `work partitioning`, `exact`, and `memory`.
- S3 searches included `PagedAttention`, `prefill`, `decode`, `fragmentation`, and `throughput`.
- S4 searches included `prefill`, `decode`, `sliding`, `window`, `CUDA Graph`, and `benchmark`.
- Repository searches/inspection concentrated on `window_size`, `window_left`, `sliding_window`, `prefix caching`, `FLASHATTENTION_DISABLE_LOCAL`, paged wrappers, and plan/run documentation.
- Release tags `v2.8.3`, `v0.2.8`, `v0.6.6`, and `v0.0.29` were resolved to the full commit IDs in the table above. Root licenses and relevant source files were fetched at those commits rather than from mutable `main` branches.
- A GitHub REST API license request received HTTP 403 with `rate limit exceeded`. The API was not treated as evidence. Exact refs from `git ls-remote`, commit HTML, and raw files provided the fallback verification path.

No upstream repository was cloned, no upstream implementation was compiled or executed, and no code, dataset, checkpoint, weight, figure, result artifact, or substantial paper text was copied into this contribution. Temporary research downloads were removed before final validation.

## Original example and test record

[serving_math.py](serving_math.py) and [test_serving_math.py](test_serving_math.py) were written for this contribution. They use only Python's standard library (`argparse` and `unittest`, plus standard typing/future features). The implementation is an original analytical prefill/decode and memory-size example, not a transcription of an upstream repository.

Environment: **Python 3.13.17**. No packages were installed and no downloads were needed for the tests.

From this topic directory, the following commands were run:

```sh
python -B -m unittest discover -s . -p "test_*.py" -v
python -B serving_math.py --prompt 1024 --decode 128 --window 64 --layers 8 --kv-heads 8 --head-dim 128 --bytes 2 --block-size 16
```

Observed unittest summary:

```text
Ran 7 tests
OK
```

Observed example output:

```text
prompt=1024, decode_steps=128, window=64
prefill SWA pairs: 63520
decode SWA pairs: 8192
prefill + decode SWA pairs: 71712
dense causal prefill + decode pairs: 664128
K/V bytes for final tokens: 37748736
minimum pages for final tokens: 72
Analytical reference counts only; no serving benchmark was run.
```

The tests verify decode windows and current-token inclusion, decode schedules, brute-force prefill/decode pair counts, the large-window dense equivalence, K/V byte arithmetic, minimum page counts, and validation errors. The K/V example assumes the stated final token count is retained; it does not assert a particular server's eviction policy. These are correctness checks for the original analytical code only. They do not test a serving engine, an accelerator kernel, an allocator, or wall-clock performance.

## Verification limits and non-claims

- This is a selected systems source map, not a systematic literature review or a backend leaderboard.
- arXiv HTML is experimental. Targeted text and MathML annotations were checked; no claim is made that every equation, table, figure, or proof in every paper was manually verified or compared with a PDF.
- Repository behavior is limited to the listed commits. Current `main` branches and later releases may differ. Paper evaluation environments and repository snapshots are not assumed to be identical.
- No upstream code was compiled or executed. No GPU kernel, serving engine, model, checkpoint, or dataset was run; no independent performance or quality replication was performed.
- Paper performance statements remain authors' reports tied to their hardware, software, models, and workloads. README pair counts, byte counts, and page counts are original analytical derivations, not measured speedups or allocator guarantees.
- Root repository license texts were inspected directly. This is not an exhaustive SPDX scan or legal opinion. Submodule gitlinks, transitive dependencies, bundled code, and assets were not all audited; the specific limits are recorded above.
- Paper-page notices, root code licenses, submodule terms, and model-asset terms are separate. ArXiv open access is not treated as a general reuse license, and no third-party material is relicensed by MITNC-1.0.
- For S1 and S2, whose abstract pages display non-exclusive distribution notices, this contribution uses original synthesis and standard mathematical notation rather than redistributing full paper text or figures.
- The archive base and rights template were used only as supplied context. No archive checkout, Git ref, or pull request was modified; all contribution files are under the two authorized SWA topic folders.

## Final documentation validation

All remaining Markdown links were checked after the sibling-link cleanup; local targets exist, and no trailing whitespace, local absolute paths, local file URLs, editorial placeholders, or repository links lacking full commit pins were found. The earlier external-link check covered 43 unique arXiv, GitHub, and Hugging Face source links returning HTTP 200 on 2026-12-21. These checks validate presentation and link availability, not the legal or empirical claims.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this contribution contains original explanatory prose and an original standard-library prefill/decode/KV-cache analytical example with tests. No upstream source code, datasets, weights, checkpoints, figures, result files, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
