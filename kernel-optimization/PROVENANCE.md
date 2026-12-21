# Provenance and verification

Research and network retrieval were performed on **2026-12-21 UTC**. The maintainer authorization for this new contribution is dated **2026-12-21**. The archive checkout at `origin/main` commit `124b653a2f84495d8a0f58dc4a9707856666239f` was inspected read-only. No files in that checkout, no Git state or pull requests, and no directories outside the designated output directory were modified.

Network responses were read into memory or standard output. No packages were installed. No upstream source archives, datasets, weights, checkpoints, model files, figures, or other binary artifacts were saved. Upstream code and examples were inspected only to understand the documented workflows; none is vendored here.

## Source records

### S01 — Roofline

- **Work:** Samuel Williams, Andrew Waterman, and David Patterson, “Roofline: an insightful visual performance model for multicore architectures,” *Communications of the ACM* 52(4), April 2009, pages 65–76.
- **Version:** 2009 version of record, DOI `10.1145/1498765.1498785`.
- **Primary record:** [OSTI bibliographic record 1407073](https://www.osti.gov/biblio/1407073).
- **Publisher identifier:** [DOI landing page](https://doi.org/10.1145/1498765.1498785).
- **Metadata cross-check:** [Crossref work record](https://api.crossref.org/works/10.1145/1498765.1498785), used for authors, venue, volume/issue, pages, date, and version-of-record license link.
- **License verification:** Crossref identifies the version of record and links to the ACM copyright policy rather than an open license. The ACM policy page and the OSTI full-text redirect were inaccessible during retrieval (HTTP 403); the linked eScholarship PDF also returned HTTP 403. **No open license was verified.** Only bibliographic facts and the OSTI abstract informed this note. The roofline equations and all derived examples are original simplifications, and no paper text or figure is reproduced.
- **Verification limit:** The full paper was not inspected. This entry does not claim access to its complete text or an open reuse license.

### S02 — FlashAttention

- **Work:** Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré, “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.”
- **Version:** [arXiv:2205.14135v2](https://arxiv.org/abs/2205.14135v2); submitted 2022-05-27, last revised 2022-06-23.
- **Versioned full text inspected:** [arXiv HTML v2](https://arxiv.org/html/2205.14135v2), especially the hardware, tiling/recomputation, and IO-complexity sections.
- **License verification:** The v2 abstract page displays arXiv's non-exclusive distribution license. The [actual license page](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) states that the submitter grants arXiv.org a perpetual, non-exclusive license to distribute the article. This is **not** treated as a public reuse license.
- **Use:** Original explanation of tiled online softmax, recomputation, and memory-versus-compute tradeoffs. No upstream code, figures, datasets, or substantial text is copied.

### S03 — FlashAttention-2

- **Work:** Tri Dao, “FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.”
- **Version:** [arXiv:2307.08691v1](https://arxiv.org/abs/2307.08691v1); submitted 2023-07-17. This is the only version listed.
- **Versioned full text inspected:** [arXiv HTML v1](https://arxiv.org/html/2307.08691v1), especially parallelism, warp work partition, and block-size discussions.
- **License verification:** The v1 abstract page displays arXiv's non-exclusive distribution license; the [actual license page](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) was inspected as described in S02. It is not treated as a public reuse license.
- **Use:** Original comparison of output-oriented and reduction-oriented work partitioning, occupancy, communication, and reproducibility tradeoffs. Upstream performance numbers are not repeated as archive results.

### S04 — CUDA C++ Programming Guide

- **Work:** NVIDIA, *CUDA C++ Programming Guide*.
- **Version:** **12.8**, [archived official HTML](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html). Relevant anchors are `#memory-hierarchy`, `#shared-memory`, `#built-in-vector-types`, and `#notices`. The page reports a last-updated date of 2025-02-28.
- **License verification:** The guide's own [Notices section](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#notices) states that no license is granted under NVIDIA patent, copyright, or other intellectual-property rights and imposes reproduction conditions. No open license is inferred from documentation availability.
- **Use:** Factual, paraphrased properties of memory spaces, shared-memory scratchpads and bank conflicts, and vector-type alignment. In particular, the 16-byte `float4` alignment statement is tied to this exact guide version. No source code or figure is reproduced.

### S05 — Triton

- **Project/version:** Triton **v3.9.0** tag, commit **`b7ddcf86c095de79527ba3098503e73158bb94bd`**. The tag was resolved with `git ls-remote`; the commit API reported committer date 2026-10-26.
- **Files inspected at that exact commit:**
  - [`python/tutorials/02-fused-softmax.py`](https://github.com/triton-lang/triton/blob/b7ddcf86c095de79527ba3098503e73158bb94bd/python/tutorials/02-fused-softmax.py)
  - [`python/tutorials/03-matrix-multiplication.py`](https://github.com/triton-lang/triton/blob/b7ddcf86c095de79527ba3098503e73158bb94bd/python/tutorials/03-matrix-multiplication.py)
  - [`python/tutorials/06-fused-attention.py`](https://github.com/triton-lang/triton/blob/b7ddcf86c095de79527ba3098503e73158bb94bd/python/tutorials/06-fused-attention.py)
  - [`python/triton/runtime/autotuner.py`](https://github.com/triton-lang/triton/blob/b7ddcf86c095de79527ba3098503e73158bb94bd/python/triton/runtime/autotuner.py)
  - [`LICENSE`](https://github.com/triton-lang/triton/blob/b7ddcf86c095de79527ba3098503e73158bb94bd/LICENSE)
- **License verification:** The actual `LICENSE` file contains the MIT permission, conditions, and disclaimer, with copyright notices for Philippe Tillet and OpenAI. Identification was based on the file contents, not a repository badge or metadata field.
- **Use:** Paraphrased tiling, fused reduction/attention, L2 scheduling, configuration pruning, and autotuning workflow. The autotuner source was inspected for tuning-key, dtype, cache, benchmarking, and resource-failure behavior; it was not executed. No tutorial code or performance claim is copied.

### S06 — CUTLASS

- **Project/version:** NVIDIA CUTLASS **v3.8.0** tag, commit **`afa1772203677c5118fcd82537a9c8fefbcc7008`**. The tag was resolved with `git ls-remote`; the commit API reported committer date 2025-02-21.
- **Files inspected at that exact commit:**
  - [`media/docs/efficient_gemm.md`](https://github.com/NVIDIA/cutlass/blob/afa1772203677c5118fcd82537a9c8fefbcc7008/media/docs/efficient_gemm.md)
  - [`media/docs/gemm_api.md`](https://github.com/NVIDIA/cutlass/blob/afa1772203677c5118fcd82537a9c8fefbcc7008/media/docs/gemm_api.md)
  - [`media/docs/pipeline.md`](https://github.com/NVIDIA/cutlass/blob/afa1772203677c5118fcd82537a9c8fefbcc7008/media/docs/pipeline.md)
  - [`LICENSE.txt`](https://github.com/NVIDIA/cutlass/blob/afa1772203677c5118fcd82537a9c8fefbcc7008/LICENSE.txt)
- **License verification:** The actual `LICENSE.txt` contains the three-clause BSD permission, conditions, and disclaimer and identifies copyright 2017–2025 NVIDIA Corporation and affiliates. The SPDX line was not relied on without reading the license text.
- **Use:** Paraphrased hierarchical tiling, epilogues, split reductions and their second kernel/workspace, register/shared-memory tradeoffs, rasterization, and asynchronous pipelines. No C++ code or figures are copied.

### S07 — PyTorch C++ extension workflow

- **Project/version:** PyTorch **v2.7.0** tag, commit **`134179474539648ba7dee1317959529fbd0e7f89`**. The tag was resolved with `git ls-remote`; the commit API reported committer date 2025-04-15.
- **Files inspected at that exact commit:**
  - [`torch/utils/cpp_extension.py`](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/torch/utils/cpp_extension.py), especially the `load` and `load_inline` docstrings and JIT build logic.
  - [`docs/source/notes/extending.rst`](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/docs/source/notes/extending.rst).
  - [`LICENSE`](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/LICENSE).
- **License verification:** The actual `LICENSE` file contains the BSD three-clause-style permission, conditions, and disclaimer along with the project's contributor copyright notices. Badge/metadata identification was not used.
- **Use:** Source-documented JIT compilation, separate C++/CUDA compilation and linking, binding boundaries, toolchain and compatibility requirements, build directories, and custom-autograd integration. No extension was built or run, and no upstream source is copied.

### S08 — PyTorch compiler workflow

- **Project/version:** PyTorch **v2.7.0**, the same commit **`134179474539648ba7dee1317959529fbd0e7f89`** as S07.
- **Files inspected at that exact commit:**
  - [`docs/source/torch.compiler_get_started.rst`](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/docs/source/torch.compiler_get_started.rst)
  - [`docs/source/torch.compiler_dynamo_overview.rst`](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/docs/source/torch.compiler_dynamo_overview.rst)
  - [`docs/source/torch.compiler_transformations.rst`](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/docs/source/torch.compiler_transformations.rst)
  - The same actual [`LICENSE`](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/LICENSE) verified in S07.
- **Use:** Paraphrased Dynamo guards/graph breaks, Inductor backend generation, pointwise fusion, and many-to-one graph transformations. No generated kernel, upstream example, or performance result is presented as locally reproduced.

### S09 — ONNX Runtime quantization and graph documentation

- **Project/version:** ONNX Runtime documentation **`gh-pages` branch head resolved to commit `e3d000e3fe1b113c4153e6250dd605c2d03da3f0`** during this research. The exact commit, rather than the moving branch, is cited. No release number is asserted for this documentation commit.
- **Files inspected at that exact commit:**
  - [`docs/performance/model-optimizations/quantization.md`](https://github.com/microsoft/onnxruntime/blob/e3d000e3fe1b113c4153e6250dd605c2d03da3f0/docs/performance/model-optimizations/quantization.md)
  - [`docs/performance/model-optimizations/graph-optimizations.md`](https://github.com/microsoft/onnxruntime/blob/e3d000e3fe1b113c4153e6250dd605c2d03da3f0/docs/performance/model-optimizations/graph-optimizations.md)
  - [`LICENSE`](https://github.com/microsoft/onnxruntime/blob/e3d000e3fe1b113c4153e6250dd605c2d03da3f0/LICENSE)
- **License verification:** The actual documentation-branch `LICENSE` contains the MIT license and Microsoft copyright notice. The release-tree license in S10 was also read separately.
- **Use:** Paraphrased QOperator/QDQ representations, calibration/static/dynamic distinctions, QAT export context, graph-rewrite levels, provider-specific fusion, and offline-target matching. No model, example code, figure, or upstream performance result is included.
- **Verification limit:** This documentation commit is not asserted to be identical to ONNX Runtime v1.20.1; S10 separately pins that release tree. Actual deployment support must be checked against the deployed release.

### S10 — ONNX Runtime operator kernels

- **Project/version:** ONNX Runtime **v1.20.1** tag, commit **`5c1b7ccbff7e5141c1da7a9d963d660e5741c319`**. The tag was resolved with `git ls-remote`; the commit API reported committer date 2024-11-19.
- **Files inspected at that exact commit:**
  - [`docs/OperatorKernels.md`](https://github.com/microsoft/onnxruntime/blob/5c1b7ccbff7e5141c1da7a9d963d660e5741c319/docs/OperatorKernels.md), a document generated from registered kernels.
  - [`LICENSE`](https://github.com/microsoft/onnxruntime/blob/5c1b7ccbff7e5141c1da7a9d963d660e5741c319/LICENSE).
- **License verification:** The actual release-tree `LICENSE` contains the MIT license and Microsoft copyright notice.
- **Use:** Evidence that operator support is version-, opset-, data-type-, and execution-provider-specific. The generated support table was not used to assert current support for any deployment and was not executed.

### S11 — ONNX operators

- **Project/version:** ONNX **v1.16.0** tag, commit **`990217f043af7222348ca8f0301e17fa7b841781`**. The tag was resolved with `git ls-remote`.
- **Files inspected at that exact commit:**
  - [`docs/Operators.md`](https://github.com/onnx/onnx/blob/990217f043af7222348ca8f0301e17fa7b841781/docs/Operators.md), especially QuantizeLinear and DequantizeLinear at default operator-set version 21.
  - [`LICENSE`](https://github.com/onnx/onnx/blob/990217f043af7222348ca8f0301e17fa7b841781/LICENSE).
- **License verification:** The actual `LICENSE` file is the full Apache License 2.0 text, including its grant, redistribution, notice, and disclaimer terms. No license identification was inferred from a badge.
- **Use:** Paraphrased quantization/dequantization equations, rounding, saturation, scale/zero-point granularity, and operator-set version. No operator example code or substantial specification text is copied, and no ONNX model was run.

### S12 — SmoothQuant

- **Work:** Guangxuan Xiao and coauthors, “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models.”
- **Version:** [arXiv:2211.10438v7](https://arxiv.org/abs/2211.10438v7); v1 submitted 2022-11-18, v7 last revised 2024-03-29.
- **Versioned full text inspected:** [arXiv HTML v7](https://arxiv.org/html/2211.10438v7), especially the smoothing transformation and migration-strength sections.
- **License verification:** The v7 abstract/HTML displays **CC BY 4.0**. The [actual CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode.txt) was retrieved and inspected, including attribution and change-indication terms. This license applies to the paper, not automatically to any separately licensed code it links.
- **Use:** Original explanation and derivation of the smoothing transformation, calibration dependence, migration strength, and offline scale-folding tradeoff. No paper figure, substantial text, code, dataset, model, or checkpoint is copied. Attribution and the paraphrased/derived status are supplied through this record and the README citation.
- **Source verification note:** An initial arXiv ID guess was rejected after its title proved unrelated. The correct paper was identified through an arXiv title search and then verified directly at the versioned abstract and HTML URLs above.

## Searches and retrieval performed

1. **arXiv discovery and version checks:** searched `SmoothQuant` and `roofline performance model`; directly retrieved the versioned abstract and HTML pages for S02, S03, and S12. The SmoothQuant title search identified `2211.10438`, whose title and v7 history were then verified. The general roofline query was not treated as evidence for S01.
2. **Roofline bibliographic retrieval:** queried Crossref for DOI `10.1145/1498765.1498785`, inspected OSTI record 1407073, and used Semantic Scholar only to locate the OSTI full-text link. ACM, OSTI full-text redirection, and eScholarship access restrictions were recorded rather than bypassed.
3. **GitHub version resolution:** used `git ls-remote` for exact tags and the documentation branch head, GitHub REST commit/content APIs where available, GitHub HTML directory listings, and `raw.githubusercontent.com` files at full commit pins. GitHub API rate limiting occurred during later queries; pinned raw-file retrieval and `git ls-remote` remained available.
4. **Official documentation retrieval:** directly inspected the NVIDIA 12.8 archive, Triton v3.9.0 sources, CUTLASS v3.8.0 sources, PyTorch v2.7.0 sources, ONNX Runtime documentation/release files, and ONNX v1.16.0 operator specification.
5. **License inspection:** read the actual Triton `LICENSE`, CUTLASS `LICENSE.txt`, PyTorch `LICENSE`, ONNX Runtime MIT licenses on both pinned trees, ONNX Apache-2.0 `LICENSE`, arXiv's non-exclusive license page, and the CC BY 4.0 legal code. NVIDIA's own notice and the Roofline access limitation were recorded instead of inferring permission from availability.
6. **Archive context:** inspected the supplied rights template and read-only archive conventions. No archive checkout or Git operation that changes state was performed.

## Claim and numerical-claim map

| Claim or example | Status and attribution |
|---|---|
| Roofline equations and ridge definition | Original simplified derivation using the framing of S01; not a quotation and not a measured result. |
| GEMM tile-traffic expression and the 1024/64 worked example | Original algebra under stated exact-tile/no-cross-tile-reuse assumptions; arithmetic executed by [kernel_models.py](kernel_models.py). Synthetic rates are not hardware claims. |
| Elementwise separate-versus-fused byte counts | Original idealized one-input/one-output model; excludes caching and launch effects and is tested arithmetically. |
| Online-softmax merge | Original explanation of the algorithm in S02; finite CPU standard-library `(m,z)` tests and non-finite rejection passed. The output accumulator, masks, all-masked rows, and GPU execution are not covered. |
| CUDA `float4` alignment | Factual statement attributed to the CUDA 12.8 guide in S04; no vector kernel was built. |
| CUTLASS split-\(K\) workspace/second kernel | Documentation statement attributed to S06; no CUTLASS kernel was run. |
| Triton autotuning keys and cache behavior | Source inspection of S05 at the exact commit; behavior was not executed. |
| PyTorch JIT extension workflow | S07 source docstrings and build logic; no compiler or native extension was run. |
| ONNX Runtime graph/kernel selection | S09 and S10 documentation only; no runtime session or support claim was tested. |
| Q/DQ equations and operator-set version | S11 specification at the exact commit; no quantized inference was run. |
| SmoothQuant equivalence and migration rule | S12 v7; exact only before quantization, with calibration and numerical-error qualifications. No quantized model was run. |

No upstream speedup, throughput, accuracy, memory-saving, or utilization figure is presented as an archive measurement. Documentation-specific numbers are tied to their exact source versions. All constructed arithmetic is labeled as such.

## Example test results

- **File:** [kernel_models.py](kernel_models.py), original Python standard-library code.
- **Command:** `python kernel_models.py` from this topic directory.
- **Interpreter:** Python 3.13.17.
- **Result:** six tests passed (`Ran 6 tests ... OK`).
- **Coverage:** exact-tile GEMM traffic, memory- and compute-dominated roofline terms, elementwise fusion traffic, finite online-softmax `(m,z)` merging on two large-magnitude cases, rejection of non-finite inputs, and invalid-input handling. The output accumulator, masks, and all-masked rows are not covered.
- **Not covered:** GPU execution, vector instructions, native compilation, Triton/CUTLASS execution, ONNX Runtime sessions, and quantized model quality. Those remain source-documented workflows rather than local test results.

## Verification limits and unresolved items

- The Roofline full text and ACM copyright policy could not be retrieved because of HTTP 403 responses; S01 is therefore limited to bibliographic metadata and the OSTI abstract. No open license is claimed for it.
- Some HTML endpoints rejected automated retrieval, while the CC plain-text legal code and pinned raw GitHub files succeeded. No access control was circumvented.
- GitHub REST rate limiting limited some metadata queries. Full commit pins were independently resolved through Git refs, and cited file contents were retrieved at those pins.
- S09 is a pinned moving-branch documentation snapshot and S10 is a separate release snapshot. Their differences were not reconciled into a single support claim.
- The independent PyTorch, Triton, CUDA, CUTLASS, ONNX Runtime, and ONNX pins were **not** tested as one compatible environment.
- No performance conclusion depends on a local GPU benchmark. Readers must validate current kernel support, numerical behavior, and achieved performance on their deployment stack.
- License notes are provenance records, not legal advice. Third-party materials remain under their own terms and are not relicensed by the archive license.

## Documentation validation

- UTF-8 decoding, prohibited-string scanning, and relative-link resolution passed for `README.md`, `PROVENANCE.md`, and `kernel_models.py`: no prohibited local path, local file-URL, or status-label strings were found, and every relative file link resolved.
- No trailing whitespace or tab characters were found.
- The archive checkout HEAD remained `124b653a2f84495d8a0f58dc4a9707856666239f` after validation.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized by the maintainer for contribution under the archive's MITNC-1.0 license; it is not an existing submission.
- **Scope:** this archive contributes original prose and an original standard-library example/test with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, documentation, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
