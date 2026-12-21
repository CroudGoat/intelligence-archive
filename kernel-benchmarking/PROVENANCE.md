# Provenance — kernel benchmarking and reproducibility

This is a new original research contribution. Sources were checked on **2026-12-21 UTC**. The archive checkout at `origin/main` commit **`124b653a2f84495d8a0f58dc4a9707856666239f`** and the supplied rights template were inspected read-only. No archive checkout, Git ref, pull request, or directory outside the requested contribution directory was modified. The contribution consists of [README.md](README.md), this file, and the original [benchmark_accounting.py](benchmark_accounting.py).

No upstream source code, substantial text, figures, datasets, weights, checkpoints, or other artifacts are vendored. No packages were installed and no artifact was downloaded into the contribution. Web pages and metadata were inspected read-only; the only executed benchmark is the original standard-library Python example described below.

## Source, version, and license pins

### S1 — CUDA programming and execution semantics

- **Source:** NVIDIA, *CUDA C++ Programming Guide*, **CUDA 12.4.1** archive: <https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html>.
- **Inspection:** asynchronous operations; stream events and elapsed time; error checking; performance guidelines; and the autotuning warmup note. The page identifies CUDA 12.4.1 and a 2024-09-16 update.
- **License/notice:** the guide's notice states that the document grants no NVIDIA intellectual-property license and restricts reproduction. It is linked and paraphrased only; no source code, figures, or substantial text are included.

### S2 — Nsight Compute

- **Source:** NVIDIA, *Nsight Compute Profiling Guide*, **v2026.4.1**: <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html>.
- **Version evidence:** the page header identifies v2026.4.1 and a 2026-11-19 update; the archive index is <https://docs.nvidia.com/nsight-compute/Archives/index.html>.
- **Inspection:** metric collection and overhead, PM sampling and its limitations, serialization, clock control, cache control, and roofline charts.
- **License/notice:** the actual [copyright and license page](https://docs.nvidia.com/nsight-compute/CopyrightAndLicenses/index.html) contains NVIDIA's proprietary software agreement. In particular, its benchmark-result distribution limitation for direct comparisons with non-NVIDIA platforms was noted. This contribution contains no NVIDIA tool output or direct cross-vendor benchmark result. No open-source license is inferred.

### S3 — Nsight Systems

- **Source:** NVIDIA, *Nsight Systems User Guide*, **v2026.6**: <https://docs.nvidia.com/nsight-systems/UserGuide/index.html>.
- **Version evidence:** the page header identifies v2026.6 and a 2026-11-04 update; the archive index is <https://docs.nvidia.com/nsight-systems/Archives/index.html>.
- **Inspection:** focused profiling, profiling overhead, and UTC/timestamp-counter/vClock time synchronization.
- **License/notice:** the actual [copyright and license page](https://docs.nvidia.com/nsight-systems/CopyrightAndLicenses/index.html) contains NVIDIA's proprietary software agreement, including the same cross-vendor benchmark-result limitation noted above. No tool output, code, or figures are included.

### S4 — NVML queries

- **Source:** NVIDIA, *NVML API Reference Guide*, **version 615**, device queries: <https://docs.nvidia.com/deploy/nvml-api/615/api/group__nvmlDeviceQueries.html>.
- **Version evidence:** <https://docs.nvidia.com/deploy/nvml-api/versions1.json> listed versions 615 and 620 at inspection; version 615 was selected for an explicit pin. The device-query page identifies a 2026-09-09 update.
- **Inspection:** `nvmlDeviceGetClockInfo`, `nvmlDeviceGetPowerUsage` (milliwatts), temperature queries, and `nvmlDeviceGetTotalEnergyConsumption` (millijoules since driver reload).
- **License/notice:** NVIDIA copyright and documentation notices were inspected. No open-source license is asserted from this documentation URL, and no NVML implementation or output is vendored.

### S5 — Google Benchmark

- **Repository:** <https://github.com/google/benchmark>.
- **Exact pin:** commit **`7a233d1c4d1525c91e81ec05b0928694b146585a`**, the `main` head returned by both the GitHub commit API and `git ls-remote` at inspection; commit timestamp **2026-12-14T14:31:40Z**. Pinned tree: <https://github.com/google/benchmark/tree/7a233d1c4d1525c91e81ec05b0928694b146585a>.
- **Inspection:** `docs/user_guide.md`, `docs/reducing_variance.md`, and `docs/random_interleaving.md` at that commit.
- **License verification:** the actual pinned [`LICENSE`](https://github.com/google/benchmark/blob/7a233d1c4d1525c91e81ec05b0928694b146585a/LICENSE) is **Apache License 2.0, January 2004**. No upstream code or substantial documentation text is copied.

### S6 — PyTorch benchmark and testing utilities

- **Repository:** <https://github.com/pytorch/pytorch>.
- **Exact pin:** tag **`v2.6.0`**, resolved by `git ls-remote` to commit **`1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340`**. Pinned tree: <https://github.com/pytorch/pytorch/tree/1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340>.
- **Inspection:** `docs/source/benchmark_utils.rst`, `docs/source/testing.rst`, `torch/utils/benchmark/README.md`, and `torch/utils/benchmark/utils/timer.py` at that commit.
- **License verification:** the actual pinned [`LICENSE`](https://github.com/pytorch/pytorch/blob/1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340/LICENSE) contains the BSD three-clause redistribution conditions, disclaimer, and multiple copyright notices. It is described here as BSD three-clause-style rather than inferring a license from repository metadata. No upstream code is copied.
- **Qualification:** the pinned benchmark README calls its components work in progress. It is used as an implementation-specific illustration of warmup, synchronization, and replicates, not as a stable cross-version API guarantee.

### S7 — Original Roofline model

- **Source:** Samuel Williams, Andrew Waterman, and David Patterson, *Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures*, technical report, **2009-09-01**, OSTI **1407078**, DOI **`10.2172/1407078`**.
- **Links:** <https://www.osti.gov/biblio/1407078> and <https://doi.org/10.2172/1407078>.
- **Inspection:** OSTI record/API metadata and abstract were read at <https://www.osti.gov/api/v1/records/1407078>. The full PDF was not parsed.
- **Use and rights:** the roofline bound in the README is an original accounting derivation, cross-checked against the inspected Nsight Compute roofline explanation in S2. No figure or substantial text is copied. OSTI availability is not treated as a reuse license.

### S8 — Instruction Roofline for GPUs

- **Source:** Nan Ding, Muaaz Awan, and Samuel Williams, *Instruction Roofline: An insightful visual performance model for GPUs*, online-first **2021-09**; print issue **2022-09-10**, *Concurrency and Computation: Practice and Experience* **34**(20), DOI **`10.1002/cpe.6591`**, OSTI **1844927**.
- **Links:** <https://doi.org/10.1002/cpe.6591> and <https://www.osti.gov/biblio/1844927>.
- **Inspection:** Crossref, OpenAlex, and OSTI metadata/abstract records, including the abstract's instruction-throughput and memory-hierarchy scope. Crossref distinguishes online-first 2021-09 from print issue 2022-09-10; the full text was not retrieved or parsed.
- **Use and rights:** only the high-level motivation for an instruction/transaction roofline is used; no experimental number or figure is repeated. No reuse license is inferred from open-access metadata.

### S9 — STREAM memory-bandwidth benchmark

- **Official sources:** <https://www.cs.virginia.edu/stream/FTP/Code/stream.c>, <https://www.cs.virginia.edu/stream/ref.html>, and <https://www.cs.virginia.edu/stream/>.
- **Exact version evidence:** the inspected source header identifies **`stream.c,v 5.10 2013/01/17 16:01:06 mccalpin Exp mccalpin $`** and copyright **1991–2013 John D. McCalpin**. There is no repository commit pin; the live URL and access date are recorded with this revision header.
- **Inspection:** the source header's license, the official reference's run rules, out-of-cache guidance, wall-clock guidance, and byte-counting discussion.
- **License verification:** STREAM uses a **custom license and publication/run-rule conditions**, not MIT or BSD. The header permits use, redistribution, and modification subject to those conditions, requires clear labelling of modified or non-conforming published results, and disclaims warranty. This contribution copies no STREAM code and runs no STREAM benchmark.

### S10 — Tail latency

- **Source:** Jeffrey Dean and Luiz André Barroso, *The Tail at Scale*, *Communications of the ACM* **56**(2), **74–80**, February 2013, DOI **`10.1145/2408776.2408794`**.
- **Link:** <https://doi.org/10.1145/2408776.2408794>.
- **Inspection:** Crossref bibliographic metadata and the OpenAlex abstract record. The full text was not retrieved or parsed.
- **Use and rights:** only the high-level motivation for measuring latency variability is used. No measurement, figure, or substantial text is copied; no reuse license is inferred.

### S11 — Statistical process control for regressions

- **Source:** Thanh H. D. Nguyen, Bram Adams, Zhen Ming Jiang, Ahmed E. Hassan, Mohamed Nasser, and Parminder Flora, *Automated detection of performance regressions using statistical process control techniques*, **ICPE 2012**, pages **299–310**, DOI **`10.1145/2188286.2188344`**.
- **Link:** <https://doi.org/10.1145/2188286.2188344>.
- **Inspection:** Crossref metadata and the OpenAlex abstract record, including the description of control charts across runs. The full text was not retrieved or parsed.
- **Use and rights:** only the high-level regression-monitoring motivation is used; no efficacy claim or numerical result is repeated. No reuse license is inferred.

## Search and verification log

| Search or check | Result used |
|---|---|
| GitHub API `repos/google/benchmark/commits/main` and `git ls-remote` for Google Benchmark `main` | Both identified commit `7a233d1c4d1525c91e81ec05b0928694b146585a`; the API supplied the commit timestamp. |
| `git ls-remote` for PyTorch tag `v2.6.0` | Resolved the tag to commit `1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340`; pinned raw documentation and license files were then read at that commit. |
| Raw GitHub files at the two pins | Read the actual Google Benchmark and PyTorch license files and the documentation/timer files listed above. |
| NVIDIA CUDA archive, Nsight archive indexes, current version-labelled pages, and NVML `versions1.json` | Selected CUDA 12.4.1, Nsight Compute v2026.4.1, Nsight Systems v2026.6, and NVML 615; recorded the living-document limitation below. |
| Crossref/OpenAlex/OSTI title and DOI lookups for Roofline, Instruction Roofline, The Tail at Scale, and the statistical-process-control paper | Verified titles, authors, publication identifiers, and abstract-level scope. Some discovery requests encountered rate limiting; no claim depends on a failed lookup. |
| Official STREAM homepage, reference page, and `stream.c` header | Verified revision 5.10, custom license conditions, run rules, and byte-accounting caveats. |

Several initial identifier guesses were rejected rather than used: `arXiv:1605.06368` resolved to unrelated social-network material, and the tried DOIs `10.1145/1966454.1966505`, `10.1145/2872454.2872471`, and `10.1109/2.462170` did not verify in these checks. They are not sources for this contribution. Discovery queries included the titles “Roofline,” “Instruction Roofline,” “The Tail at Scale,” “Memory Bandwidth and Machine Balance,” and the statistical-process-control title above.

Direct `archive.docs.nvidia.com` release URLs returned HTTP 403 in this environment. The readable archive indexes and current pages carrying explicit version labels were therefore used; this is a verification limitation, not a claim that the archived files were fetched.

## License and reuse review

- **Google Benchmark:** Apache-2.0 was verified from the actual `LICENSE` at the pinned commit, not from a repository badge.
- **PyTorch:** the actual root `LICENSE` at the pinned commit was read; its three redistribution conditions and disclaimer are preserved by link. No code is vendored.
- **STREAM:** the actual revision-5.10 source header and official reference terms were read. The custom publication/run-rule conditions remain with any future reuse; no code is vendored.
- **NVIDIA CUDA/Nsight/NVML:** documentation and proprietary tool notices were inspected. NVIDIA materials are not relicensed by the archive license. The Nsight agreement's restriction on distributing direct cross-vendor benchmark results was specifically noted; this contribution includes no such result. Any future such publication requires separate rights review.
- **Papers and reports:** DOI, OSTI, arXiv, or open-access availability is not treated as a reuse license. No paper figures or substantial text are copied.
- **Original material:** the README prose and `benchmark_accounting.py` are original to this contribution. The requested archive rights block is reproduced with its authorization sentence adapted to this new contribution.

## Verification limits and unresolved issues

- No GPU/CUDA, NVML, Nsight, distributed, or STREAM execution was performed for this contribution. No upstream performance result was reproduced or certified.
- The NVIDIA documentation URLs are living documents. Exact version labels and access dates are recorded, but those pages do not provide a source commit or content hash here. Direct archived release URLs could not be fetched because of HTTP 403 responses.
- S7, S8, S10, and S11 were verified at bibliographic metadata/abstract level only; their full texts were not parsed. The README deliberately makes no detailed experimental or numerical claim from them.
- STREAM's official source is a live URL without a repository commit pin. Revision 5.10 was verified from its header at inspection, but later changes at that URL are possible.
- PyTorch's pinned benchmark README labels its components work in progress. The example is not a promise of stable behavior across PyTorch releases.
- The Python example is host-only and synchronous. Its seed reproduces randomized order, not elapsed times. Median/MAD summaries are descriptive, not confidence intervals, and its ratios are not GPU speedup claims.
- License review is a source-notice check, not legal advice. Direct cross-vendor benchmark publication and any future vendoring of third-party code require a fresh rights review.

## Original example test results

The example was executed without installing anything. The JSON run reported **CPython 3.13.17** on **Windows Server 2025, 10.0.26100 SP0**. These are observed environment details, not a portable performance claim.

### JSON validation run

Emitting command:

```text
python benchmark_accounting.py --json
```

The JSON was parsed successfully with the Python standard library. Observations:

| Field | Observed value |
|---|---|
| Schema | 1 |
| Input size / rounds / warmup per implementation / seed | 200000 / 21 / 3 / 1729 |
| Correctness checks passed | 48 |
| Raw samples | 42 (21 per implementation) |
| Comprehension median / MAD / min / max | 6,966,000 / 316,300 / 6,485,600 / 8,805,700 ns |
| Operator-map median / MAD / min / max | 8,884,100 / 217,900 / 8,055,300 / 9,640,100 ns |
| Paired operator-map/comprehension ratio median / MAD | 1.2921762848119438 / 0.07960463417558894 |
| Paired ratio min / max | 1.094756805251144 / 1.449646453824727 |
| First / last randomized order | `operator_map-comprehension` / `comprehension-operator_map` |

These numbers describe only that JSON run on that host. They are not upstream results, not a confidence interval, and not a general statement that one Python implementation is faster.

- The JSON metadata records the timing boundary: Python dispatch, the implementation call, and output-list allocation are included; correctness comparison is outside the timed region. Warmup timing samples are discarded, while warmup correctness checks are included in the reported check count. Non-positive timing samples raise a clear `RuntimeError` rather than causing an unchecked ratio division.

### Human-format smoke run

The separate command `python benchmark_accounting.py` also passed all **48** correctness checks. It observed comprehension median/MAD/range **7,280,800 / 428,000 / 6,121,600–11,087,200 ns**, operator-map median/MAD/range **9,228,100 / 507,300 / 7,755,800–12,471,500 ns**, and paired-ratio median/MAD/range **1.194924 / 0.071135 / 0.901861–1.739970**. The difference from the JSON run is expected run-to-run variation; neither run is a benchmark of a GPU kernel.

### Edge-case and structural checks

The command `python benchmark_accounting.py --size 1 --rounds 2 --warmup 0 --seed 7 --json` was parsed successfully. It passed **4** correctness checks, emitted **4** samples, and every recorded duration was nonnegative. The default and JSON runs also confirmed that warmup calls are excluded from the raw sample count and that each round contains both implementations.

## Documentation validation

- UTF-8 decoding passed for all three contribution files.
- The prohibited local-path and file-scheme URI scan returned no matches; the prohibited non-final marking scan also returned no matches.
- Seven relative Markdown link occurrences resolve to existing files. Four inline Markdown and 21 angle-bracket external HTTP(S) links passed syntax parsing; this is not a guarantee of future availability.
- Python AST parsing passed. The final default, JSON, and edge-case executions passed as recorded above.
- The archive status remained clean at commit `124b653a2f84495d8a0f58dc4a9707856666239f`; the contribution directory contains exactly the three intended files.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and an original standard-library Python benchmarking/accounting example with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, documentation, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
