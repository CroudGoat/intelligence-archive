# Provenance — kernel profiling and debugging

This is a new original research contribution. Sources were checked on **2026-12-21**. The archive checkout was inspected read-only at commit `124b653a2f84495d8a0f58dc4a9707856666239f`; no archive checkout, Git ref, pull request, or unrelated content was modified. The final contribution consists of original prose and an original standard-library Python example. No upstream source code, substantial text, figures, datasets, weights, checkpoints, traces, or model artifacts are vendored.

## Source versions and commit pins

### PyTorch: `v2.16.0`

The GitHub release metadata identified PyTorch `v2.16.0` as the latest non-prerelease release during this session. Resolving `https://api.github.com/repos/pytorch/pytorch/commits/v2.16.0` gave the exact commit:

`27e20e8715c941909a0fabc8d9efb408936a04b1`

All PyTorch source documents and implementation files below were read at that commit. The commit is used in the links rather than a mutable `main` or `stable` branch.

| ID | Pinned files inspected |
|---|---|
| S01 | [`torch/profiler/profiler.py`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/torch/profiler/profiler.py) and [`docs/source/profiler.md`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/profiler.md). The implementation supplied activity availability, schedule, export, aggregation, shape/stack, and CUPTI-fallback behavior. |
| S02 | [`docs/source/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.md`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.md), plus [`torch/_dynamo/utils.py`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/torch/_dynamo/utils.py) for the `compile_times` implementation. |
| S03 | [`docs/source/user_guide/torch_compiler/torch.compiler_troubleshooting.md`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/user_guide/torch_compiler/torch.compiler_troubleshooting.md) and [`docs/source/user_guide/torch_compiler/torch.compiler_inductor_profiling.md`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/user_guide/torch_compiler/torch.compiler_inductor_profiling.md). |
| S04 | [`docs/source/notes/numerical_accuracy.md`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/notes/numerical_accuracy.md) and [`docs/source/notes/randomness.md`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/notes/randomness.md). |
| S05 | [`docs/source/cuda._sanitizer.md`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/cuda._sanitizer.md). The page explicitly labels the feature a prototype. |
| S12 | [`docs/source/notes/gradcheck.md`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/notes/gradcheck.md), [`docs/source/testing.md`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/testing.md), [`torch/testing/_comparison.py`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/torch/testing/_comparison.py), and [`torch/autograd/anomaly_mode.py`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/torch/autograd/anomaly_mode.py). |

The actual [`LICENSE`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/LICENSE) file at this commit was inspected. It contains contributor copyright notices and BSD 3-clause redistribution conditions. Its fetched SHA-256 was `bd018feef8825e88181c84eb7e3aa4eafb8f08a20d9fd6ef948569610c4a3e43` (3,464 bytes). No PyTorch code or substantial documentation text is copied into the contribution; links and short technical names are retained for attribution.

### LLVM: `llvmorg-20.1.8`

The release page for `llvmorg-20.1.8` identified commit `87f0227cb60147a26a1eeb4fb06e3b505e9c7261`. Raw files at that commit returned successfully for the sanitizer documentation:

| ID | Pinned file inspected |
|---|---|
| S09 | [`clang/docs/ThreadSanitizer.rst`](https://github.com/llvm/llvm-project/blob/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/clang/docs/ThreadSanitizer.rst) |
| S10 | [`clang/docs/AddressSanitizer.rst`](https://github.com/llvm/llvm-project/blob/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/clang/docs/AddressSanitizer.rst) and [`clang/docs/UndefinedBehaviorSanitizer.rst`](https://github.com/llvm/llvm-project/blob/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/clang/docs/UndefinedBehaviorSanitizer.rst) |
| S11 | [`clang/docs/MemorySanitizer.rst`](https://github.com/llvm/llvm-project/blob/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/clang/docs/MemorySanitizer.rst) |

The actual [`LICENSE.TXT`](https://github.com/llvm/llvm-project/blob/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/LICENSE.TXT) at this commit was inspected. It states that the LLVM Project is under Apache License 2.0 with LLVM Exceptions and also contains third-party and legacy license notices. Its fetched SHA-256 was `8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee` (15,141 bytes). No LLVM code or substantial documentation text is vendored.

LLVM `llvmorg-23.1.8` was also examined as a candidate through GitHub release metadata; its resolved commit was `8bd1f7f0e77138b8a5a310dd1d74e74510aa32a3`. The expected sanitizer pages were not retrievable at the probed `llvm/docs`, `compiler-rt/docs`, or `clang/docs` paths for that commit, so this contribution does not make claims about LLVM 23.1.8 sanitizer behavior. The verified LLVM 20.1.8 files are used instead.

### NVIDIA documentation

No source commit pin was available from the inspected NVIDIA documentation pages. The guide therefore records the displayed product versions, retrieval date, and SHA-256 fingerprints of the fetched HTML below. It does not infer an open-source license or a repository commit for Nsight Systems, Nsight Compute, or Compute Sanitizer.

| ID | Displayed version and pages inspected |
|---|---|
| S06 | Nsight Systems documentation displayed `v2026.6`; its release notes also contained `2026.6.1` highlights. Inspected `UserGuide/index.html`, `ReleaseNotes/index.html`, `Archives/index.html`, `CopyrightAndLicenses/index.html`, and documentation metadata. |
| S07 | Nsight Compute documentation displayed `v2026.4.1`. Inspected `ProfilingGuide/index.html`, `NsightComputeCli/index.html`, `ComputeTriage/index.html`, `ReleaseNotes/index.html`, `Archives/index.html`, `CopyrightAndLicenses/index.html`, and documentation metadata. The Sphinx `VERSION` metadata value `13.5` was not treated as the product version; the visible product header is `v2026.4.1`. |
| S08 | Compute Sanitizer documentation displayed `v2026.4.0`. Inspected `ComputeSanitizer/index.html`, `ReleaseNotes/index.html`, `CopyrightAndLicenses/index.html`, and documentation metadata. |

The main documentation pages displayed these build dates: Nsight Systems **Nov 04, 2026**, Nsight Compute **Nov 19, 2026**, and Compute Sanitizer **Nov 04, 2026**. The top-level NVIDIA URLs are mutable; the fingerprints below identify the bytes read during this session.

## License verification

| Implementation or material | Actual notice inspected | Result and reuse boundary |
|---|---|---|
| PyTorch profiler, compiler, numerical, testing, and stream-sanitizer sources | [`LICENSE`](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/LICENSE) at commit `27e20e8715c941909a0fabc8d9efb408936a04b1` | BSD 3-clause terms and contributor notices verified. Only attribution and original synthesis are included. |
| LLVM ThreadSanitizer, AddressSanitizer, UndefinedBehaviorSanitizer, and MemorySanitizer sources | [`LICENSE.TXT`](https://github.com/llvm/llvm-project/blob/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/LICENSE.TXT) at commit `87f0227cb60147a26a1eeb4fb06e3b505e9c7261` | Apache-2.0 with LLVM Exceptions, plus third-party and legacy notices, verified. No implementation files are vendored. |
| Nsight Systems, Nsight Compute, and Compute Sanitizer | Each product's [`CopyrightAndLicenses`](https://docs.nvidia.com/nsight-systems/CopyrightAndLicenses/index.html) page; corresponding Nsight Compute and Compute Sanitizer pages were also read | The pages contain NVIDIA software license agreements and third-party notices. The documentation JavaScript inspected for all three products carries `SPDX-License-Identifier: LicenseRef-NvidiaProprietary`. These are proprietary tools; no open-source implementation license is asserted. |

The NVIDIA copyright pages list third-party components with their own notices. Those components are not included here. The contribution links to documentation and paraphrases technical behavior; it does not copy upstream figures, substantial prose, sample programs, or artifacts. License inspection is a provenance check, not a legal opinion.

## NVIDIA fetched-content fingerprints

SHA-256 values were computed over the HTTPS response bytes in memory. They are retrieval fingerprints, not NVIDIA-supplied signatures.

| Page | SHA-256 | Bytes |
|---|---|---:|
| [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) | `55c048476ded375d7f00a16ab960e9d3047aa452bcb3fbede2f462dce8ebf1b0` | 1,314,852 |
| [Nsight Systems Release Notes](https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html) | `45b26ccff54d699092bdf6bdf73efc81db233e49661cf3e98487cceb7226120e` | 50,764 |
| [Nsight Systems Copyright and Licenses](https://docs.nvidia.com/nsight-systems/CopyrightAndLicenses/index.html) | `a35184322083a9a26413f333168bdeb07aa0597df1fee1efdbe6e3e565137b30` | 333,129 |
| [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) | `0ce6578d85fc937fafa7faccdd334a21211eeab18d1cfca4de6a26949d1f2fc3` | 383,205 |
| [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) | `63e9e9ddaf93fa21f9dacebd0762379fcdc5231821e5540df504b0849b35cd7a` | 162,930 |
| [Nsight Compute Release Notes](https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html) | `ab8c088a02d7b5144c59d0330fd1e5514dc2f558ff0921f62a76845ff0336f08` | 237,932 |
| [Nsight Compute Copyright and Licenses](https://docs.nvidia.com/nsight-compute/CopyrightAndLicenses/index.html) | `c58cb98e4cc08370e2c82493577a2a0b68d85e9dfeadf8d0a629bad219ded996` | 145,442 |
| [Compute Sanitizer guide](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) | `acf087903ada8211fb86a73eb11a5bbd90fcb840aed3d29332b10aa6be11c35e` | 207,478 |
| [Compute Sanitizer Release Notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html) | `c9be0c94a1fbeedbb05374f420a61480fbeb0b432f7990baecad5f2066de2188` | 87,128 |
| [Compute Sanitizer Copyright and Licenses](https://docs.nvidia.com/compute-sanitizer/CopyrightAndLicenses/index.html) | `5b956d92116560e9702faa41f1caa25ec570b6bda93e3d45bc62b64af864510d` | 72,598 |

## Searches and verification performed

### Repository and release discovery

- Read the archive HEAD and worktree status with Git, and read the archive license and rights template without changing them. HEAD was `124b653a2f84495d8a0f58dc4a9707856666239f` before and after the work.
- Queried `https://api.github.com/repos/pytorch/pytorch/releases/latest` and `https://api.github.com/repos/pytorch/pytorch/commits/v2.16.0`; used the resulting tag and commit for all PyTorch pins.
- Listed PyTorch documentation directories through the GitHub Contents API at the pinned commit and then read the selected raw files. Search terms within those files included `ProfilerActivity`, `schedule`, `export_chrome_trace`, `record_shapes`, `graph_breaks`, `guards`, `recompiles`, `dynamic`, `kernel_code`, `numerical_accuracy`, `randomness`, `gradcheck`, `assert_close`, and `set_detect_anomaly`.
- Queried LLVM release metadata and release HTML. Probed the expected sanitizer paths under `llvm/docs` and `compiler-rt/docs`; those probes returned 404. The successful LLVM 20.1.8 paths are under `clang/docs`, as listed above. A later GitHub API contents request returned a rate-limit error, so no claim relies on that response; raw files and release HTML supplied the verified pins.
- Probed GitHub repository URLs for NVIDIA Nsight Systems, Nsight Compute, and Compute Sanitizer; they returned 404. This contribution links no implementation repository for those proprietary tools.

### NVIDIA documentation discovery

- Read the top-level documentation, release notes, user/profiling guides, CLI guide, triage guide, archives, copyright pages, `documentation_options.js`, and `version-patch.js` for the three NVIDIA products.
- Filtered the documentation text for focused collection and CUPTI behavior, PyTorch annotations, `nsys stats`, metric sets and sections, replay and overhead, kernel/process filters, Compute Triage, and the `memcheck`, `racecheck`, `synccheck`, and `initcheck` tools.
- Probed guessed top-level versioned URLs such as `docs.nvidia.com/nsight-systems/2026.6/` and `docs.nvidia.com/nsight-compute/2026.4/`; they returned 404. The archive pages instead exposed `archive.docs.nvidia.com` links for older releases. Current-version claims therefore use the visible version headers and the hashes above, not a guessed immutable URL.
- A general DuckDuckGo search for LLVM sanitizer documentation returned a bot challenge and supplied no evidence. The LLVM claims come only from the pinned repository files.

### Original example

The only executable example is [examples/numerical_benchmark.py](examples/numerical_benchmark.py). It was written specifically for this contribution and imports only `math`, `statistics`, and `timeit` from the Python standard library. It contains no upstream code or data.

Run from the topic directory:

```bash
python examples/numerical_benchmark.py
```

Environment: Windows Server 2025 (`Windows-2025Server-10.0.26100-SP0`), Python 3.13.17, 64-bit AMD64. The command exited with status 0 and produced:

```text
naive_sum=0.0
math_fsum=1000.0
naive_sum: median=0.000026189s min=0.000024561s per call
math_fsum: median=0.000010373s min=0.000010293s per call
```

The program asserts that `math.fsum(VALUES) == 1000.0`; that assertion passed. It uses 100 calls per timing sample and five samples per function, then reports the median and minimum per-call time. The explicit left-to-right loop and `math.fsum` produce different results for the constructed input, demonstrating summation-algorithm sensitivity. The timings vary between repeated runs on this machine; the block above is the final observed run and is not a general performance claim; in particular, no universal speedup of `math.fsum` is asserted. The example run generated no bytecode, trace, dataset, or benchmark artifact.

No PyTorch, CUDA, Nsight, Compute Sanitizer, or LLVM sanitizer command was executed. The command lines in the README are documentation-derived illustrations and have no claimed test result.

## Verification limits and unresolved issues

- No GPU, PyTorch installation, Nsight installation, CUDA toolkit, or LLVM sanitizer runtime was exercised. Performance, race, numerical, and sanitizer statements are attributed to the pinned documentation, not independently reproduced measurements.
- PyTorch and LLVM commit IDs were resolved through GitHub metadata or release HTML; no Git fetch, rebuild, or independent cryptographic signature verification was performed.
- NVIDIA's current documentation URLs are mutable, and the inspected pages did not expose a source commit pin. The recorded product versions and response hashes are the available verification boundary. Newer documentation can change CLI defaults, metric names, replay behavior, and sanitizer coverage.
- LLVM 20.1.8 is an explicit older pin selected after the LLVM 23.1.8 documentation-path probes failed. The guide does not claim that its sanitizer behavior is identical in LLVM 23.1.8 or later.
- Some PyTorch APIs used in the discussion are internal or experimental, including `torch._dynamo.utils.compile_times` and the CUDA Stream Sanitizer prototype. Their availability and behavior can change independently of the stable public API.
- Illustrative CLI commands require confirmation against the installed version's `--help`, shell quoting rules, platform permissions, and process-tree setup. They were not run and should not be treated as tested instructions.
- The standard-library timings are not statistically robust and are machine-specific. The numerical example demonstrates one constructed case; it does not establish a general ordering rule or a PyTorch numerical result.
- Third-party license terms, including licenses for components bundled with NVIDIA tools, remain applicable. No legal clearance is implied beyond the recorded inspection.

## Files

- [README.md](README.md) — original research guide and workflow.
- [PROVENANCE.md](PROVENANCE.md) — this source, license, search, and verification record.
- [examples/numerical_benchmark.py](examples/numerical_benchmark.py) — original standard-library numerical and timing example.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized by the maintainer for contribution under the archive's MITNC-1.0 license. It is not an existing submission or a corrected rewrite.
- **Scope:** this archive contributes original prose and an original standard-library Python example with attribution. No upstream source code, substantial text, datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
