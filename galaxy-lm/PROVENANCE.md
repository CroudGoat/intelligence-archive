# Provenance — `galaxy-lm`

Original native C/C++ + CUDA 12.6 language model research submission prepared on **2026-12-21** (updated after maintainer review to address commit reachability, licensing clarity, validator metadata, CUDA determinism, and portability).

## Source & Exact Commits

| Field | Value |
|---|---|
| Upstream repository | [TerminalDev-1/Galaxy-LM](https://github.com/TerminalDev-1/Galaxy-LM) |
| Pushed upstream commit (this submission) | [`274f4a00b7814805d902d5b0f04e4548b6b81bdd`](https://github.com/TerminalDev-1/Galaxy-LM/commit/274f4a00b7814805d902d5b0f04e4548b6b81bdd) (`main`, **Iteration 17b**) |
| Prior commits in reachable history | `3bb65c4` (Iter 14) → `9084c5a` (Iter 15) → `18a7d2a` (Iter 16) → `68983c7` (Iter 17) → `274f4a0` (Iter 17b) |
| Copyright holder / author | **Talmeez Ahmad** |
| Upstream repository license | `ApacheNC-1.0` (Apache 2.0 + No Claude, UK/EU TDM rights reservation) — see upstream [`LICENSE`](https://github.com/TerminalDev-1/Galaxy-LM/blob/274f4a00b7814805d902d5b0f04e4548b6b81bdd/LICENSE) |
| Archive contribution license | **`MITNC-1.0`** (`LicenseRef-MITNC-1.0`), authorized by the sole copyright holder (**Talmeez Ahmad**) |

All upstream commits referenced above are pushed to `https://github.com/TerminalDev-1/Galaxy-LM` (`main`) and publicly reachable. The upstream `ApacheNC-1.0` `LICENSE` file has been removed from this archive directory so that `galaxy-lm/` does not carry a conflicting license file alongside the archive's `MITNC-1.0` license; the upstream license citation and commit pin remain recorded above.

## Per-File Origin, Adaptation & License Register

Every file in `galaxy-lm/` is original work authored by **Talmeez Ahmad** (with AI coding assistance from Google Antigravity / Gemini 4 Neon, documented in commit trailers and PR #84). No third-party source code, datasets, or model weights are vendored.

| Path in `galaxy-lm/` | Origin / Upstream Match | Summary of Iterations 15–17b Adaptations | License in Archive |
|---|---|---|---|
| `ARCHITECTURE.md` | Identical to upstream `3bb65c4` & `274f4a0` | Unchanged design specification | `MITNC-1.0` |
| `include/galaxy_config.h` | Identical to upstream `3bb65c4` & `274f4a0` | Unchanged core config structs | `MITNC-1.0` |
| `include/galaxy_cpu.h` | Adapted from `3bb65c4` (exact match to `274f4a0`) | Added `quantize_sym_int8_block64_2d` declaration | `MITNC-1.0` |
| `src/galaxy_cpu.cpp` | Adapted from `3bb65c4` (exact match to `274f4a0`) | Per-row block-64 layout, `G-Opt v1` `eps²` + bias correction + overflow-safe clipping, `double`-accumulated `total_mean_v` with `!isfinite` clamp parity, `ReLU(s)²` overflow cap (`1e15f`), grid overflow rescaling | `MITNC-1.0` |
| `src/test_sanity.cpp` | Adapted from `3bb65c4` (exact match to `274f4a0`) | Added deep-layer, `1e20f` spike, `M=512` `ReLU(s)²`, `2e38f` grid overflow, and zero-grad (`max_abs_g == 0`, mean even/odd weight movement + `ms` decay) tests; gated `[PASS]`/`[FAIL]` printout | `MITNC-1.0` |
| `cuda/galaxy_kernels.cuh` | Adapted from `3bb65c4` (exact match to `274f4a0`) | `cudaError_t` return values on all `launch_*` wrappers; added `launch_sym_int8_quant_block64_2d` | `MITNC-1.0` |
| `cuda/galaxy_kernels.cu` | Adapted from `3bb65c4` (exact match to `274f4a0`) | Per-row block-64 `G-Opt v1` & `quant_2d`, deterministic Stage 1c `gopt_v1_sum_row_rms_kernel<<<1, 1>>>` (`double` sum, zero `atomicAdd`), block-uniform `max_abs_g` barrier comment, grid-dim validation prior to mutation | `MITNC-1.0` |
| `cuda/galaxy_train.cu` | Adapted from `3bb65c4` (exact match to `274f4a0`) | Every-layer INT8 `8×8` sparse grid (`max_k = 4`, exact L1-norm router Jacobian, symmetric zero-mean bias balance), `fb_adamw_kernel` for small FP32 tensors, `--preset 750m`, `.glm` v6 format with streaming read-back self-verification (full 52-byte header `memcmp`, `eof && !bad`, exact byte count, thread-safe IEEE CRC32), relative defaults (`data/shakespeare.txt`, `galaxy_full.glm`) | `MITNC-1.0` |
| `cuda/test_gpu_qa.cu` | Adapted from `3bb65c4` (exact match to `274f4a0`) | Added `Test 8a` (deep-layer + `1e20f` spike), `Test 8b` (`5×7×19` end-to-end), `Test 8c` (`M=512` `ReLU(s)²` + grid overflow), `Test 8d` (odd-tail `5×67` zero-grad bit-exact CPU parity + decay/movement check), `Test 5` `ws` finiteness check | `MITNC-1.0` |
| `cuda/galaxy_ablation_relu2.cu` | Adapted from `3bb65c4` (exact match to `274f4a0`) | Non-mutating warmup (`do_update`), NaN propagation on all-non-finite CE rows, `--data <path>` CLI (default `data/shakespeare.txt`), `ifs.bad()` check, `isfinite` exit gate | `MITNC-1.0` |
| `README.md` | Archive-only documentation | Architecture summary, verified benchmarks pinned to exact commits, complete Linux + Windows build/run commands | `MITNC-1.0` |
| `PROVENANCE.md` | Archive-only documentation | This provenance, license, rights, and verification register | `MITNC-1.0` |

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** **Talmeez Ahmad**, as the sole copyright holder of `TerminalDev-1/Galaxy-LM` and all code in `galaxy-lm/`, authorizes this submission for inclusion in `empero-org/intelligence-archive` under **`MITNC-1.0`** (`LicenseRef-MITNC-1.0`). Regarding the upstream repository's `ApacheNC-1.0` license: Section 5 of `ApacheNC-1.0` governs *inbound* third-party contributions submitted *to* the Licensor (`Talmeez Ahmad`), and does not restrict the sole copyright holder from separately contributing and licensing his own original work under `MITNC-1.0`.
- **Scope:** This folder contributes original C/C++/CUDA source code, design documentation, and provenance notes authored by **Talmeez Ahmad** with AI coding assistance. No third-party source code, datasets, weights, checkpoints, or compiled binaries are vendored.
- **Upstream rights:** The upstream repository `TerminalDev-1/Galaxy-LM` remains available under its own `ApacheNC-1.0` license; the TinyShakespeare dataset used in benchmarks is not vendored and remains subject to its original terms.
- **Attribution:** Preserve attribution to **Talmeez Ahmad**, the upstream repository link, and commit pin `274f4a00b7814805d902d5b0f04e4548b6b81bdd`.

## Verification Summary & Honest Limits

- **Hardware verified on:** NVIDIA GeForce RTX 4060 Ti (`8,188 MiB` VRAM, `SM 8.9`, CUDA 12.6, Windows) and local CPU (`g++ -std=c++17 -O2 -Wall -Wextra`).
- **Audits:** Audited across Iterations 15–17b by three independent skeptical-yet-constructive read-only bug-scouting passes per iteration (0 Critical / 0 High bugs remaining in `274f4a0`), verifying 100% parameter update coverage, per-row block-64 `INT8` scale layout parity, deterministic `G-Opt v1` reduction (`double` sum, no `atomicAdd`), block-uniform `max_abs_g` barrier safety, full 52-byte `.glm` v6 header + streaming CRC32 read-back verification, and non-finite guards.
- **Dataset used for reported benchmarks:** TinyShakespeare (`1,115,394` bytes, 90% train / 10% held-out validation, byte-level `V = 256`); the dataset itself is not vendored in this folder.
- **Known limits (honest reporting):**
  - Benchmarks are short smoke/proof runs (`10–40` optimizer steps on TinyShakespeare byte-level text) demonstrating memory fit, numerical stability, active sparse grid routing, and finite loss decrease—not full pretraining convergence or downstream benchmark scores.
  - `galaxy_train.cu` saves and self-verifies `.glm` v6 checkpoints (full 52-byte header, exact byte count, streaming IEEE CRC32); a standalone `.glm` v6 load/inference CLI is not yet included in this submission.
  - `fb_grid_sparse_bwd_qint8_kernel` uses intra-block `atomicAdd` into `d_h_in` and `d_blocks_w`, so `750m` throughput (`79.8 tok/s`) is not yet optimized with tiled backward grid GEMMs.
  - `gopt_v1_sum_row_rms_kernel` uses a single-thread deterministic `<<<1, 1>>>` `double` sum (up to `rows = 16,384` on `750m` sparse grids). Measured `750m` throughput changed negligibly (`80.4 → 79.8 tok/s`), though a fixed-tree multi-thread deterministic reduction would be preferable for future throughput tuning.
  - Note on `float` precision: outside Stage 1c (`gopt_v1_sum_row_rms_kernel`), default `nvcc` `--fmad=true` contraction remains enabled, so small FP32 rounding differences remain possible across unrelated hardware/compiler versions.
