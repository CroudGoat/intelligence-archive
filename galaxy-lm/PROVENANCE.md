# Provenance — `galaxy-lm`

Original native C/C++ + CUDA 12.6 language model research submission prepared on **2026-12-21**.

## Source & Exact Commit

| Field | Value |
|---|---|
| Upstream repository | [TerminalDev-1/Galaxy-LM](https://github.com/TerminalDev-1/Galaxy-LM) |
| Exact commit | `68983c7` (Iteration 17, every-layer sparse grid, local `main` branch; `18a7d2a` = Iteration 16 every-other-layer grid; `9084c5a` = Iteration 15 bug-hardening pass) |
| Copyright holder / author | **Talmeez Ahmad** |
| Upstream license | `ApacheNC-1.0` (Apache 2.0 + No Claude, UK/EU TDM rights reservation) — copy preserved in `galaxy-lm/LICENSE` |
| Archive contribution license | Contributed by the sole copyright holder (**Talmeez Ahmad**) for inclusion in `empero-org/intelligence-archive` under **`MITNC-1.0`** (`LicenseRef-MITNC-1.0`) |

## Contribution Rights & Scope

- **Original work:** All included C/C++ and CUDA source files (`include/`, `src/`, `cuda/`), `ARCHITECTURE.md`, and documentation are original work authored by **Talmeez Ahmad** with AI coding assistance (`Antigravity`). No third-party source code, datasets, or model weights are vendored.
- **No binaries/checkpoints:** Compiled `.exe` binaries and `.glm` checkpoint files are intentionally excluded.
- **Dataset used for reported benchmarks:** TinyShakespeare (`1,115,394` bytes, 90% train / 10% held-out validation, byte-level `V = 256`); the dataset itself is not vendored in this folder.

## Verification Summary & Honest Limits

- **Hardware verified on:** NVIDIA GeForce RTX 4060 Ti (`8,188 MiB` VRAM, `SM 8.9`, CUDA 12.6, Windows) and local CPU (`g++ -std=c++17 -O2 -Wall -Wextra`).
- **Audits:** Audited across Iterations 15–17 by independent read-only bug-scouting passes verifying parameter coverage (`100%` of allocated tensors updated every step, including all `n_layers` sparse grid layers), per-row block-64 `INT8` scale layout parity, shared-memory barriers, exact router L1-normalization Jacobian, non-finite guards, and zero `__restrict__` aliasing UB.
- **Known limits (honest reporting):**
  - Benchmarks are short smoke/proof runs (`10–40` optimizer steps on TinyShakespeare byte-level text) demonstrating memory fit, numerical stability, active sparse grid routing, and finite loss decrease—not full pretraining convergence or downstream benchmark scores.
  - `galaxy_train.cu` saves `.glm` v6 checkpoints with CRC32 verification; a standalone `.glm` v6 load/inference CLI is not yet included in this submission.
  - `fb_grid_sparse_bwd_qint8_kernel` uses intra-block `atomicAdd` into `d_h_in` and `d_blocks_w`, so `750m` throughput (`80.4 tok/s`) is not yet optimized with tiled backward grid GEMMs.
