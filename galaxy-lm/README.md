# Galaxy-LM — Native CUDA 8 GB VRAM Looped + Sparse-Grid Language Model

> Original C/C++ + CUDA 12.6 research implementation by **Talmeez Ahmad** ([TerminalDev-1/Galaxy-LM](https://github.com/TerminalDev-1/Galaxy-LM), pinned at [`274f4a0`](https://github.com/TerminalDev-1/Galaxy-LM/commit/274f4a00b7814805d902d5b0f04e4548b6b81bdd)).

Galaxy-LM is a clean-slate native C/C++ and CUDA (`sm_89`) language model training stack designed to train **100% GPU-resident** inside an **8 GB RTX 4060 Ti** (`≤ 7,168 MiB` usable VRAM, zero CPU/PCIe offloading) — scaling up to **`841.23M` unique / `2.52B` effective parameters (`120` effective layers, `40L` sparse grid)** inside **`6,062.5 MiB` VRAM**.

## Architecture Highlights

1. **Local + Global `M = 256` Normalized Squared Attention (`ReLU(s)²`):**
   - Keeps sharp attention for exact recall instead of replacing attention with fixed-size recurrent state.
   - Pairs a causal local `M = 256` window with a read-only per-layer global `M = 256` salience whiteboard (updated once after `loop == 0` backward finishes; zero target leakage across chunks).
   - Achieves **44.5% exact-zero attention sparsity** on TinyShakespeare vs. 0% for softmax (**`-0.0123` Val BPC, `+20.4%` faster** in controlled head-to-head ablation).
2. **All-Layer Looping (`K = 3`):**
   - Runs the entire `n_layers` stack `K = 3` times with a learned `loop_emb` and per-layer activation checkpointing, tripling effective depth per GB of VRAM.
3. **Every-Layer `8 × 8` Sparse Grid FFN (Symmetric `INT8` + `G-Opt v1`):**
   - On **every layer** (`0 .. n_layers - 1`), routes each token to up to `max_k = 4` of `64` uniform `(D/8) × (D/8)` SiLU blocks via a row+column router with exact L1-normalization Jacobian backward, router input gradients, and symmetric zero-mean bias balancing.
   - Stored in **per-row symmetric `INT8` block-64** (`-127..+127`, exact zero, FP16 scale per 64 weights) and updated by `G-Opt v1`.
4. **Symmetric `INT8` Tiled `__dp4a` GEMMs + Deterministic `G-Opt v1` Optimizer:**
   - Custom `32 × 32` shared-memory tiled `__dp4a` INT8 forward GEMM (**`11,915.6 GOP/s`, `40.98×` faster** than naive on RTX 4060 Ti).
   - Custom `32 × 32` shared-memory tiled backward GEMMs (`dW` and `dH`).
   - `G-Opt v1` (`~0.56 B/param` optimizer state): packed symmetric `INT4` momentum + FP32 factored `row_rms`/`col_rms` variance with `eps²` denominator scaling, bias correction, deterministic Stage 1c `double`-accumulated `row_rms` reduction (no `atomicAdd`), overflow-safe per-block RMS clipping, cautious sign gating, and unbiased stochastic rounding directly onto symmetric `INT8`.
   - `fb_adamw_kernel` for small FP32 tensors (embeddings, `halt_gate`, sparse grid routers).
5. **Self-Verified Versioned `.glm` v6 Checkpoints w/ IEEE CRC32:**
   - Packed 52-byte header with payload byte count and thread-safe 256-entry IEEE CRC32 checksum.
   - Immediately after saving, `galaxy_train` re-opens the file and verifies `memcmp` of all 52 header bytes, `eof && !bad`, exact payload byte count, and streaming recomputed CRC32 — gating process exit status on verification.

## Verified Benchmarks (RTX 4060 Ti `8,188 MiB`, `nvcc 12.6`, `sm_89`, zero warnings)

All runs in the first table below are from commit **`274f4a0`** (Iteration 17b) on TinyShakespeare (`M = 256`, byte-level `V = 256`, 90/10 split, strict non-overlapping stride `M = 256`), with `.glm` v6 read-back self-verification enabled:

| Preset | Unique Params | Effective (`K=3`) | Grid Layers | Peak VRAM | Throughput | Train Loss | Val BPC | Active Grid | Checkpoint (`.glm` v6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `small` (40 steps, `ga=4`) | `1.46M` | `4.08M` | `4L` | `1,136.5 MiB` | `12,461.0 tok/s` | `5.8576 → 3.3999` | `4.8608` | `43.2 / 64` | `1,760,308 B` (`0x0184838C`, verified) |
| `50m` (25 steps, `ga=4`) | `63.64M` | `189.47M` | `12L` | `1,550.5 MiB` | `803.9 tok/s` | `5.9786 → 3.3779` | `5.0009` | `34.9 / 64` | `67,005,492 B` (`0x54C9ADCE`, verified) |
| **`750m`** (10 steps, `ga=1`) | **`841.23M`** | **`2.52B`** | **`40L`** | **`6,062.5 MiB`** | **`79.8 tok/s`** | `5.6154 → 4.7168` | **`8.0273`** | `17.5 / 64` | `872,998,964 B` (`0x3F2791D1`, verified) |

*(Prior Iteration 17 commit `68983c7` also verified `--preset 100m`: `126.75M` unique / `378.41M` eff., `24L` grid, `1,948.5 MiB`, `406.2 tok/s`, `5.6779 → 4.6846`, `Val BPC = 6.4049`, `grid=19.3/64`, `.glm` v6 `132,675,636 B`, `CRC32=0x99219333`, PASS.)*

### Core QA & Ablation Suites (commit `274f4a0`)

- **CPU Oracle (`src/test_sanity.cpp`, `g++ -std=c++17 -O2 -Wall -Wextra`):** **9/9 PASS**, 0 warnings (incl. zero-grad Test 4 checking `ms` decay and mean even/odd weight movement).
- **GPU Core + Regressions (`cuda/test_gpu_qa.cu`, `nvcc 12.6`, `sm_89`):** **8/8 PASS**, 0 warnings — including:
  - `Test 7 (256×512×1024)` tiled `__dp4a` GEMM: **`11,915.6 GOP/s` (`40.98×` faster)**, `max_diff=0.00e+00`.
  - `Test 8a`: deep-layer `g=1e-3, eps=1e-4` (`w0=0.4901`) + `1e20f` spike exact CPU parity.
  - `Test 8b`: `5×7×19` `quant_2d → G-Opt v1 → Tiled GEMM` (`max_diff=0.00e+00`).
  - `Test 8c`: `M=512` `ReLU(s)²` (`y=1.0000`) & `2e38f` grid-router overflow (`sum=1.0000`, `cnt=2`).
  - `Test 8d`: odd-tail `5×67` all-zero gradient (`max_abs_g == 0`): **`wq=0 ws=0 mp=0 ms=0 rr=0 cr=0 moved=107`**.
- **ReLU² vs. Softmax Controlled Ablation (`cuda/galaxy_ablation_relu2.cu`, 250 steps × `M=256`, TinyShakespeare):**
  - `Softmax`: `Val BPC = 4.1560`, `0.0%` sparsity, `144,184.6 tok/s`
  - `ReLU(s)²`: **`Val BPC = 4.1437` (`-0.0123`)**, **`44.5%` sparsity**, **`173,531.1 tok/s` (`+20.4%` faster)**

## Files Included

- `ARCHITECTURE.md` — full design specification.
- `include/galaxy_config.h`, `include/galaxy_cpu.h` — core structs and CPU oracle declarations.
- `src/galaxy_cpu.cpp`, `src/test_sanity.cpp` — C++17 reference primitives and 9-test CPU QA suite.
- `cuda/galaxy_kernels.cuh`, `cuda/galaxy_kernels.cu` — symmetric `INT8` block-64 quant/GEMM, `ReLU(s)²` attention, deterministic `G-Opt v1`, and `8 × 8` grid router kernels.
- `cuda/galaxy_train.cu` — unified full-BPTT trainer (`small`, `50m`, `100m`, `300m`, `750m`) with `.glm` v6 read-back verification.
- `cuda/test_gpu_qa.cu` — 8-test GPU parity and regression suite.
- `cuda/galaxy_ablation_relu2.cu` — controlled `ReLU(s)²` vs. softmax ablation on real text (`--data <path>`).
- `PROVENANCE.md` — exact upstream commit pin, per-file register, and `MITNC-1.0` authorization.

*(Upstream repository license is `ApacheNC-1.0`; see `PROVENANCE.md` for details on the sole copyright holder's `MITNC-1.0` archive contribution authorization.)*

## Building & Running (Reproducible Commands)

All executables default to relative dataset path `data/shakespeare.txt` (override with `--data <path>`) and checkpoint path `galaxy_full.glm` (override with `--save <path>`). TinyShakespeare is not vendored in this folder. Replace `-arch=sm_89` if targeting a GPU architecture other than Ada Lovelace (e.g., `sm_86` for Ampere, `sm_80` for A100).

### Linux (`g++` + `nvcc` / CUDA 12.x)

```bash
cd galaxy-lm

# 1. CPU sanity oracle (no GPU required)
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude src/galaxy_cpu.cpp src/test_sanity.cpp -o galaxy_test_cpu
./galaxy_test_cpu

# 2. GPU parity & regression QA suite
nvcc -std=c++17 -O2 -arch=sm_89 -Iinclude -Icuda cuda/galaxy_kernels.cu cuda/test_gpu_qa.cu src/galaxy_cpu.cpp -o test_gpu_qa
./test_gpu_qa

# 3. Full-BPTT trainer (presets: small, 50m, 100m, 300m, 750m)
nvcc -std=c++17 -O2 -arch=sm_89 -Iinclude -Icuda cuda/galaxy_kernels.cu cuda/galaxy_train.cu -o galaxy_train
./galaxy_train --preset small --steps 40 --data path/to/shakespeare.txt --save galaxy_small.glm
./galaxy_train --preset 50m   --steps 25 --data path/to/shakespeare.txt --save galaxy_50m.glm
./galaxy_train --preset 750m  --steps 10 --grad-accum 1 --data path/to/shakespeare.txt --save galaxy_750m.glm

# 4. ReLU(s)^2 vs. Softmax controlled ablation
nvcc -std=c++17 -O2 -arch=sm_89 cuda/galaxy_ablation_relu2.cu -o galaxy_ablation_relu2
./galaxy_ablation_relu2 --data path/to/shakespeare.txt
```

### Windows (Developer Command Prompt / MSVC + CUDA 12.6)

```bat
cd galaxy-lm

:: 1. CPU sanity oracle (MSVC or MinGW g++)
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude src/galaxy_cpu.cpp src/test_sanity.cpp -o galaxy_test_cpu.exe
galaxy_test_cpu.exe

:: 2. GPU parity & regression QA suite
nvcc -std=c++17 -O2 -arch=sm_89 -Iinclude -Icuda cuda/galaxy_kernels.cu cuda/test_gpu_qa.cu src/galaxy_cpu.cpp -o test_gpu_qa.exe
test_gpu_qa.exe

:: 3. Full-BPTT trainer (presets: small, 50m, 100m, 300m, 750m)
nvcc -std=c++17 -O2 -arch=sm_89 -Iinclude -Icuda cuda/galaxy_kernels.cu cuda/galaxy_train.cu -o galaxy_train.exe
galaxy_train.exe --preset small --steps 40 --data path\to\shakespeare.txt --save galaxy_small.glm
galaxy_train.exe --preset 50m   --steps 25 --data path\to\shakespeare.txt --save galaxy_50m.glm
galaxy_train.exe --preset 750m  --steps 10 --grad-accum 1 --data path\to\shakespeare.txt --save galaxy_750m.glm

:: 4. ReLU(s)^2 vs. Softmax controlled ablation
nvcc -std=c++17 -O2 -arch=sm_89 cuda/galaxy_ablation_relu2.cu -o galaxy_ablation_relu2.exe
galaxy_ablation_relu2.exe --data path\to\shakespeare.txt
```
