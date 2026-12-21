# Galaxy-LM — Native CUDA 8 GB VRAM Looped + Sparse-Grid Language Model

> Original C/C++ + CUDA 12.6 research implementation by **Talmeez Ahmad** ([TerminalDev-1/Galaxy-LM](https://github.com/TerminalDev-1/Galaxy-LM)).

Galaxy-LM is a clean-slate native C/C++ and CUDA (`sm_89`) language model training stack designed to train **100% GPU-resident** inside an **8 GB RTX 4060 Ti** (`≤ 7,168 MiB` usable VRAM, zero CPU/PCIe offloading) — scaling up to **`841.23M` unique / `2.52B` effective parameters (`120` effective layers, `40L` sparse grid)** inside **`6,062.5 MiB` VRAM**.

## Architecture Highlights

1. **Local + Global `M = 256` Normalized Squared Attention (`ReLU(s)²`):**
   - Keeps sharp attention for exact recall instead of replacing attention with fixed-size recurrent state.
   - Pairs a causal local `M = 256` window with a read-only per-layer global `M = 256` salience whiteboard (updated once after `loop == 0` backward finishes; zero target leakage across chunks).
   - Achieves **45.0% exact-zero attention sparsity** on TinyShakespeare vs. 0% for softmax (`+23.1%` faster in controlled head-to-head ablation).
2. **All-Layer Looping (`K = 3`):**
   - Runs the entire `n_layers` stack `K = 3` times with a learned `loop_emb` and per-layer activation checkpointing, tripling effective depth per GB of VRAM.
3. **Every-Layer `8 × 8` Sparse Grid FFN (Symmetric `INT8` + `G-Opt v1`):**
   - On **every layer** (`0 .. n_layers - 1`), routes each token to up to `max_k = 4` of `64` uniform `(D/8) × (D/8)` SiLU blocks via a row+column router with exact L1-normalization Jacobian backward, router input gradients, and symmetric zero-mean bias balancing.
   - Stored in **per-row symmetric `INT8` block-64** (`-127..+127`, exact zero, FP16 scale per 64 weights) and updated by `G-Opt v1`.
4. **Symmetric `INT8` Tiled `__dp4a` GEMMs + `G-Opt v1` Optimizer:**
   - Custom `32 × 32` shared-memory tiled `__dp4a` INT8 forward GEMM (**`11,437.3 GOP/s`, `38.96×` faster** than naive on RTX 4060 Ti).
   - Custom `32 × 32` shared-memory tiled backward GEMMs (`dW` and `dH`).
   - `G-Opt v1` (`~0.56 B/param` optimizer state): packed symmetric `INT4` momentum + FP32 factored `row_rms`/`col_rms` variance with `eps²` denominator scaling, bias correction, overflow-safe per-block RMS clipping, cautious sign gating, and unbiased stochastic rounding directly onto symmetric `INT8`.
   - `fb_adamw_kernel` for small FP32 tensors (embeddings, `halt_gate`, sparse grid routers).
5. **Versioned `.glm` v6 Checkpoints w/ IEEE CRC32:**
   - Packed 52-byte header with payload byte count and 256-entry IEEE CRC32 checksum.

## Verified Benchmarks (RTX 4060 Ti `8,188 MiB`, `nvcc 12.6`, `sm_89`, zero warnings)

All runs below are from commit `68983c7` (Iteration 17, every-layer sparse grid) on TinyShakespeare (`M = 256`, byte-level `V = 256`, 90/10 split, strict non-overlapping stride `M = 256`):

| Preset | Unique Params | Effective (`K=3`) | Grid Layers | Peak VRAM | Throughput | Train Loss | Val BPC | Active Grid | Checkpoint (`.glm` v6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `small` (40 steps, `ga=4`) | `1.46M` | `4.08M` | `4L` | `1,136.5 MiB` | `12,571.2 tok/s` | `5.8576 → 3.3884` | **`4.8482`** | `48.8 / 64` | `1.76 MB` (`0xA94155C3`) |
| `50m` (25 steps, `ga=4`) | `63.64M` | `189.47M` | `12L` | `1,550.5 MiB` | `817.7 tok/s` | `5.9786 → 3.4076` | `5.2293` | `31.0 / 64` | `67.0 MB` (`0x7E86152B`) |
| `100m` (20 steps, `ga=4`) | `126.75M` | `378.41M` | `24L` | `1,948.5 MiB` | `406.2 tok/s` | `5.6779 → 4.6846` | `6.4049` | `19.3 / 64` | `132.7 MB` (`0x99219333`) |
| **`750m`** (10 steps, `ga=1`) | **`841.23M`** | **`2.52B`** | **`40L`** | **`6,062.5 MiB`** | **`80.4 tok/s`** | `5.6154 → 5.3379` | `8.1235` | `18.6 / 64` | `873.0 MB` (`0x6C992206`) |

### Core QA Suites (Iteration 15–16)

- **CPU Oracle (`src/test_sanity.cpp`, `g++ -std=c++17 -O2 -Wall -Wextra`):** **9/9 PASS**, 0 warnings.
- **GPU Core + Regressions (`cuda/test_gpu_qa.cu`, `nvcc 12.6`, `sm_89`):** **8/8 PASS**, 0 warnings — including bit-exact `G-Opt v1` parity (`wq=0 ws=0 mp=0 ms=0 rr=0 cr=0`) on `32×128`, `7×19` odd-tail, deep-layer `g=1e-3, eps=1e-4`, and `1e20f` spike; `5×7×19` `quant_2d → G-Opt v1 → Tiled GEMM` (`max_diff=0.00e+00`); and `M=512` ReLU² / `2e38f` grid-router overflow guards.
- **ReLU² vs. Softmax Controlled Ablation (`cuda/galaxy_ablation_relu2.cu`, 250 steps × `M=256`, TinyShakespeare):**
  - `Softmax`: `Val BPC = 4.1560`, `0.0%` sparsity, `141,527.9 tok/s`
  - `ReLU(s)²`: `Val BPC = 4.2103`, **`45.0%` sparsity**, **`174,274.9 tok/s` (`+23.1%` faster)**

## Files Included

- `ARCHITECTURE.md` — full design specification.
- `include/galaxy_config.h`, `include/galaxy_cpu.h` — core structs and CPU oracle declarations.
- `src/galaxy_cpu.cpp`, `src/test_sanity.cpp` — C++17 reference primitives and 9-test CPU QA suite.
- `cuda/galaxy_kernels.cuh`, `cuda/galaxy_kernels.cu` — symmetric `INT8` block-64 quant/GEMM, `ReLU(s)²` attention, `G-Opt v1`, and `8 × 8` grid router kernels.
- `cuda/galaxy_train.cu` — unified full-BPTT trainer (`small`, `50m`, `100m`, `300m`, `750m`).
- `cuda/test_gpu_qa.cu` — 8-test GPU parity and regression suite.
- `cuda/galaxy_ablation_relu2.cu` — controlled `ReLU(s)²` vs. softmax ablation on real text.
- `LICENSE` — original `ApacheNC-1.0` notice.

## Building (Windows / CUDA 12.6, `sm_89`)

```bat
nvcc -std=c++17 -O2 -arch=sm_89 -Iinclude -Icuda cuda/galaxy_kernels.cu cuda/galaxy_train.cu -o galaxy_train.exe
galaxy_train.exe --preset 750m --steps 10 --grad-accum 1 --data path\to\shakespeare.txt
```
