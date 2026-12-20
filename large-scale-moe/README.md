# Large-scale MoE serving — EP, MLA, parallelism, capacity, and interconnects

*Corrected contribution combining PRs #19 and #20 (`refs/pull/19/head` at `8f2d5c376c979161ad4d9fd671b947887731182d`; `refs/pull/20/head` at `c7e6663a3b37ae2412942d7e8237a1609f4b2a16`). It covers the shared capacity and distributed-serving problem rather than maintaining overlapping folder topics. FP8 compute, activation paths, weight-only quantization, and FP8 KV are in [quantization](../quantization/README.md); scheduling is in [inference systems](../inference-systems/README.md); cost and goodput are in [serving economics](../serving-economics/README.md). No upstream code or model artifacts are vendored.*

## Capacity arithmetic

For `N` parameters stored at `b` bytes per parameter, weight storage is approximately `N × b`. Using decimal TB (`1 TB = 10^12` bytes):

| Total parameters | BF16/FP16 weights (2 B/parameter) | 8-bit weights (1 B/parameter) |
|---|---:|---:|
| 1T | 2.0 TB | 1.0 TB |
| 2T | 4.0 TB | 2.0 TB |

These are **derived weight-only estimates**, not measured deployment sizes. They exclude KV cache, activations, redundant experts, metadata, fragmentation, and usable-memory headroom. Precision choices and their compute implications are discussed in [quantization](../quantization/README.md).

## Parallelism axes

| Axis | What it shards or replicates | Main communication/capacity consideration |
|---|---|---|
| Tensor parallelism (TP) | Matrices within layers across devices | Frequent all-reduce; often kept within a fast interconnect domain |
| Data parallelism (DP) | Independent request streams/replicas | Replicates work and weight capacity; does not remove expert routing |
| Expert parallelism (EP) | Experts across devices | Token dispatch/combine all-to-all and expert-load imbalance |
| Pipeline parallelism (PP) | Layers/stages across devices | Adds pipeline stages and bubbles; can be used for inference |

**PP is not training-only.** The DeepSeek-V3 README §6.5 documents vLLM v0.6.6 pipeline parallelism for multi-machine DeepSeek-V3 inference. The Kimi-K2 deployment guide likewise says to combine with pipeline parallelism above 16 GPUs. The DeepSeek-V3 technical report's TP4/DP/EP inference design is a particular design choice, not evidence that PP is unused for inference. Exact pins are in [PROVENANCE.md](PROVENANCE.md).

## Expert parallelism and dispatch

EP shards experts and requires tokens to be dispatched to their routed experts and the results combined. That all-to-all can be a decode critical-path cost, especially across nodes. Redundant experts can improve load balancing under skewed routing, but duplicate weight memory and rebalancing overhead must be included in capacity and cost estimates.

The DeepSeek-V3 technical report §3.4 describes a recommended inference design with:

- prefill: 4 nodes / 32 GPUs, TP4 with sequence parallelism and DP8, and EP32;
- decode: 40 nodes / 320 GPUs, TP4 with DP80, and EP320, with redundant/shared experts.

These are the paper's design points, not universal minimums or a measured 2T production benchmark. Current DeepEP/DeepGEMM implementations are implementation examples only; their APIs should not be backdated to the paper's kernels.

## MLA and KV capacity

Multi-head Latent Attention (MLA) caches a low-rank latent KV representation plus a shared decoupled RoPE key rather than a full conventional K/V pair for every head. Using the DeepSeek-V3 paper's simplified per-layer dimensions, the cached latent (`c^KV`, 512 elements) plus RoPE key (64 elements) is `576` elements versus `2 × 128 × 128 = 32,768` elements for the comparison MHA layout: approximately **57× fewer cached elements**.

That ratio is an **architecture-specific derivation from the paper's hyperparameters**, not a universal MLA ratio or an end-to-end measured serving speedup. Paging and prefix reuse are covered in [inference systems](../inference-systems/README.md), and FP8 KV is covered in [quantization](../quantization/README.md).

## Interconnects and placement

NVLink/NVSwitch and InfiniBand/RoCE provide different intra-node and inter-node communication paths. TP all-reduce and EP all-to-all place different demands on those paths; placement, latency, and actual achieved bandwidth matter more than a single headline bandwidth number.

The DeepSeek-V3 report uses historical bandwidth figures of approximately **160 GB/s for NVLink versus 50 GB/s for InfiniBand** (about a 3.2× ratio) in its design accounting. They are 2024-era paper figures, not current product specifications, and are not used here to size a new cluster.

## Evidence boundary and cross-topic map

No verified **2T-class production serving benchmark** (tokens/s, TTFT, TPOT, or goodput at production SLOs) was found in the audited primary sources. The DeepSeek-V3 32/320-GPU design and Kimi-K2 deployment examples are configuration examples from smaller systems; they must not be represented as measured 2T production results.

- Scheduling, paging, prefix caching, and decoding: [inference systems](../inference-systems/README.md).
- FP8 compute, W8A8/W8A16, weight-only quantization, and FP8 KV: [quantization](../quantization/README.md).
- Cost, pricing, offload, and goodput: [serving economics](../serving-economics/README.md).
