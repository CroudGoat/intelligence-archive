# Inference systems — scheduling, KV cache, and decoding

*Corrected contribution for PR #18 (`refs/pull/18/head`, commit `593de181d41684ac5e57a5e01cf90a75ffcb9236`). This is a general serving-systems topic, not a model-specific capacity or pricing guide. See [large-scale MoE](../large-scale-moe/README.md) for EP/MLA and parallelism, [quantization](../quantization/README.md) for precision, and [serving economics](../serving-economics/README.md) for cost and goodput. No upstream code or model artifacts are vendored.*

## Scheduling and batching

Continuous, or iteration-level, batching rebuilds the active batch after each forward pass and admits requests as capacity becomes available. It avoids holding a fixed request batch until every request finishes, but it does not by itself eliminate prefill/decode interference.

Orca reported **36.9× throughput** relative to FasterTransformer at the same latency for its GPT-3 175B evaluation. That is a paper-specific result, not a universal engine multiplier. Chunked prefill is a related scheduling mechanism: long prefills are divided into token-budgeted chunks and can be coalesced with decodes. Sarathi-Serve reported **2.6×** on Mistral-7B and up to **5.6×** on Falcon-180B with pipeline parallelism under tail-latency constraints; the results depend on the workload and scheduling policy.

## Paged KV allocation and prefix reuse

PagedAttention allocates KV cache in fixed-size, non-contiguous blocks on demand. Block sharing and copy-on-write can reduce fragmentation and make cache sharing possible. The PagedAttention paper reports **2–4× throughput** relative to FasterTransformer/Orca at equal latency in its evaluation; those numbers should not be transferred to a different engine or workload without a new measurement.

Prefix caching reuses KV tensors for a shared prompt prefix, skipping redundant prefill work. Implementations include vLLM automatic prefix caching and SGLang RadixAttention. RadixAttention organizes cached prefixes as a radix tree and adds cache-aware scheduling and eviction; it is not interchangeable with every engine's prefix-cache implementation.

The SGLang paper reports **up to 6.4× throughput and up to 3.7× lower latency** for the **SGLang system** across its evaluated workloads. The paper attributes the end-to-end result to several mechanisms together—KV-cache reuse, intra-program parallelism, and faster constrained decoding. These figures must therefore **not** be attributed to RadixAttention alone or presented as a RadixAttention-only ablation.

Prefix reuse can reduce TTFT and prefill FLOPs, but its value depends on the actual prefix hit rate. A cache implementation's flags, eviction policy, and retention behavior are version-specific; the pinned documentation is listed in [PROVENANCE.md](PROVENANCE.md).

## Speculative and multi-token decoding

Speculative decoding uses a draft to propose tokens and the target model to verify them. With the appropriate rejection-sampling procedure, verification preserves the target distribution. Draft acceptance, verification cost, batch size, and whether decoding is memory-bound determine whether the approach helps.

Medusa uses multiple decoding heads and tree-based verification. The paper's **general Medusa-2 speedup range is 2.3–2.8× across prompt types**. The **3.62×** figure is the paper's **Extraction-category result on Vicuna-7B**, not the general Medusa-2 range. EAGLE and trained multi-token-prediction heads are related approaches, but this note does not assert an acceptance rate, speedup, or engine-support claim without a matching primary evaluation and release pin.

## Prefill/decode disaggregation

Prefill and decode have different compute and memory profiles. Disaggregation places them in separate GPU pools and transfers KV state between them. This can isolate the two phases, but it also introduces KV-transfer bandwidth, connector/load-balancing overhead, and a second pool to operate.

DistServe, Splitwise, and Mooncake are research systems with workload-specific evaluations. Their throughput, latency, cost, and production claims are not interchangeable; the economic and goodput interpretation is kept in [serving economics](../serving-economics/README.md).

## KV management and the precision boundary

KV management includes block allocation, eviction, recomputation, and offload. Reusing a cached prefix and reducing the bytes needed to store each cached token are different optimizations. FP8 and other KV precision formats are covered in [quantization](../quantization/README.md); MLA's architecture-specific KV reduction is covered in [large-scale MoE](../large-scale-moe/README.md). Halving KV bytes does not automatically imply the same throughput gain: scales, kernel support, eviction, and workload all matter.

## Evidence limits

- Engine feature support is tied to the exact documentation pins in [PROVENANCE.md](PROVENANCE.md), not to an unversioned `latest` page.
- Medusa engine support, EAGLE-3 numbers, and a vLLM-specific prefix-caching speedup were not verified and are not claimed here.
- No verified 2T-class production serving benchmark is asserted in this topic; see the evidence boundary in [large-scale MoE](../large-scale-moe/README.md).
