# Sliding-window attention: systems and evaluation

*Original research synthesis, 2026-12-21. This topic covers implementations, fused kernels, backend constraints, prefill/decode/serving, evaluation protocols, counterevidence, and license provenance. Mathematical mask foundations are in the foundations topic (swa-foundations/README.md). Exact source pins, license checks, searches, verification limits, and tests are in [PROVENANCE.md](PROVENANCE.md). No upstream code, figures, datasets, weights, checkpoints, result files, or model artifacts are included.*

## 1. Four layers that must not be conflated

A serving claim about SWA usually combines four independent mechanisms:

1. **Mask semantics:** which query-key pairs are allowed, including causality and self-inclusion.
2. **Attention kernel:** how scores and softmax are tiled, fused, parallelized, and executed on a device.
3. **KV-state management:** how keys and values are stored, paged, shared, evicted, or recomputed.
4. **Serving schedule:** how prefill, decode, batching, prefix reuse, and request scheduling interact.

FlashAttention primarily addresses the second layer. PagedAttention primarily addresses the third. FlashInfer spans kernel generation and serving-oriented state formats. vLLM and xFormers are integration points where mask configuration, backend dispatch, and cache policy meet. A speedup in one layer cannot be attributed to another without an ablation.

## 2. Implementation landscape at verified pins

| ID | Implementation | Verified snapshot | Relevant verified behavior |
|---|---|---|---|
| S5 | Official FlashAttention repository | Tag `v2.8.3`, commit `060c9188beec3a8b62b33a3bfa6d5d2d44975fab` | Python interfaces expose inclusive `window_size=(left, right)`; C++ has a compile-time local-attention guard; KV-cache API documents no backward pass |
| S6 | Official FlashInfer repository | Tag `v0.2.8`, commit `3f8317c67ac129facb8525b2fb581be42f634459` | Decode/prefill APIs expose `window_left`; paged wrappers separate `plan` and `run`; kernel variants and dtype paths impose additional constraints |
| S7 | vLLM serving integration | Tag `v0.6.6`, commit `f49777ba62b4926d0f8c100ab06edb03c5c10098` | Converts model window `W` to `(W - 1, 0)`; has model-level cache eviction; interleaved attention and prefix caching have version-specific limitations |
| S8 | xFormers attention operators | Tag `v0.0.29`, commit `56be3b5e7f390072a5a0e95e5e64916916dc9cd0` | Provides total-window and left/self/right mask classes plus operator dispatch; parameter conventions differ between classes |

These snapshots are evidence for the statements below, not claims about current `main` branches or every release. Full links and inspected files are listed in [PROVENANCE.md](PROVENANCE.md#repository-pins-and-license-verification).

## 3. Window semantics in the pinned APIs

### 3.1 FlashAttention: inclusive distances, not total width

The pinned `flash_attn_func` documentation says query `i` attends to keys in

```text
[i - window_size[0], i + window_size[1]]
```

inclusive. For rectangular inputs it uses the bottom-right offset:

```text
[i + seqlen_k - seqlen_q - left, i + seqlen_k - seqlen_q + right].
```

Therefore, with causal masking enabled, a self-inclusive causal width `W` maps to `left = W - 1` and `right = 0`. A value of `(-1, -1)` means an unbounded window. The KV-cache interface uses the same convention and explicitly states that it does not support backward propagation. See the [pinned Python interface](https://github.com/Dao-AILab/flash-attention/blob/060c9188beec3a8b62b33a3bfa6d5d2d44975fab/flash_attn/flash_attn_interface.py#L1001-L1092) and [KV-cache documentation](https://github.com/Dao-AILab/flash-attention/blob/060c9188beec3a8b62b33a3bfa6d5d2d44975fab/flash_attn/flash_attn_interface.py#L1476-L1525).

Two backend qualifications matter:

- The C++ source defines causal attention as the special case `left < 0` and `right == 0`, and contains a `FLASHATTENTION_DISABLE_LOCAL` guard that rejects local attention in builds with that feature disabled. A Python signature alone therefore does not prove that a particular binary supports SWA. See [flash_api.cpp, lines 137–148](https://github.com/Dao-AILab/flash-attention/blob/060c9188beec3a8b62b33a3bfa6d5d2d44975fab/csrc/flash_attn/flash_api.cpp#L137-L148).
- The pinned README lists “Sliding Window” among work items for its AMD Triton backend while documenting sliding-window arguments in the main interface. Support must be checked per backend rather than generalized from the CUDA API. See the [pinned README](https://github.com/Dao-AILab/flash-attention/blob/060c9188beec3a8b62b33a3bfa6d5d2d44975fab/README.md).

### 3.2 FlashInfer: `window_left` and plan/run separation

The pinned decode and prefill APIs expose `window_left`, with `-1` selecting full sequence length. When sliding-window mode is enabled, the CUDA prefill mask rejects keys satisfying `kv_idx + window_left < idx_in_original_seq`, where the aligned query position is `q_idx + kv_len - qo_len`. Consequently, a causal local row with no right-side extension contains `window_left + 1` positions including self when enough keys are available. The same aligned distance appears in the default attention variant. See [prefill.cuh, lines 842–846](https://github.com/flashinfer-ai/flashinfer/blob/3f8317c67ac129facb8525b2fb581be42f634459/include/flashinfer/attention/prefill.cuh#L842-L846) and [variants.cuh, lines 90–92](https://github.com/flashinfer-ai/flashinfer/blob/3f8317c67ac129facb8525b2fb581be42f634459/include/flashinfer/attention/variants.cuh#L90-L92).

The paged decode wrapper's `plan` method documents that it cannot be used in CUDA Graph or `torch.compile`. The FlashInfer paper describes a CPU planning stage outside graph capture and a `run` stage inside capture. Graph support is therefore API- and wrapper-specific, not a blanket property of every call. See the [pinned decode wrapper](https://github.com/flashinfer-ai/flashinfer/blob/3f8317c67ac129facb8525b2fb581be42f634459/flashinfer/decode.py#L804-L875) and [FlashInfer v2, section 3.3](https://arxiv.org/html/2501.01005v2).

Feature interactions also matter. At this pin, the FP8 branch of `single_prefill_with_kv_cache` asserts `window_left == -1`; this is a concrete restriction of that path, not a claim about every FlashInfer API or a later release. See [prefill.py, lines 898–903](https://github.com/flashinfer-ai/flashinfer/blob/3f8317c67ac129facb8525b2fb581be42f634459/flashinfer/prefill.py#L898-L903).

### 3.3 xFormers: two related but different mask classes

The pinned xFormers source provides:

- `LowerTriangularFromBottomRightLocalAttentionMask(window_size)`, whose helper uses diagonal `shift - window_size + 1`; here `window_size` is the total self-inclusive causal width under the bottom-right convention.
- `LocalAttentionFromBottomRightMask(window_left, window_right)`, whose total width is `window_left + 1 + window_right`. Its documented inequality uses `s = num_queries - num_keys`; its materialization uses the opposite sign as a matrix diagonal, `shift = num_keys - num_queries`. Both describe the same aligned geometry when the formula and diagonal are kept distinct.

See [attn_bias.py, lines 90–206](https://github.com/facebookresearch/xformers/blob/56be3b5e7f390072a5a0e95e5e64916916dc9cd0/xformers/ops/fmha/attn_bias.py#L90-L206) and [the total-window class](https://github.com/facebookresearch/xformers/blob/56be3b5e7f390072a5a0e95e5e64916916dc9cd0/xformers/ops/fmha/attn_bias.py#L242-L293). The memory-efficient attention dispatcher also checks operator support, so selecting a mask does not guarantee that every backend will execute a fused path.

### 3.4 vLLM: explicit conversion and configuration-dependent behavior

At the vLLM `v0.6.6` pin, both FlashAttention and FlashInfer backends convert a model-level `sliding_window = W` into `(W - 1, 0)`. The FlashAttention path passes that pair to `window_size`; the FlashInfer path passes the left value as `window_left`. This matches the self-inclusive convention used throughout this topic. See [FlashAttention backend, lines 614–615](https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/vllm/attention/backends/flash_attn.py#L614-L615), [FlashInfer backend, lines 759–760](https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/vllm/attention/backends/flashinfer.py#L759-L760), and the [`window_left` assignment](https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/vllm/attention/backends/flashinfer.py#L840-L884).

The same source snapshot shows why configuration must be recorded:

- For interleaved attention, the non-xFormers path treats the scheduler/model as full attention and leaves mask handling to individual layers. The xFormers path disables sliding window and caps maximum length to the minimum configured window. See [config.py, lines 301–326](https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/vllm/config.py#L301-L326).
- For a configured model-level sliding window, prefix caching raises `NotImplementedError` in `_verify_prefix_caching`. See [config.py, lines 1028–1034](https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/vllm/config.py#L1028-L1034).
- The model-level block-table path caps required blocks and drops blocks no longer needed by the sliding window. The interleaved path described above instead retains full-attention behavior. See [block_table.py, lines 146–153](https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/vllm/core/block/block_table.py#L146-L153).

These are historical, version-specific behaviors. They are useful evaluation counterexamples, not a specification for a newer vLLM release.

## 4. Fused kernels and backend considerations

### 4.1 Exact attention and memory traffic

The FlashAttention paper introduces IO-aware tiling and recomputation to avoid reading and writing the full attention matrix to HBM. Its exactness does not imply dense connectivity, and its memory-traffic result does not reduce the dense mask's logical pair count. The block-sparse extension is a separate approximation relative to dense global attention. See [FlashAttention v2, sections 3.1–3.3](https://arxiv.org/html/2205.14135v2).

FlashAttention-2 focuses on parallelism and work partitioning: reducing non-matmul work, increasing occupancy for long sequences or small batch/head counts, and distributing work between warps to reduce shared-memory communication. These optimizations do not change the attention mask. See [FlashAttention-2 v1, sections 3.1–3.3](https://arxiv.org/html/2307.08691v1).

### 4.2 A backend checklist

Before comparing two kernels, record and test:

- **Mask support:** causal, local, rectangular/bottom-right, variable lengths, custom masks, and empty-row behavior.
- **Build support:** compile-time feature flags, backend implementation, and whether a fallback occurred.
- **Data support:** FP16/BF16/FP32/FP8 paths, head dimensions, KV heads versus query heads, and KV layout.
- **State support:** contiguous, ragged/varlen, and paged KV caches; block size and page-table handling.
- **Execution support:** training forward/backward versus inference only; JIT/AOT compilation; CUDA Graph capture points; `torch.compile` compatibility.
- **Numerical behavior:** accumulation precision, softmax stability, output tolerance, NaN handling, and deterministic versus nondeterministic reductions.
- **Scheduling:** host planning time, device kernel time, workspace allocation, and graph replay requirements.

A fused kernel is not automatically faster for every shape. Tile size, occupancy, memory bandwidth, query length, KV length, and batch shape all affect the result. The FlashInfer paper specifically discusses different tile choices for prefill and decode and evaluates variable-length distributions rather than assuming one shape is representative [S4, sections 3.2 and 4.2](https://arxiv.org/html/2501.01005v2).

## 5. Prefill, decode, and serving math

### 5.1 Work differs by phase

For causal prefill of length `N`, the allowed-pair count under this topic's self-inclusive window is

```text
sum_i min(i + 1, W).
```

For one-token decode with `T` total tokens including the current token, the count is `min(T, W)`. Chunked prefill with `Q > 1` queries and `K > Q` keys needs the bottom-right alignment rule; it is not interchangeable with either ordinary prefill or single-token decode.

The original [serving_math.py](serving_math.py) implements these counts and a dense causal reference. For the default analytical example (`prompt = 1024`, `decode_steps = 128`, `W = 64`):

| Quantity | Exact analytical result |
|---|---:|
| SWA prefill pairs | 63,520 |
| SWA decode pairs | 8,192 |
| SWA prefill + decode pairs | 71,712 |
| Dense causal prefill + decode pairs | 664,128 |

These are formula outputs, not measured FLOPs, latency, or kernel visits. Actual tiled kernels can visit additional pairs.

### 5.2 KV bytes and pages are separate from pair count

For `T` retained tokens, `L` layers, `H_kv` KV heads, head dimension `d`, and `b` bytes per element, a simple K-and-V tensor size is

```text
T * L * H_kv * d * b * 2.
```

The factor two is for K and V; grouped-query attention uses `H_kv`, not the larger query-head count. This formula excludes page rounding, allocator metadata, fragmentation, workspaces, and other requests.

A fixed block size `B` needs `ceil(T / B)` pages to hold `T` entries. That is a minimum logical page count, not a guarantee of the allocator's reserved or retained count. SWA can permit eviction, but full-attention layers or an allocator that retains history can require more.

In the same analytical example, the script computes 37,748,736 K/V bytes **if all 1,152 final tokens are retained**, using 8 layers, 8 KV heads, head dimension 128, and 2-byte elements. It also computes 72 minimum pages at block size 16. Neither number asserts that a particular SWA server retains all tokens; the example simply makes the retention assumption explicit.

### 5.3 PagedAttention is not the mask

The vLLM/PagedAttention paper describes fixed-size, noncontiguous KV blocks, on-demand allocation, reduced fragmentation, and block-level sharing. Those mechanisms can increase batch capacity without changing which tokens a query may attend to. Conversely, a sliding-window mask can reduce allowed pairs while an implementation still stores or schedules the full history. The paper's serving results belong to its evaluated systems and workloads, not to SWA alone.

## 6. Evaluation protocol

### 6.1 Correctness oracle

1. Generate small explicit allowed-key sets using the convention in the foundations topic (swa-foundations/README.md). Compare the implementation's effective mask, not only its final output; different masks can occasionally produce similar outputs.
2. Evaluate a dense reference in a higher-precision standard numerical environment with disallowed scores set to negative infinity and stable row softmax. Use dtype-appropriate tolerances rather than requiring bitwise equality.
3. Cover `W = 1`, small `W`, `W` near `N`, and `W >= N`; causal and noncausal bands; `Q = K`, `Q < K`, and `Q > K`; empty rows; padding and variable lengths; GQA; contiguous and paged KV; and prefill versus incremental decode.
4. Specifically test bottom-right alignment and self-inclusion. A one-token error can leave most outputs plausible while changing the intended mask.
5. Check NaNs, empty-row policy, output shape, cache contents, and whether old or future tokens became visible. Test forward and backward separately when training is in scope.

### 6.2 Workload and configuration record

For every run, preserve:

- model and layer mask pattern, including any full-attention layers;
- window value and its self/left/right convention;
- prompt length, query length, KV length, decode steps, and batch composition;
- query heads, KV heads, head dimension, dtype, and KV layout;
- implementation name, release tag, commit, backend, and build flags;
- hardware, accelerator software, framework versions, JIT/AOT mode, and graph-capture settings;
- paging block size, prefix caching, cache eviction, and scheduler settings.

A benchmark that omits the backend or mask pattern is not reproducible.

### 6.3 Metrics and ablations

Measure and report separately:

- **Correctness:** effective allowed-key mismatches, maximum absolute/relative error, NaN count, and empty-row behavior.
- **Kernel:** warmed-up device time distribution, achieved bandwidth or utilization where meaningful, and memory allocated/reserved.
- **Host and planning:** metadata generation, JIT compilation, plan time, and graph capture/replay overhead.
- **End to end:** time to first token, inter-token latency, throughput, goodput under a stated latency objective, and peak KV memory.
- **Quality:** task performance, perplexity or retrieval measures as appropriate, and window/layer-pattern ablations.

Use identical inputs and the same intended mask for kernel comparisons. Then change one factor at a time: mask, kernel, KV management, and scheduler. Do not attribute an end-to-end improvement to a fused kernel when cache reuse or scheduling changed simultaneously.

Use warmup, repeated runs, fixed shapes, and a reported distribution rather than a single timing. Randomize or rotate comparison order where practical. Record failed runs and fallbacks instead of silently dropping them.

### 6.4 Quality and counterevidence tests

A kernel benchmark alone cannot establish that SWA is a better model. Evaluate the intended training or fine-tuning regime with window size and layer-pattern ablations. Include both local tasks and tasks requiring distant retrieval or global comparison. Needle-style retrieval can supplement, but not replace, broader quality evaluation.

Useful falsification checks include:

- A smaller window may reduce work without improving, and sometimes hurting, target quality.
- A larger receptive field may not help when the task does not need distant information.
- A sparse kernel may lose to a dense fused kernel at short lengths because of overhead or memory behavior; the FlashAttention paper reports such regime dependence [S1, section 4.3](https://arxiv.org/html/2205.14135v2).
- A kernel-level gain may not translate proportionally to end-to-end serving. The FlashInfer paper explicitly notes this for shared-prefix speedups when real prefix sizes are smaller [S4, appendix G.2](https://arxiv.org/html/2501.01005v2).
- Prefix reuse and sliding-window eviction can pull in opposite directions. At the pinned vLLM configuration, model-level sliding window and prefix caching are incompatible; an evaluation must not assume both benefits simultaneously.
- Backend fallback or disabled SWA can change both semantics and performance. Log the effective configuration rather than the requested one.

### 6.5 Minimum comparative matrix

A compact but informative study would include:

1. A dense reference and each available pinned backend.
2. Ordinary causal prefill, one-token decode, and chunked prefill with `Q < K`.
3. Lengths below, near, and above `W`; windows `1`, a small local value, `N / 2`, `N`, and greater than `N`.
4. Square and bottom-right rectangular shapes, variable-length batches, and paged versus contiguous KV where supported.
5. Model-level SWA and, if relevant, interleaved full/local layers with prefix caching both disabled and, where permitted, enabled.
6. Correctness first, then kernel metrics, then end-to-end metrics, then task-quality ablations.

This is a protocol, not a claim that any GPU comparison was run for this contribution.

## 7. Original analytical example

From this topic directory:

```sh
python -B serving_math.py --prompt 1024 --decode 128 --window 64 --layers 8 --kv-heads 8 --head-dim 128 --bytes 2 --block-size 16
python -B -m unittest discover -s . -p "test_*.py" -v
```

[serving_math.py](serving_math.py) uses only the Python standard library. It computes decode key sets, prefill/decode pair schedules, dense causal references, analytical K/V bytes, and minimum page counts. [test_serving_math.py](test_serving_math.py) contains 7 `unittest` tests, including brute-force schedule checks. No serving engine or accelerator is invoked.

## 8. Primary sources

### Papers

- **S1 — Tri Dao et al., “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness,” arXiv:2205.14135v2, 2022-06-23.** [Versioned abstract](https://arxiv.org/abs/2205.14135v2); [versioned HTML](https://arxiv.org/html/2205.14135v2). Used for exact attention, tiling/recomputation, HBM traffic, block-sparse extension, and regime-dependent runtime results.
- **S2 — Tri Dao, “FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning,” arXiv:2307.08691v1, 2023-07-17.** [Versioned abstract](https://arxiv.org/abs/2307.08691v1); [versioned HTML](https://arxiv.org/html/2307.08691v1). Used for occupancy, work partitioning, warp scheduling, and causal/GQA context.
- **S3 — Woosuk Kwon et al., “Efficient Memory Management for Large Language Model Serving with PagedAttention,” arXiv:2309.06180v1, 2023-09-12.** [Versioned abstract](https://arxiv.org/abs/2309.06180v1); [versioned HTML](https://arxiv.org/html/2309.06180v1). Used for paged KV management, fragmentation, sharing, prefill/decode serving, and evaluation scope.
- **S4 — Zihao Ye et al., “FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving,” arXiv:2501.01005v2, 2025-04-21.** [Versioned abstract](https://arxiv.org/abs/2501.01005v2); [versioned HTML](https://arxiv.org/html/2501.01005v2). Used for prefill/decode kernels, customizable variants, paged formats, plan/run scheduling, CUDA Graph considerations, and counterevidence about end-to-end gains.

> **Rights caveat — FlashInfer / S4:** The cited paper displays **CC BY-SA 4.0**. The maintainer elected on 2026-12-21 to retain the original paraphrased kernel and serving discussion with attribution. The archive's MITNC-1.0 license does not relicense the paper; downstream adaptation or sharing may carry share-alike obligations and requires separate rights review. No verbatim paper text, figures, code, checkpoints, or model artifacts are vendored.

### Pinned repositories

- **S5 — [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention/tree/060c9188beec3a8b62b33a3bfa6d5d2d44975fab), tag `v2.8.3`, commit `060c9188beec3a8b62b33a3bfa6d5d2d44975fab`.** Official FlashAttention/FlashAttention-2 implementation; [pinned LICENSE](https://github.com/Dao-AILab/flash-attention/blob/060c9188beec3a8b62b33a3bfa6d5d2d44975fab/LICENSE) is BSD 3-Clause.
- **S6 — [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer/tree/3f8317c67ac129facb8525b2fb581be42f634459), tag `v0.2.8`, commit `3f8317c67ac129facb8525b2fb581be42f634459`.** Official FlashInfer kernel library; [pinned LICENSE](https://github.com/flashinfer-ai/flashinfer/blob/3f8317c67ac129facb8525b2fb581be42f634459/LICENSE) is Apache License 2.0.
- **S7 — [vllm-project/vllm](https://github.com/vllm-project/vllm/tree/f49777ba62b4926d0f8c100ab06edb03c5c10098), tag `v0.6.6`, commit `f49777ba62b4926d0f8c100ab06edb03c5c10098`.** Third-party serving integration for FlashAttention and FlashInfer; [pinned LICENSE](https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/LICENSE) is Apache License 2.0.
- **S8 — [facebookresearch/xformers](https://github.com/facebookresearch/xformers/tree/56be3b5e7f390072a5a0e95e5e64916916dc9cd0), tag `v0.0.29`, commit `56be3b5e7f390072a5a0e95e5e64916916dc9cd0`.** Third-party attention operators and mask classes; [pinned LICENSE](https://github.com/facebookresearch/xformers/blob/56be3b5e7f390072a5a0e95e5e64916916dc9cd0/LICENSE) is BSD 3-Clause, not Apache-2.0.

Together with F1–F4 in the foundations source list (swa-foundations/README.md), these are the 12 core primary sources. Mistral asset metadata is tracked separately in the foundations provenance (swa-foundations/PROVENANCE.md).

## 9. Evidence and reuse boundary

No backend was compiled or benchmarked for this contribution. Paper performance statements remain authors' reports tied to their hardware, software, models, and workloads. Repository behavior is limited to the inspected commits; current APIs may differ. Root repository licenses were inspected directly, but this is not an exhaustive audit of every submodule, dependency, or asset. See [PROVENANCE.md](PROVENANCE.md#verification-limits-and-non-claims) for those boundaries.

The archive contribution-rights and upstream-rights terms are stated in [PROVENANCE.md](PROVENANCE.md#contribution-rights-and-reuse).
