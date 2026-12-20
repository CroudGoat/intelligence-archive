# Inference Systems — Batching, Paging, Caching, and Disaggregation

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.
Model names (Qwen3.8, Kimi K3) are used only as scale examples.*

Serving a 2T-class MoE is mostly a scheduling and memory problem:
the weights fit in HBM only by sharding them across many GPUs, and
every token generated requires reading the active experts'
weights. The techniques below are engine-level (vLLM, SGLang,
TensorRT-LLM) and apply regardless of which 2T model is loaded.

## Continuous batching

Iteration-level scheduling: rebuild the batch after every forward
pass, admitting new requests as slots free up, instead of holding a
fixed request batch until all finish (Orca, OSDI '22). TensorRT-LLM
calls this in-flight batching. Orca reported **36.9× throughput**
vs. FasterTransformer at the same latency (GPT-3 175B). This is
the single most important scheduling change in modern engines.

## Paged attention and radix-tree caching

- **PagedAttention** (vLLM, arXiv:2309.06180): KV cache in
  fixed-size, non-contiguous blocks allocated on demand, with
  block-granularity sharing (copy-on-write). Pre-paging systems
  wasted **60–80%** of KV memory to fragmentation; paging cuts
  waste to **<4%**, giving **2–4× throughput** vs.
  FasterTransformer/Orca at the same latency.
- **RadixAttention** (SGLang, arXiv:2312.07104): a radix tree maps
  token sequences to KV tensors, retained after requests finish
  for prefix reuse, with LRU leaf-first eviction and
  cache-aware scheduling (longest-shared-prefix first). Reported
  **up to 6.4× throughput, 3.7× lower latency**; prefix hit rates
  50–99%.

## Prefix caching

Cache KV blocks of processed prompts and reuse them on shared
prefixes, skipping redundant prefill. vLLM uses hash-based
block caching (full blocks only); RadixAttention is the
tree-generalized form. Prefill is compute-heavy, so reuse cuts
both time-to-first-token and prefill FLOPs. (No vLLM-specific
speedup number was verified; use SGLang's numbers only.)

## Chunked prefill

Split prefills into token-budgeted chunks coalesced with ongoing
decodes in the same batch, decode-first (stall-free) scheduling
(Sarathi-Serve, arXiv:2403.02310). Prefill saturates compute
around 512 tokens while decode is memory-bound; prefill-priority
schedulers let long prefills stall decodes for seconds. Sarathi
reported **2.6–5.6× throughput** under tail-latency constraints.
vLLM V1 defaults to chunked, decode-prioritised prefill.

## Speculative decoding

A small draft model proposes k tokens; the target verifies them
in one parallel forward pass; rejection sampling preserves the
exact target distribution (Leviathan et al., arXiv:2211.17192 —
**2–3×** on T5-XXL; Chen et al., arXiv:2302.01318 — **2–2.5×** on
Chinchilla 70B). Best for low/medium batch, memory-bound,
latency-sensitive serving.

- **EAGLE** (arXiv:2401.15077): autoregresses on second-to-top-
  layer features. **2.7–3.5× latency, 2× throughput** (LLaMA2-Chat
  70B). Verified in vLLM, SGLang, and TensorRT-LLM docs.
- **Medusa** (arXiv:2401.10774): extra decoding heads predict
  future tokens in parallel with tree-attention verification
  (Medusa-1 >2.2× lossless; Medusa-2 2.3–3.6×). Paper-only in
  the docs fetched — engine support unverified.
- Trained multi-token prediction (MTP) heads, as shipped on
  Qwen3.8 and DeepSeek-V3, are the same idea folded into the
  model itself: the extra module can be repurposed for
  speculative decoding. No acceptance/speedup number was verified
  for either model.

## Prefill/decode disaggregation

Prefill (compute-intensive) and decode (memory-intensive) run on
separate GPU pools; KV cache is transferred between them.
Colocation forces one parallelism plan for both phases and lets
prefills stall decodes. Reported gains: DistServe
(arXiv:2401.09670) **7.4× more requests or 12.6× tighter SLOs**;
Splitwise (arXiv:2311.18677) **1.4× throughput at 20% lower
cost**; Mooncake (arXiv:2407.00079) **up to 525% throughput
(simulated), Kimi +75% requests** (real workloads). Supported by
vLLM (XpYd, KV connectors), SGLang (PD, Mooncake/NIXL), and
TensorRT-LLM. KV-transfer overhead is the main cost; gains are
largest for long inputs with moderate outputs.

## KV cache management

- **Paging**: block allocation on demand; preemption by
  all-or-nothing eviction per sequence, recovery via CPU-RAM swap
  or recomputation (vLLM V1 default: recompute).
- **Eviction**: LRU free queue (vLLM); LRU leaf-first with
  refcount-locked nodes (SGLang; alternatives `lfu`, `slru`,
  `priority`, `tlru`, `state_cost`).
- **FP8 KV cache** (a minor precision step, *not* weight
  quantization): 8-bit K/V vs. 16-bit BF16 halves per-token KV
  bytes before scale overhead → more tokens fit → higher
  throughput and longer context. vLLM: `kv_cache_dtype="fp8"` /
  `fp8_e4m3` / `fp8_e5m2`, per-tensor or per-head scales.
  Dequantization must be fused into the attention kernel or
  throughput collapses.

## Worked example: what 2T-class serving looks like

Kimi K2's official deploy guide (Moonshot, verified) sets the
minimum unit at **16 GPUs (H200/H20, 128K context, FP8 weights)**
with TP16 or DP16+EP, and shows a SGLang prefill/decode
disaggregation example: 4 prefill nodes (`--tp-size 32
--dp-size 32 --enable-deepep-moe`) + 12 decode nodes
(`--tp-size 96 --dp-size 96 --deepep-mode low_latency`,
46,080 max running requests). Qwen3.8 and Kimi K3 cards list
vLLM, SGLang, and TokenSpeed as compatible engines. At 2.4–2.8T
parameters, weight memory alone (4.8–5.6 TB in BF16, half in
FP8) forces exactly this kind of multi-node, expert-parallel
design — see `scaling-beyond-1-node` and `moe-inference-at-scale`.

## Caveats

- Medusa engine support, SGLang chunked prefill, and EAGLE-3
  numbers were not verified from primary sources fetched.
- Doc versions were "latest/developer preview"; stable-release
  availability of the newest flags may differ.
