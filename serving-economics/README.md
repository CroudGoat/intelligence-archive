# Serving economics — cost, goodput, pricing, and offload

*Corrected contribution for PR #22 (`refs/pull/22/head`, commit `a02bd7e68fe8b998fb728e64c4d75abb87cb1f37`). This folder is intentionally economics-only: it does not repeat hardware topology, EP/MLA design, scheduling mechanics, or FP8 compute guidance. Those topics are cross-linked to [inference systems](../inference-systems/README.md), [large-scale MoE](../large-scale-moe/README.md), and [quantization](../quantization/README.md). No upstream code or model artifacts are vendored.*

## Unit economics and goodput

For API prices quoted in USD per million tokens, a request cost can be calculated as:

```text
cost = (uncached_input_tokens × p_input
        + cached_read_tokens × p_cache_read
        + cache_write_tokens × p_cache_write
        + output_tokens × p_output) / 1,000,000
```

The token categories must be mutually exclusive and must match the provider's billing rules; taxes, batch discounts, region surcharges, and other fees are separate. Cache-read savings are savings on that token category, not a `20×` reduction in the total request price.

**Goodput** is completed work—requests or output tokens per unit time—that satisfies the required TTFT/TPOT (and, where relevant, cost) SLOs. Raw tokens/s is not sufficient. Comparisons should hold the prompt/output distribution, cache-hit rate, batching policy, hardware, region, cache TTL, and SLOs constant, or explicitly report their differences.

## Dated primary pricing snapshot

The following figures are from Anthropic's primary pricing page, **retrieved 2026-12-20**, canonical URL <https://claude.com/pricing>. No local snapshot is vendored; the canonical page was checked on 2026-12-20. Prices are USD per million tokens and are subject to change; the page notes a five-minute TTL for the shown prompt-caching pricing.

| Model and context tier | Input | Output | Cache write | Cache read | Cache-read price vs. regular input |
|---|---:|---:|---:|---:|---:|
| Sonnet 5.5 | $2.00 | $10.00 | $2.50 | $0.10 | **20× lower** (`2.00 / 0.10`) |
| Opus 5.5 | $4.00 | $20.00 | $5.00 | $0.20 | **20× lower** (`4.00 / 0.20`) |
| Haiku 5.5, prompts ≤100K tokens | $0.10 | $0.50 | $0.125 | $0.01 | **10× lower** (`0.10 / 0.01`) |

Thus the corrected cache statement is **20× for Sonnet/Opus and 10× for Haiku at ≤100K tokens**. No generic cache-savings multiplier is used. The Haiku >100K tier is not used in this note. The retrieved page identifies a point in time; a new deployment must take a new dated snapshot rather than treating these rates as permanent.

DeepSeek API prices from the original PR are **not carried forward as numeric claims**. The audited material did not contain a dated primary pricing snapshot, and the live endpoints checked during the rewrite returned HTTP 401/403. See [PROVENANCE.md](PROVENANCE.md) for the exact attempted URLs and the unresolved issue.

## Offload and transfer economics

| Approach | Economic mechanism | Evidence boundary |
|---|---|---|
| Weight offload (FlexGen) | Moves weights/activations among HBM, CPU RAM, and SSD to make a large model feasible | Useful primarily when latency is flexible; storage/network transfer cost can dominate interactive serving. The paper's OPT-175B setup is not a general interactive benchmark. |
| KV offload/reuse (LMCache, Mooncake) | Keeps weights resident while transferring or reusing KV state | Value depends on prefix hit rate, transfer size, network, and whether transfers stall the active stream. Vendor-affiliated best-case gains are not generalized. |
| Prefill/decode disaggregation (DistServe, Splitwise) | Separates compute-heavy prefill from memory-heavy decode | Can improve goodput under an SLO, but adds a second GPU pool, KV transfer, and load balancing. |

DistServe's paper reports up to **7.4× more requests or 12.6× tighter SLOs** in its evaluation. Splitwise reports up to **1.4× throughput at 20% lower cost** in its evaluation. Both are paper-specific results, not portable multipliers; their mechanisms and costs are described in [inference systems](../inference-systems/README.md).

## Training cost is not inference cost

The DeepSeek-V3 technical report gives **2.788M H800 GPU-hours** for full training and, under its assumed `$2` per H800-hour, **$5.576M** in training cost. It explicitly excludes prior research and ablation experiments. These are training figures, not an inference API price or a serving-cost benchmark.

## Quarantined or excluded claims

The following original claims are removed or explicitly quarantined pending exact, dated primary sources:

- NVIDIA `30×`/`25×`/`50×` inference or energy claims and FP4 quality claims;
- SemiAnalysis/InferenceX per-token cost figures quoted through a vendor FAQ;
- current H100/GB200/NVLink/Quantum-X800/AMD specification tables and unverified RoCE bandwidth figures;
- LMCache/Mooncake self-reported best-case gains as general production economics;
- any verified 2T-class production tokens/s or goodput claim.

None of these quarantined claims is used in the cost formula or pricing table above.

## Cross-topic map

- Scheduling, KV reuse, and disaggregation mechanisms: [inference systems](../inference-systems/README.md).
- Capacity, EP/MLA, parallelism, and interconnect evidence limits: [large-scale MoE](../large-scale-moe/README.md).
- Weight, activation, and KV precision choices that affect cost: [quantization](../quantization/README.md).
