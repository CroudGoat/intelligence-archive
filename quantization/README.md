# Quantization and precision for serving

*Corrected contribution for PR #21 (`refs/pull/21/head`, commit `05f8af80e4732c012db7199ec16f3e445006f0e9`), with the relevant FP8/KV material from PRs #19 and #22 moved here. This is a distinct precision topic. Precision choices are evaluated per deployment rather than assigned a universal default or prohibited categorically. See [inference systems](../inference-systems/README.md) for KV scheduling and [large-scale MoE](../large-scale-moe/README.md) for MLA and capacity. No upstream code or model artifacts are vendored.*

## Separate the precision decisions

| Decision | What it changes | What it does not establish |
|---|---|---|
| Weight storage | BF16/FP16, FP8, INT4/INT8, or another stored format | The activation or compute path used by an engine |
| Activation compute | W8A8, W8A16, higher-precision activations, or a fallback kernel | That a checkpoint's storage format alone guarantees a fast kernel |
| KV cache | 16-bit, FP8, or another cache representation | A change to weight or activation quantization |

A serving evaluation should record all three independently. FP8 can reduce stored weight bytes, but memory savings and throughput gains are separate measurements.

## FP8 compute and native training evidence

FP8 E4M3 and E5M2 are floating-point formats. Fine-grained scales and accumulation affect numerical behavior; the kernel and hardware determine whether the FP8 compute path is used.

- **DeepSeek-V3 native training:** the technical report describes FP8 mixed-precision training with fine-grained quantization and high-precision accumulation. Its relative loss error stayed below **0.25%** in the paper's smaller-scale training comparisons. That is training evidence, not a full-scale serving accuracy guarantee. The pinned README also says FP8 weights are provided and describes conversion to BF16 for experimentation; it does not make every serving activation path FP8.
- **Kimi K2 training activations:** §2.4.3 describes FP8-E4M3 storage for insensitive training activations in `1 × 128` tiles with FP32 scales. The authors explicitly say they did **not** apply FP8 in computation because of potential performance degradation. This is a training activation-storage technique, not evidence of serving W8A8.
- **A separate Qwen3 checkpoint:** the pinned `Qwen3-235B-A22B-FP8` card describes a fine-grained FP8 checkpoint with block size 128. It is an example of a quantized checkpoint, not proof that all Qwen models or all serving stacks use FP8 computation.

## W8A8, W8A16 fallback, and weight-only quantization

W8A8 quantizes weights and activations to 8-bit formats, subject to the kernel's scaling and accumulation requirements. W8A16 keeps activations at a higher precision while using 8-bit weights; FP8-Marlin is one example of a weight-only FP8 fallback path. INT4/INT8 weight-only methods such as GPTQ and AWQ are also legitimate storage/compression choices, with their own calibration and accuracy trade-offs.

The **vLLM v0.6.6** documentation is a useful versioned example: it describes W8A8 support on Hopper/Ada Lovelace and FP8-Marlin **W8A16 weight-only** operation on Ampere. That is an engine/version-specific statement, not a universal hardware rule. BF16, FP8 W8A8, FP8 W8A16, and INT weight-only paths should be compared on the same model, kernel, hardware, workload, and quality target.

FP8 is one option among BF16, FP8 W8A8/W8A16, and INT weight-only paths. The choice depends on checkpoint availability, engine/kernel support, memory capacity, accuracy, latency, and cost; weight-only quantization is evaluated on its own merits rather than dismissed categorically.

## FP8 KV cache and related memory formats

FP8 KV cache stores K/V tensors in 8-bit floating-point formats rather than 16-bit formats. Before scales and metadata, this halves the per-token K/V bytes and can allow more tokens or a longer context to fit. The pinned vLLM v0.6.6 E4M3/E5M2 documentation also notes that scale storage and kernel support affect the result; E4M3's smaller dynamic range can require higher-precision scaling.

FP8 KV is distinct from FP8 weights and FP8 activation compute. Block allocation, eviction, recomputation, and prefix reuse belong to [inference systems](../inference-systems/README.md); MLA's architectural KV reduction belongs to [large-scale MoE](../large-scale-moe/README.md). The earlier NVFP4 cold-page claim is not used without an exact primary documentation pin.

## Evaluation checklist

1. Pin the checkpoint revision and its weight format.
2. Record the activation scheme separately: W8A8, W8A16, or higher precision.
3. Record KV dtype, scale format, engine/kernel version, and hardware.
4. Measure quality, memory, TTFT/TPOT, and goodput on the same workload; do not infer speed from byte counts alone.
5. Recheck current documentation before deployment; the versioned examples above are evidence for those releases, not a current compatibility matrix.

## Evidence limits

- The Kimi K2 FP8 weight-conversion procedure was not documented in the audited sources.
- DeepGEMM's “1550 TFLOPS” news claim and FP4 quality claims are not used.
- No verified 2T-class production serving benchmark is asserted; see [large-scale MoE](../large-scale-moe/README.md).
- Pricing and offload economics are in [serving economics](../serving-economics/README.md).
