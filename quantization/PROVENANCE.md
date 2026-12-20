# Provenance — quantization

Corrected contribution for PR #21, with relevant FP8/KV material from PRs #19 and #22 consolidated here. Source refs: `refs/pull/21/head` = `05f8af80e4732c012db7199ec16f3e445006f0e9`; related source refs are `refs/pull/19/head` = `8f2d5c376c979161ad4d9fd671b947887731182d` and `refs/pull/22/head` = `a02bd7e68fe8b998fb728e64c4d75abb87cb1f37`. Audit and pin checks: **2026-12-20**. No upstream code, checkpoints, weights, or model artifacts are vendored.

## Claim sources and exact pins

| Claim area | Primary source and pin | Use and limitation |
|---|---|---|
| DeepSeek-V3 native FP8 mixed-precision training; <0.25% relative loss error in smaller-scale comparisons | DeepSeek-V3 Technical Report, arXiv:2412.19437 **v2**, §3.3 and Appendix B: <https://arxiv.org/abs/2412.19437v2> | Native training evidence, not a full-scale serving accuracy guarantee or proof of a serving activation path. |
| DeepSeek-V3 FP8 weight distribution and BF16 conversion | DeepSeek-V3 README §6, commit `9b4e9788e4a3a731f7567338ed15d3ec549ce03b`: <https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/README.md> | Supports the statement that FP8 weights are provided and BF16 conversion is available; it does not establish universal W8A8 support. |
| Kimi K2 FP8 storage for insensitive training activations; no FP8 computation | Kimi K2 report, arXiv:2507.20534 **v2**, §2.4.3: <https://arxiv.org/abs/2507.20534v2> | Training activation storage only. The paper explicitly says FP8 was not applied in computation because of potential performance degradation. |
| Qwen3-235B-A22B-FP8 checkpoint and block size 128 | Hugging Face card at revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`: <https://huggingface.co/Qwen/Qwen3-235B-A22B-FP8/tree/39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35> | A separate quantized checkpoint example. The card metadata at this revision says Apache-2.0; no weights were downloaded or vendored. |
| FP8 W8A8 and W8A16 fallback | vLLM v0.6.6 `docs/source/quantization/fp8.md`, commit `f49777ba62b4926d0f8c100ab06edb03c5c10098`: <https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/docs/source/quantization/fp8.md> | Documents Hopper/Ada W8A8 and Ampere FP8-Marlin W8A16 weight-only operation for that release. It is not a universal hardware rule. |
| FP8 KV cache, E4M3/E5M2, and scale overhead | vLLM v0.6.6 KV docs at the same commit: <https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/docs/source/quantization/fp8_e4m3_kvcache.md> and <https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/docs/source/quantization/fp8_e5m2_kvcache.md> | Supports memory-footprint and scale caveats. It does not prove a universal throughput multiplier or current per-head scaling support. |
| GPTQ, SmoothQuant, and AWQ context | arXiv:2210.17323 **v2** <https://arxiv.org/abs/2210.17323v2>; arXiv:2211.10438 **v7** <https://arxiv.org/abs/2211.10438v7>; arXiv:2306.00978 **v6** <https://arxiv.org/abs/2306.00978v6> | Weight-only/activation-aware quantization context; no performance or quality multiplier is carried over without a matching evaluation. |

## Verification snapshots

- The pinned DeepSeek-V3 and Kimi K2 paper versions were checked on 2026-12-20; no local snapshots are vendored. Canonical versioned URLs are listed above.

## Source terms and reuse boundaries

- DeepSeek-V3 model artifacts use the separate custom **DeepSeek License Agreement v1.0, 23 October 2023**, with use-based restrictions: <https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/LICENSE-MODEL>. Code is MIT at the same commit; the two terms are not conflated.
- Kimi K2 uses a **Modified MIT License** with an additional commercial attribution/display condition at commit `1b4022bbb7187cf4011a8bdf0b4cd10e2daa26c4`: <https://github.com/MoonshotAI/Kimi-K2/blob/1b4022bbb7187cf4011a8bdf0b4cd10e2daa26c4/LICENSE>.
- The pinned Qwen3-235B-A22B-FP8 card is Apache-2.0 at revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`. Other Qwen/Kimi model cards and checkpoints can have custom or gated terms; do not infer permission from a code license or from this card. No model artifacts are vendored.
- Splitwise and DistServe paper terms are documented in `../inference-systems/PROVENANCE.md` and `../serving-economics/PROVENANCE.md`; no Splitwise/DistServe text or code is vendored in this topic.

## Unresolved source issues

- The Kimi K2 FP8 weight-conversion procedure was not documented in the audited sources.
- DeepGEMM's “1550 TFLOPS” news claim and FP4 quality claims were not used because the underlying primary evidence was not established.
- The earlier TensorRT-LLM NVFP4 cold-page compression claim lacks an exact primary documentation pin in this rewrite and is omitted.
- Current engine/kernel/hardware compatibility must be rechecked. The vLLM v0.6.6 documentation is a historical pin, not a current support matrix.
- No verified 2T-class production serving benchmark is asserted. Specific Qwen/Kimi custom/gated card terms remain source-by-source review items; no artifacts are included.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
