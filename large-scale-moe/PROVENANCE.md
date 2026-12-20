# Provenance — large-scale-moe

Corrected contribution combining PR #19 and PR #20. Source refs: `refs/pull/19/head` = `8f2d5c376c979161ad4d9fd671b947887731182d`; `refs/pull/20/head` = `c7e6663a3b37ae2412942d7e8237a1609f4b2a16`. Original files were `moe-inference-at-scale/*` and `scaling-beyond-1-node/*`. Audit and pin checks: **2026-12-20**. FP8 compute and KV precision are deliberately maintained in `../quantization`, not duplicated here.

## Claim sources and exact pins

| Claim area | Primary source and pin | Use and limitation |
|---|---|---|
| MLA dimensions; EP32/EP320; TP4, DP8/DP80; prefill/decode design; historical interconnect figures | DeepSeek-V3 Technical Report, arXiv:2412.19437 **v2**, §§2.1.1 and 3.4: <https://arxiv.org/abs/2412.19437v2> | The 32/320-GPU units are the paper's recommended design, not universal minimums or 2T production benchmarks. The ~57× MLA comparison is derived from the stated dimensions, not quoted as an end-to-end result. |
| DeepSeek-V3 inference with pipeline parallelism | DeepSeek-V3 README §6.5, commit `9b4e9788e4a3a731f7567338ed15d3ec549ce03b`: <https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/README.md> | Documents vLLM v0.6.6 FP8/BF16 inference and pipeline parallelism for multi-machine inference. This directly refutes any training-only characterization of PP. |
| Kimi K2 training parallelism and activation-storage context | Kimi K2 report, arXiv:2507.20534 **v2**, §§2.4.2–2.4.3: <https://arxiv.org/abs/2507.20534v2> | Training context only; not a serving benchmark or an FP8 compute claim. |
| Kimi-K2 deployment and PP above 16 GPUs | MoonshotAI/Kimi-K2 `docs/deploy_guidance.md`, commit `1b4022bbb7187cf4011a8bdf0b4cd10e2daa26c4`: <https://github.com/MoonshotAI/Kimi-K2/blob/1b4022bbb7187cf4011a8bdf0b4cd10e2daa26c4/docs/deploy_guidance.md> | Requires vLLM v0.10.0rc1 or later and says to combine with pipeline parallelism above 16 GPUs. The 16-GPU and 4P12D examples are configuration examples, not 2T benchmarks. |
| vLLM version named by the K2 guide | vLLM v0.10.0rc1 tag commit `d1fb65bde367aa6e3d72520c84b60be3d1539917`: <https://github.com/vllm-project/vllm/tree/v0.10.0rc1> | Version pin for the guide's prerequisite; not a claim that this is the current latest release. |
| DeepEP / DeepGEMM implementation context | DeepEP commit `009ee50ae7f076c2e73a15318a4429a442971c5f`: <https://github.com/deepseek-ai/DeepEP/tree/009ee50ae7f076c2e73a15318a4429a442971c5f>; DeepGEMM commit `09e7d8e7edfb12b84042526bff814844b2c1dbbf`: <https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf> | Current implementation examples only. No API or performance claim is backdated to the V3 paper. |

## Derived arithmetic and verification

- Weight capacity is calculated as `parameters × bytes/parameter`, using decimal TB. It excludes KV, activations, redundant experts, metadata, fragmentation, and usable-memory headroom. It is not a benchmark.
- The DeepSeek-V3 v2 paper was checked on 2026-12-20; no local snapshot is vendored. Its canonical versioned URL is listed above.
- The DeepSeek-V3 README at commit `9b4e9788e4a3a731f7567338ed15d3ec549ce03b` was checked on 2026-12-20; the canonical link above is the reference.
- The Kimi K2 v2 paper was checked on 2026-12-20; no local snapshot is vendored. Its canonical versioned URL is listed above.
- The Kimi K2 deployment guide at commit `1b4022bbb7187cf4011a8bdf0b4cd10e2daa26c4` was checked on 2026-12-20; the canonical link above is the reference.

## Source terms and reuse boundaries

- DeepSeek-V3 code is MIT at the pinned commit, but its model is governed by the separate **DeepSeek License Agreement v1.0, 23 October 2023**, including use-based restrictions: <https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/LICENSE-MODEL>. The custom model terms are not relicensed by this archive.
- Kimi K2 uses a **Modified MIT License** at commit `1b4022bbb7187cf4011a8bdf0b4cd10e2daa26c4`: <https://github.com/MoonshotAI/Kimi-K2/blob/1b4022bbb7187cf4011a8bdf0b4cd10e2daa26c4/LICENSE>. Its additional commercial attribution/display condition applies to qualifying large products/services. No code or weights are vendored.
- Qwen and Kimi model cards/checkpoints have source-specific custom or gated terms where applicable; a code license or another model's license must not be assumed to cover them. The pinned Qwen3 FP8 card discussed in `../quantization/PROVENANCE.md` is Apache-2.0 at its own revision, but that does not generalize to other Qwen/Kimi artifacts. No model artifacts are vendored.

## Unresolved source issues

- No verified 2T-class production tokens/s, TTFT, TPOT, or goodput benchmark was found in the audited primary sources. Extrapolation from smaller systems is explicitly qualified.
- The V3 interconnect figures are historical bandwidth inputs, not current hardware specifications.
- The PR's Qwen3.8/Kimi K3 2.4T/2.8T scale examples were not revalidated with exact primary revision pins and are omitted.
- The public Kimi K2 Hugging Face model-card endpoint returned HTTP 401 during the rewrite; no card-specific claim is made. Current DeepEP/DeepGEMM APIs remain a moving target despite the commit pins above.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
