# Provenance — inference-systems

Corrected contribution for PR #18. Source ref: `refs/pull/18/head` = `593de181d41684ac5e57a5e01cf90a75ffcb9236`; original files were `inference-systems/README.md` and `inference-systems/PROVENANCE.md`. Audit and pin checks: **2026-12-20**. This file documents sources and limitations; it does not vendor upstream material.

## Claim sources and exact pins

| Claim area | Primary source and pin | Use and limitation |
|---|---|---|
| Continuous/iteration-level batching; Orca 36.9× | Orca, OSDI 2022: <https://www.usenix.org/conference/osdi22/presentation/yu> | Paper-reported result for the evaluated GPT-3 175B setup, not a universal multiplier. |
| PagedAttention and block sharing | Kwon et al., arXiv:2309.06180 **v1**: <https://arxiv.org/abs/2309.06180v1> | Technique and paper-specific fragmentation/throughput results; no transfer to another engine without measurement. |
| RadixAttention and SGLang system results | Zheng et al., arXiv:2312.07104 **v2**: <https://arxiv.org/abs/2312.07104v2> | The up-to-6.4× throughput and up-to-3.7× latency figures are end-to-end **SGLang system** results. The paper names KV reuse, intra-program parallelism, and constrained decoding together; they are not a RadixAttention-only ablation. |
| Chunked prefill / Sarathi-Serve 2.6× and up to 5.6× | arXiv:2403.02310 **v3**: <https://arxiv.org/abs/2403.02310v3> | Paper-specific results on Mistral-7B and Falcon-180B with pipeline parallelism under tail-latency constraints. |
| Speculative decoding verification | Leviathan et al., arXiv:2211.17192 **v2**: <https://arxiv.org/abs/2211.17192v2> | General mechanism; no engine-specific acceptance or speedup is inferred. |
| Medusa and Medusa-2 | arXiv:2401.10774 **v3**: <https://arxiv.org/abs/2401.10774v3> | General Medusa-2 range is **2.3–2.8×**; **3.62×** is the Extraction-category Vicuna-7B result. |
| EAGLE context | arXiv:2401.15077 **v3**: <https://arxiv.org/abs/2401.15077v3> | Named only as a related approach; no EAGLE-3 number or engine-support claim is made. |
| DistServe disaggregation | arXiv:2401.09670 **v3**: <https://arxiv.org/abs/2401.09670v3> | Mechanism and paper-specific goodput results; economic interpretation is in `../serving-economics`. |
| Splitwise disaggregation | arXiv:2311.18677 **v2**: <https://arxiv.org/abs/2311.18677v2> | Mechanism and paper-specific cost/throughput results; see the source-terms note below. |
| Mooncake disaggregation | arXiv:2407.00079 **v5**: <https://arxiv.org/abs/2407.00079v5> | Named as a research system; simulated and production claims are not interchanged. |

## Pinned engine documentation

These are historical release/documentation pins, not claims about an unversioned `latest` page.

- **vLLM v0.6.6**, tag commit `f49777ba62b4926d0f8c100ab06edb03c5c10098`:
  - Automatic Prefix Caching: <https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/docs/source/automatic_prefix_caching/apc.md>
  - FP8 E4M3 KV cache: <https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/docs/source/quantization/fp8_e4m3_kvcache.md>
  - FP8 E5M2 KV cache: <https://github.com/vllm-project/vllm/blob/f49777ba62b4926d0f8c100ab06edb03c5c10098/docs/source/quantization/fp8_e5m2_kvcache.md>
- **SGLang v0.4.1**, tag commit `efc52f85e2d5c9b31545d4092f2b361b6ff04d67`:
  - README feature list (RadixAttention, chunked prefill, and other runtime features): <https://github.com/sgl-project/sglang/blob/efc52f85e2d5c9b31545d4092f2b361b6ff04d67/README.md>
- The FP8 KV documentation is cross-linked to `../quantization/PROVENANCE.md`; it is not a claim that every current engine supports the same flags.

## Verification snapshots

- The Medusa v3 paper was checked on 2026-12-20; no local snapshot is vendored. Its canonical versioned URL is listed above.
- Other paper links above are versioned primary URLs checked on 2026-12-20.

## Source terms and reuse boundaries

- The **Splitwise arXiv v2 paper** is marked **CC BY-NC-SA 4.0** (<https://creativecommons.org/licenses/by-nc-sa/4.0/>). This is non-permissive for commercial reuse and share-alike obligations apply to adaptations. This contribution cites and summarizes facts/ideas with attribution; it does not republish the paper text or vendor its code.
- The **DistServe arXiv v3 paper** is marked **CC BY-SA 4.0** (<https://creativecommons.org/licenses/by-sa/4.0/>). Share-alike obligations apply to adaptations; no paper text or code is vendored here.
- Repository licenses are separate from the arXiv paper licenses. No upstream source code is vendored. DeepSeek, Qwen, and Kimi model cards/checkpoints can have custom or gated terms; the PR's unverified Qwen3.8/Kimi K3 examples were omitted rather than treated as licensed or verified artifacts. No model artifacts are vendored.

## Unresolved source issues

- Current Medusa/EAGLE engine support and current SGLang/vLLM flags were not established against one current release; the pins above establish only the listed historical releases.
- No vLLM-specific prefix-caching speedup or EAGLE-3 performance number was verified.
- No verified 2T-class production serving benchmark is claimed. The PR's Qwen3.8/Kimi K3 scale examples remain unverified for this rewrite and are not used.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
