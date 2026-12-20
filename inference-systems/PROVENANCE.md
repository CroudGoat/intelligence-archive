# Provenance — `inference-systems`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Continuous batching / iteration-level scheduling | Orca, OSDI '22 | <https://www.usenix.org/conference/osdi22/presentation/yu> |
| PagedAttention, fragmentation, 2–4× | vLLM paper, arXiv:2309.06180 | <https://arxiv.org/abs/2309.06180> |
| RadixAttention, 6.4×/3.7×, hit rates | SGLang paper, arXiv:2312.07104 | <https://arxiv.org/abs/2312.07104> |
| Chunked prefill, Sarathi 2.6–5.6× | Sarathi-Serve, arXiv:2403.02310 | <https://arxiv.org/abs/2403.02310> |
| Speculative decoding (Leviathan 2–3×, Chen 2–2.5×) | arXiv:2211.17192; arXiv:2302.01318 | arXiv (open access) |
| EAGLE (2.7–3.5× latency, 2× throughput) | arXiv:2401.15077 | <https://arxiv.org/abs/2401.15077> |
| Medusa (2.2× / 2.3–3.6×) | arXiv:2401.10774 | <https://arxiv.org/abs/2401.10774> |
| PD disaggregation (DistServe 7.4×/12.6×; Splitwise 1.4×; Mooncake 525% sim / Kimi +75%) | arXiv:2401.09670; arXiv:2311.18677; arXiv:2407.00079 | arXiv (open access) |
| FP8 KV cache, eviction policies | vLLM design/docs; SGLang docs | <https://docs.vllm.ai/en/latest/design/prefix_caching/> |
| Kimi K2 deployment example (16-GPU min; 4 prefill + 12 decode nodes) | MoonshotAI/Kimi-K2 `docs/deploy_guidance.md` | <https://github.com/MoonshotAI/Kimi-K2> |
| Qwen3.8 / Kimi K3 engine compatibility | HF model cards `Qwen/Qwen3.8-2.4T-A95B`, `moonshotai/Kimi-K3` | Hugging Face (fetched 2026-12-20) |

## Verification notes

- Five initially-guessed arXiv IDs were wrong and caught by
  fetching; all IDs above were re-verified by title/author.
- Unverified: Medusa engine support; SGLang chunked prefill;
  EAGLE-3 paper numbers; vLLM-specific prefix-caching speedup.
