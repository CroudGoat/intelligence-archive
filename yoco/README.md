# YOCO and cross-layer KV-cache sharing

*Consolidated original synthesis for the Intelligence Archive, 2026-12-20, combining archive PR #43 and PR #44. This is a literature and reproducibility map, not a benchmark or a claim that the methods are interchangeable. Numerical results are authors' reports, not independent archive replications. See [PROVENANCE.md](PROVENANCE.md) for exact source versions, commit pins, licenses, and verification limits. Here YOCO refers to the language-model architecture, not unrelated robotics, calibration, dataset, or hardware uses of the acronym.*

## Original YOCO: decoder–decoder architecture

YOCO (**You Only Cache Once: Decoder-Decoder Architectures for Language Models**, [arXiv:2405.05254v2](https://arxiv.org/abs/2405.05254v2)) splits an `L`-layer Transformer into two `L/2`-layer parts:

1. **Self-decoder:** lower layers use efficient causal self-attention, such as gated retention or sliding-window attention. Its state/cache is bounded by the window or recurrent-state size rather than stored independently for every layer and sequence position.
2. **Cross-decoder:** upper layers use global cross-attention. The self-decoder's final hidden state is projected into shared global keys and values, which all cross-decoder layers reuse through causal cross-attention.

In the paper's notation:

```text
K̂ = LN(X_(L/2)) W_K,    V̂ = LN(X_(L/2)) W_V
Q̂^l = LN(X^l) W_Q^l
Y^l = Attention(Q̂^l, K̂, V̂) + X^l
```

Both parts use causal masking. The cross-attention is compatible with grouped-query attention, and the model remains autoregressive.

### What “cache once” means

The global KV cache is produced once and shared by all cross-decoder layers. It does **not** mean that every layer has only one cache tensor: the self-decoder still needs bounded local/window or recurrent state.

The paper summarizes inference cache memory as approximately:

| Model | KV-cache memory |
|---|---:|
| Standard Transformer | `O(L N D)` |
| YOCO | `O((N + L) D)` in the table; approximately `O(N D)` for the dominant global cache at long sequence lengths |

Here `N` is sequence length, `L` is layer count, and `D` is hidden dimension. The self-decoder's bounded local state is why the expression should not be read as “one cache for the whole model.”

The paper reports attention-prefill complexity changing from `O(L N² D)` to `O(L N D)`, with early exit before the cross-decoder for prompt processing. This is an exact architectural property claimed for the original decoder–decoder computation. It is different from later methods that **approximate or fill** late-layer caches and can change output quality.

### Authors' reported original results

- A 3B-class model with 2.8B non-embedding parameters, 26 layers, hidden size 3072, grouped-query attention (24 query heads / 8 KV heads), and gated retention; the reported training budget was 1.6T tokens.
- Comparable validation loss to strong Transformer baselines over model sizes from 160M to 13B, and comparable downstream performance in its 3B scaling setup.
- Extension to 1M context with near-perfect single-needle retrieval. Multi-needle accuracy at 128K was `0.98, 0.98, 0.84, 0.56` for `N=1,2,4,8`, so the result should not be generalized to arbitrary multi-needle tasks.
- In its H100 profiling setup, 1M-context inference memory was 12.4 GB for YOCO versus 9.4× as much GPU memory for the Transformer comparison; 512K prefill was below 6 seconds versus about 180 seconds; and 512K-query throughput was 43.1 versus 4.5 tokens/s.

These measurements depend on the implementation, kernels, batch size, hardware, and baseline configuration. They are not universal speedup guarantees.

## Direct evolutions and closely related cache-sharing methods

Later work changes different parts of YOCO's design: learned KV combinations, recursion confined to the self-decoder, shared routing indices, selected full-attention-layer bridging, first-layer Value-head reuse, SSM memory sharing, and training-free cache filling. Their cache footprints, prefill/decode computation, I/O, approximation error, and training requirements differ.

| Method | Mechanism | Reported result and qualification |
|---|---|---|
| **YOCO++** — [2604.13556v1](https://arxiv.org/abs/2604.13556v1) | Adds learnable weighted residual connections between each bottom-half layer's KVs and the bottom layer's KVs; the top half reuses the enhanced middle cache. | Reports 50% cache reduction and best average zero-shot accuracy `48.99` versus `48.37` for its Transformer baseline on a 1.1B TinyLlama-style setup. A scaling factor (`λ=35`) helps learning. Additional cache-I/O considerations remain in the full text. |
| **Universal YOCO (YOCO-U)** — [2604.01220v1](https://arxiv.org/abs/2604.01220v1) | Iterates a shared self-decoder `T` times while leaving the cross-decoder and global cache unchanged. | Global cache is independent of `T`; local cache scales with window and iterations. Reports `ΔL=0.033` at matched FLOPs in one comparison, an 80B versus 210B token comparison, and `+4.45` average end-task gain under its equal-FLOPs setup. Specific MoE/training configuration. |
| **CLSA** — [2606.06467v1](https://arxiv.org/abs/2606.06467v1) | A single-head query-aware indexer computes token-level top-`k` routing once and shares it across cross-decoder layers. Multi-layer distillation trains the indexer. | Reports up to `7.6x` decoding speedup and `17.1x` overall throughput improvement at 128K in its 4B setup. Its benchmark table includes some quality regressions, so speedup is not uniform quality improvement. |
| **HySparse2** — [2609.26368v1](https://arxiv.org/abs/2609.26368v1) | Outer full-attention-only KV bridging plus inner sparse K/V and index reuse; token-level selection and a forced recent window replace the separate SWA branch. | Reports better long-context retrieval and multi-turn agentic results than HySparse and Hybrid SWA while reducing prefill computation and KV storage in an 80B-A3B MoE setup. |
| **SkipV1Former** — [2510.16807v2](https://arxiv.org/abs/2510.16807v2) | Reuses half of the first layer's Value heads in deeper layers while computing the other half normally. | About 25% total KV-cache reduction; combinations with GQA/MLA and YOCO-style key sharing reach about 50% in reported variants. Uptraining uses `10–15%` additional compute. The mesa-optimization argument is a simplified motivation, not a general proof. |
| **SambaY** — [2507.06607v3](https://arxiv.org/abs/2507.06607v3) | Uses a Samba/SSM self-decoder and Gated Memory Units in place of half the cross-attention layers, sharing previous SSM readout states. | Linear prefill and reduced memory I/O for replaced layers. Reports fitted irreducible loss `C=0.58` in its FLOPs-scaling comparison and up to `10x` decoding throughput for its largest Phi4-mini-Flash-Reasoning configuration on a 2K prompt / 32K generation vLLM setup. Its scaling analysis also reports shared compute-efficiency exponents under μP++. |
| **RidgeFill** — [2611.09709v1](https://arxiv.org/abs/2611.09709v1) | Fits closed-form ridge maps from a split state to each late layer's input; uses an exact tail and selected exact rows. No backbone training and no token dropping. | Related to, but not identical to, YOCO or a drop-in replacement for it. Reports deployment-specific prefill speedups of `1.25–1.31x` and `1.50–1.60x`, with retrieval/loss changes and intervals that sometimes include zero. Average token loss can hide filled-region errors. |

### Rights exclusion — FusedKV / FusedKV-Lite

The pinned paper, [arXiv:2512.03870v3](https://arxiv.org/abs/2512.03870v3), is **CC BY-NC-ND 4.0**. For this archive contribution, NC-compatible redistribution under MITNC-1.0 and ND-compatible permission to share the source submission's adapted methodological summary could not be established; the pinned code repository's license is also unresolved. The FusedKV methodological section and its reported results are therefore excluded. Only this citation and exclusion record are retained; see the [NC/ND rights review](PROVENANCE.md#fusedkv-rights-review-and-exclusion).

## Related but distinct methods

- **CLA (Cross-Layer Attention):** Brandon et al., [2405.12981v1](https://arxiv.org/abs/2405.12981v1). Some layers compute fresh K/V while others reuse earlier layers' K/V, with consecutive-layer sharing. CLA2 shares each projection across a pair of adjacent layers, CLA3 across a group of three, and a layer count not divisible by the sharing factor produces smaller remainder groups. It reports another `2x` cache reduction relative to MQA while maintaining nearly the same accuracy in 1B/3B experiments. This consecutive-layer grouping is distinct from YOCO's contiguous self-/cross-decoder split; CLA is orthogonal to MQA/GQA and can be combined with them.
- **SwiftKV:** Qiao et al., [2410.03960v3](https://arxiv.org/abs/2410.03960v3). Prefills later-layer caches from an earlier layer's output and applies knowledge-preserving distillation. Reports `25–50%` prefill-FLOP reduction, up to `2x` aggregate throughput, and `60%` lower time per output token in its serving evaluations. It is a trained cache-fill/distillation method, not the original YOCO architecture.
- **GQA/MLA:** within-layer KV-head sharing and low-rank compression are complementary axes, not cross-layer cache sharing.
- **DeepSeek-V4.1-Flash:** RidgeFill names this system as another trained cache-projection design. No primary technical report or official architecture source was verified in this pass, so it is only an unverified related lead here.

## Evaluation guidance

1. **Layout and cache accounting:** report the exact self-decoder/cross-decoder layout and which layers compute fresh K/V, reuse earlier layers' K/V, or reconstruct caches. Separate cache storage, computation, routing, and reconstruction costs; include the global cache, local window/recurrent state, projection or fusion I/O, and recurrent-state updates.
2. **Prefill and decoding:** report prefill early-exit behavior separately from approximate cache filling. Distinguish exact from approximate decoding, including generation agreement and confidence intervals.
3. **Controlled comparisons:** match model size, training tokens/FLOPs, context length, KV-head configuration, batch size, hardware, and evaluation protocol before comparing methods.
4. **Quality in affected regions:** evaluate long-range retrieval and loss on tokens that depend on distant context, plus filled-region retrieval and long-range dependency loss. Average token loss alone can hide approximation errors.
5. **Reproducibility and rights:** pin paper versions and code commits, distinguish official implementations from third-party reproductions, and inspect actual license files rather than badges or metadata alone.

## Reproducibility and demo

Exact repository commits and license status are recorded in [PROVENANCE.md](PROVENANCE.md#implementation-references-and-license-status). Commit pins identify inspected revisions, not claims of current maintenance; no upstream code is vendored.

Run the original standard-library cache-arithmetic demo with:

```sh
python examples/yoco_cache_demo.py
```

It uses no model, dataset, weights, or upstream implementation.
