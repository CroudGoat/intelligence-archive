# RWKV: time mixing, recurrent state, kernels, and evaluation

*Original research synthesis prepared 2026-12-21. This is not a replication study or a new benchmark. Exact source versions, repository pins, license checks, searches, verification limits, and test results are in [PROVENANCE.md](PROVENANCE.md).*

## Executive summary

RWKV is a family of recurrent token mixers, not one interchangeable equation. RWKV-4 maintains normalized channel-wise numerator and denominator statistics. Eagle/RWKV-5 and Finch/RWKV-6 introduce multi-head matrix states and, for Finch, input-dependent decay. RWKV-7 generalizes the delta-rule state transition with vector-valued removal and in-context learning rates. Token shift and a previous-input vector are separate parts of the recurrent layout.

Transformer-like full-sequence training and recurrent autoregressive inference are different execution modes. Training can parallelize projections and use scans, chunks, or fused kernels; it is not ordinary softmax self-attention and is not necessarily parallel across every time step. Pure RWKV decoding updates a fixed state without reading a prefix cache. That makes its per-token work independent of context length at fixed model dimensions, but does not make state memory zero, parameter-independent, or end-to-end serving cost constant.

The evidence is mixed. The authors report large-scale training, competitive language-modeling results, and favorable kernel timings. Other results and the papers' own limitations identify long-context, prompt-order, recall, numerical-precision, and implementation-fidelity problems. No training run, checkpoint evaluation, upstream kernel execution, or serving benchmark was performed for this contribution.

The scope boundary is deliberate: the separate linear-attention evaluation topic provides a general literature map and cost accounting. This topic instead examines generation-specific RWKV state equations, execution modes, kernels, hybrids, and counterevidence rather than duplicating that map.

## Primary-source map

Ten primary papers form the literature core. Repository and model assets are implementation provenance, not additional evidence of benchmark quality.

| ID | Exact primary source | Role and evidence boundary |
|---|---|---|
| S1 | [*RWKV: Reinventing RNNs for the Transformer Era*](https://arxiv.org/abs/2305.13048v2), arXiv:2305.13048 **v2** | RWKV-4 time mixing, recurrent form, parallel-training distinction, scale report, and original limitations. |
| S2 | [*Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence*](https://arxiv.org/abs/2404.05892v4), arXiv:2404.05892 **v4** | RWKV-5/6 matrix states, dynamic decay, state accounting, training kernels, and evaluations. |
| S3 | [*RWKV-7 “Goose” with Expressive Dynamic State Evolution*](https://arxiv.org/abs/2503.14456v2), arXiv:2503.14456 **v2** | Generalized delta rule, state evolution and output, expressivity proofs, kernels, long-context results, and precision caveats. |
| S4 | [*GoldFinch: High Performance RWKV/Transformer Hybrid with Linear Pre-Fill and Extreme KV-Cache Compression*](https://arxiv.org/abs/2407.12077v1), arXiv:2407.12077 **v1** | A hybrid boundary case: recurrent prefill plus a compressed, shared attention-key cache. |
| S5 | [*RWKV-X: A Linear Complexity Hybrid Language Model*](https://arxiv.org/abs/2504.21463v2), arXiv:2504.21463 **v2** | Sparse-attention hybrid with explicit complexity assumptions and implementation limitations. |
| S6 | [*Just read twice: closing the recall gap for recurrent language models*](https://arxiv.org/abs/2407.05483v1), arXiv:2407.05483 **v1** | Set-order analysis and two different interventions; not a result for unmodified RWKV alone. |
| S7 | [*Linearizing Large Language Models*](https://arxiv.org/abs/2405.06640v1), arXiv:2405.06640 **v1** | SUPRA linearization of Transformer-style attention and persistent ICL/long-context shortfalls; not an RWKV conversion method. |
| S8 | [*Stuffed Mamba: Oversized States Lead to the Inability to Forget*](https://arxiv.org/abs/2410.07145v4), arXiv:2410.07145 **v4** | State-size, training-length, and forgetting evidence; Mamba-2 is the focus and RWKV-7 is explicitly out of scope. |
| S9 | [*When Less Memory Helps: Selective Recall and Compression Pressure in Recurrent Models*](https://arxiv.org/abs/2611.40596v1), arXiv:2611.40596 **v1** | Recent RWKV-7 cue-use and compression-pressure analysis with explicit small-scale and reproducibility limitations. |
| S10 | [*Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers*](https://arxiv.org/abs/2612.25687v1), arXiv:2612.25687 **v1** | Question-order counterevidence and LoRA adaptation on one QA task; full text was checked from the versioned arXiv source because HTML was unavailable. |

> **Rights caveat — Stuffed Mamba / S8:** The cited paper displays **CC BY-SA 4.0**. The maintainer elected on 2026-12-21 to retain the original paraphrased state-size/forgetting discussion with attribution. The archive's MITNC-1.0 license does not relicense the paper; downstream adaptation or sharing may carry share-alike obligations and requires separate rights review. No paper text, figures, code, checkpoints, or model artifacts are vendored.

## 1. Architecture and time mixing

### 1.1 The shared token-shift idea

A useful original schematic for the token-shift operation is

```text
shifted(x, previous, μ) = x + μ ⊙ (previous - x)
```

Here `μ` is a learned or input-dependent mixing vector and `⊙` is elementwise multiplication. Depending on the paper or implementation, the equivalent interpolation may be written with the complementary coefficient. Time-mixing uses shifted inputs to produce receptance, key, value, decay, and other gates; channel-mixing also benefits from a previous-input vector. Residual pre-normalized blocks surround these mixers. The important point is that recurrence includes both the WKV-like state and previous-input information, not just a matrix called “the state.”

### 1.2 RWKV-4: normalized channel statistics

The [original WKV equation](https://arxiv.org/html/2305.13048v2#S3.SS1.SSS2) and its [Appendix D recurrence](https://arxiv.org/html/2305.13048v2#A4) can be restated with past-only numerator `a` and denominator `b` vectors. All operations below are elementwise, `a₀ = b₀ = 0`, and receptance/output gating is omitted from this schematic:

```text
c_t = exp(u + k_t)
wkv_t = (a_(t-1) + c_t ⊙ v_t) / (b_(t-1) + c_t)
a_t = exp(-w) ⊙ a_(t-1) + exp(k_t) ⊙ v_t
b_t = exp(-w) ⊙ b_(t-1) + exp(k_t)
```

The ordering matters. The current token receives the separate boost `u` in the read, while the state update stores its unboosted `exp(k_t)` contribution for future reads. Collapsing this into a generic exponentially decayed average changes the recurrence.

Direct exponentiation can overflow. The paper's numerical-safe form therefore carries a shared exponent/log-scale vector `p` and rescales the numerator and denominator with maxima. An implementation must reproduce that scaling behavior rather than merely evaluating the algebraic formula in low precision.

### 1.3 Eagle and Finch: matrix states and dynamic decay

For one head of width `N`, let `A_t = k_t v_tᵀ` be an `N × N` outer product. Using a column-state orientation, the [Eagle recurrence](https://arxiv.org/html/2404.05892v4#S4.SS1.SSS2) can be written as

```text
y_t = r_tᵀ (S_t + diag(u_t) A_t)
S_(t+1) = diag(w_t) S_t + A_t
```

The current-token boost is again present in the read but not in the stored outer product. Eagle uses a learned decay vector; [Finch makes decay input-dependent](https://arxiv.org/html/2404.05892v4#S4.SS2.SSS2), with low-rank functions and data-dependent token shifting supplying the time variation. Head-wise normalization, gating, and output projections are additional operations, not part of this minimal state equation.

This is no longer a normalized channel-wise average. It is a matrix-valued fast-weight state with diagonal decay and a separate current-token correction.

### 1.4 RWKV-7: a generalized delta transition

RWKV-7 uses the paper's row-state orientation. With normalized removal key `κ̂_t = κ_t / ‖κ_t‖₂`, the [state evolution](https://arxiv.org/html/2503.14456v2#S4.SS1.SSS0.Px2) is

```text
G_t = diag(w_t) - κ̂_tᵀ (a_t ⊙ κ̂_t)
WKV_t = WKV_(t-1) G_t + v_tᵀ k̃_t
```

Here `κ̂_tᵀ(a_t ⊙ κ̂_t)` is an outer product, `a_t` is a vector-valued in-context learning rate, and `k̃_t` is the replacement key. Unlike RWKV-5/6, the current token is incorporated into `WKV_t` before the read. The [output rule](https://arxiv.org/html/2503.14456v2#S4.SS1.SSS0.Px3) then applies receptance and a separate current-token bonus; before normalization, gating, and output projection, the read can be schematically written as

```text
bonus_t = (r_t (ρ ⊙ k̃_t)ᵀ) v_t
read_t = r_t WKV_tᵀ + bonus_t
```

The bonus lets the model use the current shifted input without requiring that entire token to remain in the matrix state. Value residuals across layers and previous-input shift vectors are separate implementation concerns.

The paper proves state-tracking and regular-language recognition under stated constructions and complexity assumptions. That theoretical result is not a practical long-context guarantee. The paper also notes that some proofs use a different transition scale from the deployed models and that negative eigenvalues were restricted because of observed training instabilities.

## 2. Parallel training is not recurrent inference

The original paper explicitly describes full-sequence training as matrix-parallel projections plus a [serial WKV scan](https://arxiv.org/html/2305.13048v2#S3.SS2), and decoding as [time-sequential recurrence](https://arxiv.org/html/2305.13048v2#S3.SS3). Later papers add associative, chunked, and fused formulations. “Transformer-like” therefore describes matmul-rich full-sequence execution, not identical attention semantics or automatic time parallelism.

| Execution mode | What happens | What must not be inferred |
|---|---|---|
| Full-sequence training | Token projections can run in parallel; WKV transitions use a scan, chunk algorithm, or fused kernel. Pure RWKV does not materialize an `N × N` attention-score matrix. | The whole model is not necessarily parallel over time, backward passes are free, or activation/state traffic is negligible. |
| Prompt prefill | A prompt can be processed in chunks to produce the final recurrent state. Chunk size trades parallelism against stored states, workspace, and memory traffic. | Every hybrid prefills identically, or a large chunk is always faster. GoldFinch has a full-model tail dependency described below. |
| Autoregressive decode | Each new token updates and reads the fixed per-layer state. At fixed `L`, width, and head size, work and state size do not grow with prefix length. | There is no memory cost, state updates are cheap on every device, or batching/concurrency is constant-cost. |
| Request/state isolation | Each independent request or conversation needs its own state; batched serving packs those states into tensors. | A single model-level state can safely be shared across unrelated prompts. |

For one pure-RWKV layer, the original paper's training accounting is `O(BTd)` for the WKV scan plus `O(BTd²)` for projections. At fixed dimensions, decode is `O(1)` with respect to prefix length. These are structural operation-count statements, not measured FLOPs or latency; projections, normalization, backward passes, communication, and kernel efficiency remain separate.

Hybrids change the boundary:

- [GoldFinch](https://arxiv.org/html/2407.12077v1#S3) generates a compressed reusable key cache recurrently, but its GOLD attention still has linear work per generated token with respect to the cache. Its description also requires the last `2G - 1` prefill positions for `G` GOLD layers to run through the full model to supply shifted hidden states. Thus “linear prefill” is not a claim that every prefill token avoids attention.
- [RWKV-X](https://arxiv.org/html/2504.21463v2#S3.SS2.SSS2) uses top-`k` chunk-sparse attention and a bounded compressed cache/window. Its linear-training and constant-decode table is conditional on those fixed sparse-selection and cache assumptions. It is not the complexity of full attention or of unmodified RWKV-7.

## 3. State and cache layout

Let `L` be layers, `D` model width, `H` heads per time-mixing layer, and `N` head width, so `D = HN` in the layouts below.

| Model/layout | Persistent per-layer information | Total scalar count and context dependence |
|---|---|---|
| RWKV-4, numerical implementation | Time-mix previous input, channel-mix previous input, scaled numerator, scaled denominator, and shared log scale `p`; each is width `D`. | `5LD`. In the paper's infinite-precision algebraic form, `p` can be omitted, giving `4LD`. Neither grows with tokens. |
| Eagle/RWKV-5 and Finch/RWKV-6 | Two previous-input vectors plus `H` matrices of shape `N × N`. | `L(2D + HN²) = L(2D + DN)`. For the paper's `N = 64`, this is `66LD`. |
| RWKV-7 reference layout | Time-mix previous input, an `H × N × N` WKV state, and channel-mix previous input. | The same `L(2D + HN²)` form for head width `N`; the released paper models use `N = 64`. |
| Full multi-head attention cache | Per-layer keys and values for every cached token. | `2LDT` scalars for `T` tokens when keys and values each have width `D`; grouped, shared, compressed, or index-based caches differ. |

The RWKV-7 `v_first` value passed between layers within one token is a cross-layer activation, not an additional persistent cross-request cache. GoldFinch and RWKV-X add their own attention-cache structures on top of recurrent states, so their total memory cannot be described by the pure-RWKV formulas.

These are **state scalars, not trainable parameters, bytes, or a measure of information capacity**. Dtype, allocator overhead, state cloning, batching, and precision all affect actual memory. A larger matrix state may hold more information but also increases update work and memory traffic.

The [original example](examples/rwkv_recurrence_demo.py) checks these formulas. For `L = 24`, `D = 2048`, `H = 32`, and `N = 64`, it counts `245,760` numerical RWKV-4 state scalars and `3,244,032` matrix-plus-shift scalars. A full-attention key/value cache at the same `L` and `D` contains `402,653,184` scalars at 4,096 tokens and `805,306,368` at 8,192 tokens. These counts are not a speedup estimate.

## 4. Kernels and implementation options

No upstream implementation was executed for this contribution. The following options were inspected at pinned revisions; full SHAs, file hashes, and license details are in [PROVENANCE.md](PROVENANCE.md).

| Implementation | Role and inspection result |
|---|---|
| Maintainer-linked [BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM) | Multi-generation PyTorch training and recurrent/full-sequence demos, including CUDA sources. Its pinned root `LICENSE` is Apache-2.0. The snapshot also contains checkpoints and dataset files, which are separate assets and were not vendored. |
| Maintainer-linked [BlinkDL/RWKV-CUDA](https://github.com/BlinkDL/RWKV-CUDA) | Experimental RWKV-4 through RWKV-7 CUDA kernels. No `LICENSE` file was present in the inspected 56-file snapshot, so no reuse grant was verified. |
| Maintainer-linked [BlinkDL/ChatRWKV](https://github.com/BlinkDL/ChatRWKV) and PyPI `rwkv` 0.8.32 | Inference/package reference. The inspected repository and wheel license files normalize to Apache-2.0 text. The exact wheel hash and line-ending check are recorded in provenance. |
| Maintainer-linked [BlinkDL/Albatross](https://github.com/BlinkDL/Albatross) | Serving and evaluation code in multiple generation-specific directories. Root and inspected nested `LICENSE` files are Apache-2.0; evaluation datasets in the snapshot are separate assets. |
| Paper-linked [recursal/GoldFinch-paper](https://github.com/recursal/GoldFinch-paper) | Separate GoldFinch training/inference project rather than the main RWKV-LM tree; pinned root license is Apache-2.0. Authorship overlap does not make it the same repository revision. |
| Third-party [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | Triton chunk and fused-recurrent RWKV-6/7 implementations under a pinned MIT root license. The inspected RWKV-7 layer itself warns that it may be buggy and recommends cross-checking against the official repository. |

Kernel evaluation needs to separate several choices:

1. **Scan versus chunk versus recurrent loop.** A naive token loop is simple but sequential. Chunked or associative forms expose more parallelism but can materialize intermediate states and increase memory traffic. RWKV-7's expanded parallel equation does not make a naive implementation fast.
2. **Head width and precision.** The RWKV-7 paper says its CUDA kernels were tuned for head width 64 and that its fp32 kernel was used for World-model training. It also reports precision sensitivity and kernel-dependent training dynamics. FLA targets other configurations, but its own warning makes numerical and quality cross-checks essential.
3. **Kernel primitive versus complete system.** A faster WKV kernel does not establish faster end-to-end training or serving. Projections, MLPs, normalization, backward passes, state cloning, communication, sampling, and tokenizer work remain.
4. **Repository and asset rights.** Paper licenses, code licenses, model-card declarations, dataset terms, and this archive's license are distinct. In particular, the absence of a license file in RWKV-CUDA at the inspected pin must not be replaced with an assumption of openness.

## 5. Authors-reported training and inference results

All entries below are attributed reports from the exact papers, not independent replications. They are not merged into a leaderboard because data, tokenization, checkpoints, hardware, and protocols differ.

| Source | Reported result | Essential qualification |
|---|---|---|
| S1 | Models from 169M to **14B** parameters were trained for one epoch on **330B** Pile tokens; the authors report performance on par with similarly sized Transformers. | Authors' scale and quality report, not an independent or universally matched iso-FLOP comparison. |
| S2 | Four Eagle models from **0.46B to 7.5B** and Finch models at **1.6B** and **3.1B** were trained on a **1.12T-token** multilingual corpus, with competitive benchmark reports. | Architecture, data, tokenizer, and training recipe changed together; gains cannot be assigned to time mixing alone. |
| S2 kernel setup | With batch size 8, model dimension 4096, and head size 64, Finch was reported about **4.2×** faster than FlashAttention-2 at 16K and using **40%** and **17%** less memory than FlashAttention-2 and Mamba respectively. | Specific attention-like kernel comparison, not complete-model training or serving throughput. |
| S3 | RWKV-7 models from **0.19B to 2.9B** were trained with a **3.1T-token** corpus; the authors report strong multilingual and downstream results with fewer tokens than compared models. | Several models continued from earlier RWKV checkpoints and reused data. This is not an iso-data or from-scratch comparison. |
| S3 kernel setup | At 16K, batch size 8, model dimension 4096, on an H100 SXM, the paper reports **7.9 ms** forward without stored state, **11.2 ms** with stored state, **22.5 ms** backward, and **33.9 ms** for FlashAttention-3 forward; the optimized RWKV-7 kernel was about **3×** the RWKV-6 kernel. | Kernel-only timings under one setup, not end-to-end training or inference benchmarks and not independently replicated here. |
| S4 | GoldFinch models up to the **1.5B** class report improved modeling and a much smaller shared compressed key cache. | Full attention, cache compression, and hybrid layer design all contribute; the result is not attributable to base RWKV alone. |
| S5 | RWKV-X reports near-perfect **64K** pass-key retrieval after continual pretraining on **64K-token** sequences. | A sparse-attention hybrid, not pure RWKV. Its limitations section also says sparse-attention decoding was slower than vanilla RWKV in the current implementation. |
| S6 | JRT-Prompt improves recall by **11.0 ± 1.3 points** averaged over **16 recurrent LMs** and **6 ICL tasks**. | Prompt repetition increases context and the throughput comparisons use specific kernels. JRT-RNN is a separate non-causal architecture, not unmodified RWKV. |

## 6. Scaling and counterevidence

### 6.1 Scaling axes must remain separate

- **Width/depth scaling:** parameters, gradients, optimizer state, and per-layer states grow even when context length is fixed. Constant inference complexity with respect to tokens does not mean constant cost with respect to model size.
- **State-size scaling:** larger matrices can improve recall in some experiments but increase state traffic and update work. S8 motivates studying whether training length is sufficient to learn forgetting as state size grows; it does not prove a universal threshold for RWKV.
- **Context scaling:** pure recurrence avoids a growing prefix cache, but quality can degrade through interference, lost recency, prompt order, or insufficient training length. Longer context also increases total generation work even when each decode step is constant-time.
- **Data/compute scaling:** corpus mixture, synthetic data, continued checkpoints, tokenization, and training length are confounded in several RWKV reports. An iso-parameter, iso-FLOP, iso-data, or iso-token claim must be stated explicitly rather than inferred.
- **Serving scaling:** batch size, concurrency, state cloning, memory bandwidth, and communication can dominate a theoretically favorable per-token update.

### 6.2 Counterevidence and qualifications

- S1 itself warns that funneling long context through recurrent vectors can hurt retrieval of minutiae and increase prompt sensitivity. Later architectural improvements do not erase that question.
- In [S3's long-context experiments](https://arxiv.org/html/2503.14456v2#S7.SS5), World-trained RWKV-7 loss begins rising after about **10K** tokens. The authors report perfect pass-key retrieval through **19,600** tokens for the 1.5B model and **35,000** for the 2.9B model, with degradation beyond **20,600** and around **35,000** respectively. Long-context fine-tuning improved these checkpoints but did not eliminate degradation. These are checkpoint- and task-specific observations, not universal thresholds.
- [S3's precision limitation](https://arxiv.org/html/2503.14456v2#S10.SS1.SSS0.Px1) reports sensitivity of the WKV7 kernel and different training dynamics across kernels. Mathematical equivalence alone is insufficient without dtype and kernel checks.
- S6 connects recall difficulty to set order. Its prompt-repetition and non-causal remedies change the input or architecture; they should not be presented as properties of vanilla causal RWKV.
- S7's SUPRA method linearizes Transformer-style attention with its own normalization and decay design, not RWKV. Its report of competitive standard NLU but persistent ICL and long-context shortfalls is a warning against assuming that linearization preserves all base-model capabilities.
- S8 reports less severe pass-key length-generalization failure for RWKV-5/6 than for Mamba-1 in some tests, while its main inability-to-forget analysis concerns Mamba-2 and explicitly excludes RWKV-7. It is therefore neither a direct RWKV-7 refutation nor proof that RWKV solves forgetting.
- In S9, fine-tuning RWKV-7 raised cued recall at **256 biographies from 8% to 97%** in the reported setup. This used one training seed per model and 12,000 biography episodes; exact-match and even adversarial negative-cue effects remained. The authors explicitly describe analysis rather than real-world performance gains, small synthetic proofs of concept, and operational rather than formal bit budgets. Their reproducibility statement says code “will be released”; no such code was verified here.
- In [S10's source](https://arxiv.org/src/2612.25687v1), the untuned **7.2B RWKV-7** generally recalled less when the question appeared before a long context than after it, except in the no-distractor case. LoRA fine-tuning reversed the result in their SQuAD setup. The authors limit their claims to one QA task, two models, recall rather than precision/overall correctness, and LoRA rather than full-parameter fine-tuning.

The appropriate conclusion is conditional: recurrence can provide attractive scaling, but state capacity, training recipe, prompt structure, precision, and implementation fidelity determine whether that scaling is useful.

## 7. Evaluation protocol

A reproducible RWKV comparison should include the following.

1. **Match and label the scaling protocol.** Record parameter count, training tokens, data mixture, tokenizer, optimizer, precision, devices, and whether comparisons are iso-parameter, iso-FLOP, iso-data, or iso-token. Separate pure token-mixer results from complete models and attention hybrids.
2. **Check training/inference equivalence.** Compare full-sequence, chunked, and token-by-token execution with identical weights and initial state. Test chunk boundaries, padding/varlen handling, state cloning, fp32 agreement, and explicit bf16/fp16 tolerances. Include forward and backward checks for training kernels.
3. **Measure more than average perplexity.** Report perplexity by sequence position and held-out longer lengths, associative recall, pass-key/UUID retrieval, multi-hop and in-context learning, distractors, question position, cue semantics, and negative cues. Use multiple seeds where fine-tuning or stability is under test.
4. **Vary state size and training length deliberately.** Record `L`, `D`, `H`, `N`, state dtype, and training context. Test whether larger states improve recall without requiring proportionally longer training and whether forgetting remains stable beyond the trained range.
5. **Benchmark the complete system.** Report prefill time, time to first token, inter-token latency, throughput, concurrency, peak memory, and state bytes. Include hardware, batch size, generated length, chunk size, kernel/library versions, warmup, and compilation policy. Do not substitute a WKV microbenchmark for serving results.
6. **Check numerical and training stability.** Monitor state norms, NaN/Inf events, loss spikes, gradient norms, precision-sensitive updates, and recovery after spikes across width, depth, context length, and training tokens.
7. **Verify assets before reuse.** Record paper version, code commit, model revision, license file or model-card declaration, dataset terms, and any nested or third-party notices separately.

## 8. Open questions

- Do generalized delta transitions preserve recall and composition at substantially longer contexts across datasets and training recipes?
- When does increasing state size help, and how much longer training is required to learn robust forgetting?
- Can chunk and fused kernels match reference numerics and improve complete-system performance across head widths, dtypes, and hardware?
- Do question-conditioned state-adaptation gains generalize beyond LoRA, one QA task, and recall-only metrics?
- What are the actual costs of state cloning, batching, concurrency, and hybrid caches in serving?

## Reproduce the original example

From this topic directory:

```bash
python -B examples/rwkv_recurrence_demo.py
```

The standard-library-only example requires no installs or downloads. Its five tests check RWKV-4 against a direct normalized sum, RWKV-5/6 dynamic decay against a direct sum, RWKV-7 against an expanded transition product, and state/cache accounting. The RWKV-7 test checks the state transition and simplified `r WKVᵀ` read only; it does not implement the current-token bonus `u_t`, LayerNorm, output gating, or value residuals. It is an algebraic educational check, not an official numerical kernel or an empirical performance claim. See [PROVENANCE.md](PROVENANCE.md) for the actual test output and final validation.
