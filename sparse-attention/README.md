# Sparse attention families

## Scope and central distinction

This topic compares sparse-attention designs by **what support each query reads**, **how that support is chosen**, and **what state remains in the cache**. It covers Native Sparse Attention (NSA), DeepSeek Sparse Attention (DSA), Compressed Sparse Attention (CSA and CSA2), MiniMax Sparse Attention (MSA and MSA2), HySparse and HySparse2, plus HISA, MInference, and two useful counterarguments.

The main distinction is between three operations that are often conflated:

1. **Routing or masking** chooses a subset of keys for a query.
2. **Compression** maps several positions to fewer cache entries.
3. **Reuse or offload** shares state across heads or layers, or moves it between memory tiers.

A small Top-k main attention branch does not imply a small indexer or a small KV cache. A flat indexer can still score every prefix position for every query, and selected tokens can require the full original cache. Conversely, compression and cross-layer sharing can reduce storage without making selection exact. Wall-clock performance also depends on arithmetic intensity, memory traffic, kernel shape, and communication rather than FLOPs alone.

The bibliography contains 12 primary sources. Links are versioned, and implementation or model-asset pins and license checks are recorded separately in [PROVENANCE.md](PROVENANCE.md).

## Acronym resolution

Acronyms are ambiguous outside these papers. The mappings below are contextual, based on exact primary-source titles and mechanisms, not claims that no other work uses the same letters.

| Label | Primary-source identification | Source and disambiguation |
| --- | --- | --- |
| NSA | **Native Sparse Attention** | [S1]; “Native” refers to natively trainable sparse attention, not to a generic neural approximator. |
| DSA | **DeepSeek Sparse Attention** | [S2]; not the generic phrase “dynamic sparse attention,” which has many unrelated uses. |
| CSA | **Compressed Sparse Attention** | [S3]; compresses KV entries and then applies DSA-style selection. It does not mean “Causal Sparse Attention” in this topic. |
| CSA2 | **Compressed Sparse Attention 2** | [S4]; adds cross-layer KV/index reuse and a hierarchical sparse indexer to the CSA design space. |
| MSA | **MiniMax Sparse Attention** | [S5]; the organization is styled **MiniMax**. This is GQA-based, per-group, blockwise selection. |
| MSA2 | **MiniMax Sparse Attention 2** | [S6]; the successor to MSA, with shared-KV MQA and a redesigned indexer and serving path. |
| HySparse | **Hybrid Sparse Attention** | [S7]; hybridizes full-attention and sparse layers and reuses full-layer oracle selections and KV state. |
| HySparse2 | **HySparse2**, exact paper title: *HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing* | [S8]; a refinement of HySparse. No separate acronym expansion is asserted beyond the paper’s title and description. |
| HISA | **Hierarchical Indexed Sparse Attention** | [S9]; a two-stage replacement for a flat token indexer, not another name for NSA. |
| MInference | **MInference 1.0**, described in the paper as “Milliontokens Inference” | [S12]; an earlier per-head pattern-based prefill method. |

Two rejected name collisions are worth recording: an arXiv search for “Causal Sparse Attention” led to an unrelated image-colorization paper, and one “MSA2” search result concerns an nnUNet convolution module. Neither is part of this attention family; see the [search log](PROVENANCE.md#searches-and-identification-method).

## A common cost model

For a length-`L` causal sequence, a simple pair count for dense causal main attention is `L(L+1)/2`. If each query retains at most `k` tokens, the corresponding main-branch count is `sum(min(i+1, k) for i in range(L))`. A flat indexer that scores every visible key for every query still has `L(L+1)/2` score evaluations in this simplified model. These are teaching counts, not latency predictions; the [standard-library example](sparse_attention_stdlib.py) tests them.

Four quantities should be accounted for separately:

- **Main attention work:** score and value aggregation over selected entries.
- **Index work:** pooled scoring, token refinement, and Top-k selection.
- **State:** main KV, index keys, local-window KV, candidate pools, and reused copies.
- **Data movement:** HBM residency, host/SSD offload, prefetch distance, and cross-device communication.

## Family review

### NSA — Native Sparse Attention [S1]

**Routing and sparsity pattern.** NSA remaps each query’s history into three gated branches: overlapping compressed blocks for coarse global context, Top-n selected fine-grained blocks, and a recent sliding window. Compression uses a learnable MLP with intra-block position encoding; the stride can be smaller than the block length, so adjacent compressed representations overlap. Compression-branch attention scores provide block-importance scores for selection. Scores are aggregated across query heads within a GQA group so that the group shares selected blocks. The three branches have independent K/V paths and learned sigmoid gates.

**Cost and memory.** The paper’s central budget is the total number `N_t` of remapped keys and values, kept much smaller than the original prefix length. This reduces the main attention support, but compression and selection still inspect the original history, and the local branch retains recent uncompressed state. The paper does not reduce the whole design to one universal big-O formula. Its Triton kernels instead target group-centric query loading and contiguous shared-KV fetches to improve arithmetic intensity.

**Evidence and implementation.** The authors report maintained or improved quality across general, long-context, and instruction-reasoning evaluations, together with training and decoding speedups on their setup. Those are author-reported results, not independently reproduced here. No official implementation link was present in the reviewed v2 HTML; no repository or code license is therefore claimed.

### DSA — DeepSeek Sparse Attention [S2]

**Routing and sparsity pattern.** DSA’s lightning indexer computes a multi-head, low-rank, ReLU-activated score between each query and each preceding token. Fine-grained selection keeps the Top-k token KV entries and runs ordinary attention over them. During sparse continued training, the indexer is aligned to the main attention distribution with KL loss while its input is detached; the main model is optimized with the language-modeling loss. The report’s sparse-training configuration uses 2,048 selected tokens at 128K-token sequence length, a configuration rather than a universal requirement.

**Cost and memory.** The paper explicitly separates the costs: the main attention path falls from `O(L^2)` to `O(Lk)` for fixed `k`, while the lightning indexer remains `O(L^2)` but is much cheaper than dense MLA. Token selection alone leaves the original KV cache intact. Later work in this topic shows how compression, shared-KV MQA, and cross-layer reuse attack that remaining storage cost [S3, S4, S6].

**Evidence and implementation.** DeepSeek-V3.2 reports parity with its dense predecessor after continued training, but the full model also has post-training and data-recipe changes; benchmark parity should not be attributed to the mask alone. The pinned Hugging Face model repository contains an inference directory and weight-file metadata. Its root MIT license is separate from the arXiv paper’s non-exclusive distribution license; see the pin register.

### CSA and CSA2 — Compressed Sparse Attention [S3, S4]

**CSA mechanism.** CSA first compresses every `m` KV positions into one entry. In DeepSeek-V4, adjacent compressed entries use overlapping source positions: each output is formed from `2m` original entries, while the sequence length becomes `1/m` of the original. A lightning indexer then selects Top-k **compressed** entries. Shared-key-value MQA lets each selected compressed entry serve as both key and value. A recent uncompressed sliding-window branch restores local fine detail, and learned sink logits and partial rotary treatment complete the design. HCA, the related heavily compressed branch, uses larger compression and no sparse Top-k stage; CSA and HCA are interleaved rather than synonyms.

**CSA cost and memory.** Sequence compression reduces both the main candidate set and the flat indexer’s search space by approximately the compression factor, while shared K/V and mixed-precision storage reduce cache footprint further. Compression weights, positional biases, index keys, and the local branch still require computation and memory. The benefit is therefore multiplicative only when entry size, sequence compression, precision, and layer reuse are accounted together.

**CSA2 mechanism.** CSA2 jointly exploits entry size, sequence length, and layer dimension. Each layer is statically assigned one of three modes:

- **Full:** compute main KV and indexer K, score the visible context, and produce fresh Top-k indices.
- **Reindex:** reuse the latest main KV and indexer K from a preceding layer, but compute a new query and fresh Top-k selection.
- **Reuse:** reuse both the main KV and the latest Top-k indices, skipping a new indexer evaluation.

Cache sharing and index reuse are deliberately decoupled. In the causal encoder-decoder setting, the decoder’s first Full-mode layer builds a block-derived candidate pool; later Reindex layers search only that pool, while Reuse layers perform no new indexing. The first Full layer still scans the full causal prefix. For a fixed candidate-pool size, later per-query indexing cost is bounded independently of context length. CSA2 removes CSA’s overlap and absolute positional embedding, and derives indexer K by projecting main KV entries rather than using a separate compression path. An uncompressed main KV configuration is the special case with compression ratio 1 [S4].

**Evidence and implementation.** The original model papers report million-token efficiency, but [S10] supplies an important counterweight: retrieval varies with a token’s phase relative to compression windows. At 128K context, base DeepSeek-V4-family models show best-to-worst phase gaps up to 40.2 percentage points in the reported single-token NIAH experiment; post-training narrows but does not eliminate the effect. This is phase-specific retrieval evidence, not a claim that every benchmark degrades by the same amount. Both model repositories include readable inference code and weight-file metadata at the recorded pins; the V4.1 README explicitly calls its code a reference implementation, not a production serving engine.

### MSA — MiniMax Sparse Attention [S5]

**Routing and sparsity pattern.** MSA adds a lightweight Index Branch to GQA. For each query, each GQA group independently selects Top-k KV **blocks** using block-level dot-product indexing and max-pooling scores. The Main Branch performs exact softmax attention over causally visible tokens in the selected blocks. The local block containing the query is always retained. The indexer has two projection matrices, and selections are shared by all query heads in a GQA group but can differ between groups.

**Training.** Top-k is non-differentiable, so MSA uses KL alignment between the indexer and a detached Main Branch teacher. Gradient detachment confines the auxiliary loss to indexer projections; indexer warmup lets the indexer track a stable target before sparse routing is enabled. Ablations in the paper show why both the training signal and initialization matter: LM loss alone preserves short-context ability but performs poorly on long retrieval, while KL-only training improves retrieval at the cost of short-context ability.

**Complexity and memory.** With `B_k` tokens per block and `k` selected blocks, the paper’s FLOP comparison is:

```text
F_GQA(N)  = 2 H_q d_h N^2
F_MSA(N)  = H_kv d_idx N^2                         (Index Branch)
            + 4 H_q d_h N k B_k                    (Main Branch)
```

Thus the Main Branch is linear in `N` for a fixed selected budget, but the Index Branch remains quadratic unless it is itself compressed or hierarchically pruned. The reviewed configuration uses `B_k=128` and `k=16`, a 2,048-token selected budget. Selecting a budget does not eliminate the full cache needed by indexing or future routing changes. The GPU path uses exp-free Top-k and KV-outer sparse attention to improve tensor-core utilization under block-granular access.

**Implementation.** The pinned `MiniMax-AI/MSA` main commit documents MSA kernels for NVIDIA SM100. Its root MIT license does not erase separate notices for bundled CUTLASS, FlashInfer, and TensorRT-LLM-derived code; the actual `NOTICE` and third-party license summaries were inspected. No upstream code is included in this archive topic.

### MSA2 — MiniMax Sparse Attention 2 [S6]

**Main Branch.** MSA2 replaces per-group GQA with shared-KV MQA: 128 query heads read one cached vector per token that serves as both key and value. Wider heads and this sharing increase arithmetic intensity and permit 16-token selection blocks. The reviewed configuration uses `k=128`, preserving a 2,048-token budget with eight-times finer block granularity than MSA’s 128-token blocks. A rotary-free value design is used for low-precision stability.

**Index Branch and scheduling.** A multi-head indexer with a shared index-key head scores blocks by the maximum over index heads and intra-block logits, avoiding exponentials at inference. Learned Softmax Pool merges each group of four index keys into one representative, reducing index-key storage and indexer GEMM work by a reported factor of four. A two-layer lookahead feeds the indexer from an earlier residual state, creating time to score blocks and prefetch selected KV before the target layer. This can support host- or SSD-resident KV caches with only active blocks fetched.

**Tradeoffs and counterevidence.** Softmax Pool does **not** reduce the number of original blocks presented to Top-k: if blocks contain 16 tokens, a 1M-token context still has 65,536 block candidates. Lookahead changes scheduling, not asymptotic indexing work. Shared-KV MQA reduces main-state footprint, while index-key compression reduces a different cache. The paper reports that direct layer- and query-level index reuse substantially degraded quality and was not adopted. It also finds that uniform pooling can dilute peaked attention and that four-token compression can produce periodic single-token retrieval errors; leaving selected critical layers uncompressed mitigates the latter in their calibration experiment.

**Implementation status.** The MSA main repository documents MSA2 and points to a community-maintained `nv_dev` branch. At the exact pins reviewed, however, that branch’s README contains no MSA2 reference and the expected MSA2 paper path returns 404. The M4 repository says weights will be released later and has no root `LICENSE` or `LICENSE.md`. MSA2 implementation and weights are therefore recorded as unresolved, not inferred from the paper’s deployment claims.

### HySparse and HySparse2 [S7, S8]

**HySparse mechanism.** HySparse interleaves one full-attention layer with several sparse layers. The full layer emits block-wise maximum attention scores, and Top-k blocks are reused by following sparse layers. Those layers reuse the full layer’s KV cache and selection indices, avoiding a separate proxy indexer and adding no per-layer global KV cache. A separate sliding-window branch with its own small cache handles local context, and sigmoid gates fuse the two branch outputs. GQA group-wise max aggregation makes selection shared within a group.

**HySparse cost and evidence.** Full-attention layers remain quadratic, but their fraction determines how much global computation remains. Sparse layers avoid both a new indexer and global KV replication. The authors report that a 49-layer 80B MoE model with five full layers achieves nearly ten-times KV-cache reduction while remaining competitive. Their ablations also show that removing the local SWA branch hurts accuracy and that sharing one cache for both global and local branches can be too restrictive.

**HySparse2 mechanism.** HySparse2 adds two levels of sharing. At the outer level, a YOCO-style self-decoder and cross-decoder are connected by **full-attention-only KV Bridging**: layer-specific projections turn self-decoder hidden states into distinct cross-decoder full-layer K/V caches, while queries come from the cross-decoder’s own states. At the inner level, sparse layers retain HySparse-style reuse of a block’s full-attention KV and indices.

HySparse2 changes the inner design in two important ways. It selects individual tokens rather than 64-token blocks, and it forces a recent window into that selection instead of maintaining a separate cross-decoder SWA branch. This removes a cascading local-KV dependency and permits prefill to exit after the self-decoder and KV Bridging projections. Full attention remains present as the oracle and initial cache source; it has not been eliminated.

**HySparse2 evidence.** The 80B-A3B comparison reports lower prefill FLOPs and KV storage than HySparse and Hybrid SWA, with the strongest gains on long-context and agentic retrieval. General-capability results are mixed rather than uniformly better. Token-level selection improves retrieval and graph reasoning under the same budget; removing the local branch generally hurts. Forced local selection is competitive but not uniformly superior, and KV Bridging shows task-specific regressions in the larger ablation. These qualifications matter when comparing the reported efficiency gains.

No official implementation link was present in either reviewed paper’s HTML, so no repository or code license is claimed for HySparse or HySparse2. The existing `yoco/` topic provides a brief related cache-sharing summary; this topic retains the broader sparse-family mechanism and evaluation detail.

### HISA — Hierarchical Indexed Sparse Attention [S9]

HISA replaces DSA’s flat indexer without additional training. It mean-pools indexing keys within contiguous blocks, scores block representatives with the original indexer heads, and keeps Top-m blocks. The first and last eligible blocks are always included to preserve sink and local context. The original token-level indexer then reranks only tokens in the candidate union and returns the final Top-k token set to the unchanged Sparse MLA operator. Feasibility requires `mB >= k`.

Assuming pooled representatives are maintained incrementally, the paper gives per-query indexing cost `O(L/B + mB)` and per-layer cost `O(L^2/B + LmB)`, compared with `O(L^2)` for flat DSA. Larger blocks reduce coarse-filter cost but make proxies coarser; smaller candidate sets reduce refinement cost but increase the risk of missing relevant tokens.

The v5 paper includes phase-sensitivity experiments and failure cases such as entity-relation blurring and needle dilution. Some paired-bootstrap intervals include zero, and the paper explicitly limits its refactored-code check to eight prompts rather than claiming bitwise equivalence of full runs. A pinned TileLang `examples/dsa_hisa` implementation and its license were verified; the paper’s archived-results repository is separately pinned in [PROVENANCE.md](PROVENANCE.md#github-repositories).

### MInference 1.0 [S12]

MInference accelerates **prefill**, not the whole inference lifecycle. It first identifies an A-shape, Vertical-Slash, or Block-Sparse pattern for each attention head offline. It then builds input-dependent sparse indices online and executes optimized sparse kernels. Vertical-Slash estimation uses recent queries; Block-Sparse estimation mean-pools queries and keys. Offline pattern search accounts for actual kernel FLOPs and attention-output recall rather than only conceptual sparsity.

The method changes the computation pattern but does not itself compress the KV cache. Its own limitations section notes that index construction becomes a larger fraction of latency at shorter contexts and that higher sparsity can noticeably reduce quality. The pinned Microsoft repository has an MIT license and documents later SGLang/vLLM integrations; those integrations are not treated as independently tested here.

## Side-by-side comparison

| Family | Selection or mask unit | Main cache/compression/reuse mechanism | Cost caveat |
| --- | --- | --- | --- |
| NSA | Overlapping compressed blocks, Top-n blocks, recent window | Three gated remapped branches; group-shared selected blocks | Construction still inspects history; no single end-to-end big-O claimed |
| DSA | Individual tokens | Top-k token support over original KV | Main path `O(Lk)`, flat indexer `O(L^2)` |
| CSA | Top-k compressed entries plus local window | Overlapping sequence compression and shared-KV MQA | Compression and positional information remain; phase sensitivity reported |
| CSA2 | Compressed entries with Full/Reindex/Reuse modes | Cross-layer main-KV/indexer-K sharing and optional Top-k reuse | First Full scan remains; candidate-pool quality is critical |
| MSA | Top-k blocks independently per GQA group | Exact attention over selected original blocks | Indexer remains quadratic; selected budget does not shrink cache by itself |
| MSA2 | Unified Top-k 16-token blocks across query heads | Shared-KV MQA, 4x index-key pooling, two-layer lookahead | Pooling does not reduce Top-k candidate count; offload needs scheduling |
| HySparse | Oracle Top-k blocks from preceding full layer | Sparse-layer reuse of full-layer KV and indices plus local SWA | Retained full layers remain quadratic; local cache is separate |
| HySparse2 | Oracle Top-k tokens plus forced recent window | Outer full-layer KV Bridging and inner KV reuse | Early-exit prefill depends on retaining useful full-attention layers |
| HISA | Top-m pooled blocks, then Top-k tokens | Candidate union and incremental pooled keys | Approximation can miss tokens; incremental state has memory cost |
| MInference | Per-head A-shape, Vertical-Slash, or Block-Sparse pattern | Dynamic prefill indices and sparse kernels | Prefill only; no KV compression; short-context overhead |

## Evaluation and counterevidence

All numerical results below are **reported by the cited authors**, not measurements from this archive topic. Configurations and denominators differ, so the rows should not be collapsed into a leaderboard.

| Reported result | Source and qualification |
| --- | --- |
| MSA reports a 28.4x reduction in per-token attention compute at 1M context on a 109B model, and 14.2x prefill and 7.6x decoding wall-clock speedups on H800 with its kernel | [S5]; compute reduction and wall-clock speedup are different metrics and setups. |
| MSA2 reports a 4x reduction in per-token, per-layer KV cache relative to MiniMax-M3 and 4.48x/8.00x sparse-attention TFLOP/s in FP8 prefill/decode relative to MSA | [S6]; kernel-throughput comparisons are not end-to-end serving speedups. |
| In the 80B-A3B FP8 comparison, HySparse2 reports 2.69 GB KV at 1M versus 6.72 GB for HySparse and 12.09 GB for Hybrid SWA, with 2.92x and 5.02x lower prefill FLOPs respectively | [S8]; specific model, precision, and layer configuration. |
| HySparse reports nearly 10x KV-cache reduction for a 49-layer 80B MoE model with only five full-attention layers | [S7]; the ratio follows from the hybrid layout and is not universal. |
| HISA reports 1.65x throughput and 1.70x TTFT improvement over the official DSA implementation | [S9]; HISA-specific operators had different tuning from the hand-tuned baseline, so this is not a controlled same-kernel comparison. |
| Periodic Weak Spots reports best-to-worst phase gaps up to 40.2 percentage points for base DeepSeek-V4-family models at 128K in single-token NIAH; the post-trained V4.1-Flash gap shown is 6.1 points | [S10]; phase-specific retrieval evidence, not a uniform benchmark penalty. |
| MInference reports up to 10x prefill speedup on a single A100 while maintaining accuracy in its evaluations | [S12]; the paper separately warns about short-context index overhead and quality loss at higher sparsity. |

Additional counterevidence is structural rather than numerical:

- **Training signal matters.** MSA’s ablations and MSA2’s detached KL objective show that Top-k routing is not trainable by simply ignoring the discrete selection [S5, S6].
- **Reuse can be harmful.** MSA2 rejects direct layer/query index reuse after quality degradation; HySparse2 retains full-attention oracle layers rather than assuming they are unnecessary [S6, S8].
- **Pooling can hide evidence.** HISA documents dilution and phase-sensitive failures, while MSA2 reports periodic errors from fixed-window compression [S6, S9].
- **Average accuracy can conceal positional failure.** Periodic Weak Spots uses controlled pretraining and causal interventions to show stride-periodic retrieval variation [S10].
- **Theory is scoped, not a verdict on every sparse model.** *Average-Case Lower Bounds For Sparse-Attention LLMs* proves an average-case separation for a formal pairwise Top-k model on Andreev’s function. It also gives sparse upper-bound constructions. It does not prove that all sparse, hybrid, or cross-layer-reusing systems are worse than full attention, and its discussion about open-weight capability gaps is not treated here as causal empirical evidence [S11].

## Open questions

1. **Joint recall and cost:** how do candidate recall, attention-mass recall, and actual latency vary together as block size, candidate pool, and Top-k budget change?
2. **Compression phases:** how should evaluation shift inputs by one or more tokens while preserving the queried information, especially for CSA, CSA2, and other fixed-window compressors?
3. **Trainability:** which surrogate objectives provide reliable gradients through non-differentiable Top-k selection without destabilizing the backbone?
4. **State accounting:** what are the total main-KV, index-key, local-KV, candidate-pool, and reused-cache costs at prefill and decode?
5. **Hybrid and reused attention:** how many full-attention or Full-mode layers are needed for multi-hop retrieval, and how should cross-layer index reuse change effective depth in theory [S11]?
6. **Hardware realization:** when do arithmetic intensity, special-function throughput, communication, and memory-tier latency outweigh theoretical FLOP savings?
7. **Realistic theoretical models:** can lower bounds incorporate non-negative softmax value mixing, bounded hidden states, and low-depth MLPs without hitting the circuit-complexity barrier noted in [S11]?
8. **Reproducibility:** can implementations publish complete pinned code, configurations, and licenses, rather than only papers or partial reference kernels?

## Primary source register

### [S1] Native Sparse Attention

*Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*, arXiv:2502.11089 **v2** (27 February 2025). [Versioned abstract](https://arxiv.org/abs/2502.11089v2) · [Versioned HTML](https://arxiv.org/html/2502.11089v2). Paper license: arXiv non-exclusive distribution.

### [S2] DSA

*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*, arXiv:2512.02556 **v1** (2 December 2025). [Versioned abstract](https://arxiv.org/abs/2512.02556v1) · [Versioned HTML](https://arxiv.org/html/2512.02556v1). Paper license: arXiv non-exclusive distribution.

### [S3] CSA and HCA

*DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*, arXiv:2606.19348 **v1** (26 April 2026). [Versioned abstract](https://arxiv.org/abs/2606.19348v1) · [Versioned HTML](https://arxiv.org/html/2606.19348v1). Paper license: arXiv non-exclusive distribution.

### [S4] CSA2

*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*, arXiv:2609.19969 **v1** (17 September 2026). [Versioned abstract](https://arxiv.org/abs/2609.19969v1) · [Versioned HTML](https://arxiv.org/html/2609.19969v1). Paper license: arXiv non-exclusive distribution.

### [S5] MSA

*MiniMax Sparse Attention*, arXiv:2606.13392 **v2** (12 June 2026). [Versioned abstract](https://arxiv.org/abs/2606.13392v2) · [Versioned HTML](https://arxiv.org/html/2606.13392v2). Paper license: arXiv non-exclusive distribution.

### [S6] MSA2

*MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale*, arXiv:2612.07395 **v1** (4 December 2026). [Versioned abstract](https://arxiv.org/abs/2612.07395v1) · [Versioned HTML](https://arxiv.org/html/2612.07395v1). Paper license: arXiv non-exclusive distribution.

### [S7] HySparse

*HySparse: A Hybrid Sparse Attention Architecture with Oracle Token Selection and KV Cache Sharing*, arXiv:2602.03560 **v1** (3 February 2026). [Versioned abstract](https://arxiv.org/abs/2602.03560v1) · [Versioned HTML](https://arxiv.org/html/2602.03560v1). Paper license: arXiv non-exclusive distribution.

### [S8] HySparse2

*HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing*, arXiv:2609.26368 **v1** (22 September 2026). [Versioned abstract](https://arxiv.org/abs/2609.26368v1) · [Versioned HTML](https://arxiv.org/html/2609.26368v1). Paper license: arXiv non-exclusive distribution.

### [S9] HISA

*HISA: Efficient Hierarchical Indexing for Fine-Grained Sparse Attention*, arXiv:2603.28458 **v5** (3 November 2026; COLM 2026). [Versioned abstract](https://arxiv.org/abs/2603.28458v5) · [Versioned HTML](https://arxiv.org/html/2603.28458v5). Paper license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### [S10] Compression-phase counterevidence

*Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression*, arXiv:2609.36322 **v1** (28 September 2026). [Versioned abstract](https://arxiv.org/abs/2609.36322v1) · [Versioned PDF](https://arxiv.org/pdf/2609.36322v1). Paper license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Versioned HTML was unavailable at verification, so the PDF was inspected.

### [S11] Formal counterargument and scope limits

*Average-Case Lower Bounds For Sparse-Attention LLMs (Or: Why Open-Source LLMs Are Falling Behind?)*, arXiv:2611.39147 **v1** (28 November 2026). [Versioned abstract](https://arxiv.org/abs/2611.39147v1) · [Versioned HTML](https://arxiv.org/html/2611.39147v1). Paper license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### [S12] MInference 1.0

*MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention*, arXiv:2407.02490 **v2** (30 October 2024; NeurIPS 2024 Spotlight). [Versioned abstract](https://arxiv.org/abs/2407.02490v2) · [Versioned HTML](https://arxiv.org/html/2407.02490v2). Paper license: arXiv non-exclusive distribution.

## Runnable original example

The included [standard-library example and tests](sparse_attention_stdlib.py) use only Python’s standard library. Run from this directory:

```bash
python -B sparse_attention_stdlib.py -v
```

The eight tests cover causal and local/sink masks (including the all-sinks causal edge case), deterministic Top-k ties, a hierarchical routing miss caused by score dilution, overlapping compression windows, the distinction between sparse main work and a flat quadratic indexer, and invalid arguments. The example is original teaching code, not an upstream implementation or a performance benchmark.

## Rights and verification

See [PROVENANCE.md](PROVENANCE.md) for exact repository and model-asset pins, paper/code/asset license distinctions, searches, rejected leads, verification limits, and test results. No upstream source code, substantial text, figures, datasets, weights, checkpoints, or model artifacts are included here.
