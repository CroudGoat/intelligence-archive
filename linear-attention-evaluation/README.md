# Linear-attention variants: evaluation, scaling, and serving

*Original research synthesis for the Intelligence Archive, prepared 2026-12-21. This is a literature map and an original cost-accounting example, not a replication study. Exact source versions, repository pins, license checks, searches, and verification limits are in [PROVENANCE.md](PROVENANCE.md).*

## Executive summary

Linear attention is a family of token-mixing mechanisms, not a single architecture or a guarantee of lower end-to-end cost. In an idealized fixed-state recurrent form, the state size is independent of context length and the per-token update is independent of the prefix length. That statement does **not** include parameter scaling, optimizer state, activation storage, backward passes, kernel launches, memory traffic, communication, or the cost of reading and writing a potentially large recurrent state.

Gated linear attention (GLA), matrix-memory mLSTM, delta-rule models, RWKV, and RetNet share useful efficiency ideas but differ in state updates, gating, normalization, and parallel formulations. Mamba is a selective state-space model rather than pure linear attention; BASED is a hybrid of linear and sliding-window attention. Treating all of these as interchangeable would hide the mechanisms that determine quality and cost.

The literature contains both encouraging authors' reports and important counterevidence. Some papers report competitive language modeling, length generalization, or kernel speedups; others identify recall limitations of fixed-size states, underperformance relative to softmax attention, and memory-movement costs that can erase theoretical scaling advantages. No training run, checkpoint evaluation, or serving benchmark was performed for this contribution.

## Primary-source map

The literature core is twelve primary papers. Repository links in the provenance register are implementation references, not additional evidence of benchmark results.

| ID | Primary paper | Role in this map |
|---|---|---|
| S1 | Katharopoulos et al., [*Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*](https://arxiv.org/abs/2006.16236v3) | Kernel-feature factorization and the original recurrent/linear-complexity argument. |
| S2 | [*Linear Transformers Are Secretly Fast Weight Programmers*](https://arxiv.org/abs/2102.11174v3) | Fast-weight interpretation, memory-capacity concerns, and delta-rule motivation. |
| S3 | [*Gated Linear Attention Transformers with Hardware-Efficient Training*](https://arxiv.org/abs/2312.06635v6) | GLA, data-dependent gates, hardware-aware training, and length-generalization claims. |
| S4 | Beck et al., [*xLSTM: Extended Long Short-Term Memory*](https://arxiv.org/abs/2405.04517v2) | Scalar sLSTM versus matrix-memory mLSTM, covariance updates, and stabilization. |
| S5 | [*RWKV: Reinventing RNNs for the Transformer Era*](https://arxiv.org/abs/2305.13048v2) | Transformer-like parallel training and recurrent inference as relevant boundary cases. |
| S6 | [*Retentive Network: A Successor to Transformer for Large Language Models*](https://arxiv.org/abs/2307.08621v4) | Parallel, recurrent, and chunkwise-recurrent forms of retention. |
| S7 | Gu and Dao, [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752v2) | Selective state-space contrast and a strong efficiency baseline, not a pure linear-attention variant. |
| S8 | Arora et al., [*Simple linear attention language models balance the recall-throughput tradeoff*](https://arxiv.org/abs/2402.18668v2) | Fixed-state recall tradeoffs and the BASED linear/sliding-window hybrid. |
| S9 | [*Parallelizing Linear Transformers with the Delta Rule over Sequence Length*](https://arxiv.org/abs/2406.06484v6) | DeltaNet, sequence-parallel delta-rule training, and hybrid models. |
| S10 | [*Linear Attention Sequence Parallelism*](https://arxiv.org/abs/2404.02882v3) | Distributed sequence parallelism, communication, and very-long-sequence training. |
| S11 | Beck et al., [*Tiled Flash Linear Attention: More Efficient Linear RNN and xLSTM Kernels*](https://arxiv.org/abs/2503.14376v3) | Tile/chunk kernel design, arithmetic intensity, and mLSTM kernel comparisons. |
| S12 | Lu et al., [*ReGLA: Refining Gated Linear Attention*](https://arxiv.org/abs/2502.01578v3) | Feature maps, normalization, gating saturation, and training stability. |

> **Rights caveat — TFLA / S11:** The cited paper displays **CC BY-SA 4.0**. The maintainer elected on 2026-12-21 to retain the original paraphrased TFLA discussion with attribution. The archive's MITNC-1.0 license does not relicense the paper; downstream adaptation or sharing may carry share-alike obligations and requires separate rights review. No paper text, figures, code, checkpoints, or model artifacts are vendored.

## 1. What “linear” does—and does not—mean

### A canonical recurrent schematic

For one head, let `N` be sequence length, `d_k` the key/feature dimension, and `d_v` the value dimension. An unnormalized, ungated additive linear-attention schematic can be written as

```text
S_t = S_(t-1) + phi(k_t) v_t^T
 o_t = phi(q_t)^T S_t
```

Here `S_t` is a `d_k × d_v` matrix and `phi` is a feature map. This is an original schematic for accounting, not a claim that every variant uses this exact update. It uses the transpose/row-state convention; transposing it gives the equivalent value-by-key column-state form used in the foundations topic. GLA adds data-dependent gating; mLSTM uses a matrix memory and covariance update; RetNet adds retention/decay and normalization; delta-rule models correct an existing mapping rather than only adding an outer product. Normalized variants also need a separate normalizer state or equivalent denominator.

The important asymptotic statement is conditional: with fixed `d_k`, `d_v`, and heads, the recurrent state and one token's idealized update do not grow with `N`. The total work over a sequence still grows with `N`, and the state itself may be much larger than one key/value pair.

### Cost accounting without conflating units

| Quantity | Standard softmax attention | Canonical fixed-state linear form | Qualification |
|---|---|---|---|
| Training sequence work | Quadratic in `N` for pairwise scores and value aggregation, before projections and other layers. | Linear in `N` for the idealized token mixer at fixed state dimensions. | Parallel/chunkwise training can change memory and communication; backward passes are additional. |
| Training memory | A naive implementation may materialize an `N × N` score matrix. FlashAttention reduces materialization/memory traffic but does not remove quadratic compute. | One recurrent state is independent of `N`; chunked training may materialize multiple intermediate states. | Activations, gradients, optimizer state, and workspace are separate. |
| One autoregressive decode step | Attends to the cached prefix; prefix attending work grows with the prefix. | Updates a fixed-size state; idealized update work is independent of prefix length. | Reading/writing the state and kernel efficiency can dominate latency. |
| Serving memory | Key/value cache grows with the prefix. | Recurrent state is fixed with respect to prefix length. | State size depends on heads and dimensions; it is not zero or necessarily smaller than a KV cache. |
| Quality | Exact softmax pairwise interactions, subject to the model and training recipe. | Depends on feature maps, gates, normalization, decay, and update rule. | Linear complexity is not an expressivity guarantee. |

These are asymptotic/structural statements, not measured FLOPs or latency. The original [accounting example](examples/accounting_demo.py) makes the distinction explicit with separate counts for causal score positions, KV-cache scalars, recurrent-state scalars, and update products. Its counts use different units and must not be divided to infer a speedup.

### Three axes that must not be collapsed

1. **Parameter scaling:** more layers, heads, dimensions, or state matrices increases parameters, gradients, and optimizer memory even when context length is fixed.
2. **Context scaling:** longer sequences increase pairwise-attention work or recurrent update work; they also change cache/state traffic and numerical dynamics.
3. **Batch/device scaling:** batch size, data parallelism, sequence parallelism, and device count change utilization and communication independently of either asymptotic axis.

A claim about one axis is not evidence about the others.

## 2. Variant map and mechanisms

### GLA and hardware-efficient linear attention

S3 introduces GLA as a more expressive linear-attention variant with data-dependent gates and a matrix-valued recurrent state. Its hardware-aware algorithm explicitly trades memory movement against parallelizability. The paper also reports that its standalone linear-attention layer can outperform FlashAttention-2 in its setup, while the full GLA model is competitive with several baselines on moderate-scale language modeling. Those are authors' reports, not a general guarantee for every sequence length, backend, or model.

S12 further examines feature maps, normalization, gating, and gate saturation in GLA. It provides a direct reminder that gating alone does not settle training stability or expressivity: normalization and the feature/update rule remain design choices. S12 reports improvements in both training from scratch and post-linearization with continual pretraining, but the abstract does not supply a universal scaling law.

### mLSTM and xLSTM

S4 distinguishes sLSTM's scalar memory from mLSTM's matrix memory and covariance update. The mLSTM formulation is described as fully parallelizable, while exponential gating is paired with normalization and stabilization techniques. This is a specific recurrent memory design, not merely the additive feature-map attention in S1.

S11 applies later tiled kernel work to mLSTM. It explains that earlier limited-chunk FLA implementations can materialize many intermediate states and incur substantial I/O cost, then introduces TFLA to enlarge chunks and improve arithmetic intensity. Any mLSTM evaluation therefore needs to separate the mathematical update from the kernel that implements it.

### RWKV and RetNet

S5 presents RWKV as a way to combine transformer-like parallel training with RNN-like inference. Its authors report scaling to 14 billion parameters and performance on par with similarly sized Transformers in their experiments. The abstract's constant-complexity inference statement should be read together with the actual state layout, kernel, batching, and serving implementation; it is not a measurement made here.

S6 derives a connection between recurrence and attention for RetNet and gives parallel, recurrent, and chunkwise-recurrent computation paradigms. The recurrent form supports low-cost `O(1)` inference in the paper's formulation, while the chunkwise form addresses long sequences with linear complexity. RetNet is relevant to the family but is not identical to GLA, mLSTM, or RWKV; decay, normalization, and state organization matter.

### Fast-weight and delta-rule variants

S2 formalizes a relationship between linearized self-attention and fast-weight controllers. It identifies a memory-capacity limitation in purely additive variants and motivates delta-rule-like corrections and dynamically changing learning rates. This supplies a mechanism for why replacing an additive update can improve associative recall, rather than merely changing a kernel.

S9 introduces a hardware-efficient sequence-parallel training algorithm for DeltaNet using products of rank-one transition matrices described as Householder-like in the paper. The authors report a 1.3B-parameter model trained for 100B tokens and report comparisons with Mamba, GLA, and Transformer baselines. Those results are setup-specific; the paper's hybrid models also show why a pure linear-attention result cannot automatically be transferred to an attention hybrid.

### Mamba and BASED: useful boundaries

S7 is a selective state-space model, not pure linear attention. Its motivation includes content-based reasoning, and its input-dependent parameters require a different parallel algorithm. It is nevertheless an important baseline because many linear-attention papers compare against it. The abstract's throughput and model-size comparisons are authors' reports and should not be transferred to all recurrent or linear models.

S8 studies the recall/memory tradeoff of fixed-size states and proposes BASED, which combines linear and sliding-window attention. BASED is a hybrid: its recall and throughput results cannot be attributed to linear attention alone. The paper also explicitly notes that linear-attention implementations can be less efficient than optimized standard-attention implementations.

## 3. Long-context behavior and evaluation

Long-context evaluation needs at least three separate questions:

| Question | What can be misleading | Required measurement |
|---|---|---|
| Does perplexity remain acceptable beyond training length? | A single perplexity number can hide retrieval failures or a narrow length range. | Perplexity at training length and several held-out longer lengths, with the same tokenization and data distribution. |
| Can the model retrieve specific earlier information? | General language modeling quality does not establish associative recall or multi-hop composition. | Needle/associative recall, in-context learning, multi-hop queries, and adversarially placed distractors. |
| Does the model use context efficiently in serving? | Constant recurrent-state size does not imply low latency or high throughput. | Prefill time, per-token decode latency, throughput, concurrency, state/cache memory, and quality at the same context. |

A useful evaluation also reports the state dimension, number of heads, context length, batch size, dtype, kernel/version, and whether any sliding-window or global-attention layers are present. For hybrids, report the pure token mixer and the complete model separately. For length extrapolation, distinguish interpolation within a trained range from extrapolation far beyond it.

## 4. Training stability and scalability

### Stability is an empirical property

The sources motivate several mechanisms—exponential gating and normalization in S4, feature-map/normalization/gating analysis in S12, and delta-rule corrections in S2/S9—but none makes stability universal. A training evaluation should record:

- state-norm and normalizer diagnostics, including NaN/Inf checks;
- loss spikes, gradient norms, and recovery after spikes;
- learning-rate and batch-size sensitivity, with multiple seeds;
- mixed-precision and lower-precision behavior where relevant;
- train/inference consistency of gates, normalization, state updates, and any detached states; and
- stability as model width/depth, context length, and training tokens increase, not only at one small configuration.

These are recommended measurements, not claims that any source has established a universal remedy.

### Parallel training is not free

A token-by-token recurrence can be difficult to parallelize. Chunkwise and sequence-parallel formulations restore matmul-rich computation, but they can materialize intermediate states, increase memory traffic, and add communication. S9's delta-rule parallelization and S10's sequence parallelism are therefore as important as the recurrent equation itself. S11's tile design addresses arithmetic intensity and large chunks rather than assuming that a small chunk is always best.

When comparing scaling, report training tokens, sequence length, batch size, parameter count, devices, and whether the comparison is iso-parameter, iso-FLOP, iso-data, or merely iso-architecture. The abstracts used here do not by themselves establish a common iso-FLOP protocol across papers.

## 5. Hardware, kernels, and distributed training

The practical cost of a linear token mixer is often determined by memory movement and kernel design rather than by the asymptotic operation count alone.

- **Chunk size and state materialization:** S3 describes a tradeoff between memory movement and parallelizability. S11 argues that limited chunks can require many intermediate states and low arithmetic intensity. Evaluate both, rather than selecting a chunk size from asymptotic complexity alone.
- **Kernel fusion and arithmetic intensity:** S11 reports kernel-level improvements for mLSTM. A kernel primitive's speed does not automatically imply end-to-end training or serving speed because projections, MLPs, normalization, and other layers remain.
- **Sequence parallelism:** S10 uses ring-style communication and the right-product-first property of linear attention, with kernel fusion and intermediate-state caching. Its reported reach to very long sequences is a distributed-training result, not evidence of inference speed or quality.
- **Batch/data-parallel compatibility:** S10 specifically considers compatibility with batch-level data parallelism. Communication overlap, state exchange, and device count belong in any scalability report.
- **Backend portability:** CUDA/Triton and other backends should be evaluated independently where available. No upstream kernel or backend was executed for this archive contribution, so no portability or performance claim is made here.

A sound hardware report includes hardware model, GPU/CPU/accelerator count, dtype, kernel and library versions, chunk size, batch size, sequence length, memory allocation, and whether timing includes compilation or warmup.

## 6. Serving considerations

Serving splits the problem into prefill and autoregressive decode, and into compute versus memory movement.

- **Prefill:** standard attention can require quadratic pairwise work over the prompt; recurrent/chunkwise forms can use linear or chunk-parallel work, but their kernels and state initialization determine actual time to first token.
- **Decode:** standard attention reads a growing KV cache. A fixed-state model updates a fixed-size state, but that state may require substantial reads and writes at every step. Memory-bandwidth-bound decoding can therefore violate naive expectations from operation counts.
- **Batching and concurrency:** report tokens per second, requests per second, maximum concurrent requests, and memory per request at a fixed quality target. A single-request latency result is not a serving-throughput result.
- **Approximations:** speculative decoding, state-update batching, quantization, and hybrid attention require separate correctness and quality evaluation. Do not assume that a serving optimization preserves the training recurrence exactly.
- **Metrics:** report time to first token, inter-token latency, throughput, concurrency, peak memory, and task quality. Include context length and generated length in every comparison.

The numerical serving-like claims in S3, S7, and S8 are authors' reports under their own setups. This contribution did not run a serving stack or validate those claims.

## 7. Authors-reported benchmark and scaling comparisons

All entries below are paraphrases of the pinned papers' abstracts. They are **authors' reported results**, not independent replications for this archive. The abstract-level claims do not by themselves establish a matched iso-FLOP, iso-data, or end-to-end serving comparison.

| Source | Reported result | Essential qualification |
|---|---|---|
| S1 | Similar performance to vanilla Transformers and up to **4000× faster** autoregressive prediction on very long sequences. | A specific linear-transformer/autoregressive setup; not a universal full-model training or serving speedup. |
| S3 | Standalone FlashLinearAttention faster than FlashAttention-2 as a standalone layer, even at **1K** sequence length in the paper's example. | Kernel/layer comparison, not a complete language-model benchmark. |
| S3 | GLA competitive with LLaMA-architecture Transformers, RetNet, and Mamba at moderate scale; training at **2K** generalized to sequences **longer than 20K** without significant perplexity degradation; higher training throughput than a similarly sized Mamba model. | Multiple authors' setups; no common protocol or independent replication is supplied by the abstract. |
| S5 | RWKV scaled to **14B parameters** and performed on par with similarly sized Transformers. | Authors' scale and quality report; not a guarantee at other sizes or contexts. |
| S7 | Mamba reported **5× higher inference throughput** than Transformers; Mamba-3B outperformed same-size Transformers and matched Transformers twice its size. | Mamba is a selective SSM, not pure linear attention; setup and baseline details matter. |
| S8 | Models up to **1.3B parameters**; BASED matched strong sub-quadratic models in perplexity and outperformed them by **6.22 accuracy points** on real-world recall tasks; **24× higher generation throughput** than FlashAttention-2 when generating **1024 tokens** with 1.3B models. | BASED is a linear/sliding-window hybrid; the throughput claim is generation-specific and authors-reported. |
| S9 | A **1.3B** DeltaNet model trained for **100B tokens** outperformed Mamba and GLA in perplexity and zero-shot downstream performance; two attention hybrids outperformed strong Transformer baselines. | Authors' training recipe and baselines; no independent replication or general scaling law is implied. |
| S10 | Experiments from **2K to 4096K** sequence lengths; LASP reached **4096K on 128 GPUs**, reported as **8× longer** than existing sequence parallelism. | Distributed training reach, not a quality comparison or an inference benchmark. |
| S11 | TFLA-based mLSTM kernels outperformed highly optimized FlashAttention, linear-attention, and Mamba kernels in the authors' speed benchmarks. | Kernel primitives, not end-to-end models; the abstract gives no universal speedup factor. |

S4 reports favorable xLSTM performance and scaling relative to state-of-the-art Transformers and state-space models without a numerical abstract-level comparison. S6 reports favorable RetNet scaling, parallel training, and efficient inference without a numerical abstract-level comparison. S12 reports improved GLA variants in scratch training and continual post-linearization without a universal numerical claim. These qualitative reports should not be converted into invented effect sizes.

## 8. Critical counterevidence

The encouraging results do not settle the architecture question:

- S3 itself notes that linear attention generally underperforms ordinary softmax attention and that earlier implementations lacked I/O awareness. A gated variant and a new kernel do not erase that caveat.
- S8 reports that fixed-size recurrent-state alternatives can struggle with recall and frames a state-size/recall tradeoff. Its remedy is a hybrid, which cautions against attributing the result to fixed-state linear attention alone.
- S11 explains how limited chunks can cause intermediate-state materialization, low arithmetic intensity, high memory consumption, and I/O cost. Theoretical linear complexity can therefore coexist with unfavorable training behavior.
- S7 identifies content-based reasoning as a weakness in several subquadratic models and motivates selectivity. This is a reason to test retrieval and content-dependent behavior, not to declare every linear model inadequate.
- S10 demonstrates that distributed engineering can extend training to much longer sequences, but it does not establish long-context quality or serving superiority.

Accordingly, the evidence supports a conditional research program—match the recipe, measure recall and stability, and benchmark the complete system—not a blanket claim that linear attention either replaces Transformers or is inherently inferior.

## 9. Evaluation protocol and open questions

A reproducible comparison should include:

1. Matched parameter count, training tokens, data mixture, tokenizer, optimizer, precision, and evaluation suite, with explicit iso-parameter/iso-FLOP/iso-data labels where applicable.
2. Pure token-mixer and complete-model results, including any sliding-window or global-attention hybrid.
3. Perplexity at trained and held-out longer contexts, plus associative recall, multi-hop, in-context learning, and distraction tests.
4. Multiple seeds and learning-rate/batch-size sweeps; state norms, loss spikes, gradient norms, and train/inference consistency.
5. Training and inference throughput, prefill/decode latency, peak memory, concurrency, and memory-bandwidth-relevant kernel settings on the target hardware.
6. Exact source and code revisions, including whether a reported result corresponds to the pinned paper version and implementation commit.

Open questions include:

- Whether fixed-size states can match attention on recall and composition at substantially longer contexts, and what state dimension or hybrid window is optimal.
- Whether normalization, gating, and delta updates remain stable across scale, precision, and continual post-linearization.
- Whether linear-attention kernels remain faster than optimized attention after end-to-end layers, batching, communication, and memory traffic are included.
- How sequence parallelism and state-update batching behave at production context lengths and device counts.
- Whether scaling laws transfer across data quality, tokenization, model families, and evaluation tasks.
- Which repository assets have separate or custom terms before any code, model, or dataset is reused.

## Reproducing the original accounting example

Run the standard-library-only example with:

```bash
python examples/accounting_demo.py
```

It requires no installs or downloads and makes no empirical performance claim. See [PROVENANCE.md](PROVENANCE.md) for its test result and for the complete source/license register.
