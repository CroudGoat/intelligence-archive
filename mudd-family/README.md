# MUDD, MUDDFormer, and the Limette/Limite name check

This is an original research note for the Intelligence Archive. It separates the
Transformer residual-connection method called **MUDD** from other uses of the
same acronym, explains the MUDDFormer architecture, and checks the requested
“Limette 1 with MUDD” name against primary sources. It does not reproduce a
training run, load a checkpoint, or independently replicate a benchmark.

## Executive findings

- The primary MUDD paper is Da Xiao, Qingye Meng, Shengping Li, and Xingyuan
  Yuan, *MUDDFormer: Breaking Residual Bottlenecks in Transformers via Multiway
  Dynamic Dense Connections* ([arXiv:2502.12170v2](https://arxiv.org/abs/2502.12170v2)).
  MUDD expands to **MUltiway Dynamic Dense**. MUDDFormer is the architecture
  name formed from that method, not a separate acronym expansion.
- MUDD is not just a weighted skip connection. It computes connection weights
  from the current hidden state at each sequence position, and it can maintain
  separate query, key, value, and residual streams. The paper's dynamic depth
  aggregator deliberately has no softmax; it uses RMSNorm, a small MLP, GELU,
  and a learnable static prior.
- The requested name **“Limette 1”** could not be verified directly in the searched sources. The maintainer confirmed on 2026-12-21 that the intended reference is
  *Limite 1B - Violetto: Technical Report* ([arXiv:2611.21646v1](https://arxiv.org/abs/2611.21646v1)).
  Limite 1B uses a **simplified MUDD-style residual mixer**, not the full
  MUDDFormer design. This note reports that confirmed configuration explicitly
  and documents the spelling difference rather than claiming a separate
  “Limette 1” source.
- Reported results below are the authors' results for the stated models,
  datasets, and protocols. They are not a new leaderboard and are not
  independent replications. Numerical claims are qualified at the point of use.

## 1. Name and source disambiguation

| Name | Verified meaning | Primary evidence and scope |
|---|---|---|
| MUDD | **MUltiway Dynamic Dense** connections | [MUDDFormer v2](https://arxiv.org/abs/2502.12170v2), especially Sections 2.1–2.3. This is the Transformer residual-stream method used here. |
| MUDDFormer | The Transformer architecture using MUDD connections | Same paper; the full title is *MUDDFormer: Breaking Residual Bottlenecks in Transformers via Multiway Dynamic Dense Connections*. |
| Limette 1 | Requested name, resolved by the maintainer to Limite 1B - Violetto | The maintainer confirmed on 2026-12-21 that this is the intended reference; see `PROVENANCE.md` for the search record and spelling distinction. |
| Limite 1B - Violetto | Verified model name and the confirmed “Limette 1” reference | [Technical report v1](https://arxiv.org/abs/2611.21646v1). Its Section 2.4 specifies two sparse MUDD-style mixing sites at layers 24 and 47. |
| DCFormer / DCMHA | Dynamically Composable Multi-Head Attention | [DCFormer v2](https://arxiv.org/abs/2405.08553v2). DCMHA composes attention score/weight matrices; it is a related but distinct mechanism, not MUDD's multiway dense residual aggregation. |
| MUDD dataset | Muddy Racer re-IDentification Dataset | [*MUDD: A New Re-Identification Dataset with Efficient Annotation for Off-Road Racers in Extreme Conditions*](https://arxiv.org/abs/2311.08488v1). A computer-vision re-identification dataset, unrelated to MUDDFormer. |
| MUDD in communications | Iterative multiuser detection and decoding | [*Iterative Multiuser Detection and Decoding with Spatially Coupled Interleaving*](https://arxiv.org/abs/1308.3957v1). The abstract expands MUDD as multiuser detection and decoding; this is unrelated to the Transformer method. |

The name check is intentionally conservative. Searches did not find a separate
“Limette 1” source, but the maintainer confirmed that the intended reference is
*Limite 1B - Violetto*. The spelling difference is documented; no separate
configuration or evaluation is invented.

## 2. Residual, update, stream, and cache vocabulary

A conventional pre-norm residual block can be written as

```text
u_l = F_l(Norm(x_l))
x_(l+1) = x_l + u_l
```

Here `x_l` is the residual stream, `u_l` is the block update, and the additive
connection is the residual connection. These are related but different objects:
the stream is the state carried between layers; the update is what a sublayer
writes; the connection determines how earlier states and updates are combined.
MUDD changes the connection and, in its multiway form, the inputs read by a
block. It does not make every hidden state a separate token or a separate KV
cache entry.

Two axes must also be kept separate:

- **Sequence axis:** causal self-attention mixes positions within a layer and
  produces the usual key/value cache.
- **Depth axis:** MUDD's depth-wise aggregator mixes representations from
  earlier layers at the same sequence position. Its history is a layer cache or
  an equivalent recomputation strategy, not merely the token KV cache.

For a block, MUDD names four logical input streams: `Q` for queries, `K` for
keys, `V` for values, and `R` for the residual path. They are logical streams;
implementations may fuse projections for efficiency. A KV cache stores attention
keys and values. A layer-history cache stores earlier residual representations
needed by a depth aggregator. Conflating them leads to incorrect memory and
serving analysis.

## 3. MUDD mechanism

### 3.1 Static dense aggregation

The paper first defines a static depth aggregator. Using row-vector notation,
with earlier states `X_0, ..., X_i`, it can be summarized as

```text
Xbar_i = sum_{j=0}^i a_ij * X_j
```

The scalar `a_ij` is learned, but it is shared across sequence positions and
logical input streams. This is the static-dense/DenseFormer side of the design
space; it is not yet MUDD's dynamic, multiway mechanism.

### 3.2 Dynamic, position-dependent weights

MUDD makes the weight a function of the current state at each position `t`.
In a row-vector formulation consistent with the paper's equations (5)–(6),

```text
h_t = GELU(RMSNorm(X_i[t]) W1)
A_i[t, j] = a_ij + (h_t W2)_j,       j = 0, ..., i
Xbar_i[t] = sum_{j=0}^i A_i[t, j] * X_j[t]
```

`W1`, `W2`, and the static vector `a_i` are trained. The important properties
are:

- weights vary with the hidden state and sequence position;
- the same current state supplies the query side of the depth aggregation;
- earlier states supply the values being aggregated;
- there is a learnable static prior rather than a purely input-dependent weight;
- there is **no softmax** in the depth aggregator. The paper compares this to a
  simplified form of depth-wise self-attention, with GELU instead of softmax and
  no input-dependent keys or value projection in the aggregator itself.

The paper reports that adding input-dependent keys or softmax did not improve
its experiments and slowed training. That is an empirical statement about its
setup, not a proof that those choices can never help.

### 3.3 Multiway block organization

A standard block reuses one input for attention queries, keys, values, and the
residual addition. MUDDFormer instead forms four logical streams and applies a
separate depth aggregator to each:

```text
XA = MHA(LN(XQ), LN(XK), LN(XV)) + XR
B'(XQ, XK, XV, XR) = FFN(LN(XA)) + XA
```

All four streams begin at the embedding. After each block, the paper defines
new `Q`, `K`, `V`, and `R` aggregates from the history and uses the final `R`
stream as the model output. The four aggregators can be implemented together;
the logical separation is what matters for the mechanism.

The optional PrePostDANorm variant normalizes the history before aggregation,
then normalizes the aggregate and adds the current residual state:

```text
history_norm = {Norm(X_0), ..., Norm(X_i)}
Xbar_i = Norm(DA_i(history_norm)) + X_i
```

This is distinct from the ordinary attention and MLP residual additions. It is
used for the paper's DeepNarrow and vision variants; it should not be assumed
to be the default for every MUDDFormer checkpoint.

The paper also re-allocates feed-forward width with depth,

```text
D'_f(i) = ((0.5 * (L - i) + 1.5 * (i - 1)) / (L - 1)) * D_f
```

so width grows linearly from `0.5 * D_f` to `1.5 * D_f` while the authors say
the total parameter count is unchanged. This re-allocation is a separate design
choice, not part of the definition of dynamic dense connections.

### 3.4 Initialization and optimization

For the main scaling experiments, the paper initializes `W1` with
`N(0, 1/D)`, `W2` with zero, and the static vector to the identity-like prior
(one at the current-layer diagonal entry and zero elsewhere). The intended
starting point is therefore the ordinary Transformer rather than a random new
mixing rule. With PrePostDANorm it instead uses pre-DA scale 1, post-DA scale
`1e-3`, and a zero static prior because the current state is added after the
aggregate.

The scaling-experiment recipe uses AdamW with `beta1=0.9`, `beta2=0.95`, gradient
clipping 1.0, weight decay 0.1, 1% warmup, cosine decay to 10% of peak learning
rate, and no dropout. The large 2.8B experiment uses a different Transformer++
recipe, including peak learning rate `3.2e-4` cosine-decayed to `3.2e-6`; those
settings should not be conflated with the smaller scaling runs.

## 4. The confirmed Limite 1B - Violetto configuration

The primary source is Mario Prignano and colleagues, *Limite 1B - Violetto:
Technical Report* ([arXiv:2611.21646v1](https://arxiv.org/abs/2611.21646v1),
[HTML](https://arxiv.org/html/2611.21646v1)). Its exact name is **Limite**
(`L-i-m-i-t-e`), not **Limette** (`L-i-m-e-t-t-e`), and the model is `1B`, not
`1`. The maintainer confirmed on 2026-12-21 that this is the intended
“Limette 1” reference.

### 4.1 Backbone

The report and the pinned model configuration agree on the following central
architecture details:

| Field | Verified value |
|---|---|
| Layers / hidden size | 48 layers, `d=1280`; RMS pre-norm and tied token embeddings |
| Parameter count | 1.04B total and 0.80B non-embedding in the report's Table 2; the total includes a 38.8M value-embedding table and counts tied input/output embeddings once |
| Attention | 10 query heads and 2 KV heads, head dimension 128 |
| Local/global pattern | 36 local layers with window 1024; 12 global layers at `l = 3 mod 4` |
| Positional encoding | Partial RoPE on 64 of 128 dimensions, base 1024 locally; NoPE globally |
| Feed-forward | Bias-free SwiGLU, intermediate size 3328 |
| Context | 8192 tokens in pretraining; up to 131072 in post-training/serving configuration |
| Other components | Gated grouped-query attention, value embeddings every `l = 1 mod 3`, Exclusive Self-Attention, gated attention, and sigmoid logit soft-capping |

The model is deliberately specialized for mathematical reasoning. It is not a
general-purpose instruction-following checkpoint.

### 4.2 Sparse MUDD-style residual mixing

Section 2.4 of the report places the mixer at layers `l in {24, 47}`. For a
layer `l`, the tap set is

```text
T_l = {0, floor(l/2), l}
```

so the concrete tap lists are `{0, 12, 24}` and `{0, 23, 47}`. The initial
state is `x_t^(0) = RMSNorm(E_t)`, where `E_t` is the token embedding. A shared
first layer produces

```text
h_t = GELU(W1 * RMSNorm(x_t^(l))),       W1 in R^(32 x d)
```

and each mixing site and each of the two destinations `r in {attn, res}` has a
second-layer map and bias producing three weights:

```text
w_t^(l,r) = W2^(l,r) h_t + b^(l,r) in R^3
x~_t^(l,r) = sum_{j in T_l} w_t,j^(l,r) * x_t^(j)
```

The attention input is `RMSNorm(x~_t^(l,attn))`. The residual update is

```text
x_t <- lambda * x~_t^(l,res) + lambda' * y_t
```

where `y_t` is the attention output after the report's XSA/gating operations.
The MLP has its own scaled residual update. The second-layer matrices are
initialized to zero and the biases to `(0, 0, 1)`, making the mixer exactly the
identity at initialization because the current state is the final tap.

This is **not** full MUDDFormer:

- it has two mixing sites rather than a dense aggregator at every layer;
- it reads three taps rather than every earlier layer;
- it does not instantiate the full four-stream Q/K/V/R MUDDFormer block;
- it is an input-dependent form of DenseFormer-style sparse residual mixing.

The pinned configuration and modeling code confirm `mudd=true`, `mudd_at=[24, 47]`, three taps,
intermediate width 32, ordered left-to-right accumulation, and separate
attention/residual second-layer weights. The report says this sparse version
adds 2.3% to step time while retaining most of the gain from the full MUDD
formulation **in its own experiments**. That statement is not a universal
overhead bound.

## 5. Training and inference behavior

### 5.1 MUDDFormer training

The paper's main language-modeling experiments train from scratch on Pile,
including scaling runs from 405M to 1.4B and large Pythia/Transformer++ runs on
300B tokens. The large MUDDPythia models retain the Pythia architecture and
training hyperparameters except for MUDD; MUDDFormer-2.8B instead uses the
Transformer++ recipe. These are different baselines, not one uniformly matched
model family.

The pinned official repository has two useful snapshots with different roles:

- the paper-era snapshot at commit
  [`43400701dc77f9f666ea4223b7cfd3c64ad2f485`](https://github.com/Caiyun-AI/MUDDFormer/tree/43400701dc77f9f666ea4223b7cfd3c64ad2f485)
  describes JAX training and PyTorch inference;
- the current `main` snapshot at commit
  [`b6262d18ac575351bed24f992d838e4caa31197d`](https://github.com/Caiyun-AI/MUDDFormer/tree/b6262d18ac575351bed24f992d838e4caa31197d)
  additionally documents PyTorch multi-GPU DDP training, fused Triton kernels,
  FineWeb10B presets, and inference verification.

The later repository features are implementation claims, not results measured
for this note. In particular, the current 2.8B YAML sets `mudd_prenorm=false`
and `mudd_postnorm=true`, and uses dense Q/K/V/R mixing. The pinned model
configuration also enables layer caching. These settings must be read from
the pinned configuration rather than inferred from the paper's optional variant.

### 5.2 MUDDFormer inference and memory

The paper's theoretical analysis says inference activation memory is dominated
by the KV cache and that MUDD does not add to that dominant term. The actual
implementation is more specific: it also needs earlier layer states for depth
aggregation. The pinned PyTorch model has a `LayerCache` in addition to the KV
cache, and its single-token decode path can use that layer cache. Training
mode disables the inference layer cache in the model configuration.

Consequently, “KV cache unchanged” is not a license to say “MUDD is free in
memory.” Layer history can require O(L × T × d) scalars per stream, asymptotically
comparable to the KV cache, with material constant-factor costs. A serving
implementation must account for layer history, recomputation, prefill, and the
extra operations; compare caching with recomputation rather than assuming
negligible storage. The paper's measured overhead comes
from untrained Transformer++ models, pure JAX/PyTorch without custom Pallas or
Triton kernels, and `torch.compile`; later fused-kernel results are a different
implementation and should not be substituted into that table.

### 5.3 Limite pretraining and post-training

The report says Limite is trained from scratch on 237B tokens from a
mathematics-centric corpus. It describes pretraining on six nodes of eight H100
GPUs for about 449k steps, with a final batch size of 524k tokens. Hidden
two-dimensional linear-operator weights use NorMuon, except for the simplified
MUDD and gate linear layers; the remaining parameters use AdamW, updated once
every two training steps. The learning-rate schedule has a short
warmup, a stable phase, and a linear decay over the last 20% of training.

Post-training combines off-policy distillation, DPO/SFT, targeted supervised
fine-tuning, checkpoint averaging/souping, and reinforcement learning with
verifiable rewards and a learned critic. The final stages expand the supported
context from 65k to 131k tokens. These stages are part of the reported recipe;
they are not reproduced by the small example in this note.

### 5.4 Limite inference support

The pinned model card and serving repository describe several distinct support
levels:

- Transformers inference supports SDPA with `DynamicCache` and mixed
  global/sliding-window `StaticCache`, and FlashAttention 2 with
  `DynamicCache`.
- FlashAttention 2 with `StaticCache` is explicitly rejected because the
  hybrid local/global layout does not produce numerically correct logits for
  that combination. SDPA with `StaticCache` is the documented alternative.
- The vLLM plugin requires one tensor-parallel and one pipeline-parallel size;
  the Transformers path supports one complete model replica per process and
  does not formally support sharding or the full training/PEFT/distributed
  workflows.
- The current repository README names vLLM 0.28.0 with PyTorch 2.13.0 and a
  locked dependency environment, while the model card contains the earlier
  vLLM 0.26.0 / PyTorch 2.11.0 example.
  The exact commit, rather than an unversioned “latest” claim, is the relevant
  reference for either statement.

No GPU serving test was run for this contribution. These are documented support
boundaries, not a new compatibility certification.

## 6. Reported evaluations and counterevidence

### 6.1 MUDDFormer: authors' reported results

The following values are selected from the v2 paper, not independently
recomputed. “Average accuracy” refers to the paper's listed downstream task
set; Pile and FLAN perplexities are separate metrics.

| Experiment | Reported value and qualification |
|---|---|
| Scaling | The authors estimate that MUDDFormer-834M matches Transformer++ trained with 1.89x compute. DeepNarrow results retain gains through 42 layers, whereas Transformer++ shows diminishing returns after about 24 layers in their curves. |
| Large downstream average | MUDDPythia-2.8B reports 55.0 zero-shot average accuracy versus 53.1 for Pythia-2.8B and 55.1 for Pythia-6.9B, so its zero-shot average is slightly below the 6.9B baseline. Five-shot values are 57.0, 54.1, and 56.4 respectively; Pythia-12B is 57.2 in the five-shot table (its zero-shot value is 56.5). These are authors' task averages, not a universal accuracy claim. |
| Compute/parameter overhead | The paper's abstract reports 1.8x–2.4x compute equivalence and, for MUDDPythia-2.8B, 0.23% additional parameters and 0.4% additional computation. Table 1 gives architecture-specific estimates; they are not measured guarantees for other models. |
| Component ablation, 405M Pile ppl | Transformer++ is 11.68 and full MUDDFormer 10.77. Static dense is 11.44, dynamic dense 11.09, multiway static 11.27, multiway dynamic 10.83, and the final re-allocated model 10.77. Re-allocation on Transformer++ is 11.93, a negative result that cautions against treating every component as beneficial. |
| Stream ablation | Removing dense connections from each of Q, K, V, or R hurts performance in the authors' ablation; the value stream shows the largest benefit. This supports, but does not prove, the multiway interpretation. |
| Sparse connectivity | Moving from full 1x1 to 2x2 connectivity changes relative training/inference speed from 89.8%/88.1% to 97.8%/93.4% with a reported 0.18 perplexity increase. The paper also reports that SW8 is inferior on its speed/perplexity trade-off. |
| Efficiency, untrained Transformer++ | Relative training/inference speed is 89.8%/88.1% at 1.3B, 84.0%/90.0% at 2.8B, and 95.6%/94.0% at 6.9B. Training used TPU v5p-128, context 2048 and batch 2M tokens; inference used A100 80G, prompt 4096, batch 1, and 128 generated tokens. These are the paper's measurements, not current-kernel benchmarks. |
| Vision | On ImageNet-1k, MUDDViT-S/16 reports 78.1% top-1 at epoch 300 versus 76.0% for ViT-S/16 and 77.9% for ViT-M/16. The paper calls ViT-M/16 1.72× larger than ViT-S/16; its architecture table lists 39M versus 22M parameters for ViT-M/16 and MUDDViT-S/16, respectively. The authors note that the gain decreases over repeated epochs. |

The paper's own ablations are useful counterevidence to a simple “more dense
connections are always better” story: parameter re-allocation hurts the
Transformer++ baseline, sparse long-range patterns can be worse, and practical
overhead is nonzero. The reported representation-collapse and attention-head
analyses are also authors' measurements on sampled Pile sequences, not causal
proof of why every downstream gain occurs.

### 6.2 Limite 1B: authors' reported results

The report evaluates seven mathematical reasoning benchmarks. Headline scores
are pass@1 percentages averaged over 32 samples per problem. The standard
errors below are percentage points from the report's Table 10.

| Benchmark | Limite 1B - Violetto score | Table 10 SE |
|---|---:|---:|
| AIME 2026 | 94.01 | 0.54 |
| HMMT February 2026 | 83.62 | 0.74 |
| APEX Shortlist | 50.80 | 0.88 |
| BeyondAIME | 74.25 | 1.03 |
| AIME 2025 | 90.21 | 0.49 |
| HMMT February 2025 | 91.35 | 0.72 |
| ArXivMath May 2026 | 25.08 | 0.81 |

For AIME, HMMT, and APEX, the report uses MathArena's published grader. For
BeyondAIME and ArXivMath it uses Math-Verify on the final boxed answer because
the other grader was unavailable or produced false positives and negatives.
The repository also records exact/reference, lenient, permissive, format, and
truncation views; those views are not interchangeable. Some comparison scores
are marked as externally reported and were not reproduced by the Limite team,
and evaluation configurations can differ.

Important qualifications and counterevidence include:

- The report's compute figure uses an analytical `6ND` estimate, counts
  pretraining, offline distillation and SFT, excludes RL, and uses different
  training-stage accounting for comparison models. It is not a measured total
  compute ledger.
- The 64k results are partly offline estimates: responses were generated at
  128k, retokenized, and truncated to 61,440 tokens. Original sequences were
  not saved, and DPO/RL concurrency differed between the 64k and 128k runs.
  They are not fresh 64k generations.
- The first and second RL runs report reward collapse after the selected
  checkpoints as target and behavior policies drift. Checkpoint selection is
  therefore part of the result, not a detail to omit.
- The model is only lightly instruction-tuned and can reinterpret a request as
  a mathematical task. The report's photosynthesis example is illustrative,
  not an estimate of how often that happens. Its conclusion also says the deep
  architecture can limit decoding speed and that inference was not fully
  optimized.

## 7. Related mechanisms and counterevidence

| Primary source | Distinction and relevance |
|---|---|
| [*DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging*](https://arxiv.org/abs/2402.02622v2) | Uses learned Depth-Weighted-Average weights over current and past representations, with dilation/periodicity options. MUDD adds position-dependent weights and separate Q/K/V/R streams. |
| [*Hyper-Connections*](https://arxiv.org/abs/2409.19606v3) | Expands the residual stream into multiple hidden vectors with learnable depth and width connections, statically or dynamically. It is not the same as MUDD's four logical streams or its all-layer dense aggregator. |
| [*mHC: Manifold-Constrained Hyper-Connections*](https://arxiv.org/abs/2512.24880v2) | Projects HC residual matrices toward doubly stochastic matrices using Sinkhorn–Knopp, addressing identity/conservation and stability concerns. This is a useful counterpoint to assuming that unconstrained residual mixing is stable. |
| [*Attention Residuals*](https://arxiv.org/abs/2603.15031v1) | Uses softmax attention over preceding layer outputs and Block AttnRes partitioning. It is an alternative depth-wise selection mechanism, not MUDD's GELU/no-softmax aggregator. Its CC BY-NC-ND license requires special review; see `PROVENANCE.md`. |
| [*Residual Stream Duality in Modern Transformer Architectures*](https://arxiv.org/abs/2603.16039v2) | Argues that depth-wise residual attention and sequence-axis ShortSWA are locally related operators but not systems-equivalent. This cautions against inferring identical KV-cache, kernel, or serving behavior. |
| [*Rewirable Circuits in Transformers with Loom Attention*](https://arxiv.org/abs/2611.30634v3) | Introduces vertical attention over earlier heads plus horizontal token attention and a second matrix residual stream for control/content. It is a recent alternative and a comparison point, not independent replication of MUDD results. |
| [*M3Former: Fine-Grained Cross-Layer Mixing for Transformers*](https://arxiv.org/abs/2611.02436v1) | Proposes Multi-Role Multi-Group Mixing Residual (M3), with role- and hidden-group-specific token-dependent mixtures and exact residual initialization. It shows that MUDD is one point in a larger design space, not the only possible relaxation of the residual bottleneck. |
| [*Improving Transformers with Dynamically Composable Multi-Head Attention*](https://arxiv.org/abs/2405.08553v2) | DCMHA dynamically composes attention matrices. It should not be confused with MUDD's depth-wise residual aggregation or with DCFormer's model name. |

These sources supply alternative designs and limitations, not a controlled
head-to-head reproduction. In particular, the Loom and M3 papers' own scaling
claims should be read with their model sizes, token budgets, and baselines;
they do not overturn or validate MUDDFormer's numbers by themselves.

## 8. Implementations and pinned assets

### 8.1 Repositories inspected

| Repository and exact pin | Role | Actual license file inspected |
|---|---|---|
| `Caiyun-AI/MUDDFormer` at [`43400701dc77f9f666ea4223b7cfd3c64ad2f485`](https://github.com/Caiyun-AI/MUDDFormer/tree/43400701dc77f9f666ea4223b7cfd3c64ad2f485) | Paper-era JAX training and PyTorch inference snapshot | [`LICENSE`](https://github.com/Caiyun-AI/MUDDFormer/blob/43400701dc77f9f666ea4223b7cfd3c64ad2f485/LICENSE): MIT, Copyright (c) 2025 Caiyun-AI |
| `Caiyun-AI/MUDDFormer` at [`b6262d18ac575351bed24f992d838e4caa31197d`](https://github.com/Caiyun-AI/MUDDFormer/tree/b6262d18ac575351bed24f992d838e4caa31197d) | Current snapshot with later PyTorch training and fused-kernel documentation | Same MIT license text at the pinned commit |
| `paradigma-inc/limite-violetto` at [`e3d88980b6eb6263b3e711cf51ba14e7590a3a88`](https://github.com/paradigma-inc/limite-violetto/tree/e3d88980b6eb6263b3e711cf51ba14e7590a3a88) | Limite serving plugin, model integration, and evaluation harness | [`LICENSE`](https://github.com/paradigma-inc/limite-violetto/blob/e3d88980b6eb6263b3e711cf51ba14e7590a3a88/LICENSE): Apache License 2.0; `licenses/belluxx-MIT.txt` separately preserves Belluxx's MIT notice |
| `epfml/DenseFormer` at [`c99a623bdb5f6611bf0d37e964c67ecbf15c3c19`](https://github.com/epfml/DenseFormer/tree/c99a623bdb5f6611bf0d37e964c67ecbf15c3c19) | DenseFormer reference implementation | [`LICENSE`](https://github.com/epfml/DenseFormer/blob/c99a623bdb5f6611bf0d37e964c67ecbf15c3c19/LICENSE): Apache License 2.0 |
| `Kingchet10/m3former` at [`7f4a764992669029087103cda72c5dc8a4081171`](https://github.com/Kingchet10/m3former/tree/7f4a764992669029087103cda72c5dc8a4081171) | M3Former implementation reference | [`LICENSE`](https://github.com/Kingchet10/m3former/blob/7f4a764992669029087103cda72c5dc8a4081171/LICENSE): Apache License 2.0; third-party notices remain upstream |
| `Caiyun-AI/LoomFormer` at [`3e86f1f7564cda2878dc224f6908144c82ed1f0e`](https://github.com/Caiyun-AI/LoomFormer/tree/3e86f1f7564cda2878dc224f6908144c82ed1f0e) | LoomFormer implementation reference | [`LICENSE`](https://github.com/Caiyun-AI/LoomFormer/blob/3e86f1f7564cda2878dc224f6908144c82ed1f0e/LICENSE): Apache License 2.0 |
| `Caiyun-AI/DCFormer` at [`df8671f23b4830cb3a254c23e5576d45141cfbd6`](https://github.com/Caiyun-AI/DCFormer/tree/df8671f23b4830cb3a254c23e5576d45141cfbd6) | DCFormer/DCMHA implementation reference | [`LICENSE`](https://github.com/Caiyun-AI/DCFormer/blob/df8671f23b4830cb3a254c23e5576d45141cfbd6/LICENSE): MIT, Copyright (c) 2024 Caiyun-AI |

No upstream source file is vendored in this topic. The links are for audit and
further reading, not permission to relicense the repositories.

### 8.2 Model asset revisions

The following revisions were returned by the Hugging Face API. The pinned file
lists and relevant model cards/configurations were inspected. Weights were not
downloaded or included.

| Asset | Pinned revision | License evidence and qualification |
|---|---|---|
| `Caiyun-AI/MUDDFormer-2.8B` | `f6626e7184e89323e09df6fb72a0c239812c1b97` | Model card declares MIT; pinned file list has no standalone `LICENSE`. Config confirms dense Q/K/V/R mixing, 32 layers, hidden size 2560, and layer cache enabled. |
| `Caiyun-AI/MUDDPythia-1.4B` | `3c241c89b82542a5d2250aea181beae64327a973` | Model card declares MIT; no standalone `LICENSE` in the pinned file list. |
| `Caiyun-AI/MUDDPythia-2.8B` | `d42522ecfeb4b281216cb4f6db13905b0044fe77` | Model card declares MIT; no standalone `LICENSE` in the pinned file list. |
| `paradigma-inc/limite-1b-violetto` | `190ee8d9c6777b7c5f8e7592cc00caf495a90ca7` | Model card declares Apache-2.0; no standalone `LICENSE` in the pinned file list. Config confirms MUDD sites/taps and inference settings. |
| `paradigma-inc/limite-1b-base` | `6f0985b99349c6210f0134920bfed3a15b2646c3` | Model card declares Apache-2.0; no standalone `LICENSE` in the pinned file list. |
| `paradigma-inc/limite-1b-base-soup` | `0b5c816b0ec65aee5f520e8e602048a26dbe6b9e` | Model card declares Apache-2.0; no standalone `LICENSE` in the pinned file list. |
| `paradigma-inc/limite-1b-value-model` | `bb417c50f6cd222c0d4758737de486fde67635d6` | Model card declares Apache-2.0; no standalone `LICENSE` in the pinned file list. |

A model-card license tag is not the same thing as an inspected repository
`LICENSE` file. The code repositories and model repositories have separate
terms, and neither establishes the terms of a training or evaluation dataset.

## 9. Original standard-library example

[`examples/mudd_math.py`](examples/mudd_math.py) is an original, small,
standard-library-only demonstration of the equations above. It implements
RMSNorm, exact GELU, dynamic weight generation, weighted tap aggregation,
identity initialization, sparse tap selection, and scaled residual updates. It
does not contain a Transformer, trainer, tokenizer, checkpoint loader, or any
upstream code.

[`examples/test_mudd_math.py`](examples/test_mudd_math.py) checks a manual
weight/aggregation calculation, identity initialization, the Limite tap lists,
and residual scaling. From this topic directory, run:

```bash
python -B examples/mudd_math.py
python -B -m unittest discover -s examples -p "test_*.py" -v
```

The tests validate only the toy mathematics. They do not certify a pretrained
model, a serving engine, or any published benchmark.

## 10. Primary source register

The following 12 sources were used. Full version, license, repository, asset,
search, and verification details are in [`PROVENANCE.md`](PROVENANCE.md).

1. *MUDDFormer: Breaking Residual Bottlenecks in Transformers via Multiway
   Dynamic Dense Connections*, [arXiv:2502.12170v2](https://arxiv.org/abs/2502.12170v2).
2. *Limite 1B - Violetto: Technical Report*,
   [arXiv:2611.21646v1](https://arxiv.org/abs/2611.21646v1).
3. *Improving Transformers with Dynamically Composable Multi-Head Attention*,
   [arXiv:2405.08553v2](https://arxiv.org/abs/2405.08553v2).
4. *DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted
   Averaging*, [arXiv:2402.02622v2](https://arxiv.org/abs/2402.02622v2).
5. *Hyper-Connections*, [arXiv:2409.19606v3](https://arxiv.org/abs/2409.19606v3).
6. *mHC: Manifold-Constrained Hyper-Connections*,
   [arXiv:2512.24880v2](https://arxiv.org/abs/2512.24880v2).
7. *Attention Residuals*, [arXiv:2603.15031v1](https://arxiv.org/abs/2603.15031v1).
8. *Residual Stream Duality in Modern Transformer Architectures*,
   [arXiv:2603.16039v2](https://arxiv.org/abs/2603.16039v2).
9. *Rewirable Circuits in Transformers with Loom Attention*,
   [arXiv:2611.30634v3](https://arxiv.org/abs/2611.30634v3).
10. *M3Former: Fine-Grained Cross-Layer Mixing for Transformers*,
    [arXiv:2611.02436v1](https://arxiv.org/abs/2611.02436v1).
11. *MUDD: A New Re-Identification Dataset with Efficient Annotation for
    Off-Road Racers in Extreme Conditions*,
    [arXiv:2311.08488v1](https://arxiv.org/abs/2311.08488v1) — rejected name lead.
12. *Iterative Multiuser Detection and Decoding with Spatially Coupled
    Interleaving*, [arXiv:1308.3957v1](https://arxiv.org/abs/1308.3957v1) —
    rejected name lead.

## 11. Rights and reuse boundary

The contribution uses newly written explanatory prose, equations, and original
standard-library code/tests. No upstream source code, substantial text,
figures, datasets, weights, checkpoints, or model artifacts are vendored.
Third-party papers, repositories, models, and datasets remain under their own
terms. ArXiv open access is not treated as a reuse license.

See [`PROVENANCE.md`](PROVENANCE.md) for the exact license audit before any
reuse. In particular, Attention Residuals is CC BY-NC-ND 4.0; the maintainer
elected on 2026-12-21 to retain the original paraphrased AttnRes comparison
with an explicit caveat. Downstream NC/ND and adaptation rights require
separate review. Several other papers use arXiv's non-exclusive distribution
license, and dataset terms are not interchangeable with paper, code, or model
terms. Dataset and asset notices are recorded in the provenance; no dataset or
other third-party asset is included in this contribution.
