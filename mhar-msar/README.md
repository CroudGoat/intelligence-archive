# MHAR and MSAR: residual and depth-attention methods

## Scope and acronym identification

This note compares two residual-attention designs and places them beside the
older residual, dense-connection, and multi-stream families. It is a research
synthesis, not a reproduction of any model or benchmark.

- **MHAR** means **Multi-Head Attention Residuals**, the title of Luo, Cai, and
  Hu's 2026 paper [S9]. In this paper, a depth-routing query is reshaped into
  per-feature-subspace heads. It is not the acronym for multimodal human action
  recognition or for Matrix Hit and Run.
- **MSAR** means **Multi-Stream Attention Residuals**, the title of Qin and
  colleagues' 2026 paper [S10]. Here, several full-width contextual views of a
  residual source provide separate depth-attention streams. It is not the
  acronym for time-series forecasting, Markov-switching autoregression, or a
  vision fusion block.
- **AttnRes** is the shorter name for **Attention Residuals** [S7]. **Delta
  Attention Residuals** [S8] changes both the source representation and the
  way a routed result is combined with the current state. These distinctions
  matter: “multi-head” does not have one implementation across these papers.

The rejected, same-acronym leads and their exact primary-source links are
recorded in [PROVENANCE.md](PROVENANCE.md). No technical claim in this note
relies on one of those unrelated papers.

## A common notation and the important design axes

Let \(u_i\) be the output of residual branch \(i\), and let \(s_i\) be a
retrievable source. A conventional residual stack uses

\[
 h_{i+1}=h_i+u_i.
\]

Thus \(h_i\) contains an accumulated history, but later branches do not
individually address each earlier \(u_j\). ResNet supplies the identity-path
motivation [S1]; the Transformer supplies the contrasting sequence-axis
multi-head attention operation [S2]. DenseNet instead concatenates earlier
feature maps, increasing the representation width [S3].

Three axes are easy to conflate:

1. **What is retained?** A running sum, individual branch outputs, block
   summaries, deltas, or several persistent streams.
2. **How is a read computed?** Fixed addition, static learned weights,
   input-dependent weights, or softmax attention over depth.
3. **What state must an implementation retain or communicate?** Ordinary
   token-level attention keys and values are different from the depth sources
   needed by a residual-attention read.

For a generic routed read, this note uses its own notation. For head \(h\),
let \(q_h\) be a query for a feature slice, and define

\[
 \alpha_{i,h}=\frac{\exp(q_h^\top\operatorname{norm}(s_i)_{[h]})}
 {\sum_j\exp(q_h^\top\operatorname{norm}(s_j)_{[h]})},\qquad
 y_{[h]}=\sum_i\alpha_{i,h}s_{i,[h]}.
\]

The normalization and the available source set are part of the design. A
softmax over depth is not the same operation as softmax over tokens, and a
weighted average is not automatically an identity residual connection.

## AttnRes: full reads, block reads, and execution state

Attention Residuals [S7] replaces fixed accumulation with a learned mixture
of earlier sources. The source can be the embedding and earlier branch
outputs. A learned pseudo-query and normalized keys make the read
content-dependent; the retrieved values remain full hidden-state vectors.

Full AttnRes exposes the depth history but can require retaining and moving
all prior branch outputs. Block AttnRes partitions branches into contiguous
blocks. Within a block, outputs are accumulated; across blocks, attention is
over block summaries and, for layers after the first layer of a block, the current partial sum. The partial sum is omitted at the first layer of a block, and the implementation resets `partial_block` at boundaries. This reduces the number of
persistent depth sources from a per-branch list to a per-block list. It also
changes what information is individually addressable: outputs inside a block
are no longer separate sources.

S7 describes individual/raw sublayer outputs and defines block summaries as sums of those outputs. S8's cumulative-hidden-state/reset account is its reimplementation interpretation, not an unqualified description of S7; the canonical implementation remains unresolved.

The AttnRes report describes two related execution ideas [S7]:

- **Cross-stage caching:** a pipeline worker can retain blocks received in an
  earlier virtual stage instead of sending the complete history again.
- **Two-phase computation:** queries for several target layers in a block are
  batched against completed sources first. The current partial source is then
  incorporated sequentially, with an online-softmax merge. The pseudo-queries
  are parameters, so they are available before the sequential branch outputs
  are known.

These are depth-source and pipeline mechanisms, not a replacement for the
usual autoregressive token KV cache. The report also discusses sharded
prefill. Its reported latency and memory figures are author measurements on
particular deployments, not universal bounds [S7].

A useful qualification comes from the report's own small ablation: a
channel-split multi-head variant was worse than the single-stream block
variant in that experiment [S7]. That result does not disprove MHAR or MSAR,
because their head constructions differ, but it is a reason not to treat
“more heads” as a universal improvement.

## MHAR: Multi-Head Attention Residuals

### From-scratch organization

In the from-scratch formulation in [S9], the source list contains the token
embedding and the raw output of every earlier attention or MLP sublayer.
Each routing site has a learned pseudo-query and an RMS-normalized key view.
The routed mixture supplies the next sublayer input; the raw sublayer output
is then appended as a new source. This is replacement routing, not the usual
\(h\leftarrow h+u\) update at that routing site.

For \(H\) heads, the \(d\)-dimensional query is viewed as \(H\) contiguous
queries of width \(d/H\). Each head scores and mixes only its own slice of
each source, and the slices are concatenated. Consequently:

- each head has its own softmax over the same depth history;
- the heads can prefer different layers for different feature subspaces;
- the query tensor still contains \(d\) entries, so the reshape is
  parameter-matched to the single-query AttnRes routing site;
- \(H=1\) recovers the single-query formulation used by the paper.

“Parameter-matched” here is relative to the AttnRes routing site, not a claim
that a complete MHAR model has no additional routing parameters relative to
a vanilla Transformer. The paper also reports small routing-query and
normalization overheads [S9].

The main from-scratch experiments zero-initialize routing queries. That makes
the initial depth softmax uniform over available sources; it is not, by
itself, an identity map. The paper separately uses an identity-preserving
conversion for mid-training, described next.

### Delta conversion for mid-training

The mid-training path in [S9] uses the delta/additive form. A learnable null
source and block-aggregated deltas are routed, while the routed term is added
to an intact residual stream through a zero-initialized output gate. At gate
value zero, the converted model is intended to be numerically identical to
the pretrained model. The paper's 32-layer example uses eight blocks and
\(H=8\). This is different from both the from-scratch replacement route and
a claim that every AttnRes initialization is identity-preserving.

Delta Attention Residuals [S8] supplies the related conceptual distinction:
route over \(u_i=h_{i+1}-h_i\), the change made by a branch, rather than over
cumulative states. Its additive form preserves the current stream and can
use a null source for safe conversion. The paper reports that cumulative
sources can become redundant and produce low-contrast routing, but its
AttnRes comparison is a reimplementation because the original implementation
was not publicly available at that time [S8].

### State, training, inference, and implementation limits

The from-scratch source list is forward-pass state. The paper's protocol uses
20K steps, AdamW with a cosine schedule, and bfloat16; the 100M setting uses
sequence length 2048 and global batch 64, while 350M/1B use sequence length
1024 and global batch 32 [S9]. Validation is a tail mean of the last eleven
evaluations, with one fixed seed in the principal tables. The paper emphasizes
that re-reading a growing depth history creates memory traffic; its asymptotic
accounting is \(O(L^2BTd)\) source traffic per training step in the dense
formulation. Fused Triton kernels reduce implementation overhead, but do not
remove the underlying repeated reads [S9]. The paper does not specify a
single general MHAR depth-cache format for autoregressive decoding. Ordinary
token KV caching and the depth-source list must therefore be discussed
separately.

The MHAR v2 HTML links to mid-trained model artifacts rather than to a
repository for the complete from-scratch training implementation. One artifact
contains custom Hugging Face modeling code and a configuration for the
`delta_mh` mode [S9]. Static inspection shows ordinary Hugging Face token
cache calls and per-forward block/partial state. No upstream model, custom
code, or checkpoint was executed for this note, so the artifact is not treated
as proof of a paper-standard decoding cache or of numerical equivalence.

The related Delta code repository is linked by [S8], not by MHAR v2. It should
not be relabeled as the official MHAR v2 repository without another primary
source.

## MSAR: Multi-Stream Attention Residuals

### Contextual stream expansion

MSAR [S10] starts with a single full-width residual source and creates
\(m\) full-width views. Stream zero is the identity view. Other views use
causal depthwise one-dimensional convolutions along the token axis. With the
paper's default, three additional views have kernel sizes 4, 8, and 12, so
\(m=4\). For token \(t\), a view can be written in this note's notation as

\[
 v_{i,t}^{(r)}=\sum_{\delta=0}^{\kappa_r-1}
 c_{i,r,\delta}\odot v_{i,t-\delta},
\]

with zero padding before the sequence start. Causality is what prevents the
convolution from reading future tokens. The streams are contextual views, not
disjoint slices of the hidden width.

Each target layer has an independently learned pseudo-query for each stream.
A separate depth softmax retrieves a full-dimensional state from each
stream. An input-dependent scalar mixer then produces

\[
 h_\ell=\sum_{r=0}^{m-1}g_{\ell,r}z_\ell^{(r)},
\]

where \(z_\ell^{(r)}\) is the retrieved state for stream \(r\). Within each
stream, the depth weights are normalized over the available historical sources
with the RMS-normalized exponential kernel. The mixer computes sigmoid gates
from the flattened retrieved states. This is
different from MHAR's coordinate-wise query split: every MSAR stream retains
the full hidden representation until the final fusion.

### Block MSAR and source propagation

Block MSAR partitions residual branches into contiguous blocks. A completed
block summary is the sum of its branch outputs, while the current block has a
partial sum. The implementation accumulates single-stream outputs **before**
applying stream expansion. For a target in block \(n\), the available sources
are the embedding, completed earlier block summaries, and the current
partial sum. The partial source is omitted at the first layer of a block. In
this note's notation, the two summary states are

\[
 b_n=\sum_{j\in\mathcal B_n}u_j,\qquad
 b_n^{<\ell}=\sum_{\substack{j\in\mathcal B_n\\j<\ell}}u_j.
\]

This ordering is essential to the storage claim. If every branch output were
expanded first and the expanded streams were then accumulated, the persistent
state would have the multi-stream size. Accumulating first allows the expanded
views to be deterministic functions of a smaller set of summaries.

The paper's execution design retains and communicates only single-stream
summaries. Expanded views are recomputed when needed and can be consumed by a
fused kernel rather than written back. Its accounting compares \(O(mNd)\)
with \(O(Nd)\) for \(N\) stored sources and hidden width \(d\); this is an
asymptotic source-storage/communication claim, not a promise of zero overhead
[S10]. The remaining costs include retrieved-stream writes, fusion, and
ordinary token/context state.

Block MSAR also inherits the two-phase pattern from Block AttnRes. Phase one
batches target queries against completed sources and computes softmax
statistics. Phase two handles each current partial source and merges the two
results online. If the completed-source and partial-source computations return
unnormalized outputs \(o_A,o_B\), maxima \(m_A,m_B\), and normalizers \(Z_A,Z_B\),
the merge can be written as

\[
 o=\frac{e^{m_A-m^*}o_A+e^{m_B-m^*}o_B}
 {e^{m_A-m^*}Z_A+e^{m_B-m^*}Z_B},\qquad m^*=\max(m_A,m_B).
\]

The first phase retains retrieved streams separately from
the single-stream source cache. The paper states compatibility with
cross-stage caching and two-phase inference, but it does not provide an
independent MSAR latency benchmark in the pinned repository [S10].

### Training and inference behavior

The main experiments use DeepSeekMoE-style transformers, with 18B and 28B
models for the main comparison and a 10B model for ablations. The report
specifies sequence length 8192 and OpenCompass-based likelihood and
generation evaluations [S10]. Appendix A also specifies AdamW and a
warmup–stable–decay learning-rate schedule. Convolution weights and
pseudo-queries are
zero-initialized in the appendix configuration; the mixer scale is initialized
to 0.01. These details describe initialization, not a guarantee of identity
at every layer.

During autoregressive inference, causal expansion still needs the appropriate
past-token context for the convolution. The single-stream source optimization
does not eliminate ordinary token KV/context state or the work of evaluating
a causal convolution. The report's compatibility statement should therefore
be read as a source-storage and scheduling result, not as a complete serving
design.

## Neighboring residual families

| Family | Mechanism and state | Relationship to MHAR/MSAR |
| --- | --- | --- |
| DenseNet [S3] | Concatenates earlier feature maps; width grows with depth. | Makes old outputs directly available, but not with a fixed-width softmax read. |
| DenseFormer [S4] | Adds a depth-weighted average (DWA) of current and past block representations. | Learned weights are static after training, unlike input-dependent depth attention. Dilation and periodic variants reduce connectivity cost. |
| Hyper-Connections [S5] | Expands to \(n\) persistent streams with learned depth and width connections. | Changes the recurrent state topology rather than only the depth read. |
| mHC [S6] | Constrains HC mixing matrices toward doubly stochastic matrices to restore a conservation/identity property. | A stability-oriented multi-stream alternative; MSAR instead keeps persistent sources single-stream and expands temporarily. |
| MUDDFormer [S11] | Generates dynamic dense weights per sequence position and per decoupled Q/K/V/residual input stream. | A related multiway dynamic depth-aggregation family, with different parameterization and cache implementation. |
| Residual Stream Duality [S12] | Treats a truncated depth read as a short sliding-window operator on the depth axis, while noting that sequence-axis execution is often more hardware-friendly. | A conceptual counterpoint to assuming that depth attention is automatically the best systems choice. |

The comparison is intentionally not a claim that these methods are
interchangeable. Their source sets, weight dynamics, persistent state, and
implementation costs differ.

## Evidence and counterevidence

All numerical results below are **reported by the cited authors**, with the
stated model or ablation setting. They were not independently reproduced for
this note. Values are not combined across incompatible protocols.

| Source and setting | Reported result | Qualification and counterevidence |
| --- | --- | --- |
| AttnRes scaling and 48B/3B-activated pretraining [S7] | Block AttnRes is reported to match the loss of a baseline with 1.25× more compute in a fitted scaling-law estimate at 5.6 PFLOP/s-days, not a direct matched run; downstream results are reported to improve across the evaluated tasks. | The report also finds that a 16-head channel-split block ablation has higher loss (1.752) than its block baseline (1.746) in a 16-layer ablation. Input-independent mixing and removing key normalization also hurt in that ablation. |
| Delta Attention Residuals, FineWeb-Edu and Qwen-scale training [S8] | At the 1044M setting, validation perplexity is reported as 29.70 for baseline, 31.76 for AttnRes, 33.36 for Full AttnRes, 29.19 for Delta Block, and 29.13 for Delta AttnRes. | The comparison uses the authors' reimplementation of AttnRes. Per-sublayer delta routing has substantial memory and throughput costs; fine-tuning is evaluated on one base model. |
| MHAR from scratch, 100M/350M/1B [S9] | The paper reports validation-loss changes of −0.061, −0.149, and −0.140 relative to its standard Transformer baseline at those scales. | The principal table uses one fixed seed and tail-mean validation loss. Its appendix says there is no explicit held-out split: validation draws from the same corpus with a different shuffle order, so train/validation overlap is reduced rather than eliminated. A second web corpus changes the single-head result at larger scales, and randomly initialized queries in that replication differ from the main zero-initialized recipe. |
| MHAR head count and systems [S9] | \(H=16\) gives back part of the gain; fused-kernel throughput is reported as 0.88×, 0.71×, and 0.55× of baseline at 100M/350M/1B, compared with 0.54×, 0.32×, and 0.23× in the end-to-end training-throughput comparison of the torch.compile reference versus fused Triton versus the same-scale baseline. Routing-only speedups are a separate measurement. | The fused path is still below baseline throughput in these measurements. The head optimum is a flat, scale- and data-dependent basin rather than a universal constant. |
| MHAR 8B mid-training [S9] | Against the schedule-matched plain control, the paper reports +3.2 percentage points on GSM8K (paired \(p=0.004\)) and +3.1 on GPQA (\(p=0.038\)); MMLU, MATH, and code results are described as statistically unchanged. | This is a schedule-matched continued-training result on one corpus and checkpoint family, not evidence of a universal downstream gain. |
| MSAR main comparison, 18B and 28B MoE [S10] | Average scores are reported as 45.7 versus 41.8 for AttnRes at 18B, and 52.4 versus 49.4 at 28B. The paper reports the best result on all 12 evaluated benchmarks at both scales. | These are author-reported downstream scores, not independent reproductions. The pinned repository contains the report and figures, not a complete/run-ready implementation. |
| MSAR scaling-law study, four scales 2.21B/3.75B/9.47B/17.40B [S10] | Iso-loss compute speedups are reported as 1.58× for MSAR, 1.35× for AttnRes, and 1.30× for mHC. | These are fitted loss–compute results from a separate four-scale study, not the 28B main comparison or wall-clock speedups. |
| MSAR 10B ablations [S10] | Default loss is 1.847; removing convolutional expansion gives 1.862, mean fusion gives 1.851, eight streams give 1.846, and full-depth MSAR gives 1.843. For fuller context, S=2 gives 1.845 and S=8 gives 1.852; the default 1.847 is not the loss optimum. | The ablations support a role for contextual diversity, but mean fusion retains much of the gain and extra streams have diminishing returns. Finer depth access also has a storage/scheduling cost. |

Two further cautions are important. First, AttnRes's negative multi-head
ablation and MHAR/MSAR's positive results use different head constructions;
they should be read as evidence about specific designs, not as a settled law.
Second, Residual Stream Duality [S12] explicitly separates operator-level
duality from systems-level symmetry. A depth-axis read may need layer-indexed
state and new kernels, while a sequence-axis sliding-window read can reuse
existing token-cache and chunked-execution machinery.

## Implementations and reproducibility assessment

The verified implementation landscape is mixed:

- [S8] links a code repository containing training and evaluation scripts.
  Its pinned recursive tree has no `LICENSE` file; the README's “MIT” statement
  is a declaration, not a license file inspected here. The code was inspected
  statically, not executed.
- [S7] has an official repository containing the report, README, and figure
  assets, but no complete/run-ready implementation or `LICENSE` file at the pinned
  commit; the README contains pseudocode and a results table.
- [S9]'s v2 HTML links to Hugging Face artifacts. The delta-artifact card
  declares Apache-2.0 and includes custom modeling code, but no `LICENSE` file
  is present at the pinned revision. The card declaration and the actual file
  set are recorded separately in [PROVENANCE.md](PROVENANCE.md).
- [S10]'s pinned repository contains the report, citation metadata, and figure
  assets, but no source files and no `LICENSE`, `LICENSE.md`, or `LICENSE.txt`.
  Its asset README describes figure provenance without granting separate
  repository-wide terms.
- DenseFormer, MUDDFormer, and Residual Stream Duality have pinned repositories
  with actual `LICENSE` files (Apache-2.0, MIT, and Apache-2.0 respectively).
  Those repository licenses are not treated as changing the licenses of the
  corresponding arXiv papers or of third-party assets.

No upstream source code, substantial paper text, figures, datasets, weights,
checkpoints, or model artifacts are vendored in this contribution. Links and
small attributed numerical facts are used instead. The complete pins, license
checks, searches, and verification limits are in
[PROVENANCE.md](PROVENANCE.md).

## Original standard-library example and tests

The files [examples/depth_mix.py](examples/depth_mix.py) and
[examples/test_depth_mix.py](examples/test_depth_mix.py) contain an original,
standard-library-only toy for stable softmax, per-slice depth routing, causal
zero-padded convolution, block summation, and gated fusion. They are not an
MHAR or MSAR implementation and do not pretend to reproduce a paper result.

From this directory, run:

```text
python -B -m unittest discover -s examples -p "test_*.py" -v
python -B examples/depth_mix.py
```

The six unit tests check normalization and numerical stability, a manual
single-head mixture, independent feature slices, causal zero padding and
future independence, short final blocks, and supplied-gate fusion.

## Primary source register

Twelve primary papers are used. Versioned abstract and HTML/PDF links are
provided so that the exact version can be checked rather than relying on a
moving landing page.

1. **S1 — _Deep Residual Learning for Image Recognition_**, He, Zhang, Ren,
   and Sun; arXiv **1512.03385v1** (2015-12-10).
   [Abstract](https://arxiv.org/abs/1512.03385v1) ·
   [HTML](https://arxiv.org/html/1512.03385v1) ·
   [PDF](https://arxiv.org/pdf/1512.03385v1).
2. **S2 — _Attention Is All You Need_**, Vaswani et al.; arXiv
   **1706.03762v7** (2023-08-02).
   [Abstract](https://arxiv.org/abs/1706.03762v7) ·
   [HTML](https://arxiv.org/html/1706.03762v7) ·
   [PDF](https://arxiv.org/pdf/1706.03762v7).
3. **S3 — _Densely Connected Convolutional Networks_**, Huang, Liu, van der
   Maaten, and Weinberger; arXiv **1608.06993v5** (2018-01-28).
   [Abstract](https://arxiv.org/abs/1608.06993v5) ·
   [HTML](https://arxiv.org/html/1608.06993v5) ·
   [PDF](https://arxiv.org/pdf/1608.06993v5).
4. **S4 — _DenseFormer: Enhancing Information Flow in Transformers via Depth
   Weighted Averaging_**, Pagliardini, Mohtashami, Fleuret, and Jaggi; arXiv
   **2402.02622v2** (2024-03-21).
   [Abstract](https://arxiv.org/abs/2402.02622v2) ·
   [HTML](https://arxiv.org/html/2402.02622v2) ·
   [PDF](https://arxiv.org/pdf/2402.02622v2).
5. **S5 — _Hyper-Connections_**, Zhu et al.; arXiv **2409.19606v3**
   (2025-03-18).
   [Abstract](https://arxiv.org/abs/2409.19606v3) ·
   [HTML](https://arxiv.org/html/2409.19606v3) ·
   [PDF](https://arxiv.org/pdf/2409.19606v3).
6. **S6 — _mHC: Manifold-Constrained Hyper-Connections_**, Xie et al. /
   DeepSeek-AI; arXiv **2512.24880v2** (2026-01-05).
   [Abstract](https://arxiv.org/abs/2512.24880v2) ·
   [HTML](https://arxiv.org/html/2512.24880v2) ·
   [PDF](https://arxiv.org/pdf/2512.24880v2).
7. **S7 — _Attention Residuals_**, Kimi Team; arXiv **2603.15031v1**
   (2026-03-16).
   [Abstract](https://arxiv.org/abs/2603.15031v1) ·
   [HTML](https://arxiv.org/html/2603.15031v1) (conversion incomplete) ·
   [PDF](https://arxiv.org/pdf/2603.15031v1).
8. **S8 — _Delta Attention Residuals_**, Luo, Cai, and Hu; arXiv
   **2605.18855v1** (2026-05-13).
   [Abstract](https://arxiv.org/abs/2605.18855v1) ·
   [HTML](https://arxiv.org/html/2605.18855v1) ·
   [PDF](https://arxiv.org/pdf/2605.18855v1).
9. **S9 — _Multi-Head Attention Residuals_**, Luo, Cai, and Hu; arXiv
   **2607.27230v2** (2026-07-31).
   [Abstract](https://arxiv.org/abs/2607.27230v2) ·
   [HTML](https://arxiv.org/html/2607.27230v2) ·
   [PDF](https://arxiv.org/pdf/2607.27230v2).
10. **S10 — _Multi-Stream Attention Residuals_**, Qin et al.; arXiv
    **2610.13630v1** (2026-10-09).
    [Abstract](https://arxiv.org/abs/2610.13630v1) ·
    [HTML](https://arxiv.org/html/2610.13630v1) ·
    [PDF](https://arxiv.org/pdf/2610.13630v1).
11. **S11 — _MUDDFormer: Breaking Residual Bottlenecks in Transformers via
    Multiway Dynamic Dense Connections_**, Xiao, Meng, Li, and Yuan; arXiv
    **2502.12170v2** (2025-05-28).
    [Abstract](https://arxiv.org/abs/2502.12170v2) ·
    [HTML](https://arxiv.org/html/2502.12170v2) ·
    [PDF](https://arxiv.org/pdf/2502.12170v2).
12. **S12 — _Residual Stream Duality in Modern Transformer Architectures_**,
    Yifan Zhang; arXiv **2603.16039v2** (2026-05-14).
    [Abstract](https://arxiv.org/abs/2603.16039v2) ·
    [HTML](https://arxiv.org/html/2603.16039v2) ·
    [PDF](https://arxiv.org/pdf/2603.16039v2).

## Rights and attribution

The original contribution is authorized under the archive's MITNC-1.0
convention by the maintainer on 2026-12-21. Third-party papers, repositories,
model cards, datasets, and assets retain their own terms; arXiv availability
is not treated as a reuse license. In particular, [S7] is labeled CC
BY-NC-ND 4.0; the maintainer elected on 2026-12-21 to retain the original
paraphrased AttnRes discussion with an explicit caveat. Downstream NC/ND and
adaptation rights require separate review. Several older arXiv papers carry
the arXiv perpetual non-exclusive license. Dataset and asset notices, including
CC BY-SA and C-UDA notices, are recorded in [PROVENANCE.md](PROVENANCE.md);
no dataset or other third-party asset is included in this contribution.
