# FlashLinearAttention, DeltaNet, and Gated Delta Networks

This topic maps the FlashLinearAttention (FLA) ecosystem, the delta-rule family, and closely related state-space and gated-linear designs. It emphasizes the difference between recurrent inference, chunkwise training, and fused kernels, and separates paper-linked implementations from third-party code.

[Implementation sources, license checks, searches, and test results](PROVENANCE.md) are recorded separately. The included [exact-arithmetic recurrence demo](examples/delta_recurrence_demo.py) is original standard-library Python; it does not reproduce an upstream model or kernel.

## Source map

The targeted map contains **12 primary sources: seven versioned papers and five repositories**. It is not a systematic review or a claim of priority. Dates below are the dates of the cited arXiv versions, not original submission dates.

| ID | Primary source | Exact cited version or pin | Role in this topic |
|---|---|---|---|
| P1 | Schlag, Irie, and Schmidhuber, [*Linear Transformers Are Secretly Fast Weight Programmers*](https://arxiv.org/abs/2102.11174v3) | arXiv:2102.11174**v3**, 2021-06-09 | Fast-weight and delta-rule conceptual origin |
| P2 | Yang et al., [*Gated Linear Attention Transformers with Hardware-Efficient Training*](https://arxiv.org/abs/2312.06635v6) | arXiv:2312.06635**v6**, 2024-08-27 | FlashLinearAttention algorithm, I/O-aware chunkwise training, and GLA |
| P3 | Yang et al., [*Parallelizing Linear Transformers with the Delta Rule over Sequence Length*](https://arxiv.org/abs/2406.06484v6) | arXiv:2406.06484**v6**, 2025-01-15 | DeltaNet recurrence and chunkwise/WY parallelization |
| P4 | Dao and Gu, [*Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*](https://arxiv.org/abs/2405.21060v1) | arXiv:2405.21060**v1**, 2024-05-31 | Structured state-space duality and Mamba-2 context |
| P5 | Gu and Dao, [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752v2) | arXiv:2312.00752**v2**, 2024-05-31 | Selective state-space baseline and official code linkage |
| P6 | Yang, Kautz, and Hatamizadeh, [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464v3) | arXiv:2412.06464**v3**, 2025-03-06 | Gated delta rule, GDN architecture, and chunkwise training |
| P7 | Kimi Team, [*Kimi Linear: An Expressive, Efficient Attention Architecture*](https://arxiv.org/abs/2510.26692v2) | arXiv:2510.26692**v2**, 2025-11-01 | KDA as a later GDN-related design and release linkage |
| R1 | [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention/tree/dcca11b5a9cff951bf189f5fc9e3460b0e82861d) | **v0.6.2**, commit `dcca11b5a9cff951bf189f5fc9e3460b0e82861d` | Main FLA toolkit: layers, reference operators, chunk kernels, recurrent kernels, and tests |
| R2 | [NVlabs/GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet/tree/b53d6d3a161267432a79c1c04af69fa52bddc921) | commit `b53d6d3a161267432a79c1c04af69fa52bddc921` | Official GDN paper repository; distinct code license |
| R3 | [state-spaces/mamba](https://github.com/state-spaces/mamba/tree/a14b1dff0454a3bc27d9eb31355dc01e4b2490ec) | **v2.3.2.post1**, commit `a14b1dff0454a3bc27d9eb31355dc01e4b2490ec` | Official Mamba/Mamba-2/SSD implementation |
| R4 | [SeanTater/opengdn](https://github.com/SeanTater/opengdn/tree/14adf7c6974dda3e130559ea8cd155aff5756d28) | **v0.1.0**, commit `14adf7c6974dda3e130559ea8cd155aff5756d28` | Third-party GDN implementation with reference and accelerated paths |
| R5 | [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear/tree/8c1d85eb6b5f8fcefb15758691b0ce50b0827ce3) | commit `8c1d85eb6b5f8fcefb15758691b0ce50b0827ce3` on `master` | Official KDA paper-linked release/pointer repository |

Full commit dates, license-file hashes, and claim-level verification notes are in [PROVENANCE.md](PROVENANCE.md).

## Design lineage

### Linear attention and FlashLinearAttention

Linear attention can be written either as a sequence-parallel operation or as a recurrence with a matrix-valued state. The recurrent form is natural for incremental decoding, while a naive fully parallel form can materialize sequence-sized intermediates. **FlashLinearAttention** is the hardware-aware treatment of the intermediate **chunkwise** form introduced in P2, together with the broader FLA implementation ecosystem in R1.

A chunk divides the sequence into blocks. Inter-chunk dependencies are propagated through state, while intra-chunk work is expressed largely as matrix products. The chunk size therefore trades sequential state propagation against sequence-level parallelism. P2's hardware argument is not simply “fewer FLOPs means faster”: memory movement, arithmetic intensity, tensor-core use, and forward/backward implementation all affect wall time. Those are algorithmic considerations, not a benchmark result claimed here.

FlashLinearAttention should not be confused with softmax FlashAttention merely because of the similar name. The sources here concern linear/recurrent sequence mixing and its chunkwise algorithms.

### DeltaNet and fast-weight memory

P1 connects linearized transformers with fast-weight programmers and introduces a delta-rule-like instruction for correcting previously stored key-value associations. P3 gives the parallel-training treatment of DeltaNet.

Using a value-by-key state matrix \(S\), the ungated recurrence can be written

\[
S_t = S_{t-1}\left(I-\beta_t k_t k_t^\top\right)
      + \beta_t v_t k_t^\top,
\qquad o_t = S_t q_t .
\]

Equivalently, the update can be expressed through the prediction error \(v_t-S_{t-1}k_t\). The transition \(I-\beta k k^\top\) is a rank-one transition matrix; it is Householder-like only under special unit-key/\(\beta\) assumptions, not a general Householder reflection. This formulation lets P3 compact products of transitions with WY-style representations instead of materializing every token's state during parallel training. Implementations may store the transpose or use another state layout; tensor-shape comparisons must account for that convention.

### Gated DeltaNet

P6 combines a decay gate with the delta update. In the cited v3 formulation,

\[
S_t = S_{t-1}\left[\alpha_t\left(I-\beta_t k_t k_t^\top\right)\right]
      + \beta_t v_t k_t^\top .
\]

The scalar decay in this equation controls broad erasure, while the delta term corrects a particular key's association. Setting the decay near one approaches the ungated delta update; setting it near zero clears the previous state before the new write. This is a design interpretation of the equation, not a guarantee about a trained model's behavior.

The GDN paper also derives an extended-WY chunkwise algorithm. The FLA layer and operator tree provides separate chunk and fused-recurrent paths. Later implementations and related designs can use more detailed gate parameterizations, so the v3 scalar equation should not be treated as a complete specification of every GDN-derived layer.

### Relationship to Mamba/SSD and KDA

P4/P5 provide the structured state-space viewpoint: recurrent SSMs and structured masked-attention matrices can be related through semiseparable-matrix decompositions. SSD supplies another route to chunkwise, matrix-multiplication-oriented algorithms. It is related machinery, not a claim that Mamba, DeltaNet, and GDN are the same layer.

P7 and R5 present KDA as a later refinement of the gated-delta lineage with more detailed gating and a hybrid architecture. R5 is primarily a release/pointer repository: its pinned tree does not contain the Python KDA kernel itself. The KDA operator is separately linked to FLA. This distinction matters when assigning code and checkpoint licenses.

> **Rights caveat:** The cited Kimi Linear paper displays **CC BY-NC-ND 4.0**. The maintainer has elected to retain this original paraphrased KDA discussion with that caveat. The archive license does not relicense the paper; downstream reuse or adaptation of its methodological content requires separate NC/ND rights review. No paper text, figures, checkpoints, or model artifacts are vendored.

## Training and inference kernel map

| Form or path | Parallelization and state behavior | Practical interpretation |
|---|---|---|
| Token recurrent | Sequential token updates; carry one matrix-valued state per head | Natural for incremental decoding; a naive training loop can have low arithmetic intensity |
| Fully parallel attention form | Exposes sequence-wide interactions | Can materialize sequence-sized matrices and does not provide the recurrent form's fixed-state decoding advantage |
| Chunkwise training | Sequential inter-chunk state propagation plus parallel intra-chunk matrix products | Balances state passing, memory movement, and tensor-core-friendly work |
| Fused recurrent inference | Fuses token-loop work around a small carried state | Appropriate for forward-only/inference paths; not automatically a differentiable training path |
| Reference/naive operators | Explicit recurrence or simpler tensor operations | Useful correctness oracles, but not evidence of production performance |

For DeltaNet and GDN, compact WY/extended-WY representations are central to avoiding per-token state materialization during chunkwise training. For GLA and SSD, gating and structured-matrix decompositions motivate related but distinct chunkwise algorithms.

“Fused” does not mean that one operator covers every use case. At the inspected FLA pin, the code contains separate naive, chunk, and fused-recurrent implementations and tests. The recurrent GDN kernel is forward-only; evaluation with gradients must select a differentiable path such as chunk mode. Upstream tests present at the pin check this behavior, but no upstream test was executed for this contribution.

## Implementations and license status

“Official” below means paper-linked or maintainer-linked by the inspected sources. It does not imply that every repository in the ecosystem has the same license or that a third-party implementation is endorsed by the paper authors.

| Repository | Status and implementation location | Actual code/repository license at the inspected pin |
|---|---|---|
| **FLA** (R1) | Main toolkit; P2/P3 link to the project, the legacy author URL redirects to the current organization, and R2 points users to FLA for additional GDN functionality | **MIT**; pinned `LICENSE` read directly |
| **NVlabs GatedDeltaNet** (R2) | Official GDN paper repository linked from P6 | **Nvidia Source Code License-NC**, a custom non-commercial license; use is limited to non-commercial research/evaluation under its terms |
| **state-spaces/mamba** (R3) | Official repository linked by both P4 and P5; contains Mamba-2 and SSD implementations | **Apache-2.0**; pinned `LICENSE` read directly |
| **MoonshotAI Kimi-Linear** (R5) | Official KDA paper-linked release/pointer repository; KDA kernel is linked to FLA, while checkpoints are separate external resources | **MIT** for the pinned repository; this does not relicense the paper, FLA code, checkpoints, or their separate terms |
| **OpenGDN** (R4) | Third-party implementation, not represented as an official paper release; reference, chunkwise, and optional Triton paths are described upstream | **MIT**; pinned `LICENSE` read directly |

Three rights boundaries are essential:

1. **Paper license is not code license.** For example, P3 displays CC0 while R1 displays MIT; P7 displays CC BY-NC-ND while R5 and R1 display MIT.
2. **One repository's license does not relicense another repository.** FLA's MIT license and NVIDIA's non-commercial code license are independent. No compatibility conclusion is made here.
3. **Code, papers, datasets, and checkpoints have separate rights.** No external checkpoint or dataset license was cleared, and no such artifact is included here.

## Reproducibility checklist

1. **Pin the whole comparison.** Record the paper version, repository commit or tag, package version, backend, dtype, and resolved dependency versions. A branch name alone is not a stable reference.
2. **Use a coherent environment.** The FLA v0.6.2 installation documentation selects backend extras because `torch` and `triton` are not base dependencies. The KDA release README contains requirements from a different release line; do not mix its instructions blindly with the FLA pin. Resolve and record a compatible set rather than assuming package names or minimum versions are interchangeable.
3. **Compare equivalent conventions.** Check state orientation, read-after-update versus read-before-update behavior, query scaling, Q/K normalization, activations, short convolutions, beta/gate parameterization, initial state, and causal or variable-length masks.
4. **Test more than final outputs.** Where supported, compare outputs, final state, and gradients against a reference path. Include dense and variable-length cases, non-multiple chunk tails, initial-state gradients, and streaming continuation as applicable.
5. **Carry complete streaming state.** A GDN mixer can require both recurrent state and short-convolution history. Detaching state creates a truncated-backpropagation boundary and is not equivalent to an uninterrupted training run.
6. **Qualify numerical parity.** Reduced-precision kernels can differ through accumulation order and fused arithmetic. Use appropriate tolerances and test gradients; bitwise equality is not a general requirement. The included exact demo checks algebra only, not GPU parity.
7. **Keep evaluation claims setup-specific.** Model scale, data, tokenizer, training tokens, hardware, and prompt design can all change results. No upstream performance number is independently reproduced here.
8. **Inspect rights at the same pin.** Read actual license files rather than relying on repository metadata, and separately inspect any external model, dataset, or asset terms before use.

## Original recurrence demo

Run from this topic directory with no package installation or download:

```sh
python examples/delta_recurrence_demo.py
python -O examples/delta_recurrence_demo.py
```

[`examples/delta_recurrence_demo.py`](examples/delta_recurrence_demo.py) uses `fractions.Fraction` and Python lists to check two equivalent forms of the DeltaNet/GDN update:

- the explicit transition-matrix form; and
- the prediction-error form.

It also checks scalar DeltaNet and gated states, exact readouts, two-dimensional states with and without decay, and streamed continuation for both designs. On Python 3.13.17, both normal and optimized (`-O`) runs passed and printed:

```text
DeltaNet scalar readouts: 1, 5/2
Gated DeltaNet scalar readouts: 1, 9/4
PASS: exact direct/error equivalence, scalar states, and streamed continuation
```

These are **original exact-arithmetic test results**, not language-model metrics, kernel benchmarks, or upstream replication results. The demo does not implement the chunkwise WY algorithm, autograd, variable-length batches, or fused kernels.

## Verification limits

No upstream package was installed or executed; no GPU kernel, training run, inference run, dataset, checkpoint, or benchmark was used. Repository pins identify the inspected revisions, not a guarantee of current maintenance or compatibility. OpenGDN's correctness and performance descriptions remain upstream claims. See [PROVENANCE.md](PROVENANCE.md#verification-limits-and-unresolved-items) for packaging and asset-license limitations.

## Contribution rights and attribution

The maintainer authorization, original-contribution scope, upstream-rights boundary, and attribution requirements are recorded in [PROVENANCE.md#contribution-rights-and-reuse](PROVENANCE.md#contribution-rights-and-reuse).
