# Foundations of linear attention and gated recurrent sequence models

*Original research synthesis, 2026-12-21. This note explains the algebra and the boundaries between related sequence models; it is not a benchmark or an implementation of any paper. See [PROVENANCE.md](PROVENANCE.md) for source pins, license checks, searches, verification limits, and tests. No upstream source code, figures, datasets, weights, checkpoints, result files, or model artifacts are included.*

## Scope and notation

The topic is **kernelized linear attention and recurrent associative memory**, together with gated and delta-rule variants. “Linear attention” is not used here as a synonym for every linear-time RNN, state-space model (SSM), or Transformer-like layer.

For the common equations in this note, vectors are columns: `q_t, k_t ∈ R^(d_k)`, `v_t ∈ R^(d_v)`, and the associative state is `S_t ∈ R^(d_v × d_k)`. The read is `o_t = S_t q_t`, and `v_t k_tᵀ` is an outer product. Common read equations use the post-update state; this is an explicit convention, not a universal property of every implementation. Some papers instead store the transpose and use row vectors; those equations are identified as such rather than silently changing their meaning. `⊙` denotes elementwise multiplication, `⊗` denotes an outer product, and `I` is an identity matrix. The symbols `α`, `β`, and `i` are defined locally; they are not interchangeable across papers.

All explanatory prose is original synthesis. Equations are standard notation introduced here or attributed to the pinned sources listed at the end and checked as described in [PROVENANCE.md](PROVENANCE.md).

## 1. Softmax attention is a different operator

In standard matrix notation, causal softmax attention computes pairwise scores and normalizes them independently for each query:

```latex
O_i = [∑_(j=1)^i exp(q_iᵀ k_j / √d_k) v_j] /
      [∑_(ℓ=1)^i exp(q_iᵀ k_ℓ / √d_k)].
```

In matrix form, a causal mask is added as negative infinity before the softmax; a multiplicative zero/one mask is not a substitute. The score matrix has `N²` entries for a length-`N` sequence. A direct implementation therefore has quadratic pairwise arithmetic in `N`; materializing the score matrix also has quadratic memory. Tiled or fused kernels can reduce memory traffic, but they do not make the underlying pairwise softmax operator a separable linear-attention kernel.

This distinction matters in three places:

- the softmax normalizer depends on all allowed keys for a query;
- the score matrix is not generally factorizable as `Φ(Q) Φ(K)ᵀ` with a fixed feature map;
- an autoregressive softmax-attention cache normally retains keys and values for the context, whereas a recurrent associative state has a fixed size per head.

“Linear attention” below means a kernel/feature-map construction or a recurrent model explicitly related to one. It does not mean any model whose wall-clock training happens to scale sub-quadratically.

## 2. Feature maps and associativity

Katharopoulos et al. introduce a feature map so that a dot-product kernel can be written as `φ(q)ᵀ φ(k)`. In a row-token notation, the causal normalized form is

```latex
V′_i = [∑_(j=1)^i φ(Q_i) φ(K_j)ᵀ V_j] /
       [∑_(j=1)^i φ(Q_i) φ(K_j)ᵀ].
```
Here `Q_i` and `K_j` are row feature vectors and `V_j` is a row value vector, so each score is scalar and each numerator term has the value-row shape.

The central algebraic identity is associativity of matrix products:

```latex
(φ(Q) φ(K)ᵀ) V = φ(Q) (φ(K)ᵀ V).
```

This identity is for an unmasked/non-causal product. A causal training computation must use the masked form above or prefix/chunk states; one global `Φ(K)ᵀV` includes future keys.
The left side can require an `N × N` intermediate. The right side can instead accumulate a small matrix and then read from it. This is useful only when the kernel really has the stated separable form and the implementation avoids materializing the large intermediate.

For feature-mapped matrices, the additive causal parallel form can also be written

```latex
O = (Q Kᵀ ⊙ M) V,
M_ij = 0 for i < j, and M_ij = 1 otherwise.
```

This multiplicative mask is appropriate for the unnormalized additive scores above; it is not a substitute for the additive negative-infinity mask used before a softmax.

After transposing to the common column-state convention, write `k_j = φ(K_j)`, `q_i = φ(Q_i)`, and let `v_j` be a value column. The equivalent recurrence is

```latex
S_i = S_(i−1) + v_i k_iᵀ,       z_i = z_(i−1) + k_i,
o_i = (S_i q_i) / (q_iᵀ z_i).
```

Here `S_i = ∑_(j≤i) v_j k_jᵀ` and `z_i = ∑_(j≤i) k_j`. The denominator is a separate normalizer state; omitting it gives an unnormalized associative read, not the same operator.

The paper's example feature map is

```latex
φ(x) = ELU(x) + 1 =
       x + 1,  if x > 0;
       exp(x), if x ≤ 0.
```

A strictly positive feature map such as ELU+1 can keep a normalized denominator nonzero for a nonempty causal prefix, but positivity is not a proof of equivalence to softmax attention. Other feature maps can be approximate, can change the kernel, or can make normalization unstable. Feature maps, key normalization, and output normalization are separate design choices.

## 3. Causal recurrence and linear complexity

Let `N` be sequence length, `d_k` the key/query dimension, `d_v` the value dimension, and `d_φ` the feature dimension. The table counts sequence-mixing and state operations and excludes projection, feature-map, and feed-forward costs unless explicitly stated.

| Computation | Arithmetic in `N` | Persistent sequence state |
|---|---:|---|
| Direct causal softmax scores and value-weighting | `Θ(N² (d_k + d_v))` in the usual dense formulation | `Θ(N (d_k + d_v))` keys/values per layer; score memory can be `Θ(N²)` if materialized |
| Factorized matrix-state linear attention | `Θ(N d_v d_φ)` for updates and reads | `Θ(d_v d_φ)` per head, independent of `N` |
| Normalized variant with a key-sum state | adds `Θ(N d_φ)` for the normalizer updates/reads | adds `Θ(d_φ)` per head |

For one token, updating `S` with an outer product costs `Θ(d_v d_φ)`, and reading `S q` costs the same order. Thus autoregressive decoding is constant **with respect to context length**, but it is not necessarily cheap in absolute terms: a matrix state can be large, and every token still performs matrix work. Total state memory also multiplies by heads, layers, and active requests. A vector-state RNN or SSM has a different state shape and cost model.

For an unmasked/non-causal full-parallel form, `Φ(Q) (Φ(K)ᵀ V)` can also avoid an `N × N` score matrix: forming `Φ(K)ᵀ V` and then multiplying by all queries is linear in `N` for fixed dimensions. This is not a causal training algorithm by itself; causal training requires the masked or prefix/chunk forms above. Forming `Φ(Q) Φ(K)ᵀ` first would reintroduce quadratic work. Chunkwise algorithms use intra-chunk pairwise products plus inter-chunk state propagation; with fixed chunk size and dimensions they can be linear in `N`, but their constants, memory movement, and sequential chunk dependencies differ from both the recurrent and fully materialized forms.

Gating, delta updates, and chunking change these details. The same per-token/state reasoning applies to the gated and delta recurrences below, with their respective state dimensions and gate costs. They do not automatically change the sequence-length exponent, but they can change memory, numerical stability, training parallelism, and wall-clock time. A backward pass, data pipeline, and complete language-model training run must be accounted for separately.

## 4. Fast weights and the delta-rule update

Schlag, Irie, and Schmidhuber relate linearized attention to fast weight programmers. In their notation, `W` is the fast-weight matrix and `φ(k)` is a feature-mapped key. The old value prediction and delta-like write are

```latex
v̄^(i) = W^(i−1) φ(k^(i)),
W^(i) = W^(i−1) + β^(i) (v^(i) − v̄^(i)) ⊗ φ(k^(i)).
```

Equivalently, the paper writes the update as writing `v_new` and removing `v̄`, with `v_new = βv + (1−β)v̄`. This is an error-correcting association update, not merely an additive outer product.

The later DeltaNet paper uses a column-state form that makes the same idea explicit:

```latex
S_t = S_(t−1) − β_t (S_(t−1) k_t − v_t) k_tᵀ
    = S_(t−1) (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ.
```

The term `S_(t−1) k_t` is the value predicted by the old state for the current key. The update corrects that prediction toward `v_t`. It can also be written as one explicit gradient step on

```latex
L_t(S) = ½ ‖S k_t − v_t‖₂²,
S_t = S_(t−1) − β_t ∇L_t(S_(t−1)).
```

For a unit key (`‖k_t‖₂ = 1`), direct substitution gives

```latex
S_t k_t = (1 − β_t) S_(t−1) k_t + β_t v_t.
```

At the limiting value `β_t = 1`, the old read along that key is replaced by the new value; components orthogonal to a unit key are preserved by `I − k_t k_tᵀ` in exact arithmetic. For non-unit keys or arbitrary learning rates, these projection and interpolation statements do not carry over unchanged. DeltaNet and GDN describe L2-normalized queries/keys in their model formulations; Schlag's feature-map and normalization choices should not be conflated with them. DeltaNet v6 applies SiLU before L2 normalization of its query/key projections; ELU+1 and L2 normalization are separate choices.

The delta rule is therefore an **update mechanism**, not a synonym for linear attention. Additive linear attention can be written with `S_t = S_(t−1) + v_t k_tᵀ`; a delta-rule model instead corrects the old read. The two can share a matrix state and a readout while having different memory dynamics. Authors may use “linear Transformer” for a delta-rule model because of its efficient recurrent/parallel form; that broader label does not make its update a feature-map linear-attention equation.

## 5. Gated linear attention (GLA)

The GLA paper starts with a general two-dimensional forget gate `G_t` and, in its row-vector convention, writes

```latex
S_t = G_t ⊙ S_(t−1) + k_tᵀ v_t.
```

It then adopts the parameterization `G_t = α_tᵀ 1`, yielding

```latex
S_t = (α_tᵀ 1) ⊙ S_(t−1) + k_tᵀ v_t
    = Diag(α_t) S_(t−1) + k_tᵀ v_t.
```

Here `α_t` is a row vector over key dimensions and `1` is a `1 × d_v` row vector of ones over value dimensions, so `α_tᵀ 1` is a `d_k × d_v` gate matrix. The paper's specific `α_t` uses a low-rank linear layer followed by sigmoid and a temperature exponent; GDN's `α` and `β` have separate parameterizations. Transposed to this note's common column-state convention, the adopted update is

```latex
S_t = S_(t−1) Diag(α_t) + v_t k_tᵀ,
o_t = S_t q_t,
```

with any output normalization and output gating treated as separate parts of the model block. The paper also discusses other low-rank gate parameterizations; the equation above is the specific hardware-efficient GLA formulation, not a definition of every possible gated recurrent model.

GLA's core update is **additive with respect to the new association**: the new `v_t k_tᵀ` term is not multiplied by a delta-rule error. Its gate controls decay of the old state. This distinguishes it from DeltaNet's rank-one correction and from GDN's combination of decay and correction.

## 6. DeltaNet and Gated Delta Network (GDN)

“GDN” here denotes the Gated DeltaNet/Gated Delta Network architecture in S5, not every delta-rule model. The GDN paper defines the gated delta rule in the common column-state orientation as

```latex
S_t = S_(t−1) [α_t (I − β_t k_t k_tᵀ)] + β_t v_t k_tᵀ,
o_t = S_t q_t.
```

`α_t ∈ (0,1)` is a data-dependent decay of the previous state, and `β_t` is the adaptive delta learning rate. In the paper's model description, queries and keys are projected, passed through a short convolution and SiLU, and L2-normalized; output normalization/gating and other block components are additional to this core recurrence.

The special cases are useful only with the equation in view:

- taking the limiting case `α_t = 1` removes the separate old-state decay and leaves the DeltaNet form;
- taking the limiting case `β_t = 0` removes both the correction and the new write, leaving only decay of the old state;
- setting `α_t` close to zero strongly suppresses the **old** state, but the additive term `β_t v_t k_tᵀ` remains. It does not make the whole updated state exactly zero unless the write is also absent.

The last point is important: an intuitive statement about “clearing memory” must not erase the current write term from the algebra.

GDN is not just GLA with an extra symbol. GLA's adopted update has an ungated `v_t k_tᵀ` write and no `S k` error correction; GDN has both a decayed old-state transition and a beta-scaled delta write. Conversely, DeltaNet is the limiting `α → 1` case of this particular GDN equation under compatible key and gate conventions. The paper's online-learning discussion provides another view of the delta update as test-time regression/SGD, but that interpretation does not make every gated linear RNN equivalent to the same objective.

## 7. mLSTM and xLSTM

The xLSTM paper's mLSTM is a matrix-memory LSTM variant with a covariance/outer-product update and a separate normalizer. Its core recurrent equations are

```latex
C_t = f_t C_(t−1) + i_t v_t k_tᵀ,
n_t = f_t n_(t−1) + i_t k_t,
h_t = o_t ⊙ [C_t q_t / max(|n_tᵀ q_t|, 1)].
```

The paper's core projections are

```latex
q_t = W_q x_t + b_q,
k_t = (1/√d) W_k x_t + b_k,
v_t = W_v x_t + b_v.
```

Here d is the paper's hidden/input dimension; `C_t` is the matrix cell state, `n_t` is the normalizer state, `f_t` is the forget gate, `i_t` is the exponential input gate, and `o_t` is the output gate. In the last equation, `o_t` is the paper's output gate, distinct from the generic read symbol used elsewhere in this note. The input gate is exponential; the forget gate may be sigmoid or exponential, and the output gate is sigmoid in the paper's formulation. The paper also specifies gate parameterizations and stabilization; those details belong to the full mLSTM/xLSTM design rather than to the three-line recurrence shown above.

mLSTM is related to fast-weight and linear-attention ideas, but it is **not the delta rule**. Its write is a gated outer product, not an error correction `C q − v` followed by a rank-one subtraction. Its normalizer and output gate also differ from GLA's simplified read and from GDN's delta write. The paper describes mLSTM as parallelizable because it removes hidden-to-hidden memory mixing; that is different from claiming that every LSTM or every gated recurrence is parallelizable.

## 8. Boundary cases: RetNet and general linear RNNs/SSMs

RetNet provides a useful gated additive boundary. In its row-vector notation, the recurrent form is

```latex
S_n = γ S_(n−1) + K_nᵀ V_n,
Retention(X_n) = Q_n S_n.
```

The causal parallel form uses a decay-aware mask, with `D_nm = γ^(n−m)` for `n ≥ m` and zero otherwise under the paper's decay parameterization. RetNet's retention is therefore related to gated linear attention/linear recurrence, but it does not contain DeltaNet's error-correcting write.

A generic linear RNN/SSM can be written `h_t = A_t h_(t−1) + B_t x_t`, `y_t = C_t h_t`; it need not have queries, keys, values, or feature maps. The additive/kernelized form can be cast as a special matrix-state linear RNN; gated and delta variants have their own update equations, and the reverse implication does not hold.

Mamba is a boundary in the other direction. Its state-space recurrence is

```latex
h_t = Ā h_(t−1) + B̄ x_t,
y_t = C h_t.
```

The selective version makes the discretization and parameters input-dependent; the paper also gives the discretization formulas. This is a general SSM/linear-RNN family, not automatically a query/key/value linear-attention layer. Some special Mamba-2/SSD parameterizations can be rewritten in a decayed associative form, but that equivalence requires the stated parameterization and readout. It does not justify calling all SSMs “linear attention.”

## 9. Precise comparison

| Model / mechanism | State and update | What it is not |
|---|---|---|
| Softmax attention | Pairwise scores, per-query softmax, usually a growing KV cache | Not a fixed-feature-map linear attention operator |
| Kernelized linear attention | Factorized features; additive matrix state or an equivalent parallel product | Not softmax attention, and not every linear-time RNN |
| Fast-weight / DeltaNet delta rule | Corrects the old key-value prediction with a beta-scaled rank-one update | Not a plain additive feature-map update |
| GLA | Old state decayed by a gate; new outer product added | Not a delta-rule correction; gate parameterizations vary |
| GDN / Gated DeltaNet | Decayed old state plus beta-scaled delta correction and write | Not merely GLA, and not every delta-rule model |
| mLSTM | Gated covariance write, normalizer state, clamped read, output gate | Not DeltaNet/GDN; not interchangeable with GLA without the full cell equations |
| RetNet | Decayed additive retention with parallel/recurrent/chunkwise forms | Not a delta-rule update |
| Mamba / general SSM | Input-dependent state-space transition and input/output maps | Not automatically Q/K/V linear attention |

The practical test is always the exact equation: state orientation, write coefficient, decay placement, normalization, and read timing can change the mechanism even when two papers use similar names.

## 10. Limitations and evaluation criteria

This is a selected literature map, not a systematic review or a leaderboard. The eight sources emphasize foundational linear attention, fast weights, GLA, DeltaNet/GDN, mLSTM, and two boundary families. Later variants and differently named related work are not exhaustively covered.

Empirical quality, retrieval, length-extrapolation, and throughput statements in the papers are **authors' reports for their own data, model sizes, training schedules, kernels, and hardware**. They were not independently replicated for this note, and no numerical performance claim is made here. Asymptotic arithmetic statements are analytical claims under the dimensions and algorithms stated above, not measurements.

A sound evaluation should:

1. **Specify the mechanism.** Record the exact recurrence, transpose convention, projections, feature map, key/value normalization, gate parameterization, output processing, and whether a read occurs before or after a write.
2. **Separate training, prefill, and decoding.** Report `N`, head dimensions, feature dimension, chunk size, state size, arithmetic, memory, I/O, and sequential dependencies. Do not infer wall-clock speed or total training cost from “linear in `N`” alone.
3. **Use controlled quality comparisons.** Match data, tokens/FLOPs, parameters, optimization, context length, and baseline tuning. Include associative recall with repeated and correlated keys, context switches, long-range retrieval, and length extrapolation; report variability and failures rather than only an average.
4. **Check numerical behavior.** Examine cumulative gate products, normalization denominators, state norms, low-precision arithmetic, and the triangular solves used by some delta/chunkwise algorithms. A stable recurrence is not automatically an accurate or useful one.
5. **Pin reproducibility and rights.** Distinguish official implementations from third-party reproductions, record code/paper versions and licenses, and do not treat an arXiv open-access notice as a general reuse license.

## 11. Original standard-library example

[recurrence_example.py](recurrence_example.py) is a new, small example using only the Python standard library. It implements an additive update, a gated additive/covariance update, a gated delta update, and the scalar ELU+1 feature map. States use value rows and key columns, and reads happen after updates. The example deliberately has no projections, softmax, training loop, weights, data, or claims about a complete language model.

[test_recurrence_example.py](test_recurrence_example.py) contains six original tests: feature-map values, direct outer-product accumulation, separate decay/write gates, manual delta correction, an explicit matrix-equation cross-check, and validation/zero-write behavior.

From this topic directory, run:

```sh
python -B recurrence_example.py
python -B -m unittest discover -s . -p "test_*.py" -v
```

No installation or download is needed. The exact environment and test output are recorded in [PROVENANCE.md](PROVENANCE.md). The tests check toy algebra only; they do not reproduce a paper or validate a model implementation.

## Primary sources

The links are version-pinned. “HTML” is the arXiv experimental HTML version; the abstract link carries the submission history and displayed license target.

| ID | Primary source | Version and links | Role in this note |
|---|---|---|---|
| S1 | Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret, *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* | [arXiv:2006.16236v3](https://arxiv.org/abs/2006.16236v3), [HTML](https://arxiv.org/html/2006.16236v3) | Feature maps, associativity, causal recurrence, normalized read |
| S2 | Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber, *Linear Transformers Are Secretly Fast Weight Programmers* | [arXiv:2102.11174v3](https://arxiv.org/abs/2102.11174v3), [HTML](https://arxiv.org/html/2102.11174v3) | Fast-weight view and delta-like correction |
| S3 | Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim, *Gated Linear Attention Transformers with Hardware-Efficient Training* | [arXiv:2312.06635v6](https://arxiv.org/abs/2312.06635v6), [HTML](https://arxiv.org/html/2312.06635v6) | GLA gate parameterization and recurrent/parallel forms |
| S4 | Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim, *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* | [arXiv:2406.06484v6](https://arxiv.org/abs/2406.06484v6), [HTML](https://arxiv.org/html/2406.06484v6) | DeltaNet update, normalization, and chunkwise training |
| S5 | Songlin Yang, Jan Kautz, and Ali Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule* | [arXiv:2412.06464v3](https://arxiv.org/abs/2412.06464v3), [HTML](https://arxiv.org/html/2412.06464v3) | Gated delta rule and GDN |
| S6 | Maximilian Beck et al., *xLSTM: Extended Long Short-Term Memory* | [arXiv:2405.04517v2](https://arxiv.org/abs/2405.04517v2), [HTML](https://arxiv.org/html/2405.04517v2) | mLSTM matrix memory, normalizer, and gating |
| S7 | Albert Gu and Tri Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* | [arXiv:2312.00752v2](https://arxiv.org/abs/2312.00752v2), [HTML](https://arxiv.org/html/2312.00752v2) | General selective SSM/linear-RNN boundary |
| S8 | Yutao Sun et al., *Retentive Network: A Successor to Transformer for Large Language Models* | [arXiv:2307.08621v4](https://arxiv.org/abs/2307.08621v4), [HTML](https://arxiv.org/html/2307.08621v4) | Gated additive retention boundary |
