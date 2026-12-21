# Sliding-window attention: foundations

*Original research synthesis, 2026-12-21. This topic covers mask semantics, causality, receptive fields, complexity, architectures, and limitations. Implementations and serving are treated separately in the systems topic (swa-systems/README.md). Source pins, license checks, searches, and tests are recorded in [PROVENANCE.md](PROVENANCE.md). No upstream code, figures, datasets, weights, checkpoints, or model artifacts are included.*

## 1. Scope and central distinction

Sliding-window attention (SWA) restricts each query to a structured set of nearby keys. The restriction can be causal, noncausal, symmetric, dilated, or aligned to the bottom-right of a rectangular query/key matrix. Those are different operators.

Three distinctions prevent most confusion:

1. **Causality and locality are independent.** Dense causal attention allows every past key; causal SWA allows only a bounded suffix of that past. Noncausal local attention can allow future keys and therefore is not, by itself, an autoregressive mask.
2. **A per-layer window is not the whole model's receptive field.** Stacked layers propagate information between positions. Full-attention layers, global tokens, random edges, dilation, and recurrence change that propagation graph.
3. **Allowed-pair count, activation memory, KV-cache storage, and wall-clock time are different quantities.** A smaller mask does not automatically imply a smaller cache, less memory traffic, or lower latency.

## 2. One explicit convention

This topic uses zero-based positions and defines `W` as the number of key positions **including the query/self position**. For a length-`N` causal sequence and a positive integer `W`, query `i` can attend to

```text
C_i(W) = { j | max(0, i - W + 1) <= j <= i }.
```

Equivalently, key `j` is allowed exactly when

```text
0 <= j <= i  and  i - j < W.
```

Thus `W = 1` attends only to self, and `W >= N` makes every row globally causal. This convention is deliberate: papers and APIs variously count self, past tokens, block width, or one side of a symmetric window. Parameter names alone are not enough to compare implementations.

For a noncausal symmetric band, use a radius `r` instead:

```text
B_i(r) = { j | max(0, i - r) <= j <= min(N - 1, i + r) }.
```

Its interior row has `2r + 1` keys. An odd total width `W` corresponds to `r = (W - 1) / 2` only after an explicit conversion; a Longformer-style `w`, a FlashAttention `(left, right)` pair, and this topic's causal `W` must not be substituted for one another.

## 3. Causality and rectangular alignment

For `Q` queries and `K` keys, bottom-right causal alignment assigns query row `i` the aligned position

```text
p_i = i + K - Q.
```

The causal local window used in this topic is then

```text
max(0, p_i - W + 1) <= j <= min(K - 1, p_i).
```

If the lower bound exceeds the upper bound, the row is empty. This can happen for early rows when `Q > K`, or when a short window does not reach any key. An implementation must define whether it returns zeros, raises an error, or handles the row another way; silently applying a uniform softmax over an empty set is invalid.

For ordinary self-attention, `Q = K = N` and `p_i = i`. For one-token decode with `K` cached tokens including the current token, `Q = 1` and `p_0 = K - 1`, so the visible set is the final `min(K, W)` positions. These alignment rules are also used by the original tests in [test_swa.py](test_swa.py).

Padding, position IDs, and rotary-position offsets are separate inputs. A correct mask does not by itself repair inconsistent position metadata.

## 4. Worked mask example

For `N = 6` and `W = 3`, the allowed key sets are:

| Query | Allowed keys |
|---:|---|
| 0 | `{0}` |
| 1 | `{0, 1}` |
| 2 | `{0, 1, 2}` |
| 3 | `{1, 2, 3}` |
| 4 | `{2, 3, 4}` |
| 5 | `{3, 4, 5}` |

The allowed-pair count is `1 + 2 + 3 + 3 + 3 + 3 = 15`. Dense causal attention has `6 * 7 / 2 = 21`. These are exact combinatorial results derived for this topic, not benchmark measurements.

The Boolean mask is applied to scores **before softmax**. A multiplicative zero/one mask applied after softmax does not generally produce the same normalized distribution. Every nonempty row must also have a well-defined normalization domain.

## 5. Complexity and memory

Let `P` be the number of allowed query-key pairs in one head and layer. Ignoring input/output projections and feed-forward layers, score formation and value weighting require on the order of `P * (d_k + d_v)` arithmetic. The following counts are analytical, not measurements of a particular kernel.

| Mask or pattern | Allowed pairs | Consequence |
|---|---:|---|
| Dense noncausal global | `N²` | Quadratic pair work and quadratic score storage if materialized |
| Dense causal global | `N(N + 1) / 2` | Still quadratic asymptotically |
| Causal SWA, `N <= W` | `N(N + 1) / 2` | Identical to dense causal attention |
| Causal SWA, `N > W` | `N W - W(W - 1) / 2` | Linear in `N` for fixed `W` |

The SWA formula is `sum_i min(i + 1, W)`. It counts logical allowed pairs; it does not prove that an implementation visits exactly that many scalar products.

### Memory has at least four separate ledgers

- **Materialized scores or probabilities:** a dense `N × N` representation remains quadratic even when most entries are masked. A gathered representation can instead use `O(P)` entries, but constructing that representation may have its own cost.
- **Fused or tiled attention workspaces:** the FlashAttention paper reports exact-attention tiling that avoids materializing the large intermediate and reduces HBM traffic. That result concerns a specific algorithm and does not make every backend memory-linear. See [FlashAttention v2, sections 3.1–3.2](https://arxiv.org/html/2205.14135v2).
- **Persistent KV cache:** keys and values are stored per layer and per KV head. A local mask does not itself evict old entries. Full-attention layers, global tokens, recurrence, or allocator policy can require longer retention.
- **Block and batch overhead:** block-sparse methods may pack extra keys into dense tiles. Paged allocation can add rounding and metadata even when the logical token count is bounded.

In the default analytical example, [swa.py](swa.py) computes 524,800 dense causal pairs versus 63,520 causal-SWA pairs for `N = 1024` and `W = 64`. If one four-byte score were materialized per allowed pair, the corresponding counts would be 2,099,200 and 254,080 bytes per head/layer. Those figures exclude Q/K/V, outputs, workspaces, allocator overhead, and all other layers; they are not claims about FlashAttention memory usage.

## 6. Local receptive fields across layers

For a pure stack of `L` identical causal local layers, each of width `W` under this topic's convention, the maximum input lookback at the final layer is

```text
R = L * (W - 1).
```

At query `i`, the earliest reachable input position is `max(0, i - R)`, and the number of reachable input positions is `min(i + 1, R + 1)`. Sequence boundaries can only reduce this reach. With `L = 0`, the bound is just the current position.

For example, `W = 4` and `L = 3` give `R = 9`; query 20 can reach input position 11 through position 20. One layer with the same window reaches only positions 17 through 20. This example is derived from the mask graph, not an empirical measure of learned dependence.

This is an upper-bound reachability argument. It does not show that training will use distant inputs effectively. A full causal-attention layer can make the entire prefix reachable. Dilated windows have gaps, random edges change connectivity, global tokens create shortcuts, and Transformer-XL recurrence adds cached hidden states. A scalar formula for one pure local stack must not be applied unchanged to those architectures.

The Mistral paper explicitly notes that tokens outside the current window can still influence later predictions through stacked layers [F1, section 2](https://arxiv.org/html/2310.06825v1). The Longformer paper likewise describes a growing receptive field under its own window convention [F2, section 3.1](https://arxiv.org/html/2004.05150v2). Numeric receptive-field formulas should therefore only be compared after converting parameter conventions.

## 7. Architectures and what they actually change

| Architecture | Connectivity and mechanism | What it does not establish by itself |
|---|---|---|
| Dense global causal Transformer | Every query attends to its full allowed prefix | Quadratic pair growth remains; fused kernels can change memory traffic without changing the mask |
| Pure causal SWA stack | A bounded contiguous suffix at each local layer | A fixed per-layer window is not a fixed whole-model context limit; quality and learned long-range use require evaluation |
| Longformer [F2] | Local window, optional dilation, and symmetric global attention on selected tokens; separate local/global projections are also described | “Global tokens” are not dense global attention; a fixed number of global tokens changes the graph but does not make every task equivalent |
| BigBird [F3] | Blocked local window plus random and global components | It is sparse block attention, not pure SWA; theoretical expressivity is not a wall-clock or task-quality guarantee |
| Transformer-XL [F4] | Segment-level hidden-state recurrence plus relative positional encoding | Recurrence is not just a larger attention mask; it adds memory and positional-coherence requirements |
| Mistral 7B [F1] | The paper describes GQA and causal SWA and discusses information propagation across layers | The paper and a model config do not, on their own, specify every serving backend's layer-by-layer mask behavior |

For Longformer, the paper gives `O(Nw)` local computation and describes symmetric global attention: selected global tokens attend to all tokens and all tokens attend to them. With a fixed number of global tokens, the combined asymptotic scaling remains linear under the paper's assumptions. BigBird similarly combines local, random, and global components and analyzes linear scaling under fixed block/window/random/global parameters. Those are architecture-specific complexity statements, not universal constants for all implementations.

The Mistral v1 paper's architecture table reports a window size of 4096 and 32 layers [F1, table 1](https://arxiv.org/html/2310.06825v1). Separately, the pinned model-card `config.json` also declares `sliding_window: 4096` and `num_hidden_layers: 32` [A1](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/27d67f1b5f57dc0953326b2601d68371d40ea8da/config.json). Neither source should be treated as a complete layer-by-layer backend specification.

## 8. Precise differences from global and sparse attention

### “Global” has two meanings

- **Dense global attention** allows all pairs permitted by a causal or noncausal mask.
- **Global tokens** in Longformer or BigBird are selected positions with special all-sequence connectivity. Their presence makes the overall pattern sparse rather than dense global.

### SWA is one structured sparse pattern

A sparse attention matrix excludes some possible pairs. SWA is the contiguous-band special case; when `W` covers the sequence it degenerates to dense causal attention. Random attention, dilated windows, block-sparse patterns, and selected global tokens are different subsets. Two masks can have the same pair count and still produce different outputs because their connectivity differs.

### “Exact” does not mean “dense”

FlashAttention's exactness concerns computing the specified attention operation without approximating its softmax. A block-sparse extension can approximate dense global attention while still computing its selected sparse pattern exactly. Exactness, sparsity, and dense coverage are separate axes [FlashAttention v2, section 3.3](https://arxiv.org/html/2205.14135v2).

## 9. Limitations and counterevidence

- **Locality can remove information needed by a task.** Longformer's ablations report a substantial WikiHop degradation when global attention is removed; that is task-specific evidence against assuming local context is always sufficient [F2, section 6.5](https://arxiv.org/html/2004.05150v2).
- **Local plus random edges were not enough in one BigBird sanity check.** The authors report that the global component was important in their setup. This argues against treating every sparse pattern as interchangeable [F3, section 2](https://arxiv.org/html/2007.14062v2).
- **Recurrence can help even without a long-range dependency.** Transformer-XL reports a controlled context-fragmentation benefit and also identifies relative positional encoding as necessary for coherent state reuse. These are authors' results in their experimental setup, not universal guarantees [F4, sections 3.3 and 4.2](https://arxiv.org/html/1901.02860v3).
- **Sparsity can hurt hardware efficiency.** BigBird discusses blockification to obtain coalesced memory accesses instead of inefficient scattered lookups [F3, appendix D](https://arxiv.org/html/2007.14062v2). Logical sparsity alone does not guarantee speed.
- **Reachability is not learned reliance.** A mask graph can permit a dependency without the trained network using it. Conversely, empirical long-range behavior needs task and length controls.
- **Boundary cases can change semantics.** Self-inclusion, bottom-right alignment, empty rows, padding, and per-layer mask patterns must be tested explicitly.

## 10. Original runnable example

From this topic directory:

```sh
python -B swa.py --length 1024 --window 64 --layers 4 --bytes 4
python -B -m unittest discover -s . -p "test_*.py" -v
```

[swa.py](swa.py) uses only the Python standard library. It constructs small masks, checks pair-count formulas, computes bottom-right alignment, and calculates pure-local-stack reachability. [test_swa.py](test_swa.py) contains 10 `unittest` tests, including brute-force cross-checks over multiple lengths and windows. The tests do not execute an upstream implementation or measure performance.

For systems-level prefill/decode and analytical KV-cache sizing, see swa-systems/serving_math.py and the evaluation protocol in swa-systems/README.md.

## 11. Primary sources

The 12 core sources across both topics comprise these four foundation papers and eight systems sources. Exact version and license metadata are preserved in [PROVENANCE.md](PROVENANCE.md).

- **F1 — Albert Q. Jiang et al., “Mistral 7B,” arXiv:2310.06825v1, 2023-10-10.** [Versioned abstract](https://arxiv.org/abs/2310.06825v1); [versioned HTML](https://arxiv.org/html/2310.06825v1). Used for causal SWA, layer-wise propagation, GQA context, and the paper-reported architecture table.
- **F2 — Iz Beltagy, Matthew E. Peters, and Arman Cohan, “Longformer: The Long-Document Transformer,” arXiv:2004.05150v2, 2020-12-02.** [Versioned abstract](https://arxiv.org/abs/2004.05150v2); [versioned HTML](https://arxiv.org/html/2004.05150v2). Used for local/dilated windows, global tokens, complexity, implementation trade-offs, and ablations.
- **F3 — Manzil Zaheer et al., “Big Bird: Transformers for Longer Sequences,” arXiv:2007.14062v2, 2021-01-08.** [Versioned abstract](https://arxiv.org/abs/2007.14062v2); [versioned HTML](https://arxiv.org/html/2007.14062v2). Used for local/random/global sparsity, blockification, expressivity claims, and counterevidence.
- **F4 — Zihang Dai et al., “Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context,” arXiv:1901.02860v3, 2019-06-02.** [Versioned abstract](https://arxiv.org/abs/1901.02860v3); [versioned HTML](https://arxiv.org/html/1901.02860v3). Used for recurrence, relative positions, context fragmentation, and evaluation limitations.

> **Rights caveat — Transformer-XL / F4:** The cited paper displays **CC BY-NC-SA 4.0**. The maintainer elected on 2026-12-21 to retain the original paraphrased recurrence, relative-position, and context-fragmentation discussion with attribution. Noncommercial and share-alike terms may restrict downstream use or adaptation; the archive's MITNC-1.0 license does not relicense the paper. No verbatim paper text, figures, code, checkpoints, or model artifacts are vendored.

License evidence beyond the core set:

- **A1 — Mistral-7B-v0.1 model repository metadata at commit `27d67f1b5f57dc0953326b2601d68371d40ea8da`.** [Pinned model card](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/27d67f1b5f57dc0953326b2601d68371d40ea8da/README.md) and [pinned config](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/27d67f1b5f57dc0953326b2601d68371d40ea8da/config.json). The model card declares `license: apache-2.0`; a root `LICENSE` request at this revision returned “Entry not found.” No weights or tokenizer assets were downloaded or used. See the asset-specific limits in [PROVENANCE.md](PROVENANCE.md#asset-metadata-and-license-scope).

## 12. Evidence and reuse boundary

This is a targeted source map, not a systematic review or a legal opinion. arXiv open access is not treated as a general reuse license. Paper landing-page notices, repository licenses, and model-asset metadata are recorded separately. Numerical results reported by papers remain tied to their authors' setups; the analytical formulas and toy outputs here are original derivations and are not empirical speedups.

The archive contribution-rights and upstream-rights terms are stated in [PROVENANCE.md](PROVENANCE.md#contribution-rights-and-reuse).
