# Block Attention Residuals and ResFormer

## Scope and name resolution

This note compares two different ideas that are easy to conflate: attention over earlier states **across network depth**, and residual connections inside a Transformer's **value pathway**. It also separates residual learning, residual connections, residual streams, and residual attention. Numerical results below are reports from the cited paper versions, not independent reproductions.

### Names that must not be conflated

| Name | Verified mapping | Status in this note |
|---|---|---|
| AttnRes / Block AttnRes | “Attention Residuals” introduces AttnRes; its blockwise variant is called “Block Attention Residuals” and “Block AttnRes.” | Canonical depth-routing mechanism discussed in Section 2. |
| BAR | In “BARFI-Q: Quantum-Enhanced Block Attention Residual Fusion Framework for Multivariate Time-Series Forecasting in Atom Interferometry,” BAR means “Block Attention Residual.” | A real naming collision, but a different task-specific formulation. See Section 2.5. |
| ResFormer | “Value Residual Learning” introduces ResFormer as a value-residual architecture and SVFormer as a shared-first-value variant. | The residual-stream-relevant meaning used here. No letter-by-letter expansion of ResFormer or SVFormer is asserted because the inspected paper does not supply one. |
| DenseFormer / DWA | “DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging” introduces **Depth-Weighted-Average (DWA)** modules. The paper title uses “Depth Weighted Averaging,” while the abstract defines the operation as “Depth-Weighted-Average.” | A useful contrast: learned depth mixing with input-independent coefficients, not content-dependent depth attention. |
| ResFormer, vision | “ResFormer: Scaling ViTs with Multi-Resolution Training” concerns replicated images at different resolutions and scale-consistent training. | Rejected for this residual-stream topic; it is not the value-residual mechanism. |
| ResFormer, reservoir | “ResFormer: All-Time Reservoir Memory for Long Sequence Classification” concerns reservoir computing plus a Transformer front end. | Rejected for this residual-stream topic; it is a separate architecture and naming collision. |

The canonical AttnRes source uses **Block AttnRes**, not BAR. The inspected source does not define BAR. BARFI-Q does define BAR, but its full initialism should not be guessed: the inspected v1 text explicitly describes Block Attention Residual Fusion with Quantum feature enhancement, while a letter-by-letter expansion of the standalone “I” in BARFI-Q remains unresolved.

> **Rights caveats — AttnRes and HAARES:** The canonical AttnRes paper displays **CC BY-NC-ND 4.0**, and the HAARES paper displays **CC BY-SA 4.0**. The maintainer elected on 2026-12-21 to retain the original paraphrased discussions with these caveats. The archive's MITNC-1.0 license does not relicense either paper; NC/ND and share-alike terms may restrict downstream use or adaptation and require separate rights review. No upstream text, figures, code, datasets, weights, checkpoints, or other artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md).

## 1. Terms, block organization, and the residual stream

### 1.1 Four ideas that are not interchangeable

- **Residual learning** asks a stack to learn a correction relative to an input rather than the whole input-output mapping. The original ResNet formulation is `F(x) + x`, where `F` is the learned residual branch. [S10]
- **A residual connection** is the skip path that carries an earlier state into a later computation. A common recurrence is `x_l = x_{l-1} + f_{l-1}(x_{l-1})`. Unrolled, it becomes `x_l = x_0 + sum_{i<l} f_i(x_i)`, up to index convention.
- **The residual stream** is the sequence of hidden states propagated through those additions. It is a communication channel, not a guarantee that information is preserved unchanged or that its norm is bounded.
- **Residual attention** in this note means a learned mixing operation over earlier residual sources. It does not mean ordinary self-attention over tokens, and it does not mean adding an attention output to a skip path.

A Transformer block and a residual block are not necessarily the same unit. Some papers count attention and MLP as separate residual events; others count a complete Transformer layer. Block counts and block sizes therefore cannot be compared without checking the implementation convention. [S1, S7, S9]

### 1.2 Token attention and depth routing are different axes

Scaled dot-product attention computes a weighted sum of values using query-key compatibility. In a conventional Transformer, those values are token representations and the softmax axis is the sequence. [S11]

$$
\operatorname{Attn}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V.
$$

AttnRes instead puts a softmax over earlier **depth sources**. There is no token-to-token attention matrix in the depth router itself. A depth logit can still vary by token because its key is a token's hidden representation.

Pre-normalization and post-normalization change where normalization sits relative to the skip path:

$$
\text{Pre-LN: } x_l=x_{l-1}+F_l(N(x_{l-1})),\qquad
\text{Post-LN: } x_l=N(x_{l-1}+F_l(x_{l-1})).
$$

Here `N` is normalization, `F_l` is a sublayer, and Pre-LN implementations commonly apply a final normalization as well. These equations clarify organization; they do not prove that a residual stream is bounded. AttnRes's claims about magnitude growth and contribution dilution are empirical and architectural arguments, not universal theorems. [S12, S1]

## 2. Block Attention Residuals / Block AttnRes

### 2.1 Full AttnRes: a learned mixture over depth

Let `s_0` be the embedding and let `s_i` be the output of residual event `i`. The canonical construction scores each source with a learned, layer-specific pseudo-query `q_l`:

$$
k_i=\operatorname{RMSNorm}(s_i),\qquad
\alpha_{l,i}=\operatorname{softmax}_i(q_l^{\top}k_i),\qquad
h_l=\sum_{i<l}\alpha_{l,i}s_i.
$$

Two details matter:

1. The pseudo-query is a learned vector, but the resulting weights are input-dependent because the keys are activations. “Learned query” does not mean “constant routing weights.”
2. Keys and values are the same source vectors in the canonical formulation, with normalization applied to the keys. RMS normalization of keys is distinct from LayerNorm around Transformer sublayers.

The paper also evaluates an input-dependent query projected from the current hidden state. It reports a lower loss in one ablation but a sequential decoding and projection cost. The canonical pseudo-query is intended to permit batched inter-block computation. [S1]

**Initialization is not ordinary residual addition.** Zero-initialized queries produce a uniform softmax, hence an average of the available sources. An ordinary residual recurrence is an unnormalized sum. A zero query therefore does not reproduce the standard residual update exactly; retraining, explicit calibration, or a different loading rule is required. This distinction is also central to the causal-probe evidence in Section 4.1.

### 2.2 Block AttnRes: completed summaries plus a current partial sum

Partition the residual events into `N` contiguous groups `B_1,...,B_N`. To avoid overloading hidden-state notation, let `u_i=f_i(h_i)` be the update produced by event `i`, with `h_{i+1}=h_i+u_i`. For block `B_n`, define the completed summary and the strict partial sum consumed by event `j`:

$$
b_n=\sum_{i\in B_n}u_i,\qquad
b_n^{<j}=\sum_{i\in B_n,\,i<j}u_i .
$$

For event `j`, the available sources are the embedding, completed earlier block summaries, and `b_n^{<j}`. It does not include updates at positions `j` or later. In the paper's indexing, the partial source is written `b_n^{i-1}` for layer `i`, meaning updates through event `i-1`.

Completed-block storage is `O(Nd)`, while including current partial sources gives effective rank between `N` and `N+S` (`S` is block size), rather than a universal `O(Nd)` bound. The paper describes `N=L` as the full-attention endpoint and `N=1` as the standard-residual endpoint in its partition analysis. That endpoint is a partition/loading convention, not a claim that softmax weights equal an unnormalized residual sum; zero-initialized queries still produce an average unless a separate calibration/loading rule is used. [S1]

### 2.3 Training and inference behavior

**Training.** Routing is part of optimization in the canonical from-scratch setup. The paper uses zero-initialized pseudo-queries, activation checkpointing, and cross-stage caching to limit additional storage and pipeline communication. It reports less than 4% end-to-end training overhead with pipeline parallelism and less than 2% inference latency overhead on its typical workloads. Those are author measurements, not portable guarantees; the EEG study in Section 4.2 found much larger costs in a different fine-tuning setting. [S1, S6]

**Inference.** A two-phase schedule batches queries that read completed blocks, then computes sequential reads of the current partial sum. An online-softmax merge combines the two parts without changing the mathematical mixture. Sequence sharding can reduce peak prefill memory, but the benefit depends on tensor parallelism and kernel implementation. Block representations are an additional depth cache; they do not eliminate the ordinary token-level key/value cache required by self-attention. These are author-described, implementation-dependent behaviors, not universal guarantees. [S1]

**Pretrained-model wrapping is not equivalent to training with routing.** A vanilla checkpoint can be loaded into an AttnRes-shaped class by imposing a deterministic recency schedule. Its routing weights then contain no newly learned content-dependent mechanism. The causal-probe paper distinguishes that construction from a checkpoint trained from scratch with routing in the loop. [S5]

### 2.4 Reported evaluation and ablations

AttnRes v1 evaluates five activated-parameter MoE scaling configurations with baseline-selected hyperparameters and approximately eight blocks. Its largest setup uses a 48B-total/3B-activated-parameter Kimi Linear model trained on 1.4T tokens. At the reported 5.6 PFLOP/s-days point, the authors give Block AttnRes validation loss **1.692 versus 1.714** for the baseline and describe this as a **1.25× compute advantage**. They also report matching or outperforming the baseline on every evaluated downstream benchmark. These are results from that training recipe, not independent evidence of a general speedup. [S1]

The ablations are equally important. Input-independent mixing, sigmoid rather than softmax, multi-head depth routing, and removing RMS normalization all degrade the reported results. Very coarse blocks move toward the baseline, while an input-dependent query helps loss but adds projection and sequential-decoding costs. The evidence therefore supports a specific design and budget, not a universal recommendation. [S1]

### 2.5 BARFI-Q's BAR is a related but distinct mechanism

BARFI-Q explicitly expands BAR as “Block Attention Residual.” Its block router pools current and previous block representations, computes compatibility with learned query/key projections, retrieves a projected value, and broadcasts the retrieved vector across tokens:

$$
r_l=\sum_j \operatorname{softmax}_j\left(
\frac{(W_q c_l)^{\top}(W_k b_j)}{\sqrt{d_r}}\right)W_v b_j,
\qquad
u_{l,n}=z_{l,n}+r_l.
$$

This differs from canonical Block AttnRes in these concrete ways:

| Aspect | Canonical Block AttnRes | BARFI-Q's BAR |
|---|---|---|
| Source representation | Per-token/position hidden or block-summary vectors | Pooled block summaries and a pooled current-block query |
| Routing parameters | Layer-specific pseudo-query plus RMS-normalized keys | Learned query, key, and value projections with routing width `d_r` |
| Score and output | Depth softmax over source keys; weighted source vectors | Scaled dot-product depth softmax; retrieved vector broadcast and added to token states |
| Surrounding model | General residual replacement studied at language-model scale | Dual-branch atom-interferometry forecasting with hierarchical fusion, sparse experts, and quantum feature mapping |

BARFI-Q cites AttnRes, so the mechanisms are related. Its forecasting results should not be used as evidence for canonical Block AttnRes, and BAR should not be substituted for the canonical name. [S1, S2]

## 3. ResFormer: value residuals, not depth attention

### 3.1 The relevant paper and mechanism

The residual-stream-relevant source is **Value Residual Learning**, arXiv:2410.17897v5. It introduces ResFormer by adding a skip connection between value vectors while retaining the hidden-state residual pathway. The name ResFormer is used as an architecture name; this note does not invent an acronym expansion.

Let `v_i = x_{i-1} W_i^V` be the current layer's value projection and `v_1 = x_0 W_1^V` the first layer's value projection. For later layers `i>1`, ResFormer forms

$$
\tilde v_i=a_i v_1+b_i v_i,
\qquad
u_i=\operatorname{Attn}(Q_i,K_i,\tilde v_i).
$$

The first layer remains unmodified, \(\tilde v_1=v_1\); equivalently, if the same formula is extended to \(i=1\), its coefficients must satisfy \(a_1+b_1=1\).

The current attention matrix is computed from the current queries and keys and is shared by the mixed values. The hidden-state residual connection remains in place. Coefficients may be fixed or learned, and the paper examines constant, sparse, learnable, and dense variants. A dense variant can draw from multiple earlier value vectors rather than only `v_1`.

This is not a softmax over earlier hidden states. It is a scalar-coefficient skip inside the value pathway, before the current attention operation. [S3]

### 3.2 SVFormer and inference caches

SVFormer goes further by sharing the first layer's value vector across later attention operations. For later layers it can be written conceptually as `u_i = A_i v_1`, where `A_i` is the current layer's attention matrix. Keys and queries are still computed per layer; sharing values does **not** mean sharing all keys and values.

Plain ResFormer still needs its current value projections. SVFormer reduces stored value vectors, and can be combined with grouped-query attention or other cache-reduction methods. Its benefit is therefore a cache/quality trade-off, not a universal inference improvement. [S3]

### 3.3 Training and evaluation evidence

The paper trains Llama-like PreNorm models with SwiGLU and rotary embeddings on a roughly 20B-token SlimPajama subsample, with additional larger-scale runs. Evaluation includes validation loss, WikiText and LAMBADA perplexity, and zero-shot reasoning tasks. The authors report that ResFormer reaches equivalent validation loss with **16.11% fewer parameters** and **20.3% less training data** in their scaling comparisons. These figures apply to their protocol and are not independently reproduced here. [S3]

SVFormer's results are sequence-dependent. In the paper's cache table, SVFormer validation loss is **2.774 versus 2.739** for the baseline at sequence length 2,048, but **2.7485 versus 2.753** at 64,000. The first comparison is worse and the second slightly better; cache reduction cannot be treated as cost-free. [S3]

The paper's ablations also argue against a simple “any skip helps” explanation. An additional hidden-state skip to the embedding was less useful or harmful under some initializations, while value residuals consistently helped in their tested setup. Manually tuned sparse and “plus” variants outperformed the standard learnable variant, showing sensitivity to source selection and coefficients. These are the authors' findings, not proof that value residuals always help. [S3]

### 3.4 Contrast with Block AttnRes and DenseFormer

| Mechanism | What is mixed | What determines the coefficients | Main inference consequence |
|---|---|---|---|
| Block AttnRes | Embedding, completed block summaries, and current partial depth sources | Content-dependent depth softmax over normalized source keys | Additional depth-source storage and routing work |
| ResFormer | First-layer and current value projections | Fixed or trainable scalar coefficients per layer | Current values remain necessary; SVFormer instead shares the first value |
| DenseFormer / DWA | Embedding and outputs of previous Transformer blocks | Learned but input-independent scalar weights; dilation and period sparsify the pattern | Previous block outputs must be available; sparsification reduces routing work |

DenseFormer initializes DWA to the identity and learns `y_i = sum_j alpha_{i,j} x_j`, with `x_i = B_i(y_{i-1})`. Its coefficients are parameters, not functions of the current input. This makes it a useful counterexample to the claim that every cross-depth method is content-adaptive. [S4]

In AttnRes v1's own ablation at 436M activated parameters, the PreNorm baseline and DenseFormer have validation losses of **1.766 and 1.767**, respectively. That result does not contradict every positive DenseFormer result, but it demonstrates that conclusions are recipe-dependent rather than universal. [S1, S4]

## 4. Counterevidence and limits of the evidence

### 4.1 Routing weights are not causal explanations

“When Does Routing Become Interpretable? Causal Probes on Block Attention Residuals” compares a deterministic inference wrapper around a vanilla checkpoint with a Block AttnRes model trained from scratch. The wrapped baseline reproduces a recency schedule and has content-independent weights. The trained model develops structured routing motifs, but the largest average routing-mass slice is not always the largest causal contribution under ablation. [S5]

The authors' limitations are important: synthetic key-value retrieval, two checkpoint regimes, block-level interventions, renormalized pathways rather than information deletion, and modest absolute accuracy. Their result supports causal testing of routing hypotheses; it does not support reading mechanism directly from average attention weights.

### 4.2 Fine-tuning gains and costs are dataset-dependent

“Dataset-Dependent Effects of Cross-Depth Aggregation and Soft-Routed Experts in EEG Foundation Model Fine-Tuning” uses matched protocols and three seeds on FACED, ISRUC, SEED-V, and PhysioNet-MI. AttnRes alone improves mean balanced accuracy on three datasets but lowers it on FACED. Adding the expert stage helps only some datasets and hurts others. [S6]

The same study reports that AttnRes adds 4,800 parameters but incurs **2.11–2.88× runtime** and **1.78–2.67× memory** in its A6000 measurements. The complete model's overhead is larger still. The authors treat three-seed differences as descriptive, note that SEED-V is not subject-disjoint, and lack a parameter-matched dense expert control. Parameter count alone is therefore a poor proxy for systems cost. [S6]

### 4.3 Block compression can lose useful structure and has its own costs

HAARES argues that a completed block summary compresses an ordered sequence of updates. Its half-split detail source is intended to retain early/late information without storing every sublayer output. The reported benefits are depth- and dataset-dependent, and the parent Block AttnRes itself is worse than Standard Residual on TinyStories and Yelp in the 48-layer comparisons. [S7]

At medium width, the authors measure **18.4% more peak memory** and **21.4% more step time** for their unfused fp32 path. They also note validation-based model selection rather than an independent test split and undocumented BPE-split disjointness in part of the preprocessing. These qualifications limit the strength of the follow-up claim. [S7]

DepthBench offers a different warning. In its implementation, eight block boundaries are fixed while block size grows with depth. The authors observe near-zero weight on the running sum during an initial segment—2, 5, and 8 layers at depths 16, 24, and 32—and propose this as a possible explanation for weakened depth scaling. This is an empirical observation in their models, not an architectural theorem. [S9]

### 4.4 A follow-up can improve quality without being efficiency-neutral

“Role-Decoupled Attention Residuals” gives queries and keys one depth route and values a second route. This addresses a shared-Q/K/V constraint in Block AttnRes: matching where to look and deciding what content to retrieve need not be the same decision. Tying the two routes recovers the parent architecture exactly. [S8]

The authors report improvement in all 10 paired comparisons across two scales and five seeds. Mean validation-NLL reductions are **0.0301 at 120M** and **0.0247 at 343M** after 2B training tokens. However, reference measurements show about **10.1% and 8.9% lower throughput**, respectively, and some runs use different fused/reference backends. Their own discussion calls for crossed-backend and longer-horizon studies. The result is promising but bounded, not a new universal state of the art. [S8]

## 5. Implementations and the original executable check

### 5.1 Verified repository pins and license scope

| Repository and commit | Role | Actual license-file finding |
|---|---|---|
| `MoonshotAI/Attention-Residuals` at `85e22310fe5ee860b4a023de312d791de8a5a5e6` | Paper-linked pseudocode and assets | Full tree inspected: no LICENSE or NOTICE; no code license is inferred. |
| `wdlctc/open-attention-residuals` at `83d2b8de82c2fbb981c7decca67d13d9db348da6` | Independent implementation used by the causal-probe study | Full tree inspected: no LICENSE or NOTICE. “Open-source” in the README is not itself a license grant. External checkpoint terms were not reviewed. |
| `Zcchill/Value-Residual-Learning` at `b7d8873683d68f81caa10f3b004b1904d74ff9e5` | README-claimed official ResFormer/SVFormer implementation | Root `LICENSE` is MIT, copyright 2024 Zcchill. Linked datasets, tokenizer, and external models have separate terms. |
| `epfml/DenseFormer` at `c99a623bdb5f6611bf0d37e964c67ecbf15c3c19` | Paper-linked DWA package | Root `LICENSE` is Apache License 2.0, verified at the commit. |
| `keyu-wang-2002/DepthBench` at `988b2e1ff826670b4a422b1646ae4e46390db161` | Paper-linked training/evaluation code | No root license file. Only `pretrain/OLMo-core/LICENSE` (Apache 2.0) was found; it does not automatically license DepthBench's own files or external checkpoints. |
| `ruitian12/resformer` at `33e2c09f6c2cfca264644f0948783ad33c8c8e64` | Implementation of the rejected vision-name collision | Root `LICENSE` is MIT; `image_classification/LICENSE` is Apache 2.0 with a Facebook copyright appendix. The subtree scope requires review rather than a blanket MIT claim. External model-zoo terms were not reviewed. |

No implementation repository was verified in the BARFI-Q v1 source. HAARES, the EEG study, and Role-Decoupled Attention Residuals also lack a verified pin in the inspected sources. The causal-probe paper's anonymous file-sharing link was not treated as an immutable repository; the explicitly cited `wdlctc` codebase was pinned instead.

### 5.2 Original standard-library example

[residual_routes.py](residual_routes.py) is an original algebraic illustration using only Python's standard library. It demonstrates stable softmax, RMS normalization, depth mixtures over caller-supplied sources, and independent value coefficients. The block helper accepts caller-supplied available sources and does not prove causal exclusion of future sources. It is not a Transformer or a reproduction of any upstream code.

Run:

```text
python residual_routes.py
```

The file contains seven `unittest` checks. The expected result is `Ran 7 tests` followed by `OK`.

## 6. Primary source register

The following 12 sources are the evidence base for this note. Exact versioned links are used throughout.

1. **Attention Residuals** — [arXiv:2603.15031v1](https://arxiv.org/abs/2603.15031v1). Canonical AttnRes and Block AttnRes mechanism, infrastructure, and evaluations.
2. **BARFI-Q: Quantum-Enhanced Block Attention Residual Fusion Framework for Multivariate Time-Series Forecasting in Atom Interferometry** — [arXiv:2605.05394v1](https://arxiv.org/abs/2605.05394v1). Verified BAR collision and distinct pooled/projection-based formulation.
3. **Value Residual Learning** — [arXiv:2410.17897v5](https://arxiv.org/abs/2410.17897v5). ResFormer, SVFormer, value-path residuals, training, inference, and evaluations.
4. **DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging** — [arXiv:2402.02622v2](https://arxiv.org/abs/2402.02622v2). Input-independent depth averaging, DWA, dilation, and periodic variants.
5. **When Does Routing Become Interpretable? Causal Probes on Block Attention Residuals** — [arXiv:2606.13168v1](https://arxiv.org/abs/2606.13168v1). Causal counterevidence to interpreting routing mass directly.
6. **Dataset-Dependent Effects of Cross-Depth Aggregation and Soft-Routed Experts in EEG Foundation Model Fine-Tuning** — [arXiv:2609.17886v1](https://arxiv.org/abs/2609.17886v1). Dataset-dependent outcomes and substantial runtime/memory overhead.
7. **HAARES Half-Split Residual Basis Routing for Deep Transformers** — [arXiv:2606.06564v3](https://arxiv.org/abs/2606.06564v3). Block-compression limitations, depth dependence, overhead, and evaluation caveats.
8. **Role-Decoupled Attention Residuals: Separating Matching and Content Retrieval Across Depth** — [arXiv:2608.01075v1](https://arxiv.org/abs/2608.01075v1). Shared-Q/K/V constraint, exact parent recovery, paired results, and backend caveats.
9. **DepthBench: Measuring How Residual Connections Enable More Computational Depth** — [arXiv:2609.32534v1](https://arxiv.org/abs/2609.32534v1). Controlled depth/width evaluation and Block AttnRes hidden-cost analysis.
10. **Deep Residual Learning for Image Recognition** — [arXiv:1512.03385v1](https://arxiv.org/abs/1512.03385v1). Original residual-learning motivation and identity-shortcut formulation.
11. **Attention Is All You Need** — [arXiv:1706.03762v7](https://arxiv.org/abs/1706.03762v7). Scaled dot-product attention, multi-head attention, and Transformer block organization.
12. **On Layer Normalization in the Transformer Architecture** — [arXiv:2002.04745v2](https://arxiv.org/abs/2002.04745v2). Pre-LN/Post-LN organization and optimization analysis.

Rejected name-collision sources and their exact versions are recorded in [PROVENANCE.md](PROVENANCE.md).

## 7. Open questions for maintainer review

- AttnRes and HAARES are retained with explicit NC/ND and ShareAlike caveats; downstream adaptation or commercial use still requires separate rights review.
- The unresolved letter-by-letter mapping of BARFI-Q's standalone “I”; no expansion is guessed.
- The absence of a license file in the canonical AttnRes and independent open-attention-residuals repositories at the inspected pins.
- The absence of verified implementation pins for BARFI-Q, HAARES, the EEG study, and Role-Decoupled Attention Residuals.
- The need for independent reproduction before making universal quality, interpretability, memory, or latency claims.
