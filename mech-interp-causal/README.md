# Causal methods and evaluation in mechanistic interpretability

## Scope and central claim

This note is an original synthesis of causal intervention methods used in mechanistic interpretability and of the evaluation problems they raise. It covers activation and attribution patching, path patching, circuit analysis, the difference between observation and intervention, faithfulness, completeness, minimality, controlled evaluation, and recurring failure modes.

The central distinction is simple but easy to lose: a representation can be informative about an output without being a cause of that output. A causal claim needs an explicit intervention, a computational graph, a patch direction, an input distribution, and a metric. A high probe score, a saliency map, or a correlation between an activation and a label does not by itself supply those ingredients [S2], [S3].

A useful report therefore states all of the following before reporting a score:

- the behavior being explained and the model or checkpoint being analyzed;
- the reference and source/counterfactual input distributions;
- whether nodes, edges, token positions, or complete paths are the units of intervention;
- which values are patched, in which direction, and what is held fixed;
- the corruption, ablation, or resampling rule;
- the output metric, aggregation rule, circuit size, and held-out evaluation.

## 1. From association to intervention

### 1.1 Conditioning is not `do`-operator semantics

A structural causal model assigns mechanisms to variables,

\[
V_i=f_i(\operatorname{pa}(i),U_i).
\]

An intervention `do(X=x)` replaces the mechanism generating `X` with the constant `x`, then propagates that change through the remaining mechanisms. Observational conditioning, `P(Y \mid X=x)`, instead selects observations in which `X=x`; it does not generally remove confounding or select the same distribution of other variables. In general,

\[
P(Y\mid X=x)\ \text{need not equal}\ P(Y\mid \operatorname{do}(X=x)).
\]

For example, if an unobserved `U` influences both `X` and `Y`, observations with `X=x` can have a different distribution of `U` from the distribution used after an intervention. This is a causal-identification issue, not a problem solved by a better correlations plot [S1].

De Lara's analysis also cautions that structural counterfactuals and potential-outcome counterfactuals should not be treated as automatically interchangeable; their equivalence requires explicit assumptions [S1]. Accordingly, this note uses `do`-style interventions on a specified computational graph and does not silently translate them into potential-outcome claims.

### 1.2 Causal abstraction and alignment

Geiger and collaborators formalize a high-level interpretable causal model and an alignment to variables or mechanisms in a low-level network [S2], [S3]. A probe can ask whether a high-level variable is decodable from a representation. An interchange intervention instead asks whether changing the representation to the value it would have under a source input changes the low-level output in the predicted way.

A compact way to express approximate abstraction in the notation of this note is

\[
F(\mathcal A;\mathcal M,\mathcal H)
 = \mathbb E_{\mathbb I\sim\mathbb P}\,
   d\!\left(\tau(\mathcal M_{\mathbb I}),
            \mathcal H_{\omega(\mathbb I)}\right),
\]

where `M` is the low-level model, `H` the high-level model, `τ` an alignment, `ω` a mapping of interventions, `d` a chosen dissimilarity, and `P` a chosen distribution of interventions. The equation makes the evaluation choices visible: changing `d`, `P`, or the aggregation can change the resulting faithfulness score without changing the network [S3]. Behavioral fidelity alone also does not identify the internal causal structure; an input-output model can reproduce behavior while omitting the network's mechanisms [S3].

## 2. Intervention methods

### 2.1 Activation patching and causal tracing

Let `M(x)` denote a full forward pass and let `h_v(x)` be the activation at node `v`, including its layer and token position. For a base input `b` and a source input `s`, define `M_{v\leftarrow s}(b)` as the run on `b` in which `h_v` is overwritten by `h_v(s)` immediately after that node is computed. Other inputs, mechanisms, and activations remain those of the base run unless explicitly patched.

Two useful, direction-sensitive measurements are

\[
\Delta_v(b,s)=d\!\left(M(b),M_{v\leftarrow s}(b)\right),
\qquad
R_v(b,s)=d\!\left(M_{v\leftarrow s}(b),M(s)\right).
\]

Here `Δ` measures how much the patch changes the base output and `R` measures the remaining discrepancy from the source output. Patching a clean value into a corrupted run and patching a corrupted value into a clean run are different experiments; their signs and interpretations must not be mixed [S4], [S5].

Activation patching is also called causal tracing or a form of interchange intervention in parts of the literature. Meng and collaborators used causal interventions to identify decisive hidden states in a factual-recall setting and then tested related weight edits. That case study supports a localized mechanism for the studied factual associations; it does not make every factual association or every model layer universally local [S4]. Zhang and Nanda show why the choice of corruption and evaluation metric can materially change the resulting localization pattern, and they warn about off-distribution corruptions [S5].

A sound activation-patching experiment uses paired runs, caches the intended activation at the intended position, and includes controls such as a no-op patch, a random component, and an all-components patch. The last control is especially useful for detecting metrics that look successful merely because the intervention disrupted the whole network.

### 2.2 Attribution patching and gradient approximations

Attribution patching estimates an intervention effect without performing a separate forward pass for every component. For a scalar loss `ℓ`, a first-order approximation in the notation of this note is

\[
\widehat{\delta}_v
  = (h_v(s)-h_v(b))^{\top}
    \nabla_{h_v}\ell(M(b)).
\]

This is a local Taylor approximation to the loss change associated with replacing `h_v(b)` by `h_v(s)`. Syed, Rager, and Conmy use this idea for edge-level circuit discovery and report benchmark-specific circuit-recovery results; they also show that the approximation can be inaccurate when the interpolation between clean and corrupted activations is nonlinear [S8]. Kramár and collaborators identify additional false-negative mechanisms, including saturation and cancellation between direct and indirect effects, and propose corrections for their setting [S9].

Thus an attribution score is a screening statistic, not automatically an exact causal effect. A large score can reflect a large activation difference or a large local gradient; a small score can occur when a nonlinearity saturates, when indirect effects cancel, or when the relevant computation is distributed across several edges.

Integrated gradients are a related but distinct construction. For a scalar function `f`, path integration gives attributions satisfying, under the usual assumptions,

\[
\sum_j IG_j=f(h(s))-f(h(b)).
\]

This is an **attribution completeness** property: the attributions add up to a specified output difference. It is not **circuit completeness**: it does not show that a selected subgraph contains every causal path, nor does it validate a circuit discovered from those attributions [S3].

### 2.3 Path patching

Path patching makes a localization hypothesis about a set of paths in a computational graph. Let `S` be the hypothesized important paths or nodes, let `x_r` be a reference input, and let `x_c` be a counterfactual or source input. In the construction used by Goldowsky-Dill and collaborators, `G_H(x_r,x_c)` preserves the important part at the reference while substituting values associated with the counterfactual on the unimportant part [S6]. When a shared subgraph feeds multiple consumers, the graph may need to be treeified so that one path can be changed without inadvertently changing another path.

The average unexplained effect is

\[
AUE(H)=\mathbb E_{(x_r,x_c)\sim D}\,
  \delta\!\left(G(x_r),G_H(x_r,x_c)\right),
\]

where `δ` is a chosen nonnegative dissimilarity. The corresponding average total effect and a commonly reported normalized score are

\[
ATE=\mathbb E_{(x_r,x_c)\sim D}\,\delta(G(x_r),G(x_c)),
\qquad
PE=100\left(1-\frac{AUE(H)}{ATE}\right).
\]

These definitions belong to Goldowsky-Dill et al. [S6]. When `ATE` is nonzero, the normalized percentage can be negative when `AUE > ATE`, and the all-paths hypothesis scores 100% by construction. More importantly, low AUE is evidence of **sufficiency on the tested distribution**, not proof of completeness. The paper explicitly notes that a majority of redundant voters can be sufficient even when other voters are omitted, and that averaging can conceal large errors on rare inputs [S6].

Causal scrubbing is a related but more constrained circuit-evaluation family. In the account given by Geiger et al., a treeified network has interventions on connections both inside and outside a proposed circuit; source inputs are resampled, with selected connections constrained to agree on a high-level variable [S3]. This is not interchangeable with zero ablation or with an unconstrained random patch. The high-level alignment and the resampling distribution are part of the claim, and Miller and collaborators show why the resulting task and faithfulness score depend on the ablation methodology [S10].

### 2.4 Circuit analysis

Circuit analysis tries to recover a subgraph that computes a specified behavior. A credible analysis distinguishes:

1. **Component importance:** does an individual node or edge affect an output under a declared intervention?
2. **Sufficiency:** can the selected part reproduce the behavior when the complement is replaced or patched?
3. **Completeness:** are all causally relevant paths represented, rather than merely enough paths to reproduce the output on average?
4. **Minimality:** can no component or edge be removed without sacrificing the declared behavior?
5. **Algorithmic interpretation:** does the recovered subgraph implement a human-understandable algorithm, rather than only matching a benchmark metric?

Olsson and collaborators present induction heads as an example of why evidence strength matters. They report causal evidence for small attention-only models but describe the evidence for larger models with MLPs as correlational [S7]. A circuit name or a visually plausible attention pattern is therefore not a substitute for an intervention test, and a causal result in one architecture does not automatically transfer to another.

## 3. Evaluation criteria

### 3.1 Faithfulness, completeness, and minimality are different claims

| Criterion | Question to answer | A useful test | Essential qualification |
|---|---|---|---|
| Faithfulness | Does the explanation or circuit reproduce the specified behavior or high-level causal variables? | Compare original and abstracted models under declared interventions, using output, high-level-state, or task metrics. | Faithfulness is graded and metric-, distribution-, and ablation-dependent [S3], [S10]. |
| Sufficiency | Are the selected paths enough to mediate the behavior? | Patch or ablate the complement while preserving the selected paths. | A sufficient subset can omit redundant or inactive mechanisms [S6]. |
| Completeness | Are all relevant causal pathways included? | Test omitted paths, complement interventions, and broader or shifted inputs. | Low average error does not establish completeness; rare failures and cancellation matter [S6]. |
| Minimality | Is any proper subset inadequate for the same declared behavior? | Perform leave-one-out and joint subset tests, then compare circuit sizes under a fixed metric. | Redundancy, synergy, saturation, and the choice of ablation can change the answer [S6], [S10]. |

These criteria should be reported together rather than collapsed into one “circuit quality” number. In particular, a small circuit with good average task performance may be sufficient and even minimal for that metric while still incomplete for a broader behavior.

### 3.2 Why the ablation method is part of the claim

Miller, Chughtai, and Saunders show that apparently small changes to ablation methodology can substantially change circuit-faithfulness measurements [S10]. Their conclusion is not that all circuit evaluation is meaningless. It is that a score must name the intervention that defines it: zero, mean, random, resampling, edge, node, or path ablation can induce different tasks and different apparent circuits.

This also limits comparisons against a “ground truth” circuit discovered with another methodology. Agreement with such a reference can measure shared methodological choices rather than independent mechanistic truth [S10]. A controlled evaluation should therefore publish the complete intervention protocol alongside the circuit.

### 3.3 Formal guarantees are useful, but narrow

Gross and collaborators prototype the use of mechanistic interpretations to derive compact formal performance guarantees for small transformers [S11]. Their work connects mechanistic understanding with tighter bounds in the studied prototypes, while identifying compounding structureless errors as a challenge. This is evidence that mechanistic analysis can support formal reasoning in restricted settings; it is not a general certificate that a discovered circuit is complete, minimal, or transferable [S11].

### 3.4 A controlled evaluation protocol

A reproducible evaluation should follow this sequence:

1. **Specify the claim.** Name the behavior, output variable, high-level variable, or algorithm to be explained.
2. **Specify the distribution.** Define reference inputs, source inputs, pairing, preprocessing, and any held-out split. Do not treat a convenience sample as the full input distribution [S6].
3. **Specify the graph.** State the node/edge granularity, token positions, shared residual-stream operations, and whether the graph is treeified.
4. **Specify the intervention.** Record patch direction, source values, corruption or resampling rule, and exactly what is frozen.
5. **Specify the metric.** Choose output probability, logit difference, KL divergence, loss, high-level-state agreement, or another declared quantity. Report per-example distributions as well as means; use worst-case summaries when rare failures matter [S5], [S6], [S9].
6. **Run controls.** Include no-op, random-component, zero/mean/resampling, and all-component controls where appropriate. Compare against the full model and the completely ablated model.
7. **Test interactions.** Use joint patches, complement patches, and leave-one-out tests instead of inferring joint behavior from independent scores [S8], [S9].
8. **Validate out of sample.** Hold out prompts or tasks, vary the corruption rule, and report uncertainty and failures. Do not compare faithfulness numbers across different ablation methods as though they were the same quantity [S10].

Numerical results should always carry their sample, metric, intervention, and uncertainty context. A benchmark-specific comparison is not a universal ranking of methods.

## 4. Common failure modes and diagnostics

| Failure mode | Why it produces a misleading conclusion | Diagnostic or safeguard |
|---|---|---|
| Decodability mistaken for causation | A probe can read a variable that the network does not use causally. | Follow probing with interchange or activation interventions [S2]. |
| Off-distribution corruption | Noise or zeroing can create activations unlike training data and change the computation being measured. | Prefer valid counterfactual prompts where possible; compare corruption rules [S5]. |
| Patch-direction or cache error | Clean-to-corrupted and corrupted-to-clean experiments answer different questions; a wrong token or layer cache can leak information. | Log run identities, positions, and patch direction; include no-op controls [S5]. |
| Shared-path leakage | Changing a shared residual-stream or subtree value can alter more than the intended path. | Treeify or otherwise duplicate shared computations; test complement patches [S6]. |
| Saturation and vanishing gradients | A large activation change can have little local gradient, causing a false negative in attribution. | Verify with exact patches and consider pre-activation or alternative interventions [S9]. |
| First-order approximation error | Nonlinear interpolation can make an attribution score overestimate or underestimate an exact effect. | Compare attribution rankings with exact patching on a held-out subset [S8]. |
| Cancellation across examples | Positive and negative effects can cancel in an average, hiding an important component. | Report absolute per-example effects, signed effects separately, quantiles, and worst cases [S6], [S9]. |
| Redundancy and synergy | One component can look unimportant alone while several jointly matter; another can look sufficient although it is not complete. | Use joint and leave-one-out interventions; do not infer minimality from one patch [S6]. |
| Incomplete circuit | A selected subgraph reproduces the average output but omits other mechanisms. | Test omitted paths and broader distributions; distinguish sufficiency from completeness [S6]. |
| Metric or denominator artifact | A loss or probability metric can reward a trivial disruption or hide negative components. | Use multiple declared metrics and inspect the total-effect denominator [S5], [S6]. |
| Greedy-search overfitting | Searching many hypotheses on the evaluation set can select a circuit that fits that set. | Hold out hypotheses and tasks; report search budget and selection procedure [S6], [S10]. |
| Circular ground truth | A reference circuit discovered with one ablation is used to evaluate another. | Treat reference circuits as methodology-specific and use independent interventions [S10]. |
| Distribution or architecture shift | A mechanism that is causal in one setting may be correlational or absent in another. | Test held-out prompts, tasks, architectures, and training checkpoints [S7], [S10]. |
| Unvalidated high-level alignment | Causal scrubbing or abstraction can inherit an incorrect mapping between low- and high-level variables. | Test the alignment itself under multiple interventions and report its assumptions [S3]. |

## 5. Established methods versus open evaluation problems

### Established within the cited scope

- Explicit interventions on a computational graph provide stronger evidence than observational association alone [S1], [S2].
- Activation patching, path patching, interchange interventions, and constrained resampling provide concrete ways to test localization hypotheses [S3], [S4], [S6].
- First-order attribution is useful as a scalable screen when its approximation error is checked [S8], [S9].
- Graded faithfulness can be defined by explicitly choosing a similarity measure, intervention distribution, and aggregation [S3].
- Mechanistic interpretations can support formal performance proofs in restricted prototype settings [S11].

### Open evaluation problems

- There is no generally accepted, ablation-independent definition of the true circuit or of a unique minimal circuit [S10].
- Completeness and minimality remain difficult under redundancy, synergy, saturation, and distribution shift [S6], [S9].
- Automated discovery needs better calibrated false-negative and false-positive analysis, not only benchmark recovery scores [S8], [S9].
- Transfer across tasks, architectures, checkpoints, and input distributions is not established by a single successful case study [S6], [S7].
- The causal units and alignments used by an explanation still need validation; behavioral fidelity and human interpretability are not identical [S3], [S11].
- Structural and potential-outcome counterfactual claims require explicit assumptions rather than notational convenience [S1].

## 6. Runnable original illustration

[`intervention_demo.py`](intervention_demo.py) is a standard-library-only, self-testing toy graph. It uses no downloads, weights, datasets, or upstream code. The graph is

\[
h_1=xz,\qquad h_2=x(1-z),\qquad y=h_1+h_2+h_1h_2.
\]

The base input is `(x,z)=(2,1)` and the source input is `(2,0)`. A patch replaces selected hidden values after computation while leaving the other hidden value and the output mechanism fixed. Running `python intervention_demo.py` produces:

| Run | `h1` | `h2` | `y` |
|---|---:|---:|---:|
| base | 2 | 0 | 2 |
| source | 0 | 2 | 2 |
| patch `h1` only | 0 | 0 | 0 |
| patch `h2` only | 2 | 2 | 8 |
| patch both | 0 | 2 | 2 |

The base and source outputs are both `2`, so an output-only comparison misses the internal rewiring. The two single-patch output changes are `-2` and `+6`, whose sum is `4`, whereas the joint patch changes the output by `0`. This illustrates why independent effects need not add and why joint interventions matter. It is an original arithmetic illustration, not an empirical claim about a language model.

## 7. Primary sources

The links below pin the exact arXiv versions used for this note. License observations and verification limits are recorded in [PROVENANCE.md](PROVENANCE.md).

| Key | Source and exact version | Role in this note | Pinned links |
|---|---|---|---|
| S1 | Lucas De Lara, *A clarification on the links between potential outcomes and do-interventions*, arXiv:2309.05997v4, 2024-12-16 | Causal semantics and counterfactual assumptions | [arXiv](https://arxiv.org/abs/2309.05997v4) · [HTML](https://arxiv.org/html/2309.05997v4) |
| S2 | Atticus Geiger, Hanson Lu, Thomas Icard, Christopher Potts, *Causal Abstractions of Neural Networks*, arXiv:2106.02997v2, 2021-10-27 | Alignment, probes, and interchange interventions | [arXiv](https://arxiv.org/abs/2106.02997v2) · [HTML](https://arxiv.org/html/2106.02997v2) |
| S3 | Atticus Geiger et al., *Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability*, arXiv:2301.04709v4, 2025-05-08 | Graded faithfulness and a common causal language for methods | [arXiv](https://arxiv.org/abs/2301.04709v4) · [HTML](https://arxiv.org/html/2301.04709v4) |
| S4 | Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov, *Locating and Editing Factual Associations in GPT*, arXiv:2202.05262v5, 2023-01-13 | Activation patching and causal tracing case study | [arXiv](https://arxiv.org/abs/2202.05262v5) · [HTML](https://arxiv.org/html/2202.05262v5) |
| S5 | Fred Zhang and Neel Nanda, *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*, arXiv:2309.16042v2, 2024-01-17 | Corruption, metrics, and best practices | [arXiv](https://arxiv.org/abs/2309.16042v2) · [HTML](https://arxiv.org/html/2309.16042v2) |
| S6 | Nicholas Goldowsky-Dill, Chris MacLeod, Lucas Sato, Aryaman Arora, *Localizing Model Behavior with Path Patching*, arXiv:2304.05969v2, 2023-05-16 | Path hypotheses, AUE/ATE, sufficiency, and limitations | [arXiv](https://arxiv.org/abs/2304.05969v2) · [HTML](https://arxiv.org/html/2304.05969v2) |
| S7 | Catherine Olsson et al., *In-context Learning and Induction Heads*, arXiv:2209.11895v1, 2022-09-24 | Circuit evidence and the causal/correlational distinction | [arXiv](https://arxiv.org/abs/2209.11895v1) |
| S8 | Aaquib Syed, Can Rager, Arthur Conmy, *Attribution Patching Outperforms Automated Circuit Discovery*, arXiv:2310.10348v2, 2023-11-20 | First-order edge attribution and approximation error | [arXiv](https://arxiv.org/abs/2310.10348v2) · [HTML](https://arxiv.org/html/2310.10348v2) |
| S9 | János Kramár, Tom Lieberum, Rohin Shah, Neel Nanda, *AtP\*: An efficient and scalable method for localizing LLM behaviour to components*, arXiv:2403.00745v1, 2024-03-01 | Attribution failure modes and corrections | [arXiv](https://arxiv.org/abs/2403.00745v1) · [HTML](https://arxiv.org/html/2403.00745v1) |
| S10 | Joseph Miller, Bilal Chughtai, William Saunders, *Transformer Circuit Faithfulness Metrics are not Robust*, arXiv:2407.08734v1, 2024-07-11 | Ablation-dependent faithfulness and circuit claims | [arXiv](https://arxiv.org/abs/2407.08734v1) · [HTML](https://arxiv.org/html/2407.08734v1) |
| S11 | Jason Gross et al., *Compact Proofs of Model Performance via Mechanistic Interpretability*, arXiv:2406.11779v14, 2024-12-24 | Formal performance guarantees and compounding errors | [arXiv](https://arxiv.org/abs/2406.11779v14) |

[S1]: https://arxiv.org/abs/2309.05997v4
[S2]: https://arxiv.org/abs/2106.02997v2
[S3]: https://arxiv.org/abs/2301.04709v4
[S4]: https://arxiv.org/abs/2202.05262v5
[S5]: https://arxiv.org/abs/2309.16042v2
[S6]: https://arxiv.org/abs/2304.05969v2
[S7]: https://arxiv.org/abs/2209.11895v1
[S8]: https://arxiv.org/abs/2310.10348v2
[S9]: https://arxiv.org/abs/2403.00745v1
[S10]: https://arxiv.org/abs/2407.08734v1
[S11]: https://arxiv.org/abs/2406.11779v14
