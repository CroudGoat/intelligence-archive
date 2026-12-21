# Foundations of Mechanistic Interpretability

Original research note for the Intelligence Archive, 2026-12-21. It contains
original prose and an original standard-library illustration. No upstream
source code, datasets, weights, checkpoints, figures, or model artifacts are
vendored. Exact source versions, searches, license checks, verification
limits, and test results are recorded in [PROVENANCE.md](PROVENANCE.md).

## Scope and reading guide

Mechanistic interpretability tries to explain **how a model computes its
outputs**, not merely whether a human can attach a label to an activation.
The central questions are:

1. What algorithm or computation is being implemented?
2. Which weights, activations, neurons, features, or circuits implement it?
3. What evidence shows that a component is used, rather than merely present
   or correlated with a label?
4. Under which models, inputs, layers, and training conditions does the
   explanation hold?

This note covers representation foundations: residual-stream activations,
neurons and features, linear representations, superposition, probes, and
sparse dictionary learning. Later causal mediation, activation steering,
circuit tracing, and large-scale SAE training or editing are treated in
related archive topics. The early SAE papers and inference-time intervention
below are included only as boundary cases where representation becomes
intervention; they are not a guide to those later methods.

Citations use the source identifiers **S1–S10**. The source table at the end
contains versioned arXiv links and, where available, versioned arXiv HTML or
  dated HTML links. Claims about a paper are restricted to the setting that
paper actually studied. No model-performance number is needed for the
argument here; the only synthetic numerical example is the explicitly
illustrated case in the final section.

## 1. What mechanistic interpretability aims to explain

A behavioral description says what a model does on a benchmark. A
mechanistic explanation goes further: it identifies a computation, decomposes
that computation into components, and describes how information moves
between those components. A useful account therefore connects **weights**,
**activations**, and **behavior**, rather than stopping at a visualization or
a probe score.

Two case studies show both the promise and the evidentiary problem.

- **Reverse-engineering an algorithm.** Nanda and colleagues studied small
  transformers trained on modular addition. They recovered a Fourier
  multiplication algorithm using trigonometric identities, checked the
  account against activations and weights, and used ablations in Fourier
  space to test its faithfulness. They then defined progress measures to
  study training dynamics [S7]. This is a mechanism for a restricted task
  and model family, not a universal explanation of every instance of
  grokking.
- **Reverse-engineering a circuit.** Olsson and colleagues analyzed
  induction heads, which implement pattern completion such as
  `[A][B] ... [A] -> [B]`. They report strong causal evidence in small
  attention-only models, but mainly correlational evidence for larger models
  with MLPs [S5]. The distinction is essential: discovering a plausible
  circuit is not the same as establishing that it accounts for the behavior
  in every model.

Thus, mechanistic interpretability is both a **representation problem** and
a **causal-computational problem**. A feature direction can describe what is
present; a circuit can describe how information moves; and a causal test can
show that a component affects an output. None of these three statements can
be substituted for the others without qualification.

## 2. Activation, neuron, and feature representations

### 2.1 The residual stream is a communication channel

In a simplified attention-only transformer, a head can be written as

\[
 v_i = W_V x_i, \qquad
 r_i = \sum_j A_{ij} v_j, \qquad
 h_i = W_O r_i ,
\]

where \(x_i\) is the input residual-stream vector, \(A_{ij}\) is the
attention pattern, and \(h_i\) is the head's output write [S3]. A schematic
residual update with attention and MLP writes is

\[
 x^{(\ell+1)} = x^{(\ell)} + a^{(\ell)} + m^{(\ell)} .
\]

Normalization, biases, and implementation details are suppressed in this
last equation; it is not a claim that every transformer has a completely
linear stream. The important distinction is between the **state vector** at
a position and layer and the individual **writes** that contribute to it.
Calling every such vector simply an “embedding” can hide which token,
position, layer, and computation it belongs to.

The residual stream also has no intrinsically privileged basis. If all
matrices interacting with the stream are rotated consistently, the
computation can remain unchanged [S3], [S4]. Consequently, a coordinate in a
particular basis is not automatically a semantic unit.

### 2.2 A neuron is not necessarily a feature

The terms occupy different levels of description:

| Unit | What it denotes | Typical interpretive question | Important caveat |
|---|---|---|---|
| Activation vector | The state at a token position and layer | What information is present here? | It mixes writes and depends on context. |
| Neuron | A coordinate or unit in a particular weight basis | What does this unit respond to and write? | The basis may be arbitrary or polysemantic. |
| Feature direction | A candidate direction or latent in an activation space | Which meaningful component is represented? | Directions need not be orthogonal or unique. |
| Circuit | A set of components and their information flow | How does the computation produce behavior? | A plausible circuit still needs causal and scope checks. |

A useful feature notation is

\[
 a = \sum_k c_k d_k ,
\]

where \(d_k\) is a candidate feature direction and \(c_k\) is its
coefficient. This equation does **not** assume that the directions are
orthogonal, that \(c_k\) is observable without a model, or that there is only
one possible decomposition.

### 2.3 The linear representation hypothesis

The **linear representation hypothesis** has two related parts [S4]:

- **Decomposability:** activations can be described in terms of separately
  understandable features.
- **Linearity:** those features correspond to directions in an activation
  space, so multiple features can be combined by addition.

It is a hypothesis about representation geometry, not a theorem that every
concept is linearly encoded, and not a claim that every neuron should be
monosemantic. A model can contain linearly decodable information without
using that information in the computation being studied.

Marks and Tegmark provide a scoped case study of this idea. Their *Geometry
of Truth* paper examines simple true/false statements in the LLaMA-2 family,
using visualizations, probe transfer, and causal interventions [S6]. It
reports evidence for linear truth/falsehood structure in that setting. The
same paper explicitly limits its conclusions: simple statements cannot
disambiguate truth from closely related properties such as being commonly
believed or verifiable, and the models studied do not establish the claim
for every LLM. The appropriate conclusion is therefore **evidence for a
specific representation in a specific setting**, not a universal theory of
all concepts.

A common probe-like direction is the difference between class-conditional
means:

\[
 \delta = \mu^{+} - \mu^{-}, \qquad s(h) = \delta^{\top} h .
\]

The second equation is simple projection notation introduced here; a
classification rule also needs a threshold or another decision rule. The
difference-in-means direction is a geometric summary of the data, not a
causal estimator by definition. Anisotropy, non-orthogonal features, and
label correlations can change which direction a trained probe selects
[S6].

### 2.4 Superposition and overcomplete representations

Superposition is the proposal that a model can represent more useful
features than it has available dimensions by using non-orthogonal directions
in a high-dimensional space. It is not just the observation that one neuron
responds to two topics. It is a claim about how a collection of features is
packed into a representation, with interference as a possible cost [S4].

Elhage and colleagues' toy model makes the geometry explicit. For a feature
vector \(x\in\mathbb{R}^{n}\), a hidden vector \(h\in\mathbb{R}^{m}\), and
\(W\in\mathbb{R}^{m\times n}\), their linear-output model is

\[
 h = Wx, \qquad
 \hat{x} = W^{\top}h + b = W^{\top}Wx + b ,
\]

while their ReLU-output model is

\[
 \hat{x} = \operatorname{ReLU}(W^{\top}h + b) .
\]

These are the equations of that toy setup, not a general equation for all
transformers [S4]. The columns of \(W\) represent candidate feature
directions. When \(n>m\), an overcomplete collection of directions can be
used, but recovery and computation become more delicate. In the toy
analysis, feature sparsity and the output nonlinearity change the balance
between representing additional features and tolerating interference. The
reported phase changes depend on sparsity and feature importance; they do
not establish that real models always occupy the same regime [S4].

A related dictionary viewpoint is

\[
 \hat a = Dc, \qquad D\in\mathbb{R}^{d\times m},\quad m>d .
\]

When \(m>d\), the coefficients are generally not identifiable from \(a\)
alone. Sparsity, dictionary constraints, and the training distribution may
select a useful solution, but they do not prove that the selected directions
are the model's “true” semantic features.

## 3. Probes: measurements with limited implications

### 3.1 What a linear probe measures

Alain and Bengio introduced linear classifier probes as independently
trained classifiers on frozen intermediate features [S1]. In their
notation, the probe at layer \(k\) is

\[
 f_k(h_k) = \operatorname{softmax}(Wh_k + b) .
\]

The probe does not update the model. Its success measures **linear
separability under the chosen data and probe family**. It does not, by
itself, show that the model reads the same direction, that the direction has
a single meaning, or that changing it will change behavior.

A difference-in-means probe is a particularly simple instance of this
idea. It can be useful because it is optimization-free and easy to compare
across datasets, but it inherits the same limitation: class separation is a
correlational fact about the sampled activations.

### 3.2 Control tasks and selectivity

High probe accuracy has an alternative explanation: the probe itself may
memorize a mapping from inputs to outputs. Hewitt and Liang address this
with **control tasks**, which assign random outputs to word types while
keeping the same input and output spaces as a linguistic task [S2]. A
control task can be learned through probe memorization rather than through
linguistic structure in the representation.

Their operational measure of selectivity is the difference

\[
 S = A_{\mathrm{task}} - A_{\mathrm{control}} ,
\]

where the two accuracies are measured on the corresponding task and
control [S2]. High task accuracy with high control accuracy is a warning
that probe capacity, rather than representation content, may explain the
result. Low control accuracy is useful evidence, but it still does not
establish downstream causal use.

### 3.3 What stronger probe evidence can and cannot add

Transfer to a new dataset, alignment across layers, and agreement between
probe families can make a representation hypothesis more credible. The
*Geometry of Truth* study combines such evidence with interventions [S6].
That combination is stronger than accuracy on one dataset, but the authors'
own scope restrictions matter: simple statements, particular models, and
particular truth-related confounds remain.

The following distinctions should accompany any correlational claim:

| Observation | What it supports | What it does not establish by itself |
|---|---|---|
| High probe accuracy | The label is linearly decodable from these activations on this data | Semantic purity, downstream use, or a causal direction |
| High difference-in-means separation | The class means differ along a direction | That the direction is used by later computation |
| PCA or another visualization | Geometry in the inspected sample | That the visual axes have a unique semantic interpretation |
| Probe transfer across datasets | Some structure generalizes across those datasets | Causal mediation or immunity to shared confounds |
| Activation correlation across models | Similar activation geometry | Identical features, functions, or circuits |
| Sparse dictionary reconstruction | An approximate decomposition under an objective | Complete coverage, monosemanticity, or causal importance |

There are several precise failure modes behind that table:

1. **Probe capacity and memorization.** A sufficiently expressive probe can
   learn the task without the representation supplying the intended
   structure; control tasks expose this possibility [S2].
2. **Dataset confounds.** Topic, style, token identity, frequency, and
   probability can correlate with a label. Cross-dataset transfer helps only
   when those confounds are actually varied.
3. **Decodability is not use.** Information can be present in an activation
   while the downstream network ignores it. The synthetic example below
   makes this distinction exact.
4. **Direction choice is geometry-dependent.** With anisotropic or
   non-orthogonal features, logistic regression, mean differences, and
   other probes can select different directions [S6].
5. **Generalization is not causation.** A probe can generalize across
   datasets and still describe a correlate rather than a mechanism.
6. **Intervention effects need controls.** An activation edit can have
   off-target effects, and a causal effect does not make a direction
   monosemantic. Conversely, a failed intervention does not prove that
   information is absent.
7. **Scope is part of the claim.** Layer, token position, model family,
   training distribution, and task all affect what was measured.

The defensible wording is therefore “this information is linearly
accessible under these conditions,” not “this neuron/feature causes the
behavior,” unless separate causal evidence supports the stronger statement.

## 4. Dictionary learning and sparse autoencoders

### 4.1 The sparse dictionary problem

Cunningham and colleagues formulate the problem as approximating activation
vectors by sparse combinations of unknown dictionary vectors [S8]:

\[
 x_i = \sum_j a_{ij} g_j, \qquad a_i \text{ is sparse} .
\]

Here \(x_i\) is an observed activation, \(g_j\) is a candidate feature
direction, and \(a_{ij}\) is its coefficient. Dictionary learning searches
for directions and coefficients that explain a collection of activations.
Because the dictionary can be overcomplete, reconstruction and sparsity are
useful objectives but not a complete theory of semantic identity.

### 4.2 An exact sparse-autoencoder formulation

In the tied-weight setup of Cunningham et al., an input activation \(x\)
produces coefficients and a reconstruction through [S8]

\[
 c = \operatorname{ReLU}(Mx + b), \qquad
 \hat{x} = M^{\top}c = \sum_i c_i f_i ,
\]

with training objective

\[
 \mathcal{L}(x) =
 \underbrace{\|x-\hat{x}\|_2^2}_{\text{reconstruction}}
 + \underbrace{\alpha\|c\|_1}_{\text{sparsity}} .
\]

The rows \(f_i\) of \(M\) are the dictionary features; the paper normalizes
them row-wise in this setup. The ReLU and the \(\ell_1\) term encourage
sparse coefficients, while the reconstruction term requires the dictionary
to preserve activation information. Other SAE variants use separate encoder
and decoder matrices, different activation functions, or different
normalization; those variants should not be silently substituted into these
equations.

### 4.3 What dictionary evidence does—and does not—show

Cunningham et al. report more interpretable dictionary features and finer
causal localization in their indirect-object-identification experiments
[S8]. Those are empirical results in their models and tasks, not a proof
that every learned feature is monosemantic or causally important. The same
paper reports nonzero reconstruction loss, incomplete information capture,
and difficulties learning robust overcomplete dictionaries in intermediate
MLP layers, including dead features [S8]. Reconstruction error is therefore
a substantive limitation, not a footnote.

Bricken and colleagues provide a complementary one-layer case study. They
inspect feature activation proxies and downstream logit or ablation effects,
and explicitly discuss whether features reflect the model, the data
distribution, or both [S9]. An activation pattern can be dataset-dependent
even when a downstream effect is a property of the model. Both sides need
evidence. Their discussion of feature splitting also means that a feature
can be resolution-dependent: a larger dictionary may divide a coarse
pattern into more specific patterns rather than reveal one fixed unit [S9].

The appropriate interpretation is thus:

- a dictionary is a **candidate coordinate system** for activations;
- an interpretable activation pattern is evidence about that coordinate
  system and the sampled data;
- a downstream effect is evidence about model use;
- completeness, uniqueness, and semantic purity remain separate questions.

### 4.4 Where later causal and SAE methods begin

Inference-Time Intervention (ITI) selects truth-correlated directions using
probes and then shifts activations during inference [S10]. It is a useful
boundary example: an intervention can test whether a direction affects
behavior, while still leaving the semantic meaning of that direction
unclear. The paper itself distinguishes probe accuracy from generation
accuracy and does not claim to explain everything about the intervention's
internal effect [S10].

This note does not provide recipes for activation patching, steering,
circuit tracing, SAE scaling, cross-layer methods, or feature editing.
Those are later causal and SAE-method topics. The foundational question
here is what a probe or dictionary direction could possibly mean before an
intervention is performed.

## 5. An evidence ladder for a mechanistic claim

A strong claim usually needs several kinds of evidence, with different
limits at each step:

| Claim | Useful evidence | Remaining limitation |
|---|---|---|
| Information is present | Frozen-representation probe, correlation, or geometry | Probe capacity, dataset confounds, and lack of downstream use |
| The probe is selective | Control tasks, complexity controls, held-out distributions | Selectivity still does not prove causal use |
| A component is used | Carefully controlled activation or weight interventions | Off-target effects, entanglement, and intervention scope |
| A computation is reverse-engineered | Weight and activation analysis plus component replacement or ablation | The account may apply only to a restricted model and task |
| An explanation is complete | Reconstruction, residual analysis, coverage, and behavioral checks | Completeness is difficult to define and measure |

Causal evidence is not a magic upgrade from correlation to truth. It answers
a different question, and it must be interpreted alongside controls and the
representation hypothesis. Likewise, a dictionary can be useful even when
it is not complete: its value and its limitations should be reported
separately.

## 6. Original standard-library illustration

[`examples/representation_limits.py`](examples/representation_limits.py) is
an original, deterministic teaching example. It uses no third-party packages,
network access, model weights, datasets, or file I/O. From this directory,
run:

```sh
python examples/representation_limits.py
```

The first demonstration constructs four synthetic activations. A
difference-in-means rule reads the first coordinate and predicts the label
perfectly, while the toy downstream readout uses only the second coordinate.
Removing the first coordinate leaves every downstream output unchanged.
This is an exact illustration that **decodability does not imply causal
use**.

The second demonstration uses three directions in two dimensions. The
activation \((1,1)\) can be produced by the coefficient vector \((0,0,1)\)
or by \((1,1,0)\). The assertions check both the identical reconstruction
and the different sparsity of the two explanations. This illustrates
overcomplete non-identifiability; it does not claim that sparsity always
selects the correct semantic feature.

## 7. Primary-source map

The list contains ten strong primary sources. S1–S9 supply the foundational
representation and method background; S10 is explicitly a later causal
boundary case. Dates below are version or publication dates, not claims
about when an idea first appeared.

| ID | Primary source | Exact version and links | Role in this note |
|---|---|---|---|
| S1 | Alain & Bengio, *Understanding intermediate layers using linear classifier probes* | [arXiv v4, 2018-11-22][S1] · [HTML v4][S1-html] | Independent linear probes and linear separability |
| S2 | Hewitt & Liang, *Designing and Interpreting Probes with Control Tasks* | [arXiv v1, 2019-09-08][S2] · [HTML v1][S2-html] | Control tasks, probe capacity, and selectivity |
| S3 | Elhage et al., *A Mathematical Framework for Transformer Circuits* | [dated HTML, 2021-12-22][S3] | Residual-stream writes and attention equations |
| S4 | Elhage et al., *Toy Models of Superposition* | [arXiv v1, 2022-09-21][S4] · [PDF v1][S4-pdf] · [HTML, 2022-09-14][S4-html] | Linear representation hypothesis, superposition, and toy equations |
| S5 | Olsson et al., *In-context Learning and Induction Heads* | [arXiv v1, 2022-09-24][S5] · [PDF v1][S5-pdf] · [HTML, 2022-03-08][S5-html] | Circuit reverse engineering and causal/correlational scope |
| S6 | Marks & Tegmark, *The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets* | [arXiv v3, 2024-08-19][S6] · [HTML v3][S6-html] | Linear structure, difference-in-means, transfer, and scoped causal evidence |
| S7 | Nanda et al., *Progress measures for grokking via mechanistic interpretability* | [arXiv v3, 2023-10-19][S7] · [HTML v3][S7-html] | Algorithm reverse engineering, ablations, and progress measures |
| S8 | Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models* | [arXiv v3, 2023-10-04][S8] · [HTML v3][S8-html] | Sparse dictionary learning, exact SAE equations, and limitations |
| S9 | Bricken et al., *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning* | [dated HTML, 2023-10-04][S9] | Feature decomposition, downstream effects, data/model ambiguity, and feature splitting |
| S10 | Li et al., *Inference-Time Intervention: Eliciting Truthful Answers from a Language Model* | [arXiv v6, 2024-06-26][S10] · [HTML v6][S10-html] | Later causal boundary: probe-derived activation intervention |

## 8. Questions that remain open

- Is linear representation a broad organizing principle, or only a useful
  description for particular features and models? The sources support
  scoped evidence, not a universal law.
- Which decomposition is identifiable when directions are overcomplete?
  Reconstruction and sparsity do not by themselves answer this question.
- Does an interpretable feature have a single meaning across contexts and
  dictionary sizes? Feature splitting and dataset dependence caution against
  assuming so.
- How much of a model does an explanation cover? Reconstruction error,
  behavioral residuals, and causal coverage measure different things.
- When does a causal intervention establish a mechanism rather than an
  off-target effect? Controls, alternative explanations, and scope
  restrictions remain necessary.

These are reasons to make claims more precise, not reasons to discard
probes or dictionaries as useful tools.

[S1]: https://arxiv.org/abs/1610.01644v4
[S1-html]: https://arxiv.org/html/1610.01644v4
[S2]: https://arxiv.org/abs/1909.03368v1
[S2-html]: https://arxiv.org/html/1909.03368v1
[S3]: https://transformer-circuits.pub/2021/framework/index.html
[S4]: https://arxiv.org/abs/2209.10652v1
[S4-pdf]: https://arxiv.org/pdf/2209.10652v1
[S4-html]: https://transformer-circuits.pub/2022/toy_model/index.html
[S5]: https://arxiv.org/abs/2209.11895v1
[S5-pdf]: https://arxiv.org/pdf/2209.11895v1
[S5-html]: https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html
[S6]: https://arxiv.org/abs/2310.06824v3
[S6-html]: https://arxiv.org/html/2310.06824v3
[S7]: https://arxiv.org/abs/2301.05217v3
[S7-html]: https://arxiv.org/html/2301.05217v3
[S8]: https://arxiv.org/abs/2309.08600v3
[S8-html]: https://arxiv.org/html/2309.08600v3
[S9]: https://transformer-circuits.pub/2023/monosemantic-features/index.html
[S10]: https://arxiv.org/abs/2306.03341v6
[S10-html]: https://arxiv.org/html/2306.03341v6
