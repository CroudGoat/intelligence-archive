# Scalable sparse autoencoders and automated mechanistic interpretability

## Purpose and scope

This note is an original research synthesis about **scaling sparse dictionary learning** and **automating the interpretation of its features**. It concentrates on the problems created by large dictionaries: optimization, dead or split features, sparsity–fidelity trade-offs, feature retrieval, machine-written labels, and evaluation. Cross-layer transcoders are included because they change what is being reconstructed and can expose structure that a same-site autoencoder cannot.

The foundational autoencoder paper is cited only to anchor notation. This note does not attempt to duplicate a separate survey of foundational techniques or causal-feature agents. It also does not reproduce upstream code, prose, figures, datasets, weights, checkpoints, or other artifacts. The small program linked below is newly written and uses only the Python standard library.

### Evidence conventions

- **Authors’ result** means a claim reported by the cited paper in the pinned version. It is not a claim independently replicated for this note.
- **External counterevidence** means a result from another primary study. It is useful evidence, but it is still the other authors’ empirical result, not a replication performed here.
- **Original derivation or synthesis** means a mathematical restatement or implication written for this note. It is not presented as a new empirical finding.
- **Toy result** means output from the included deterministic illustration. It says nothing about the quality of a trained SAE.

Numerical results are reported only with their source and experimental qualification. No numerical performance claim is made on the basis of a search snippet alone.

Here, “independent evidence” means evidence from a different primary study, not independent replication. [S9] and [S11] provide external methodological and counterevidence, while [S10] provides a separate threat-model study. No independent experimental replication was performed for this note; the original derivations and toy program are not substitutes for one.

## Executive summary

1. A sparse autoencoder (SAE) is an overcomplete dictionary with a sparse inference step, not a guarantee of monosemantic or causal features. Larger dictionaries can improve reconstruction and resolution, but also increase optimization, storage, labeling, splitting, and absorption problems.
2. The choice of activation and sparsity penalty changes training dynamics. L1 regularization can shrink magnitudes; TopK directly controls a per-example sparsity budget; gated and JumpReLU variants separate selection from magnitude estimation or introduce a differentiable estimate for a discontinuous objective.
3. Reconstruction and activation sparsity are necessary diagnostics, not sufficient evidence of interpretability. Automated labels can be useful hypotheses while remaining wrong, non-unique, judge-dependent, or insensitive to whether a model was actually trained.
4. Transcoders approximate a component’s input-to-output computation. They can support cross-layer attribution factorization, but their approximations, attention treatment, and evaluation still need scrutiny.
5. A credible evaluation is a portfolio: held-out reconstruction and downstream behavior, supervised references where available, randomized null models, natural-prevalence controls, human audit, and causal tests when feasible. No single scalar score should decide whether a dictionary is useful.

## 1. Objectives and notation

### 1.1 A compact SAE model

Let \(x\in\mathbb{R}^{d}\) be a centered activation at one model site, and let \(D\in\mathbb{R}^{d\times m}\) be a decoder whose columns are candidate feature directions. Usually \(m>d\), so the dictionary is overcomplete. Write

\[
 z=W x,\qquad f=g(z),\qquad \widehat{x}=D f,
\]

where \(W\in\mathbb{R}^{m\times d}\) is an encoder and \(g\) is an activation or selection rule. A generic training objective is

\[
 \mathcal{L}(x)=\underbrace{\|x-Df\|_2^2}_{\text{reconstruction}}
 +\lambda\,\underbrace{\Omega(f)}_{\text{sparsity or selection regularizer}}.
\]

This is an original compact notation for the family studied in [S1], [S2], [S3], and [S4]. The decoder columns are candidate directions; the encoder determines which directions are used and, in many variants, their coefficients. Neither object is automatically a semantic concept.

Overcompleteness allows more candidate directions than activation coordinates. When \(m\gg d\), reconstruction can become easier without the features becoming more meaningful. Decoder normalization also matters: otherwise one can rescale an encoder output and inverse-rescale a decoder column to change the apparent sparsity penalty without changing the reconstruction.

### 1.2 L1, TopK, and magnitude shrinkage

With \(\Omega(f)=\|f\|_1\), the objective is differentiable almost everywhere but encourages small coefficients as well as few coefficients. A small original derivation shows the shrinkage mechanism. For one active feature with unit decoder direction \(d\), let \(r=d^\top x\). Along that direction, consider

\[
 (r-f)^2+\lambda f,\qquad f\ge 0.
\]

The stationary point is \(f=r-\lambda/2\), projected onto nonnegative values:

\[
 f^\star=\max\{0,r-\lambda/2\}.
\]

Thus the penalty can reduce a coefficient even when the feature should be present. This is a scalar illustration of the shrinkage discussed by [S3] and [S2], not a complete multifeature training analysis.

TopK instead chooses a set \(S_k(z)\) containing the \(k\) largest encoder preactivations and sets the other coefficients to zero. In its simplest nonnegative form,

\[
 f_j=\max(z_j,0)\,\mathbf{1}[j\in S_k(z)].
\]

The reconstruction loss can then be optimized without an L1 term, and the per-example sparsity budget is directly controlled: at most \(k\) features remain after any positivity rule. This addresses one source of shrinkage, but it does not make the selection differentiable, guarantee that every latent is used, or establish semantic quality. [S2] studies this trade-off and the associated dead-latent problem.

### 1.3 Gated and JumpReLU variants

A **gated SAE** separates a selection preactivation from a magnitude preactivation. In a simplified schematic,

\[
 \pi_g=W_gx+b_g,\qquad \pi_m=W_mx+b_m,\qquad
 a=\mathbf{1}[\pi_g>0],\qquad m=\operatorname{ReLU}(\pi_m),
\]
\[
 f=a\odot m,\qquad \widehat{x}=Df.
\]

The selection and magnitude pathways can therefore have different roles. A compact restatement of the training idea is reconstruction loss plus an L1 penalty on the rectified selection preactivation, plus an auxiliary reconstruction through a frozen decoder. The auxiliary term supplies a learning signal to the selection pathway; the exact weight tying and stop-gradient details are in [S3]. The authors report improved reconstruction–sparsity behavior in their experiments, including reduced shrinkage; those are their results under their model and hyperparameter settings, not a universal guarantee.

A **JumpReLU SAE** uses a discontinuous forward rule of the form

\[
 f_j=\operatorname{ReLU}(z_j)\,\mathbf{1}[z_j>\theta_j],
\]

for a positive threshold \(\theta_j\). The threshold can be learned, and the number of active features can be regularized more directly than through an L1 proxy. Because the per-example loss is discontinuous in the threshold, [S4] derives and uses a straight-through/kernel-density estimate for the gradient of the **expected** loss. It is important not to describe the forward pass as ordinarily differentiable: the training signal is an estimate of a population gradient. The paper’s authors report fidelity and interpretability comparisons on particular Gemma 2 settings; this note does not independently reproduce those comparisons.

### 1.4 What a transcoder reconstructs

For a component such as an MLP sublayer, let \(u\) be its input and \(y=C(u)\) its output. A transcoder approximates the component rather than merely reconstructing the component’s input:

\[
 z=\operatorname{ReLU}(W_eu+b_e),\qquad
 \widehat{y}=W_dz+b_d,
\]
\[
 \mathcal{L}_{TC}(u)=\|C(u)-\widehat{y}\|_2^2+\lambda\|z\|_1.
\]

This distinction is the basis of [S6]. A same-site SAE asks whether \(x\) can be reconstructed from a sparse code; a transcoder asks whether a component’s output can be predicted from a sparse code of its input. The former can describe a representation, while the latter can describe a computation. Neither question alone proves that the learned features are the unique causal units of the model.

Under a linearized transcoder pathway, [S6] reports a useful factorization for a feature \(i\) in an earlier transcoder and feature \(j\) in a later one:

\[
 \text{contribution}_{i\to j}\approx z_i(u)\,(d_i^\top e_j),
\]

where \(d_i\) is an earlier decoder vector and \(e_j\) is a later encoder vector. The first factor is input-dependent; the second can be computed from weights. This is a schematic restatement of their attribution argument. It depends on the transcoder approximation and on the treatment of intervening computations, especially attention; it is not a general theorem for an arbitrary transformer.

## 2. Training dynamics and scaling

### 2.1 Dead latents are an optimization problem

A latent that never crosses its selection threshold can receive no useful forward contribution and, in some parameterizations, no useful gradient. As dictionary width grows, this can leave a substantial unused portion of the dictionary. [S2] identifies dead latents as a scaling obstacle and studies encoder initialization and an auxiliary loss that lets dead latents reconstruct residual error.

The abstract reports a 16-million-latent autoencoder trained on 40 billion tokens. In the methods discussion, the authors report 7% dead latents in their largest 16-million-latent autoencoder under their particular dead-latent criterion and mitigations. Those numbers describe their experimental settings and definition of “dead”; they are not a general bound for other SAEs. The broader lesson is to monitor usage over time and to distinguish a permanently unused latent from one that is rare but useful.

Other details that can affect dynamics include activation normalization, decoder norm constraints, learning rate, batch size, auxiliary losses, weight averaging, and the model site. A comparison of two architectures should therefore include their training protocol, not just a final loss value.

### 2.2 Scaling laws need a meaningful comparison

[S2] reports power-law-like scaling under particular compute and convergence protocols. It also cautions that comparing reconstruction MSE across different dictionary widths can be misleading: a wider dictionary has a looser information bottleneck, so lower MSE does not by itself establish a better interpretability method.

A useful scaling experiment should report at least:

- dictionary width and expansion ratio \(m/d\);
- per-example active count and the full activation-frequency distribution;
- reconstruction error at matched sparsity, and downstream loss where possible;
- dead-latent fraction and feature splitting/absorption diagnostics;
- held-out, rather than only training, activations;
- multiple seeds and a stated data/site distribution.

The authors’ scaling curves are evidence for their setup. They do not imply that every larger SAE will produce more monosemantic or more causally relevant features.

### 2.3 Feature splitting and absorption

As width increases, a broad concept can split into several narrower latents. [S5] additionally describes **feature absorption**: a more specific feature can absorb a broader co-occurring direction, reducing the number of active latents while preserving much of the reconstruction. For example, if a parent direction \(p\) usually appears with a child direction \(c\), a latent representing approximately \(p+c\) may reconstruct their joint occurrence with one activation instead of two. When \(p\) occurs alone, however, that latent may fail to fire, producing false negatives for the parent interpretation.

This is an authors’ mechanism supported by toy models and LLM experiments in [S5]. It is also consistent with the feature-over-splitting observations in [S9]. The practical warning is that a visually interpretable latent can have an incomplete activation distribution. Width and sparsity adjustments alone are not a general solution; hierarchical or structured dictionary objectives are an active research direction.

### 2.4 Sparsity is not one number

The following quantities answer different questions:

- **\(L_0\):** how many coefficients are nonzero for one example;
- **\(L_1\):** total activation magnitude, which also depends on scale;
- **activation frequency:** how often a latent fires across a dataset;
- **effective support:** a magnitude-weighted measure of how concentrated an activation or effect is;
- **semantic sparsity:** whether a feature has a concise, correct description, which is not measured by any of the preceding quantities alone.

For nonzero nonnegative \(f\) with \(k\) nonzero entries, Cauchy–Schwarz gives

\[
 \left(\frac{\|f\|_1}{\|f\|_2}\right)^2\le k.
\]

Equality occurs when the nonzero magnitudes are equal. A smaller value indicates concentration, but it does not tell us whether the corresponding features are interpretable. Related effect-sparsity metrics can be applied to downstream logit differences; those should not be confused with activation sparsity.

## 3. Feature extraction at scale

### 3.1 Expansion creates both opportunity and burden

Increasing \(m\) can provide more candidate directions and finer distinctions. It also increases the encoder/decoder matrix sizes and the number of features requiring retrieval, explanation, auditing, and storage. Two different costs must be tracked:

\[
 \text{representation cost}\approx O(md),\qquad
 \text{interpretation cost grows with the number of features to inspect}.
\]

These are complexity observations, not measurements of any particular implementation. A large dictionary can be valuable only if the additional features are used and validated rather than merely adding unlabeled entries.

A practical extraction workflow is:

1. Choose a layer and site (for example, residual, MLP input, or MLP output) and justify the choice for the question.
2. Collect a representative activation sample and fix its normalization and token-reduction rule.
3. Train several widths/sparsity settings and seeds; record dead latents and reconstruction–sparsity frontiers.
4. Retrieve candidates using activation statistics and controlled prompt groups, not only the largest activations.
5. Generate and test explanations with negative controls and held-out examples.
6. Validate selected features with supervised references or interventions when the question requires causal or task-specific claims.

### 3.2 Transcoders and cross-layer methods

Transcoders are relevant when the question is “which computation connects these features?” rather than “which direction reconstructs this activation?” [S6] uses them to approximate MLP sublayers and to factorize feature-to-feature attribution. [S7] compares transcoder and SAE features on the same model/data and reports greater interpretability for transcoder features, plus lower reconstruction loss for its skip-transcoder variant without an interpretability effect in that study. Those are authors’ comparative claims; the sample, training settings, and metrics matter, and this note does not independently verify them.

The limitations are equally important. [S6] treats attention patterns as fixed in its circuit-analysis method and reports only a limited set of qualitative circuit case studies. A faithful local approximation can still omit important computation, and errors can compound across layers. Cross-layer claims should therefore include an error budget and an explicit statement of which components were frozen or approximated.

| Method | Learning target | Main advantage | Main caution |
|---|---|---|---|
| Same-site SAE | Reconstruct an activation at one site | Direct sparse representation of that site | Reconstruction need not identify computation or semantics |
| Gated/JumpReLU SAE | Reconstruct with alternative selection/magnitude rules | Can reduce shrinkage and control sparsity more directly | Discontinuous selection and auxiliary training need validation |
| Transcoder | Predict a component output from its input | Can model cross-layer computation and factorize attribution | Approximation error, attention handling, and compounding error |

## 4. Automated interpretation and labeling

### 4.1 From a label to an experiment

A one-shot explanation can be a useful initial hypothesis, but it is not yet evidence that the hypothesis is correct. A more robust automated pipeline is:

1. **Retrieve:** find candidate features using activation enrichment, statistical separability, or prompt-group structure.
2. **Propose:** generate several competing descriptions from high-activation examples and matched low-activation controls.
3. **Test:** evaluate each description on held-out prompts, counterexamples, and controls at the feature’s natural activation prevalence.
4. **Revise:** use failures to propose narrower or alternative hypotheses; retain multiple labels when the evidence supports polysemy.
5. **Audit:** record the model, prompts, metric definitions, judge, and iteration history; ask a human to inspect a sample.
6. **Intervene cautiously:** use activation or output interventions when the claim is causal, and distinguish correlation from functional contribution.

[S12] implements an agent version of this idea. Its FeatureExplainer maintains competing hypotheses and uses targeted prompt controls and a multi-metric evaluation; its FeatureFinder constructs an activation matrix for labeled prompt groups, applies dimensionality reduction and nearest-neighbor/graph methods, and uses statistical enrichment with multiple-testing correction and effect-size filters. The authors report improvement over one-shot auto-interpretation on their Gemma 2 and weight-sparse MLP experiments and provide audit traces. Their own limitations are consequential: the discovery stage requires labeled prompt groups, refinement is not guaranteed to converge monotonically, quality depends on the generating LLM, and each refinement requires additional model calls. The paper is a single-version preprint, so its claims should be read with those restrictions.

### 4.2 Evaluator robustness is part of interpretation

[S10] presents a simple injection proof-of-concept for model-graded evaluations and discusses how similar information channels could affect an automated-interpretability pipeline. The authors explicitly limit the claim: they show a simple attack possibility, not that current models can reliably hide instructions in every automated-interpretability system. It is therefore a threat model and a reason for controls, not evidence that all automated labels are compromised.

A sound evaluation should separate:

- the model being interpreted;
- the model generating an explanation;
- the model simulating or scoring that explanation;
- any human reviewer.

If one model both proposes and judges its own explanation, correlated errors and prompt-injection channels become harder to detect. Independent judges, held-out test cases, and adversarial controls are useful safeguards, although they do not eliminate the problem.

### 4.3 Randomized null models are essential

[S11] trains SAEs on trained and randomly initialized transformers and reports that, in many settings, aggregate auto-interpretability and reconstruction metrics can be similar. The authors explicitly do **not** claim that SAEs fail to capture information in trained transformers; their conclusion is narrower: high aggregate scores do not by themselves prove that learned, computationally relevant features were recovered.

This is external counterevidence to a naïve reading of auto-interpretability scores, not a replication by this note. It motivates randomized-transformer controls and measures of feature abstractness or downstream relevance. A feature can be explained well because the input data or architecture has simple structure even when the network weights are random. Conversely, a poor aggregate score does not prove that every individual feature is useless.

### 4.4 Prevalence and label evaluation

For a binary feature detector, precision and recall are

\[
 \mathrm{Precision}=\frac{TP}{TP+FP},\qquad
 \mathrm{Recall}=\frac{TP}{TP+FN}.
\]

A balanced or artificially enriched test set can make a description look strong while hiding many false positives at natural prevalence. Evaluation should report the test distribution, positive/negative sampling rule, and confusion counts, not just an aggregate score. This is a general statistical point; no numerical performance claim is made here.

## 5. Evaluation and benchmarking

### 5.1 A portfolio, not a single leaderboard

| Evaluation | What it can establish | Important failure mode |
|---|---|---|
| Reconstruction MSE or downstream loss recovered | Activation/output fidelity under a specified intervention | Can reward dense or semantically unclear codes |
| \(L_0\), activation frequency, effective support | How sparse or concentrated activations are | Says little about meaning or causality |
| Automated explanation detection/scoring | Whether a description predicts held-out activations under a judge/protocol | judge bias, prevalence shift, injection, random-model structure |
| Sparse probing and supervised dictionaries | Isolation of prespecified task attributes | Ground-truth availability and subjective ontology |
| Sufficiency, necessity, and controllability tests | Task-relevant reconstruction or feature control | Limited to chosen tasks/models; interventions can have side effects |
| Feature absorption and disentanglement diagnostics | Hierarchy, splitting, and concept separation | Diagnostic labels and noisy ground truth |
| Randomized-transformer nulls | Whether metrics distinguish learned from inherent structure | Does not show that every trained-model feature is spurious |
| Transcoder faithfulness and attribution checks | Component-level approximation and cross-layer pathways | Approximation error and fixed/removed computations |

[S8] organizes a benchmark around concept detection, interpretability, reconstruction, and feature disentanglement, using multiple metrics rather than a single sparsity–fidelity curve. The authors report that gains on some proxy metrics do not reliably translate into better practical performance. They also caution that supervised metrics cover only concepts with reliable ground truth, quantitative metrics miss qualitative aspects, results vary by model and scale, and metrics on different scales should not be collapsed into an arbitrary single score.

[S9] provides a complementary evaluation design: construct supervised reference dictionaries for task-relevant attributes, validate those references, and then test unsupervised dictionaries for approximation, sparse controllability, and interpretability. Its authors find that supervised references can serve as a useful benchmark while acknowledging that the chosen attributes are subjective and that their experiments cover a single task and model. This is a useful external methodological result, not a general ground-truth solution.

### 5.2 A reproducible evaluation protocol

A report should include:

- pinned model, layer/site, activation site, data distribution, and preprocessing;
- dictionary width, expansion ratio, sparsity setting, seeds, and training budget;
- held-out reconstruction and downstream metrics with uncertainty;
- dead-latent, splitting, absorption, and activation-frequency diagnostics;
- positive and matched negative controls, natural-prevalence evaluation, and randomized nulls;
- the exact judge/explanation protocol and a human audit sample;
- supervised references or causal interventions when making task-specific claims;
- failures and negative results, not only the best configuration.

No benchmark should be interpreted as proving that a dictionary contains the model’s “true” features. The target is a useful, falsifiable decomposition for a stated purpose.

## 6. Open problems and research directions

1. **Identifiability and hierarchy.** How can training distinguish a genuine feature from a split, absorbed, or co-occurring composite? Structured sparsity and hierarchical dictionary objectives are candidates, but remain open.
2. **Scaling laws tied to utility.** Can dictionary width and token budget be selected using downstream or causal utility rather than reconstruction MSE alone? [S2] and [S8] show why proxy metrics need supplementation.
3. **Reliable optimization at large width.** How can dead-latent revival, normalization, and auxiliary objectives be made robust across models, sites, and activation rules?
4. **Unsupervised discovery.** Can feature retrieval work without labeled prompt groups, as required by [S12]’s discovery stage, while retaining statistical controls?
5. **Evaluator robustness.** How should automated interpretation resist prompt injection, judge sharing, adversarial explanations, and correlated model errors?
6. **Learned versus inherent structure.** How can randomized nulls and abstractness measures be incorporated routinely without overstating their conclusions, as [S11] cautions?
7. **Cross-layer faithfulness.** How should transcoders handle attention, skip connections, approximation error, and compounding error across many layers?
8. **Human–machine labeling.** What audit trails, human review rates, and disagreement measures make large-scale labels accountable rather than merely fluent?
9. **Benchmark design.** Can benchmarks report multiple objectives without arbitrary aggregation, and include negative controls and failures as first-class results?

## 7. Primary source map

All links below are pinned to a specific arXiv version. The HTML links were used to check the paper text and license marker; the abstract pages were used to check authorship and submission history.

| ID | Primary source | Role in this note |
|---|---|---|
| **S1** | Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models* — [arXiv v3](https://arxiv.org/abs/2309.08600v3) · [HTML v3](https://arxiv.org/html/2309.08600v3) | Baseline SAE formulation and interpretability context; not a causal-agent survey |
| **S2** | Gao et al., *Scaling and evaluating sparse autoencoders* — [arXiv v1](https://arxiv.org/abs/2406.04093v1) · [HTML v1](https://arxiv.org/html/2406.04093v1) | TopK, dead latents, scaling protocols, and feature-quality metrics |
| **S3** | Rajamanoharan et al., *Improving Dictionary Learning with Gated Sparse Autoencoders* — [arXiv v2](https://arxiv.org/abs/2404.16014v2) · [HTML v2](https://arxiv.org/html/2404.16014v2) | Selection/magnitude separation and L1 shrinkage |
| **S4** | Rajamanoharan et al., *Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders* — [arXiv v3](https://arxiv.org/abs/2407.14435v3) · [HTML v3](https://arxiv.org/html/2407.14435v3) | JumpReLU, expected-loss gradients, and direct sparsity objectives |
| **S5** | Chanin et al., *A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders* — [arXiv v6](https://arxiv.org/abs/2409.14507v6) · [HTML v6](https://arxiv.org/html/2409.14507v6) | Hierarchical feature splitting and absorption |
| **S6** | Dunefsky, Chlenski, and Nanda, *Transcoders Find Interpretable LLM Feature Circuits* — [arXiv v2](https://arxiv.org/abs/2406.11944v2) · [HTML v2](https://arxiv.org/html/2406.11944v2) | Transcoder objective and cross-layer attribution factorization |
| **S7** | Paulo, Shabalin, and Belrose, *Transcoders Beat Sparse Autoencoders for Interpretability* — [arXiv v2](https://arxiv.org/abs/2501.18823v2) · [HTML v2](https://arxiv.org/html/2501.18823v2) | Comparative transcoder/SAE evidence and skip transcoders |
| **S8** | Karvonen et al., *SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability* — [arXiv v4](https://arxiv.org/abs/2503.09532v4) · [HTML v4](https://arxiv.org/html/2503.09532v4) | Multi-metric benchmarking and proxy-metric limitations |
| **S9** | Makelov, Lange, and Nanda, *Towards Principled Evaluations of Sparse Autoencoders for Interpretability and Control* — [arXiv v3](https://arxiv.org/abs/2405.08366v3) · [HTML v3](https://arxiv.org/html/2405.08366v3) | Supervised reference dictionaries and task-level evaluation |
| **S10** | Lermen and Kvapil, *Exploring the Robustness of Model-Graded Evaluations and Automated Interpretability* — [arXiv v2](https://arxiv.org/abs/2312.03721v2) · [HTML v2](https://arxiv.org/html/2312.03721v2) | Injection threat model and limits of model-graded evaluation |
| **S11** | Heap et al., *Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers* — [arXiv v2](https://arxiv.org/abs/2501.17727v2) · [HTML v2](https://arxiv.org/html/2501.17727v2) | External randomized-null counterevidence |
| **S12** | Marin-Llobet and Ferrando, *Automated Interpretability and Feature Discovery in Language Models with Agents* — [arXiv v1](https://arxiv.org/abs/2605.01555v1) · [HTML v1](https://arxiv.org/html/2605.01555v1) | Iterative explanation, statistical feature discovery, and agent limitations |

## 8. Original standard-library illustration

[illustration.py](illustration.py) is a newly written, deterministic example of **nonnegative sparse coding with a fixed overcomplete dictionary**. It greedily selects at most \(k\) atoms and refits coefficients by nonnegative coordinate descent. For a selected atom \(a_j\), one coordinate update is

\[
 c_j\leftarrow \max\left\{0,\frac{a_j^\top x-\sum_{i\ne j}(a_j^\top a_i)c_i}{a_j^\top a_j}\right\}.
\]

This is a small illustration of support selection and reconstruction, **not a trained SAE, a benchmark, or evidence about language models**. It requires no installs, downloads, data files, or model artifacts.

Run the demonstration and its tests from this directory with:

```text
python -B illustration.py
python -B -m unittest -v illustration.py
```

The demonstration shows that a one-atom approximation can have nonzero error while a two-atom support reconstructs the chosen two-dimensional targets; the third atom does not improve the already exact reconstruction. Exact output and test results are recorded in [PROVENANCE.md](PROVENANCE.md).

## 9. Provenance and limitations

See [PROVENANCE.md](PROVENANCE.md) for the exact version pins, license-marker checks, search log, verification limits, archive rights block, and executable-example validation. The papers are preprints or published versions as indicated by their linked records; their empirical claims have not been independently replicated here.

[S1]: https://arxiv.org/abs/2309.08600v3
[S2]: https://arxiv.org/abs/2406.04093v1
[S3]: https://arxiv.org/abs/2404.16014v2
[S4]: https://arxiv.org/abs/2407.14435v3
[S5]: https://arxiv.org/abs/2409.14507v6
[S6]: https://arxiv.org/abs/2406.11944v2
[S7]: https://arxiv.org/abs/2501.18823v2
[S8]: https://arxiv.org/abs/2503.09532v4
[S9]: https://arxiv.org/abs/2405.08366v3
[S10]: https://arxiv.org/abs/2312.03721v2
[S11]: https://arxiv.org/abs/2501.17727v2
[S12]: https://arxiv.org/abs/2605.01555v1
