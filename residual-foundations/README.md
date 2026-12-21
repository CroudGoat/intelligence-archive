# Residual-stream foundations

This note separates ideas that are often compressed into the phrase “residual
networks.” A residual connection is an architectural update rule; a residual
stream is the activation state carried between computations. Those ideas can
coincide in a simple additive network, but they are not interchangeable. The
note also separates normalization placement, residual-branch scaling,
initialization, gradient flow, and the different meaning of “residual attention.”

The synthesis uses 12 primary sources listed at the end. It does not reproduce
benchmark accuracy, error, speedup, or gradient-magnitude results. Authors'
reported effects are qualified by their experimental setting. Numbers in the
accompanying example are synthetic arithmetic, not empirical findings.

## 1. Residual connections versus residual streams

Let `h` denote an activation vector and let `F` denote a learned transformation.
A basic residual block can be written in original notation as

\[
 h_{\ell+1}=h_\ell+\Delta_\ell,\qquad \Delta_\ell=F_\ell(h_\ell).
\]

The **residual connection** is the choice to add the old state and a new
contribution. The **residual stream** is `h` itself: the state that subsequent
components read and modify. In this simple recurrence, the stream accumulates
writes, but the connection is only one part of the architecture.

The distinction matters when the update is not a plain sum. A projection skip
may be needed when dimensions change; a normalization may be applied after the
addition; and a gate may multiply rather than add a branch. The original ResNet
formulation defines a desired mapping `H(x)` and a residual `F(x)=H(x)-x`, so
that the network computes `x+F(x)` (S1). The identity-mapping analysis later
makes the assumptions behind direct forward and backward paths explicit: an
identity skip and an identity operation after addition are both important (S2).
Those assumptions do not strictly carry over to every downsampling or
projection block.

In a Transformer, attention and feed-forward computations can be viewed as
writes to a stream, but the exact update depends on normalization placement.
The residual stream is therefore not merely a synonym for “the skip connection,”
and it is not necessarily a single semantic feature. It can contain contributions
from embeddings, attention heads, and feed-forward layers in different
subspaces (S12).

## 2. Residual learning, identity mappings, and paths

### 2.1 Why residual learning was proposed

He and colleagues motivated residual learning by the difficulty of optimizing
plain deep networks. Their hypothesis was that fitting a correction to an
identity mapping can be easier than fitting the whole mapping directly (S1).
This is an optimization argument, not a proof that every residual network is
easy to train or that every added layer improves accuracy.

The follow-up identity-mapping paper examined scaled, gated, convolutional, and
identity skips. It found that a clean identity path, together with an identity
operation after addition, supported direct signal propagation in its setting
(S2). Its “pre-activation” convolutional residual unit places normalization and
nonlinearity before weight layers. That is related to, but not identical with,
the later **pre-LN Transformer** convention discussed below.

### 2.2 The unraveled-view counterpoint

Veit, Wilber, and Belongie offered a different explanation: a residual network
can be unraveled into many paths of different lengths (S3). For `n` binary
residual blocks, the number of skip/branch paths is `2^n`; the number with
exactly `k` branch traversals is the binomial coefficient `C(n,k)`. These are
combinatorial facts, not measured model behavior.

The same paper reports lesion and reordering experiments on its trained models.
Those experiments motivate an ensemble-like interpretation and show why a
single “one identity gradient highway” description is incomplete. They do not
show that all paths are independent, that a residual network is literally an
ensemble of separately trained models, or that long paths never matter. The
appropriate conclusion is narrower: path structure and branch Jacobians both
matter when explaining optimization.

## 3. Layer normalization and pre/post placement

For a vector `x` with `d` features, the core layer-normalization operation used
here is

\[
 \mu=\frac{1}{d}\sum_{j=1}^{d}x_j,\qquad
 \sigma^2=\frac{1}{d}\sum_{j=1}^{d}(x_j-\mu)^2,\qquad
 N(x)_i=\frac{x_i-\mu}{\sqrt{\sigma^2+\varepsilon}}.
\]

The statistics are computed across features for one example, rather than across
a mini-batch. An affine gain and bias can follow normalization; the original
Layer Normalization paper includes them (S4), and a later analysis examines
when those parameters help or hurt (S7). The epsilon is included here for
numerical stability and does not change the conceptual comparison.

For a sublayer `F`, the two common Transformer placements are:

\[
 \text{post-LN:}\quad h^+=N(h+F(h)),
\]
\[
 \text{pre-LN:}\quad h^+=h+F(N(h)).
\]

The original Transformer applies residual connections around its sublayers and
then layer normalization, matching the post-LN form (S5). Xiong and colleagues
analyze both forms and include a final normalization in their pre-LN setup
(S6). A final normalization is an architectural choice, not a consequence of the
name “pre-LN.”

Placement changes both the forward state and the backward Jacobian. In post-LN,
the normalization derivative acts on the summed state. In pre-LN, the identity
skip remains outside the branch normalization. Thus pre-LN does not imply that
the residual stream itself has zero mean or unit variance; it implies that the
branch input is normalized. The toy example makes this distinction concrete.

## 4. Skip scaling, residual scaling, and initialization

Several mechanisms look similar but solve different problems:

| Mechanism | Schematic update | What is learned or initialized | Qualification |
|---|---|---|---|
| Identity skip | `h + F(h)` | No skip parameter | Identity requires compatible dimensions; projections need separate treatment (S1, S2). |
| ReZero | `h + αF(h)` | One learned scalar per residual connection, initialized to zero (S8) | The paper reports initial dynamical isometry in its setting; it also notes that normalization can remain complementary. |
| LayerScale | `h + Diag(λ)F(h)` | Learnable per-channel diagonal values, initialized to a small nonzero value in CaiT (S9) | Per-channel scaling is not the same as one scalar gate. CaiT's appendix compares zero and small nonzero initialization in its own experiments. |
| DeepNorm | `N(αh + G(h; θ))` | Architecture-dependent residual and branch-weight scales (S10) | Selected residual-branch weights use gain `β`; this is a post-normalization construction, not a ReZero scalar gate. |

For DeepNorm, the paper's displayed update is `LN(αx + G(x,θ))`, and it scales
selected residual-branch weights (including `ffn`, `v_proj`, and `out_proj`) by gain `β`; `q_proj` and `k_proj` use gain 1 (S10). The notation above makes that
initialization multiplier explicit without asserting a universal constant or a
particular layer configuration. No SAN or “Scale-attention” passage was found in
the fetched visible text, so this note does not attribute that acronym to the
paper.

Scaling is also distinct from normalization. ReZero and LayerScale change the
magnitude of a residual contribution; Layer Normalization computes statistics
of a vector. DeepNorm combines residual scaling with post-normalization. None
of these choices, by itself, guarantees stable forward activations or stable
gradients.

Initialization has the same caution. A zero-initialized gate makes the initial
update an identity when the branch is otherwise well-defined, but the gate can
still receive a nonzero gradient. For scalar `y=x+αf(x)`,

\[
 \frac{\partial y}{\partial x}=1+αf'(x),\qquad
 \frac{\partial y}{\partial α}=f(x).
\]

At `α=0`, the input derivative is one and the gate derivative is `f(x)`. If the
branch output is nonzero there, the gate can learn; if the branch is identically
zero or another symmetry blocks the gradient, that conclusion need not hold.

## 5. Gradient flow and vanishing or exploding signals

For the scaled residual update `h^+=h+αF(h)`, the local Jacobian is

\[
 J=I+α\frac{\partial F}{\partial h}.
\]

Across layers, the input-to-output derivative is an ordered product of these
Jacobians. An identity term `I` does not bound the branch term. If the total block
Jacobians \(I+\alpha\,\partial F/\partial h\) have consistently small or large
singular values—including branch sign and cancellation effects—repeated products
can attenuate or amplify signals even when every block has a skip connection.

The placement of normalization adds another Jacobian factor. Schematically,
post-LN differentiates `N` after the sum, whereas pre-LN differentiates `N`
inside the branch and retains the identity path outside it. This is why
normalization placement cannot be evaluated only by looking at forward means
and variances.

The primary sources emphasize different quantities:

- **S2** derives direct forward and backward paths under identity-mapping
  assumptions and compares skip variants experimentally.
- **S3** measures path-specific gradient contributions in its residual-network
  experiments and reports that effective paths can be relatively shallow.
- **S6** uses mean-field analysis at initialization to argue that post-LN can
  produce large expected parameter gradients near the output, while pre-LN is
  better behaved there; warm-up is a practical mitigation in its setup.
- **S10** focuses on exploding **model updates**, not simply gradient norms, and
  introduces DeepNorm to bound those updates.
- **S7** reports that derivatives of LayerNorm's mean and variance matter, so
  forward normalization alone is not a complete explanation of its benefits.

These are complementary analyses with different assumptions. None licenses the
statement “residual connections eliminate vanishing or exploding gradients.”
Forward activation scale, parameter-gradient scale, and optimizer-update scale
should be measured separately.

## 6. Residual attention versus residual learning

“Residual attention” is ambiguous. In a Transformer, attention is one possible
branch `F`, and a residual connection may surround that branch. In the
convolutional **Residual Attention Network** (RAN), the name refers to a
specific mask-based architecture (S11), not to Transformer self-attention.

Using `T` for trunk features and `M` for a sigmoid-based soft mask in `[0,1]`, the paper's
naive module is

\[
 H_{\text{naive}}=M\odot T.
\]

Its attention residual learning modification is

\[
 H_{\text{ARL}}=(1+M)\odot T.
\]

At `M=0`, the naive form suppresses the trunk while the ARL form preserves it.
Because ARL adds one to the mask, `M` is a residual modulation parameter, not necessarily a probability distribution. The paper also defines a signed L2-normalized channel-attention variant, \(f2(x_{i,c})=x_{i,c}/\|x_i\|\), which need not lie in `[0,1]`; the range statement must not be generalized to every mask in RAN. RAN also contains residual
units in its branches, but its mask combination is not the same operation as
`x+F(x)` in a basic ResNet. The authors report that ARL alleviates feature
attenuation in their experiments; that report is not independently reproduced
here.

## 7. Residual-stream analysis and its limits

Elhage and colleagues treat the residual stream as a communication channel
between model components (S12). Their framework distinguishes a direct path
from token embedding to unembedding, additive attention-head writes, and more
complex compositions of paths. This provides a useful way to ask what each
component writes, rather than treating the stream as an opaque vector.

The framework's strongest conclusions are tied to its simplified models and
assumptions. In particular, linear path interpretations rely on the structure
of attention-only models and, in some analyses, frozen attention patterns.
The article also discusses how layer normalization complicates comparisons of
paths. It is therefore unsafe to infer that every full Transformer decomposes
into independent, equally important paths.

A related evaluation distinction is between **decodability** and **causal
use**. A probe may decode information from a stream without showing that the
model's output depends on that information. Ablation, activation patching, and
path-specific interventions provide stronger causal evidence when their
controls are appropriate. Neither a probe nor a path diagram alone settles the
role of a residual connection.

## 8. Evaluation and counterevidence

The following table is a checklist for evaluating claims rather than a claim
that any one experiment has already settled them.

| Claim to test | Relevant evidence or counterevidence | What to measure or control |
|---|---|---|
| “A skip guarantees gradient flow.” | The Jacobian contains both identity and branch terms; S3 analyzes path-specific gradients. | Measure per-layer and per-path gradient norms, including branch and skip contributions. |
| “Pre-LN always solves deep Transformer training.” | S6's analysis is initialization- and setup-specific; S9 reports that some alternative methods needed normalization and warm-up in its DeiT configuration. | Compare optimization stability and final task quality separately under matched recipes. |
| “Zero initialization makes a residual branch useless.” | The gate derivative is `f(x)` at zero scale; the toy example checks this algebra. | Check gate gradients, branch outputs, and whether symmetries or exact zeros block learning. |
| “LayerNorm helps only by stabilizing forward statistics.” | S7 reports the importance of mean/variance derivatives and examines affine parameters. | Ablate forward normalization, detached statistics, gain, and bias independently. |
| “Residual attention is just residual learning.” | RAN uses multiplicative masks and a `(1+M)` modulation (S11). | Compare naive and ARL modules with the same trunk and mask capacity; measure attenuation and task performance. |
| “A residual stream has one interpretable meaning.” | S12 describes multiple communication channels and model-specific path decompositions. | Use causal interventions and report the model and assumptions behind each decomposition. |

A sound comparison should hold data, depth, width or parameter budget, optimizer,
learning-rate schedule, warm-up, initialization, and random seeds as constant as
possible. It should report failed runs and variability rather than selecting a
single favorable curve. Forward activation norms, backward gradient norms, and
optimizer-update norms are different measurements and should not be substituted
for one another.

Counterevidence should remain visible in the conclusion. CaiT's experiments
qualify broad normalization-free claims; Veit's path analysis qualifies a simple
gradient-highway story; and the Layer Normalization analysis qualifies both
forward-only explanations and the assumption that learned affine parameters are
always beneficial. These findings limit one another rather than forming a
single universal ranking.

## 9. Original standard-library example

[`residual_example.py`](residual_example.py) and
[`test_residual_example.py`](test_residual_example.py) are original, deterministic
examples using only Python's standard library. They illustrate:

- population-statistic layer normalization and the difference between pre-LN and
  post-LN updates;
- the identity and gate derivatives of a zero-scaled residual;
- a scalar residual chain whose derivative can vanish or explode;
- binomial path counts and additive writes to a fixed residual stream.

From this directory, run:

```sh
python -B residual_example.py
python -B -m unittest discover -s . -p "test_*.py" -v
```

The example performs no file I/O, downloads nothing, and trains no model. Its
outputs are toy arithmetic. The tests check the implementation of those
illustrations, not a paper's empirical claims or a complete neural network.

## 10. Primary source register

| ID | Source and exact version | Role in this note |
|---|---|---|
| S1 | Kaiming He et al., *Deep Residual Learning for Image Recognition*, [arXiv:1512.03385v1](https://arxiv.org/abs/1512.03385v1), [HTML v1](https://arxiv.org/html/1512.03385v1) | Residual learning and identity shortcuts. |
| S2 | Kaiming He et al., *Identity Mappings in Deep Residual Networks*, [arXiv:1603.05027v3](https://arxiv.org/abs/1603.05027v3), [HTML v3](https://arxiv.org/html/1603.05027v3) | Identity skip/after-addition assumptions and skip ablations. |
| S3 | Andreas Veit, Michael Wilber, and Serge Belongie, *Residual Networks Behave Like Ensembles of Relatively Shallow Networks*, [arXiv:1605.06431v2](https://arxiv.org/abs/1605.06431v2), [HTML v2](https://arxiv.org/html/1605.06431v2) | Unraveled paths, lesion studies, and gradient counterpoint. |
| S4 | Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton, *Layer Normalization*, [arXiv:1607.06450v1](https://arxiv.org/abs/1607.06450v1), [HTML v1](https://arxiv.org/html/1607.06450v1) | Per-example feature statistics and affine parameters. |
| S5 | Ashish Vaswani et al., *Attention Is All You Need*, [arXiv:1706.03762v7](https://arxiv.org/abs/1706.03762v7), [HTML v7](https://arxiv.org/html/1706.03762v7) | Original Transformer residual and post-LN placement. |
| S6 | Ruibin Xiong et al., *On Layer Normalization in the Transformer Architecture*, [arXiv:2002.04745v2](https://arxiv.org/abs/2002.04745v2), [HTML v2](https://arxiv.org/html/2002.04745v2) | Pre-LN versus post-LN, initialization analysis, and warm-up. |
| S7 | Jingjing Xu et al., *Understanding and Improving Layer Normalization*, [arXiv:1911.07013v1](https://arxiv.org/abs/1911.07013v1), [HTML v1](https://arxiv.org/html/1911.07013v1) | Backward statistics, detached normalization, and affine-parameter counterevidence. |
| S8 | Thomas Bachlechner et al., *ReZero is All You Need: Fast Convergence at Large Depth*, [arXiv:2003.04887v2](https://arxiv.org/abs/2003.04887v2), [HTML v2](https://arxiv.org/html/2003.04887v2) | Zero-initialized scalar residual gates. |
| S9 | Hugo Touvron et al., *Going deeper with Image Transformers*, [arXiv:2103.17239v2](https://arxiv.org/abs/2103.17239v2), [HTML v2](https://arxiv.org/html/2103.17239v2) | CaiT and per-channel LayerScale initialization. |
| S10 | Hongyu Wang et al., *DeepNet: Scaling Transformers to 1,000 Layers*, [arXiv:2203.00555v1](https://arxiv.org/abs/2203.00555v1), [HTML v1](https://arxiv.org/html/2203.00555v1) | DeepNorm, residual scaling, and model-update stability. |
| S11 | Fei Wang et al., *Residual Attention Network for Image Classification*, [arXiv:1704.06904v1](https://arxiv.org/abs/1704.06904v1), [HTML v1](https://arxiv.org/html/1704.06904v1) | Convolutional mask attention and attention residual learning. |
| S12 | Nelson Elhage et al., *A Mathematical Framework for Transformer Circuits*, [dated HTML, published 2021-12-22](https://transformer-circuits.pub/2021/framework/index.html) | Residual stream as a communication channel and path analysis. |

## 11. Rights and reuse

See [PROVENANCE.md](PROVENANCE.md) for exact version histories, response pins,
repository commit pins, inspected license files, searches, verification limits,
and test results. Linked papers and repositories remain under their own terms.
No upstream source code, datasets, weights, checkpoints, figures, or model
artifacts are included in this contribution.
