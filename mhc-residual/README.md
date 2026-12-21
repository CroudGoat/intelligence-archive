# mHC and residual-stream stabilization

This note surveys **mHC** and nearby methods for controlling residual-stream signal, gradients, initialization, and training cost. It is an original synthesis, not a reproduction of any training run. Except for the small mathematical example in `example_mhc_math.py`, empirical numbers below are claims reported by the cited paper at the pinned version. They are not independent measurements, and setup-specific values are not universal constants. Exact versions, repository pins, license checks, searches, and verification limits are in [PROVENANCE.md](PROVENANCE.md).

## 1. Name, mechanism boundary, and terminology

The machine-learning acronym is exactly **mHC = Manifold-Constrained Hyper-Connections**, from Zhenda Xie and coauthors, *mHC: Manifold-Constrained Hyper-Connections* (S1). The lowercase `m` is part of the name; it is not the uppercase biomedical acronym **MHC**. The related architecture is **HC = Hyper-Connections**, from Defa Zhu and coauthors, *Hyper-Connections* (S2).

A primary biomedical abstract, [*Expression of MHC II genes*](https://arxiv.org/abs/q-bio/0609017v1), instead expands MHC as **major histocompatibility complex (MHC)** and concerns immune determinants (arXiv:q-bio/0609017v1). That is a different literature and is not a source for this note. Later application-specific names such as mHC-SSM and mHC-HSI also do not define the original method; those leads are recorded as rejected in [PROVENANCE.md](PROVENANCE.md).

Three distinctions matter throughout:

- A **residual connection** is a skip or additive path between computations.
- A **residual stream** is the state carried through successive computations. HC and mHC widen and mix that state; they are not attention mechanisms or optimizer update rules.
- **Normalization placement, residual-branch scaling, and initialization** are related but separate stabilization tools. A method that controls one of them does not automatically control the others.

## 2. Residual signals, norms, and optimization

For a same-width block, write

```text
x_{l+1} = x_l + F_l(x_l).
```

If `J_l = ∂x_l/∂x_0`, then `J_{l+1} = (I + ∂F_l/∂x_l) J_l`. An identity skip supplies a direct path, but it does not by itself bound the product of Jacobians. The original ResNet paper establishes the residual-learning construction and deep image experiments (S4). The identity-mapping analysis (S5) makes the conditions explicit: an identity skip and an identity after-addition activation give a clean forward and backward path, while scaling, gating, projection, or dropout on the shortcut can impede it. Its CIFAR ablations are evidence for those particular networks, not a theorem that every modified residual network fails.

A useful scaled-skip form is

```text
x_{l+1} = λ_l x_l + F_l(x_l).
```

The shortcut contribution then contains a product of the `λ_l` factors. Values consistently below or above one can therefore produce attenuation or amplification over depth. This is the geometric issue behind residual scaling, not a reason to choose one scalar for every architecture.

### Normalization placement and activation scale

Pre-LN and Post-LN below mean pre-layer normalization and post-layer normalization, respectively (S6). For one simplified sublayer, the two placements can be written as

```text
Post-LN:  x_{l+1} = LN(x_l + F_l(x_l))
Pre-LN:   x_{l+1} = x_l + F_l(LN(x_l)).
```

The Transformer Pre-LN design also uses a final normalization before prediction. Xiong and coauthors analyze these placements with mean-field arguments at initialization (S6). In their setting, Post-LN has large output-side parameter gradients and benefits from learning-rate warm-up, whereas Pre-LN has better-behaved initial gradients and can remove warm-up while retaining competitive results. That is a model- and assumption-dependent optimization result, not a proof that Pre-LN is stable for every depth or data regime. The HC paper also raises representation collapse as a possible Pre-Norm concern (S2), so normalization placement is a trade-off rather than a universal fix.

RMSNorm (root mean square layer normalization) supplies a different control (S8). For a vector `x` with `d` coordinates, define

```text
r(x) = sqrt((1/d) Σ_j x_j²)
RMSNorm(x) = g ⊙ x / r(x).
```

Implementations may add a small epsilon inside the square root. RMSNorm does not subtract the mean. With ε=0, it is invariant to positive rescaling of each input vector, including independent per-vector scalings and an upstream bias-free map producing that vector; it is not invariant to recentering or independent per-coordinate scaling. The learned gain g scales the output, so unit RMS before g does not imply a constant output RMS; with ε>0, invariance is only approximate. This matters because mHC uses RMS normalization to parameterize gates, not as a standalone guarantee of residual stability.

### Initialization and residual-branch scale

Several primary sources provide useful counterweights to a single “identity is enough” intuition:

- **Fixup** (S7) analyzes exploding activation and gradient norms at initialization for positively homogeneous residual networks. Its construction scales the non-zero weight layers of an `m`-layer residual branch by `L^(-1/(2m-2))` for `m>1`, where `L` is the number of residual branches, and also uses zero initialization for the last layer of each branch and the classifier, plus scalar multipliers and biases. The paper reports stable very deep image and translation models in its own experiments. The formula and evidence are tied to its assumptions and recipes; zeroing one layer alone is not the whole method.
- **Residual-depth scaling** (S10) studies a simplified tower `z ↦ z + λF(z)`. In this source, `n` is the residual-block count, not the HC expansion rate. The authors derive path expansions and discuss `λ = 1/n` as a way to control path-count growth, while reporting that `λ = 1/√n` can perform better in their CIFAR experiments. These are authors’ proposals for a simplified model and benchmark, not a general Transformer scaling law. The expansion also should not be read as proof that every deep network explodes without normalization.
- **Dynamical isometry** (S9) proposes RISOTTO, a structured orthogonal initialization for finite ReLU residual networks. It is intended to balance skip and residual branches while preserving norms and input correlations at initialization. It is not the same constraint as mHC’s doubly stochastic mixing, and it says nothing by itself about the Jacobian after training.

## 3. HC: widening the residual stream

Let `X_l ∈ R^(n×C)` contain `n` residual streams of width `C`. HC introduces a read map, a write map, and a residual mixing matrix. In a compact notation consistent with S1 and S2,

```text
u_l      = h_l^pre X_l                 (read/aggregate)
o_l      = F_l(u_l)                    (the layer function)
X_{l+1}  = H_l^res X_l + (h_l^post)ᵀ o_l.
```

Here `h_l^pre` and `h_l^post` are row vectors of length `n`, and `H_l^res` is an `n×n` matrix. The expansion changes the carried state from width `C` to `nC`; it can enrich cross-layer and cross-stream information flow without making the main layer function proportionally wider. It does not eliminate the cost of reading, writing, storing, and communicating the wider state.

The original HC parameterization combines static coefficients with input-dependent coefficients. Its dynamic variant normalizes the state, applies a linear projection and `tanh`, and multiplies by a small learnable scale before adding static coefficients (S2). Its initialization is designed to make the initial HC computation correspond to a Pre-Norm residual computation; in the reported OLMo implementation, output-module weight standard deviations are also scaled by `√n` to keep the final output scale consistent. Those are HC-specific initialization choices, not consequences of mHC’s manifold constraint.

HC reports language-model and vision experiments (S2), but its unconstrained residual products motivate the stability question addressed next. Wider streams also make memory traffic and pipeline communication important evaluation variables, rather than treating FLOPs alone as the cost.

## 4. mHC: the exact constraint and what it does not prove

### Parameterization

At the pinned v2 version, mHC retains the HC update but computes its coefficients from the flattened, normalized state. Schematically,

```text
z_l = RMSNorm(vec(X_l))
ℓ_l^s = α_l^s (z_l φ_l^s) + b_l^s,
    s ∈ {pre, post, res}
```

Each `φ_l^s` is a separate learned projection and each `α_l^s` is a learned scalar gate. The residual logits are reshaped to an `n×n` matrix before exponentiation. The final maps are

```text
h_l^pre  = σ(ℓ_l^pre)
h_l^post = 2σ(ℓ_l^post)
H_l^res  = SinkhornKnopp(exp(ℓ_l^res)).
```

The iteration starts with `M^(0) = exp(ℓ_l^res)` and alternates column and row normalization, `M^(t) = RowNormalize(ColumnNormalize(M^(t-1)))`. It is not a one-step softmax. The included toy uses the opposite row-then-column order and is not paper-faithful; it is only an algebraic demonstration. The HC formulation reused by mHC describes the learned gate scales as small at initialization (S1); this is separate from the manifold constraint and from HC's output-weight scaling.

Thus the v2 mHC gate parameterization is not identical to the original HC `tanh` parameterization. The read map is non-negative, the write map lies in `(0,2)`, and the residual map is intended to be doubly stochastic. The paper uses 20 Sinkhorn iterations in its experiments (S1); a finite iteration count is an approximation, not an exact projection.

The residual constraint is

```text
D_n = { S ∈ R^(n×n) : S ≥ 0, S1 = 1, 1ᵀS = 1ᵀ }.
```

Here `1` denotes the all-ones vector of the appropriate length. This is the Birkhoff polytope. “Manifold” in the paper’s title is its terminology; geometrically, this constrained set is a convex polytope with boundary. For an exact or converged member of `D_n`:

1. Each output stream is a convex combination of input streams because entries are non-negative and rows sum to one.
2. The total stream sum is conserved: `1ᵀSX = 1ᵀX`. With fixed `n`, the stream mean is conserved as well.
3. The set is closed under matrix multiplication, so a product of exact matrices in `D_n` remains in `D_n`.
4. The spectral norm satisfies `‖S‖₂ ≤ 1`. One way to see this is that `D_n` is the convex hull of permutation matrices, each of which has spectral norm one. This is a non-expansiveness statement, not a claim that `‖SX‖ = ‖X‖` for every `X`.
5. When `n = 1`, the constraint reduces to `S = [1]`. For `n > 1`, it permits information exchange instead of forcing the identity matrix.

These properties are for exact or converged doubly stochastic mixing. Finite Sinkhorn iterates satisfy them only approximately, with error determined by iteration count, epsilon, and floating-point arithmetic.

Accordingly, mHC does **not** literally restore `H_l^res = I` for multiple streams. It replaces an unconstrained product with a closed, non-expansive family and preserves an aggregate signal. The paper’s “identity mapping” language should be read in that conservation sense, not as exact identity for every layer.

### Limits of the stability argument

The constraint alone does not bound the whole training Jacobian:

- `H_l^res` is input-dependent. For `Y = S(X)X`, the differential is `dY = S dX + (dS)X`; the second term is an additional gradient path.
- The branch `F_l`, the read/write maps, and the derivative of the Sinkhorn iteration all remain in the computation. A bound on `S` is not a bound on `F_l` or on the complete block.
- Finite Sinkhorn iterations can leave row and column sums away from one; implementation epsilon and floating-point arithmetic add further numerical error. The mHC paper itself reports such deviations in its stability diagnostic (S1).
- Non-negativity of read/write maps reduces sign cancellation but does not prevent branch-output outliers, representation collapse, loss spikes, or poor optimization.

These are reasons to measure complete activation and gradient trajectories, not to dismiss the constraint. The exact algebraic properties above and the empirical claims are different kinds of evidence.

For the paper's propagation diagnostic, forward gain is based on maximum absolute row sums and backward gain on maximum absolute column sums of the composite mixing matrix (S1). These are diagnostics, not complete network Jacobian norms.

### Systems optimization is a separate layer

The mHC paper describes fused kernels, mixed-precision strategies, recomputation of selected intermediates, and communication overlap in a DualPipe schedule (S1). Reordering normalization arithmetic or fusing operations can reduce memory traffic, but floating-point results need not be bitwise identical to a reference implementation. Recomputation trades stored activations for extra computation, and pipeline scheduling must respect stage boundaries. These engineering choices should be evaluated independently of the doubly stochastic algebra.

## 5. Reported evaluations and counterevidence

The following are **upstream-reported** results, not runs performed for this note. In S3, `identityHC` denotes the corresponding HC/mHC parameterization with residual mixing fixed to the identity.

| Source and setup | Reported evidence | Qualification |
|---|---|---|
| S1, large-scale MoE pretraining (27B main setup), `n = 4` | The paper reports 6.7% additional training time for its `n = 4` systems implementation and, in the 27B comparison, a 0.021 final-loss reduction relative to its baseline, together with eight downstream benchmark results. | In-house language-model pretraining results; no independent reproduction here. The overhead and loss values belong to these recipes, not to mHC generally. |
| S1, selected 27B propagation diagnostic | The authors report HC composite Amax-gain peaks around 30,000 and mHC values around 1.6 with 20 Sinkhorn iterations. | A selected-sequence diagnostic, not a theoretical upper bound. Finite iteration error and the complete network Jacobian must be considered. |
| S2, OLMoE-1B-7B and OLMoE-1B-7B-DHC×4, 500B tokens | The authors report improved validation loss/PPL and downstream averages for dynamic HC (DHC), with no loss spikes in the reported DHC runs. | The paper also notes zero-shot volatility and excludes volatile datasets from its analysis. The comparison is not a universal HC advantage. |
| S3, 15B-A1B and 30B-A2B MoE studies | The authors report that identity transitions with learned read/write gates, and SimpleHC, are comparable to mHC; SimpleHC is reported at 2.4% additional training time at the largest tested width. | Different models, implementations, widths, and timing protocols from S1. These numbers cannot be compared as a controlled cross-paper ranking. |
| S3, separate stress test | In a 230B-A6B stress test at 10× the reference learning rate, the authors report mHC gradient spikes around `1.9×10^6`, while SimpleHC and identityHC remain bounded. | One deliberately stressed setting, not evidence that mHC always fails. The authors also note that FFN outliers may initiate the event and that sampled residual-path coefficients are not full-network Jacobians. |
| S11, from-scratch image classification | For ViT-B on ImageNet-1k, v5 reports a +3.78 percentage-point top-1 gain over the linear residual baseline, averaged over five runs and the best five validation epochs per run. | This is an image-classification result and a model-selection protocol (best five validation epochs), not a fixed-final-checkpoint comparison or an LLM result. The authors explicitly limit deeper ImageNet ResNet and larger-scale evaluation. |

S1 also includes 3B/9B compute-scaling and a separate 3B token-scaling study; those are distinct budgets, not independent replications of the 27B result (S1).

Fixup, residual-depth, and RISOTTO experiments (S7, S9, S10) primarily concern image classification or machine translation. They motivate initialization and scaling hypotheses but do not supply frontier language-model evidence for mHC.

A sound evaluation should therefore separate several questions:

- **Algebra:** measure row-sum and column-sum errors of each residual matrix and of their products. These diagnostics are not substitutes for a full Jacobian norm.
- **Forward signal:** track activation RMS, Euclidean norm, and branch-output scale by layer and token.
- **Backward signal:** track gradient norms and loss spikes, including the derivative of input-dependent mixing.
- **Quality:** compare validation loss at matched token and compute budgets, then downstream tasks with identical shot and checkpoint protocols.
- **Systems:** report memory traffic, peak activation memory, recomputation cost, communication, and wall time separately. Do not compare overhead percentages across papers without matching the protocol.
- **Robustness:** use multiple seeds, controlled identity/unconstrained/doubly-stochastic ablations, and stress tests rather than selecting a single favorable run.

The counterevidence is substantive. S3 questions whether Sinkhorn mixing is necessary for the observed quality gain; S5 shows how shortcut manipulations can damage propagation; S7 analyzes initialization stability in positively homogeneous residual networks, while S10 studies path-count growth in a simplified residual tower, so neither supplies a universal stability/capacity/accuracy law; and S11’s orthogonal update has its own limits. In exact arithmetic with zero epsilon, if `f_perp` is orthogonal to `x`, then

```text
‖x + f_perp‖² = ‖x‖² + ‖f_perp‖².
```

Thus removing the parallel component does not keep the norm constant; it can still increase it. Finite epsilon and differentiation through the projection add further caveats.

## 6. Implementations and reproduction boundaries

The following repositories were inspected as implementation leads, not executed and not vendored. A pin identifies the snapshot used for the license and file checks; it is not an endorsement or a claim that the snapshot is the paper’s exact training stack.

- **DeepSeek TileKernels** — pinned at commit `370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`. The pinned `LICENSE` is MIT. The repository contains mHC, Sinkhorn forward/backward, and recomputation kernel files. Its README states Python 3.12+, PyTorch 2.13+, TileLang 0.1.15+, and hardware-specific requirements. This is a DeepSeek-owned implementation lead, but the mHC v2 paper does not identify this commit as its official training repository.
- **Third-party mHC research prototype** — `tokenbender/mHC-manifold-constrained-hyper-connections`, pinned at `ad20d0d8db4d6fc7e8d9b148281167141da20d47`; the pinned `LICENSE` is Apache-2.0. Its README calls it a research prototype and says it does not implement the paper’s systems optimizations. It also acknowledges code snippets from other projects, so file-level notices would need review before any future code reuse.
- **Third-party HC library** — `lucidrains/hyper-connections`, pinned at `e89e30357d1f79945b0d3558e6721451ff68789a`; the pinned `LICENSE` is MIT. It is not the original HC authors’ repository. Its root also contains an image asset whose separate terms were not cleared; no image is included here.
- **RMSNorm reference code** — `bzhangGo/rmsnorm`, pinned at `2e726f1a3f106bb719056422f4f9b6aca03d3ce6`; the pinned `LICENSE` is BSD 3-Clause. The repository links datasets and pretrained models whose terms are separate and were not audited. No such assets are included here.

Additional pins were checked but are not recommended for reuse because no root `LICENSE` file was present: `yixuan/mHC-proj` at `b85c9ab2a45410bc5afe272dbf67dda461dd9834`, `aHapBean/SimpleHC` at `67d0f9e587da6e694d8e771008bbb03a0699ed08`, and `BootsofLagrangian/ortho-residual` at `9dc256fbcbd96e9c544288e19d1b96adea869fb7`. The latter two repositories also contain report or model assets and linked external materials; their presence is not treated as permission to reuse those assets. See [PROVENANCE.md](PROVENANCE.md) for the file checks and the paper/README numerical-version discrepancy for the orthogonal-update repository.

The included `example_mhc_math.py` is an original, standard-library-only toy for row normalization, column normalization, composition, and a non-expansiveness check. Run it with `python example_mhc_math.py`. It is not a full mHC implementation and does not use or reproduce upstream code.

## 7. Contribution rights

The maintainer authorized this new original research contribution on 2026-12-21 for the archive’s MITNC-1.0 convention. That authorization covers newly written explanatory prose and original standard-library example/test, not third-party papers, repositories, datasets, weights, checkpoints, figures, or other assets. Upstream terms remain separate. In particular, S11, *Revisiting Residual Connections: Orthogonal Updates for Stable and Efficient Deep Networks*, is **CC BY-SA 4.0**; the maintainer elected on 2026-12-21 to retain the newly written explanatory orthogonal residual-update discussion with an explicit caveat. This is not a determination that the discussion is independent of or adapted from the paper. Downstream ShareAlike and adaptation rights require separate review. Repositories without license files remain excluded from code or asset reuse. No CC BY-NC, CC BY-ND, or CC BY-NC-SA terms were found in the checked core set. Any exclusion of future NC material is a contribution policy, not the meaning of archive MITNC-1.0, which is the custom No Claude exclusion and expressly permits selling copies subject to its exclusions.

## Source index

All abstract and HTML links below were checked at the listed versions. `S1`–`S11` are the primary sources used in this note.

| ID | Primary source | Versioned arXiv links |
|---|---|---|
| S1 | Zhenda Xie et al., *mHC: Manifold-Constrained Hyper-Connections* | [abstract](https://arxiv.org/abs/2512.24880v2) · [HTML](https://arxiv.org/html/2512.24880v2) |
| S2 | Defa Zhu et al., *Hyper-Connections* | [abstract](https://arxiv.org/abs/2409.19606v3) · [HTML](https://arxiv.org/html/2409.19606v3) |
| S3 | Xiangdong Zhang et al., *On the Design of Hyper-Connections: Simplification, Stability, and Scalability* | [abstract](https://arxiv.org/abs/2611.05984v1) · [HTML](https://arxiv.org/html/2611.05984v1) |
| S4 | Kaiming He et al., *Deep Residual Learning for Image Recognition* | [abstract](https://arxiv.org/abs/1512.03385v1) · [HTML](https://arxiv.org/html/1512.03385v1) |
| S5 | Kaiming He et al., *Identity Mappings in Deep Residual Networks* | [abstract](https://arxiv.org/abs/1603.05027v3) · [HTML](https://arxiv.org/html/1603.05027v3) |
| S6 | Ruibin Xiong et al., *On Layer Normalization in the Transformer Architecture* | [abstract](https://arxiv.org/abs/2002.04745v2) · [HTML](https://arxiv.org/html/2002.04745v2) |
| S7 | Hongyi Zhang, Yann N. Dauphin, and Tengyu Ma, *Fixup Initialization: Residual Learning Without Normalization* | [abstract](https://arxiv.org/abs/1901.09321v2) · [HTML](https://arxiv.org/html/1901.09321v2) |
| S8 | Biao Zhang and Rico Sennrich, *Root Mean Square Layer Normalization* | [abstract](https://arxiv.org/abs/1910.07467v1) · [HTML](https://arxiv.org/html/1910.07467v1) |
| S9 | Advait Gadhikar and Rebekka Burkholz, *Dynamical Isometry for Residual Networks* | [abstract](https://arxiv.org/abs/2210.02411v1) · [HTML](https://arxiv.org/html/2210.02411v1) |
| S10 | Benoit Dherin and Michael Munn, *On residual network depth* | [abstract](https://arxiv.org/abs/2510.03470v2) · [HTML](https://arxiv.org/html/2510.03470v2) |
| S11 | Giyeong Oh et al., *Revisiting Residual Connections: Orthogonal Updates for Stable and Efficient Deep Networks* | [abstract](https://arxiv.org/abs/2505.11881v5) · [HTML](https://arxiv.org/html/2505.11881v5) |
