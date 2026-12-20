# SADL — Supply And Demand Loss for JEPA representation collapse

**Archive topic — 2026-12-20**  
**Primary paper:** *SADL: On the Demand-Supply Geometry of Representation Collapse*, [arXiv:2611.21596v2](https://arxiv.org/abs/2611.21596v2), revised 17 December 2026.

> **Evidence convention:** the equations and selected algebraic properties are distinguished below from experimental results. All collapse rates, ranks, success rates, accuracies, ablations, and runtime claims are **author-reported**, not independently reproduced for this folder. The included example checks only small synthetic algebraic properties; it is not a benchmark.

Here SADL means **Supply And Demand Loss**. Other papers use the acronym for unrelated methods.

## 1. JEPA roles and the collapse problem

For `N` aligned samples, write

\[
H=E_\theta(X)\in\mathbb R^{N\times d_H},\qquad
Z=P_\phi(H)\in\mathbb R^{N\times d_Z}.
\]

- **Encoder \(E_\theta\):** produces \(H\), the representation that should preserve sample-dependent information. SADL regularizes this tensor directly.
- **Projector \(P_\phi\):** maps \(H\) to \(Z\). It can remix or amplify existing variation, but a deterministic projector cannot recover distinctions already absent from \(H\).
- **Demand Regularizer \(\mathcal D(Z)\):** an existing endpoint loss retained by SADL. Its calibration requires \(\mathcal D(Z)\ge0\) and \(0<\mathcal D(0)<\infty\); lower values mean greater satisfaction. SADL keeps its ordinary gradient rather than replacing it with a fixed target distribution.
- **Task loss \(\mathcal L_{\rm task}\):** also retained. In the paper's assumed path, task and endpoint losses reach \(H\) through the projector.

A healthy-looking endpoint does not by itself establish a healthy encoder representation.

## 2. Shared components and the BatchNorm null space

For the batch-level projector Jacobian \(J_P(H)\),

\[
\nabla_H\mathcal D(Z)=J_P(H)^\top\nabla_Z\mathcal D(Z).
\]

Consequently, endpoint corrective signal vanishes in the null space of \(J_P\). In training mode, BatchNorm subtracts the batch mean. Adding the same vector \(c\) to every row,

\[
\Delta H=\mathbf 1c^\top,
\]

leaves the BatchNormalized endpoint unchanged, including after a preceding linear map. Thus \(J_P[\Delta H]=0\), and losses computed only from \(Z\) do not directly correct that shared component of \(H\). **BatchNorm removes the common component from \(Z\), not from \(H\).**

This is a checkable invariance for the stated BatchNorm projector. The authors' larger causal story—that this mechanism produces the observed collapse in their particular LeWM/INTACT runs, including backend/numerical contributions—is empirical and author-reported, not a universal theorem about JEPA or normalization.

## 3. Capacities: excitation, transmission, demand, and supply

For a matrix \(U\), the finite-batch statistics are

\[
\mu_U=\frac1N U^\top\mathbf 1,\qquad
\bar U=U-\mathbf 1\mu_U^\top,\qquad
\Sigma_U=\frac1N\bar U^\top\bar U,
\]
\[
e_U=\max\!\left\{\frac{\|U\|_F^2}{Nd_U},\epsilon\right\}.
\]

The energy \(e_U\) is **uncentered** mean energy per coordinate. The experimental sample-variation energy fraction is \(f_U=\operatorname{tr}\Sigma_U/(d_Ue_U)\).

### Excitation \(F_{\rm exc}\)

\[
F_{\rm exc}(U)=
\frac{\log\det(I+\gamma\Sigma_U/e_U)}
{m_U\log(1+\gamma d_U/m_U)},\qquad
m_U=\min(d_U,N-1),\quad\gamma>0.
\]

This normalized covariance log-determinant is intended to detect both a dominant shared mean and spectral concentration. It is zero for exactly constant rows. Its bounds, invariances, and correction-flow properties are mathematical claims of the paper; they do not establish semantic usefulness.

### Transmission \(F_{\rm tr}\)

Transmission uses ridge-regularized canonical correlation. With

\[
\Sigma_{HZ}=\frac1N\bar H^\top\bar Z,\qquad
\tau_U=\max\!\left\{\frac{\operatorname{tr}\Sigma_U}{d_U},\epsilon\right\},
\]
\[
A_H=\Sigma_H+\rho\tau_HI,\qquad
A_Z=\Sigma_Z+\rho\tau_ZI,\qquad
K=A_H^{-1/2}\Sigma_{HZ}A_Z^{-1/2},
\]

the score is

\[
F_{\rm tr}(H,Z)=\frac1m\sum_{i=1}^{m}
\frac{\log(1+\gamma s_i^2)}{\log(1+\gamma)},\qquad
m=\min(d_H,d_Z,N-1),
\]

where \(s_i\) are singular values of \(K\). This measures broad **second-order linear association** across interface modes. It is not mutual information and does not capture nonlinear dependence. At zero cross-covariance, both its value and first-order gradient vanish.

### Demand \(q\)

The existing endpoint loss is calibrated against a shape-matched zero input:

\[
F_{\rm reg}(Z)=\operatorname{clip}\!\left(1-\frac{\mathcal D(Z)}{\mathcal D(0)},0,1\right).
\]

Both demand factors are computed from the **stopped** endpoint:

\[
q_{\rm reg}=F_{\rm reg}(\operatorname{sg}Z),\qquad
q_{\rm exc}=F_{\rm exc}(\operatorname{sg}Z),\qquad
q=q_{\rm reg}^{1-\alpha}q_{\rm exc}^{\alpha}.
\]

The default is \(\alpha=1/2\), hence \(q=\sqrt{q_{\rm reg}q_{\rm exc}}\). Demand is high only when both endpoint regularizer satisfaction and endpoint excitation are high; no learned coefficient is involved.

There is a small implementation discrepancy to preserve when reproducing exact runs: v2 Algorithm 1/Appendix A places \(\epsilon\) inside each logarithm before forming a smoothed geometric mean, whereas the released code and main-text composition form \(q\) first and then use \(\log(q+\epsilon)\). The difference matters at \(\epsilon=10^{-6}\) near zero demand.

### Supply \(k\)

\[
k=\min(k_{\rm exc},k_{\rm tr}),\qquad
k_{\rm exc}=F_{\rm exc}(H),\qquad
k_{\rm tr}=F_{\rm tr}(H,\operatorname{sg}Z).
\]

Supply meets demand only when **both** encoder excitation and transmission meet it; the weaker branch determines the correction.

## 4. One-sided Supply Regularizer and gradient routing

\[
\mathcal S(H,\operatorname{sg}Z)=
\left[\log\frac{q+\epsilon}{k+\epsilon}\right]_+^2,
\]
\[
\mathcal L=\mathcal L_{\rm task}
+\lambda_D\mathcal D(Z)
+\lambda_S\mathcal S(H,\operatorname{sg}Z).
\]

Reported default robotic-control constants are \(\alpha=0.5\), \(\gamma=9\), \(\rho=10^{-3}\), \(\epsilon=10^{-6}\), and \(\lambda_S=0.01\). Endpoint weights are SIGReg \(\lambda_D=0.03\), VISReg \(1.5\), and QQWorld \(3.5\); the general default is \(\lambda_S=0.01\) unless noted otherwise.

The penalty is positive when \(k<q\) and exactly zero when \(k\ge q\). There is no pressure to increase supply beyond demand. Setting \(\lambda_S=0\) recovers the Demand-Regularizer-only baseline.

Let \(\Delta(k)=[\log((q+\epsilon)/(k+\epsilon))]_+\). With demand and the endpoint stopped,

\[
\frac{\partial\mathcal S}{\partial k}=-\frac{2\Delta(k)}{k+\epsilon},
\qquad
\nabla_\phi^{\rm AD}\mathcal S=0.
\]

The Supply Regularizer instead updates encoder parameters through \(H\), bypassing the projector Jacobian. It cannot reduce the current mismatch by changing the stopped \(Z\), demand, or projector parameters. The task loss and \(\lambda_D\mathcal D(Z)\) retain their normal gradients through both encoder and projector.

## 5. Parameters, state, and computation

SADL adds **no auxiliary network, predictor, learned gate, learned interpolation coefficient, architectural change, or new trainable parameter**. The gate is a fixed ReLU-like function of existing tensors and scalar constants.

That does **not** mean zero cost or zero state. Covariance, whitening, log-determinant, and related operations add computation, and the reference demand \(\mathcal D(0)\) is cached as state. The paper describes FP32 capacity statistics within each task's local minibatch and Cholesky solves rather than explicit inverse square roots. It is a training-only objective with no added inference candidate search. Static inspection of the official `regularizers.py` found no `nn.Parameter`, but the primary report did not run a full PyTorch parameter-count test.

## 6. Experimental claims — author-reported

The following numbers are **not independently replicated benchmarks**. Protocols differ, and the primary research report preserves the full tables.

- In the ten-seed Flash LeWM/SIGReg diagnostic at epoch 2, the authors report **5/10 collapsed without SADL versus 0/10 with SADL**; all ten seeds without the Demand Regularizer collapsed. This specific diagnostic—not a universal collapse rate—is the source of the abstract's “50% to 0%” wording.
- Table 1 reports LeWM official success **31.9±5.7% → 65.0±3.5%** and INTACT official success **45.8±2.6% → 95.4±0.2%** for the stated Demand-only versus +SADL rows. Encoder effective ranks are approximately 14–20 for degraded baselines versus approximately 53 with SADL.
- For the **joint** block, the paper summarizes gains of **23.9–67.4 success points**, a **3.4–6.4×** encoder effective-rank increase, and latent prediction error reduced to **1/20–1/303** of baseline. The **single-task** block has separate ranges of 20.6–36.7 points, 3.35–3.44× rank, and 1/48–1/155 error; the protocols must not be interchanged.
- Primary performance runs use training seeds 0, 42, and 3072; the collapse diagnostic separately uses ten seeds. The historical single-task block pairs a MATH baseline encoder with Flash +SADL, so that headline is not fully backend-controlled. Appendix I separately reports matched-backend results.

Reported fixed-epoch image results also vary substantially by checkpoint:

| Dataset / protocol | Epoch | Baseline → +SADL accuracy | Mean paired gain |
|---|---:|---:|---:|
| ImageNet-LT, ViT-S/8, 3 seeds | 100 | 22.02 → 22.81% | +0.794 percentage points |
| Galaxy10, ViT-S/8, 3 seeds | 400 | 76.89 → 77.23% | +0.348 points |
| CIFAR-10, ResNet-18, 10 seeds | 1 | 50.81 → 52.64% | +1.830 points |
| CIFAR-10, same | 100 | 78.50 → 78.52% | +0.026 points; 4/10 seeds improved |
| Imagenette, LeJEPA ViT-S/8, 7 seeds | 20 | 35.60 → 44.51% | +8.906 points |
| Imagenette, same | 800 | 90.25 → 90.69% | +0.444 points; 6/7 seeds improved |

ImageNet-LT, Galaxy10, and Imagenette use an **online head**, while CIFAR-10 uses a **held-out ridge readout**; absolute scores are not directly comparable. On healthy CIFAR-10, the final gain is within seed noise.

The authors also report design ablations favoring the squared one-sided log penalty and direct Demand Regularizer gradients. Runtime/memory results are mixed: some native steps are slower while portable paths are faster but change backend/execution. The cost study uses short 40-update runs and does not establish full-epoch equal-performance overhead. These are author-reported ablations and measurements, not independent replications.

## 7. Limitations and interpretation boundaries

- The null-space argument is specific to **BatchNorm projectors**; other normalizations have different invariances.
- Exact collapse is different from near collapse. If \(H=\mathbf 1h_0^\top\), then covariance and cross-covariance vanish and both supply scores have zero first-order feature gradient. Exact zero excitation modes also remain zero under the stated excitation-only flow.
- Repair is not monotone or universal. The rescue appendix reports checkpoint- and host-dependent failures and non-monotone response to \(\lambda_S\); backend and numerical details matter.
- Transmission is a linear second-order proxy, not mutual information. High excitation/transmission can still represent nuisance or background variation rather than task-relevant information.
- Demand calibration is not valid for every loss: it requires nonnegative loss, finite positive \(\mathcal D(0)\), and a meaningful readout. Epsilon smoothing also changes ideal zero-demand boundary behavior.
- Evidence covers the stated small ViT-Tiny/ViT-S models and ResNet-18 image case, not broad architecture or scale coverage.
- Protocol and artifact differences remain: historical single-task backend pairing, different run batches, original image normalization, and the current official released configuration.
- The fixed image table uses the original excitation denominator \(d_U\log(1+\gamma)\), not always the finite-batch Eq. (3) denominator. They coincide in control when \(N-1>d_U\), but not for the stated ImageNet-LT image means. The report's finite-batch sensitivity runs are additional author experiments, not independent verification.

## 8. Official code and version caveats

- The arXiv v2 abstract, HTML, and TeX source do **not** link to the official project/code. The [official project page](https://zju3dv.github.io/SADL/) links the [official GitHub repository](https://github.com/zju3dv/SADL).
- The primary report inspected repository HEAD [`193a50621ddfc47a5a5f07c5a93c700b2b22fefc`](https://github.com/zju3dv/SADL/tree/193a50621ddfc47a5a5f07c5a93c700b2b22fefc), dated 19 December 2026—**after** paper v2. The released mode corresponding to the paper is `reference_excitation_free_energy` in `CanonicalCapacityMatching`.
- The current README describes one global BatchNorm population across tasks/GPUs and seeds 3072/3073/3074, whereas v2's primary tables use 0/42/3072 and per-task local capacity statistics/worker aggregation. Released Direct/CEM numbers are not identical to the paper tables. Pin both commit and configuration; “latest official code” is not an exact v2 reproduction.
- The demand-epsilon placement and image excitation-normalization differences above are also reproduction-relevant.
- No image-classification training code for the four paper datasets was found in that repository; its documented training/evaluation code is for LeWM/INTACT world models. [Hugging Face checkpoints/data](https://huggingface.co/DavidSunok/SADL) are linked separately and are not vendored here.
- Targeted searches recorded in the primary report found no independent replication of the exact LeWM/INTACT or four-image headline numbers. That is not a proof that no such replication exists; related third-party implementations use different protocols and are not equivalent replication.

## 9. Original offline example

[`examples/supply_demand_gate_demo.py`](examples/supply_demand_gate_demo.py) is **original archive code**, not copied upstream code. It uses only standard-library Python and deterministic synthetic matrices/vectors, so it runs offline without upstream code, data, weights, checkpoints, or model artifacts.

From this directory:

```bash
py -3 examples/supply_demand_gate_demo.py
```

(`python examples/supply_demand_gate_demo.py` also works where `python` is Python 3.)

The example independently implements small-matrix excitation and ridge transmission, a clearly labeled toy unit-scale Demand Regularizer, adaptive demand, minimum supply, and the one-sided gate/scalar derivative. It checks common-shift BatchNorm invariance, zero excitation for a constant matrix, an active deficit, and exactly zero penalty at/above demand. Its toy demand loss is **not** SIGReg, VISReg, or QQWorld. Plain Python does not perform autodiff: `sg(Z)` is represented by fixed endpoint values, and the script reports the routing algebraically rather than claiming a training run.

See [PROVENANCE.md](PROVENANCE.md) for exact source pins, verification depth, license limitations, execution results, and the required rights section. No upstream code, data, weights, checkpoints, or model artifacts are vendored in this folder.
