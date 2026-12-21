---
id: equivariant-3d-molecular-pretraining
name: "Equivariant Higher-Order Message Passing vs. Non-Equivariant 3D Diffusion (MACE / AlphaFold 3)"
category: scientific-robotics
modalities:
  - bio-scientific
era: 2024
summary: "Contrasts strict E(3)-equivariant higher-body-order tensor-product architectures (MACE) for quantum-accurate interatomic force fields against scalable non-equivariant atom-level diffusion with SE(3) data augmentation (AlphaFold 3) for biomolecular complexes."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - systems-throughput
trades_off:
  - systems-throughput
  - stability
evidence_tier: T1_replicated_ablation
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
blast_radius: local-module
symptoms_addressed:
  - low-mfu
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - ddpm-and-score-based-diffusion
    - dit-and-mmdit-adaln-zero
    - protein-language-model-pretraining-esm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "MACE Higher-Order Equivariant MPNN (NeurIPS 2022)"
    date: "2022-06"
    scale:
      params_total: "1M-15M (MACE / MACE-MP-0)"
      tokens: "rMD17, 3BPA, AcAc, Materials Project trajectories"
    outcome: positive
    metric: "force_mae_and_extrapolation"
    delta: "4-body (nu=3) E(3)-equivariant messages via atomic cluster expansion achieved state-of-the-art quantum force accuracy in just 2 message-passing layers, outperforming 6-layer 2-body equivariant networks on high-temperature 3BPA extrapolation at higher speed."
    source_url: "https://arxiv.org/abs/2206.07697"
    locator: "Section 3 & Tables 1-3"
  - source_label: "AlphaFold 3 Non-Equivariant All-Atom Diffusion (Nature 2024)"
    date: "2024-05"
    scale:
      params_total: "Pairformer + non-equivariant Atom Diffusion Module"
      tokens: "PDB + distilled biomolecular complexes"
    outcome: positive
    metric: "posebusters_and_complex_accuracy"
    delta: "Replacing AF2 rigid residue-frame IPA with a non-equivariant atom-level diffusion Transformer trained under random global SE(3) augmentation improved protein-ligand docking (>50% over Vina/RoseTTAFold All-Atom) and unified proteins, DNA, RNA, ligands, and ions."
    source_url: "https://doi.org/10.1038/s41586-024-07487-w"
    locator: "Main Text, Fig. 1, & Methods Section 3.7"
assumptions:
  relies_on:
    - "Physical potential energy surfaces are strictly invariant to E(3) rotations and translations, while conservative forces transform equivariantly as -grad(E)."
    - "Choice between hard architectural equivariance vs. SE(3) data augmentation depends sharply on whether conservative MD force fields or large-scale multimodal biomolecular structure generation is targeted."
  why_it_stalled: "Early 2-body equivariant spherical-harmonic networks incurred severe O(L_max^6) tensor-product overhead and poor Tensor Core utilization; MACE reduced depth to 2 layers via higher-order ACE contractions while AlphaFold 3 showed non-equivariant diffusion + Kabsch alignment scales cleanly across arbitrary biomolecular chemistry."
sources:
  - title: "MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields"
    url: "https://arxiv.org/abs/2206.07697"
    kind: paper
  - title: "Accurate structure prediction of biomolecular interactions with AlphaFold 3"
    url: "https://doi.org/10.1038/s41586-024-07487-w"
    kind: paper
---

## Problem & Motivation

Pre-training foundation models over 3D atomic geometry (materials, small molecules, catalysts, protein-ligand-nucleic acid complexes) faces a core architectural fork: **Hard Equivariance vs. Learned Symmetry (Data Augmentation)**.

Physical 3D systems obey Euclidean symmetry $E(3)$ (or chiral $SE(3)$ for biomolecules, since L- vs. D-amino acids are chemically distinct!). Rotate a molecule by $R \in SO(3)$ and translate by $t \in \mathbb{R}^3$:
- Scalar energy $E(R\mathbf{x} + t) = E(\mathbf{x})$ must remain **invariant**.
- Atomic forces and denoised coordinates $\mathbf{F}(R\mathbf{x} + t) = R\mathbf{F}(\mathbf{x})$ must transform **equivariantly**.

The two winning paradigms in 2024–2026 occupy opposite corners of the compute-vs-physics frontier:
1. **Hard $E(3)$-equivariant higher-body-order MPNNs (MACE):** Optimal for universal interatomic force fields (MLIPs) where sub-meV/Å quantum precision, out-of-distribution temperature extrapolation, and exact energy conservation ($\mathbf{F} = -\nabla_{\mathbf{x}} E$) are mandatory.
2. **Non-equivariant all-atom diffusion Transformers with $SE(3)$ augmentation (AlphaFold 3):** Optimal for generative 3D structure prediction of large multi-modal biomolecular complexes where GPU Tensor Core throughput, flexible chemistry (proteins + DNA + ligands + ions), and generative multimodality dominate.

## Mechanism & Clean-Room Architecture

### Paradigm A: Higher-Order $E(3)$-Equivariant Message Passing (MACE)
- Represent node features as spherical harmonic irreducible representations (`irreps`, angular momentum $l = 0, 1, \dots, L_{\max}$).
- Instead of passing 6 layers of 2-body messages, compute a pooled 2-body atomic basis $A_i$ from local neighbors within cutoff $r_{\text{cut}}$, then take the **tensor product of $A_i$ with itself $\nu$ times** (e.g., $\nu = 3 \Rightarrow$ 4-body correlation) symmetrized via generalized Clebsch-Gordan coefficients in a single layer.
- Because 4-body angular correlations are captured inside just **2 message-passing layers**, the receptive field stays compact (critical for parallel molecular dynamics across GPUs) while dramatically improving high-temperature extrapolation.
- Predict total scalar potential energy $E = \sum_i E_i$ and obtain conservative forces via automatic differentiation: $\mathbf{F}_i = -\partial E / \partial \mathbf{r}_i$ (training jointly on energy + force + stress losses).

### Paradigm B: Non-Equivariant All-Atom Diffusion with Random $SE(3)$ Augmentation (AlphaFold 3)
- Encode coarse pairwise chemical/evolutionary relationships in a **Pairformer** (48 blocks of triangular multiplicative updates + pair-biased attention on tokens; no MSA stack bottleneck).
- Pass single/pair representations to a **non-equivariant Atom-Level Diffusion Transformer** operating directly on raw 3D Cartesian atom coordinates $\mathbf{x} \in \mathbb{R}^{N_{\text{atoms}} \times 3}$.
- At every training step, sample a random uniform rotation $R \in SO(3)$ and translation $t$, apply it to the ground-truth structure `x_gt`, add EDM-scaled Gaussian noise `x_sigma = R @ x_gt + t + sigma * eps`, and predict denoised coordinates `x_hat`.
- **Crucial symmetry loss (Aligned Weighted MSE):** Rather than computing raw coordinate MSE directly (or breaking chirality), align the ground truth onto the predicted coordinates using weighted **Kabsch rigid alignment** (with stop-gradient on the alignment matrix `R_align, t_align`) and weight chemically critical atoms (e.g., nucleic acids, ligands) higher—plus an explicit distance-based / bond-length loss (smooth LDDT) to prevent steric clashes.

```python
import torch

def kabsch_aligned_diffusion_loss(
    x_pred: torch.Tensor,      # [B, N, 3] predicted denoised atom coordinates
    x_true: torch.Tensor,      # [B, N, 3] randomly SE(3)-augmented ground truth
    atom_weights: torch.Tensor,# [B, N] higher weight on ligands / nucleic acids
    sigma: torch.Tensor,       # [B] EDM noise level
    sigma_data: float = 16.0,  # Angstrom scale for biomolecular complexes
) -> torch.Tensor:
    """AF3-style weighted rigid-aligned MSE with stop-gradient on Kabsch alignment."""
    with torch.no_grad():
        w = atom_weights.unsqueeze(-1)  # [B, N, 1]
        w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-8)
        mu_pred = (w * x_pred).sum(dim=1, keepdim=True) / w_sum
        mu_true = (w * x_true).sum(dim=1, keepdim=True) / w_sum

        p = x_pred - mu_pred
        q = x_true - mu_true
        # Covariance H = Q^T W P -> [B, 3, 3]
        H = torch.einsum("bni,bnj->bij", w * q, p)
        U, _, Vt = torch.linalg.svd(H)
        # Enforce proper rotation det(R) = +1 (preserve molecular chirality!)
        det = torch.det(Vt.transpose(-1, -2) @ U.transpose(-1, -2))
        sign = torch.ones_like(U[:, :, 0])
        sign[:, -1] = torch.where(det < 0, -1.0, 1.0)
        R = Vt.transpose(-1, -2) @ torch.diag_embed(sign) @ U.transpose(-1, -2)

        x_true_aligned = torch.einsum("bij,bnj->bni", R, q) + mu_pred

    # EDM noise-level weighting
    edm_weight = (sigma.pow(2) + sigma_data ** 2) / ((sigma * sigma_data) ** 2 + 1e-8)
    sq_err = ((x_pred - x_true_aligned).pow(2).sum(dim=-1) * atom_weights).mean(dim=-1)
    return (edm_weight * sq_err).mean()
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Chirality reflection bug in Kabsch SVD:** If you omit the `det(R) = +1` sign correction in Kabsch alignment, `SO(3)` silently degrades into `O(3)` (allowing reflections). The model will then happily generate mirror-image D-amino acids and wrong-enantiomer drug ligands with zero alignment penalty! Always enforce `det(R) = +1`.
- **Precision island for SVD & conservative force autodiff:** Running `torch.linalg.svd` or second-order force backpropagation (`torch.autograd.grad(E, pos, create_graph=True)`) in BF16/FP16 causes catastrophic NaNs and jagged force landscapes. Always cast coordinate positions, Kabsch SVD, and energy-to-force autodiff to **FP32** (and FP64 during MLIP verification).
- **Diffusion hallucination in disordered regions (AF3):** Unlike AF2's regression head (which outputs harmless straight-ribbon "spaghetti" for unstructured protein loops), diffusion models trained on clean PDB structures hallucinate plausible-looking spurious $\alpha$-helices in genuinely disordered regions unless cross-distilled on AF2-predicted disordered structures during pre-training.
- **Force-to-energy loss weighting in MLIPs (MACE):** Forces provide $3N$ scalar labels per configuration vs. 1 total energy label. Start training with high force weight (e.g., `w_force = 1000`, `w_energy = 1–40`), then switch to higher energy weight in the final 20% cooldown stage (SWA / EMA) to nail both energy surfaces and force derivatives.
- **Cutoff discontinuity in equivariant MPNNs:** A hard radial cutoff $r_{\text{cut}}$ produces discontinuous forces as atoms cross the boundary, blowing up molecular dynamics integrators. Always multiply radial basis functions by a smooth polynomial envelope whose value and first two derivatives vanish at $r_{\text{cut}}$.

## Knobs & Hyperparameters

| Knob | Typical Range | Default | Notes |
|---|---|---|---|
| Paradigm choice | Equivariant (MACE) vs. Non-equivariant Diffusion (AF3) | MACE for MLIPs/MD; AF3-style for complex structure gen | Never use non-conservative heads for long NVE MD |
| MACE correlation order `nu` & `L_max` | `nu=3` (4-body), `L_max=1–2` | `nu=3, L_max=2, 2 layers` | Captures high-order geometry in 2 hops |
| AF3 EDM `sigma_data` | `10–20 Å` | `16.0 Å` | Matches standard deviation of biomolecular coordinates |
| Alignment precision | FP32 | FP32 (`det(R)=+1`) | Prevents SVD NaNs and mirror-image chirality flips |
| Force / Energy loss ratio (MLIP) | `1000:1` → `10:100` (stage 2) | Two-stage SWA schedule | High force weight early, tighter energy weight late |

## 100-Step Smoke Test

1. **Exact symmetry & chirality unit test (step 0):**
   - *Equivariant (MACE):* Apply 10 random $R \in SO(3)$ rotations to a test molecule; verify $|E(Rx) - E(x)| < 10^{-5}$ and $\|F(Rx) - R F(x)\| < 10^{-5}$. Verify finite-difference numerical gradient matches analytical `-autograd(E, x)` to `< 1e-4`.
   - *Non-equivariant Diffusion (AF3):* Feed a chiral L-alanine peptide and its mirror D-enantiomer into `kabsch_aligned_diffusion_loss`; verify loss is **strictly positive** (`> 0.1 Å²`), confirming chirality is preserved (`det(R) = +1`).
2. **Single-complex overfit (steps 1–100):** Overfit 1 small crystal/molecule (MACE) or 1 small 100-atom complex (AF3 diffusion); verify force MAE drops `< 50 meV/Å` or denoised Kabsch RMSD drops `< 1.0 Å` cleanly without SVD or gradient NaNs.

## When NOT to Use

- **Pure sequence-level evolutionary screening (millions of proteins):** Running 3D atom-level Pairformers or equivariant MPNNs is 100–1000× slower than sequence protein LMs (ESM-2/ESM3); filter with sequence LMs first, then fold top candidates in 3D.
- **Rigidly fixed-grid fluid/weather PDE simulations:** Regular-grid Fourier Neural Operators (FNO) or spherical vision transformers outperform particle-graph equivariant MPNNs on Eulerian meshes.
