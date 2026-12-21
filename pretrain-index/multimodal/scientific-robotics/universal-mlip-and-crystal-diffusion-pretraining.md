---
id: universal-mlip-and-crystal-diffusion-pretraining
name: "Periodic Crystal Diffusion & Scalable Universal Interatomic Potentials (MatterGen / EquiformerV2 / Orb / SevenNet)"
category: scientific-robotics
modalities:
  - bio-scientific
era: 2023
summary: "Bridges inverse inorganic materials discovery via joint periodic diffusion over lattices, atom types, and fractional coordinates with property-adapter fine-tuning (MatterGen) alongside fast universal ML interatomic potentials spanning DFT-level energies and forces via higher-degree SE(3)-equivariant Transformers (EquiformerV2, SevenNet) or scalable non-equivariant diffusion-pretrained GNNs (Orb)."
optimizes:
  - compute-efficiency
  - downstream-inference
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - MatterGen
  - EquiformerV2
  - Orb
  - SevenNet
  - Universal MLIP
  - Crystal Diffusion
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
  - low-mfu
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - equivariant-3d-molecular-pretraining
    - ddpm-and-score-based-diffusion
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "EquiformerV2 (Liao et al., Meta FAIR, ICLR 2024)"
    date: "2023-06"
    scale:
      params_total: "Higher-degree SE(3)-equivariant Transformer (OC20 / OC22 DFT datasets)"
      precision: "fp32/bf16"
    outcome: positive
    metric: "dft_energy_and_force_mae"
    delta: "Replacing expensive full SO(3) convolutions with eSCN-style SO(2) linear rotations unlocked scaling SE(3)-equivariant Transformers to higher spherical-harmonic degrees (L_max >= 4), sharply improving catalyst DFT energy/force accuracy"
    notes: "Showed higher-degree angular representations pay off directly on periodic surface catalysis."
    source_url: "https://arxiv.org/abs/2306.12059"
    locator: "Section 2-4"
  - source_label: "MatterGen (Zeni et al., Microsoft Research, 2023 / Nature 2025)"
    date: "2023-12"
    scale:
      params_total: "Periodic diffusion model over lattice, atom species, and fractional coordinates"
      precision: "fp32"
    outcome: positive
    metric: "stable_unique_novel_inorganic_crystals"
    delta: "Jointly diffused periodic lattice matrices, discrete atom types, and wrapped fractional coordinates—plus lightweight property-adapter fine-tuning—to generate novel stable inorganic materials with targeted chemical/magnetic/mechanical properties"
    notes: "Required strict periodic boundary condition (PBC) wrapping and space-group awareness."
    source_url: "https://arxiv.org/abs/2312.03687"
    locator: "Section 2-4"
  - source_label: "Orb (Neumann et al., Orbital Materials, 2024) & SevenNet (Park et al., 2024)"
    date: "2024-10"
    scale:
      params_total: "Universal MLIPs trained on large periodic DFT trajectories (MPtrj / Alexandria)"
      precision: "fp32/bf16"
    outcome: positive
    metric: "universal_mlip_speed_vs_accuracy"
    delta: "Orb paired diffusion pre-training + scalable non-equivariant GNNs for orders-of-faster inference vs equivariant models; SevenNet scaled equivariant message passing via multi-GPU graph parallelism"
    notes: "Highlighted the central MLIP tradeoff: non-conservative direct force heads run much faster but risk energy drift in long MD simulations."
    source_url: "https://arxiv.org/abs/2410.22570"
    locator: "Section 2-4"
assumptions:
  relies_on:
    - "Periodic Boundary Conditions (PBC) wrapping fractional atomic coordinates into the unit cell torus [0, 1)^3"
    - "Consistent DFT functional/reference calibration across pre-training datasets (mixing incompatible DFT functionals introduces systematic energy offsets)"
  why_it_stalled: "Direct non-conservative force heads (predicting F directly without -∇_r E) violate energy conservation during long NVE/NVT molecular dynamics trajectories, causing silent drift or heating/cooling explosions; crystal diffusion also produces unstable duplicate overlapping atoms without careful PBC wrapping and relaxation filtering."
sources:
  - title: "MatterGen: a generative model for inorganic materials design"
    url: "https://arxiv.org/abs/2312.03687"
    kind: paper
  - title: "EquiformerV2: Improved Equivariant Transformer for Scaling to Higher-Degree Representations"
    url: "https://arxiv.org/abs/2306.12059"
    kind: paper
  - title: "Orb: A Fast, Scalable Neural Network Potential"
    url: "https://arxiv.org/abs/2410.22570"
    kind: paper
  - title: "Scalable Parallel Algorithm for Graph Neural Network Interatomic Potentials in Molecular Dynamics Simulations (SevenNet)"
    url: "https://arxiv.org/abs/2402.03789"
    kind: paper
---

## Problem & Motivation

Inorganic materials science and computational chemistry face two coupled bottlenecks that standard molecule models fail to handle:
1. **Periodic Crystals Are Not Floating Molecules:** Bulk solids repeat infinitely along a `3 × 3` unit-cell lattice `L`. Atom coordinates live on a **periodic 3-torus** `f ∈ [0, 1)^3`—crossing `1.0` wraps cleanly back to `0.0`! Naive Euclidean diffusion or un-wrapped neighbor graphs explode at unit-cell boundaries.
2. **DFT Cost vs. Equivariance Overhead:** Exact Quantum Mechanical Density Functional Theory (DFT) scales `O(N^3)` in electrons. Classic high-degree SE(3)-equivariant GNNs match DFT accuracy closely but hit steep Clebsch-Gordan tensor-product compute walls—forcing a major architectural split between **higher-degree equivariant Transformers (`EquiformerV2`, `SevenNet`)** and **ultra-fast diffusion-pretrained non-equivariant GNNs (`Orb`)**.

## Mechanism & Clean-Room Architecture

- **Joint Periodic Crystal Diffusion (`MatterGen`):** Represent a crystal with `N` atoms as tuple `M = (A, F, L)` where:
  - `A ∈ {1..100}^N`: discrete atom species (corrupted via absorbing/uniform discrete diffusion).
  - `F ∈ [0, 1)^{N × 3}`: fractional coordinates on the torus (corrupted via **Wrapped Normal** score matching modulo `1.0`!).
  - `L ∈ R^{3 × 3}`: symmetric lattice matrix (corrupted toward an average volume-scaled cubic prior).
  - For inverse design (e.g., target band gap or bulk modulus), attach zero-initialized **property adapter layers** fine-tuned with Classifier-Free Guidance.
- **Universal MLIPs (`EquiformerV2` vs. `Orb`):**
  - **EquiformerV2:** Uses `eSCN` edge-aligned coordinate frames to reduce expensive `O(L_max^6)` SO(3) tensor products into **`O(L_max^3)` SO(2) linear layers**, unlocking high angular resolution (`L_max = 4–6`) inside graph attention.
  - **Orb (Fast Non-Equivariant + Diffusion Pre-training):** Drops strict SO(3) equivariant layers for fast standard MLP/attention message passing + **rotational data augmentation** and **denoising diffusion pre-training** on equilibrium crystal configurations—then fine-tunes on DFT energies, forces, and stress tensors.

```python
import torch
import torch.nn.functional as F

def periodic_wrapped_coord_noise(frac_coords: torch.Tensor, sigma: torch.Tensor):
    """MatterGen-style periodic torus perturbation: wraps fractional coords back to [0, 1)."""
    # frac_coords: [N, 3] in [0, 1), sigma: [N, 1] noise scale
    eps = torch.randn_like(frac_coords)
    noisy = (frac_coords + sigma * eps) % 1.0                           # exact PBC wrap on 3-torus!
    # Minimum-image displacement score target (handles wrap boundary 0.99 <-> 0.01!)
    delta = noisy - frac_coords
    delta = delta - torch.round(delta)                                  # in [-0.5, 0.5]
    # Small-sigma leading-order wrapped-normal score approximation (exact wrapped normal sums over periodic images for large sigma)
    return noisy, -delta / (sigma ** 2 + 1e-8)

def conservative_mlip_forces(energy_fn, pos: torch.Tensor, *args) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes EXACT energy-conserving forces F = -dE/dr via autograd."""
    pos_req = pos.detach().requires_grad_(True)
    energy = energy_fn(pos_req, *args).sum()
    forces = -torch.autograd.grad(energy, pos_req, create_graph=True)[0]
    return energy, forces
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Direct Non-Conservative Force Heads Drift in Long MD:** Predicting forces `F_hat` from a separate linear head (faster: avoids `autograd.grad` backward!) breaks curl-free energy conservation (`∇ × F ≠ 0`). Over tens of thousands of molecular dynamics steps, non-conservative errors inject fake phantom heat or freeze atoms unphysically. For **long MD trajectories or geometry relaxation**, prefer **conservative forces `F = -∇_r E`** (with `create_graph=True` during training!).
- **Minimum-Image Convention Is Mandatory:** Computing `r_i - r_j` without subtracting `round(f_i - f_j)` in fractional coordinates breaks whenever an atom sits near a cell face (`0.98` vs `0.02`), silently corrupting neighbor distances and wrapped-normal scores!
- **Mixing Incompatible DFT Functionals:** Training a single universal MLIP on raw uncalibrated energies pooled from PBE, r2SCAN, and hybrid functionals produces giant systematic jumps on energy-hull stability—always harmonize reference offsets or pass explicit DFT functional embeddings.
- **FP32 Required for Force Second-Derivatives:** Computing conservative training loss `|| -∇_r E - F_dft ||^2` requires double-backward (`d^2 E / dθ dr`). Run energy-gradient layers in **`float32`** to prevent gradient underflow/NaNs!

## Knobs & Hyperparameters

| Knob | Safe Default | Notes |
| --- | --- | --- |
| `force_mode` | Conservative (`-∇_r E`) for MD | Direct heads are faster for static screening but non-conservative. |
| `pbc_handling` | Exact minimum-image wrap | Never omit across unit-cell torus boundaries `[0, 1)^3`. |
| `l_max` (EquiformerV2) | `4 – 6` | SO(2) reduction keeps higher angular degrees computationally feasible. |
| `force_vs_energy_weight` | Heavily weight forces (`~10–100×`) | Per-atom forces carry `3N` supervision signals vs. `1` scalar energy per cell. |
| `precision` (forces) | `float32` | Critical for stable conservative force autograd & MD energy drift. |

## 100-Step Smoke Test

1. **Exact Periodic Translation Invariance:** Shift every fractional atom coordinate by `+0.37` modulo `1.0` (`(f + 0.37) % 1.0`). Predicted energy and forces must stay identical (`max_abs_diff < 1e-5` in `float32`)!
2. **Curl-Free Conservation Test (Direct vs. Conservative):** Compare predicted forces against finite-difference `(E(r+δ) - E(r-δ)) / (2δ)` along random coordinates; conservative heads match to `<1e-4`.
3. **Overlap / Clash Filter (Crystal Diffusion):** Check generated crystal samples for minimum inter-atomic distance `d_min > 0.5 Å` before expensive DFT validation.

## When NOT to Use

- **On large biomolecular protein-ligand folding/binding where quantum DFT forces aren't needed:** Use all-atom structural co-folding (`all-atom-pairformer-biomolecular-pretraining`).
- **When predicting pure non-periodic gas-phase molecules with tiny datasets (<1K structures):** Standard compact invariant/equivariant GNNs (`equivariant-3d-molecular-pretraining`) generalize faster without heavy universal crystal pre-training.
