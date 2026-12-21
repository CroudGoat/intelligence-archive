---
id: rc-equivariant-dna-ssm-pretraining
name: "Sub-Quadratic & Reverse-Complement Equivariant DNA Architectures (HyenaDNA / Caduceus)"
category: scientific-robotics
modalities:
  - bio-scientific
era: 2023
summary: "Complements long-context genomics models like Evo 2 with foundational attention-free single-nucleotide DNA families: long implicit convolutions enabling up to 1M-bp contexts without k-mer tokenization loss (HyenaDNA), and bidirectional Mamba blocks with built-in exact reverse-complement (RC) equivariance respecting DNA double-helix symmetry (Caduceus)."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - HyenaDNA
  - Caduceus
  - RC-Equivariant Mamba
  - Reverse-Complement Equivariance
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - genomics-long-context-dna-pretraining
    - mamba-2-structured-state-space
  conflicts_with: []
  evolved_from:
    - hyena-and-shortconv-hybrids
    - bidirectional-mlm-pretraining
observations:
  - source_label: "HyenaDNA (Nguyen et al., Stanford, NeurIPS 2023)"
    date: "2023-06"
    scale:
      params_total: "Lightweight implicit-conv Hyena models (~1M–6M+ params)"
      seq_len: 1000000
      precision: "fp32/bf16"
    outcome: positive
    metric: "long_range_genomic_context_scaling"
    delta: "Scaled single-nucleotide DNA sequence modeling up to 1M base pairs using sub-quadratic implicit long convolutions, avoiding k-mer/BPE frame-shift tokenization artifacts"
    notes: "Showed 500x longer contexts than classic BERT-era k-mer genomic Transformers at a fraction of the parameter count."
    source_url: "https://arxiv.org/abs/2306.15794"
    locator: "Section 2-4"
  - source_label: "Caduceus (Schiff et al., Cornell, ICML 2024)"
    date: "2024-03"
    scale:
      params_total: "BiMamba + RC-equivariant DNA MLM backbones"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "long_range_variant_effect_prediction"
    delta: "Built exact reverse-complement (RC) equivariance directly into bidirectional Mamba blocks (MambaDNA), outperforming non-equivariant DNA baselines several times larger on long-range variant-effect prediction"
    notes: "Eliminated the need to rely solely on brute-force RC data augmentation or test-time strand averaging."
    source_url: "https://arxiv.org/abs/2403.03234"
    locator: "Section 2-4"
assumptions:
  relies_on:
    - "Exact single-nucleotide alphabet ({A, C, G, T, N}) where Watson-Crick base pairing maps A↔T and C↔G under sequence reversal"
    - "Bidirectional context for regulatory DNA tasks (enhancer-promoter interactions act in both 5'→3' and 3'→5' directions)"
  why_it_stalled: "Unidirectional causal DNA LMs break double-helix strand symmetry (requiring expensive RC augmentation and risking inconsistent variant scoring across strands), while single-nucleotide MLM needs very long contexts to capture distal enhancers without diluting local motif gradients."
sources:
  - title: "HyenaDNA: Long-Range Genomic Sequence Modeling at Single Nucleotide Resolution"
    url: "https://arxiv.org/abs/2306.15794"
    kind: paper
  - title: "Caduceus: Bi-Directional Equivariant Long-Range DNA Sequence Modeling"
    url: "https://arxiv.org/abs/2403.03234"
    kind: paper
---

## Problem & Motivation

Standard NLP Transformers break down on genomic DNA for three fundamental reasons:
1. **Tokenization Frame-Shift Fragility:** K-mer or BPE tokenization groups nucleotides into multi-base chunks—a **single-nucleotide mutation (SNP)** or 1-bp insertion shifts *every* downstream token ID, shattering representations of disease-causing variants!
2. **Distal Regulation Horizon:** Human enhancers regulate target promoters from **100K–1M base pairs** away—far beyond quadratic `O(L^2)` attention budgets.
3. **Double-Helix Strand Symmetry (Reverse-Complement Equivariance):** DNA is double-stranded. Reading `5'-ATGCA-3'` on the forward strand carries the exact same physical sequence information as reading its **reverse complement** `5'-TGCAT-3'` (`A↔T`, `C↔G`, reversed!) on the opposite strand. Standard LMs assign completely different predictions to the same gene depending on which strand is fed in!

**HyenaDNA** attacks (1)+(2) with sub-quadratic implicit long convolutions up to **1M bp** at single-nucleotide resolution; **Caduceus** attacks (1)+(2)+(3) by baking **exact reverse-complement (RC) equivariance** directly into **bidirectional Mamba** layers (`MambaDNA`).

## Mechanism & Clean-Room Architecture

- **HyenaDNA (Causal Single-Nucleotide Implicit Long Convolutions):** Uses a tiny 4-base vocab (`A, C, G, T, N`) and stacks `Hyena` operators (elementwise multiplicative gating + FFT-based implicit long convolutions parameterized by positional MLPs). Complexity scales `O(L log L)`, reaching 1M-bp contexts for next-nucleotide pre-training.
- **Caduceus (RC-Equivariant Bidirectional Mamba, `RCPS`):**
  - **RC Operator `RC(x)`:** Reverses the sequence along the length axis (`flip(dim=1)`) *and* swaps embedding channels paired according to Watson-Crick complements (`A↔T`, `C↔G` — generalized inside hidden layers by splitting channels into `(h, h_rc)` or reversing channel order!).
  - **RC-Equivariant Embedding:** Embed `x` and `RC(x)` using shared weights and concatenate along channels with sequence + channel reversal on the second half: `E_rc(x) = [Embed(x), RC_hidden(Embed(RC(x)))]` (where `RC_hidden` flips both the sequence axis and channel order, matching `_rc_hidden` below).
  - **RC-Equivariant `BiMamba` Block:** Share a single **bidirectional Mamba** module `M` across both views so that reversing and complementing the input yields the **exact mathematically reversed/channel-swapped hidden state**:
    `y = 0.5 * (M(x) + RC_hidden(M(RC_hidden(x))))` (plus symmetric forward+backward scans inside `M`!).
  - **Invariant vs. Equivariant Heads:** Pool with RC-invariant summing for sequence-level classification (e.g., enhancer activity), or apply RC-equivariant projection for base-pair-level variant scoring/MLM.

```python
import torch
import torch.nn as nn

# Vocab convention: 0=A, 1=C, 2=G, 3=T, 4=N (complements: A<->T => 0<->3, C<->G => 1<->2)
COMP_MAP = torch.tensor([3, 2, 1, 0, 4])

def reverse_complement_ids(ids: torch.Tensor) -> torch.Tensor:
    """ids: [B, L] integer nucleotides -> reversed & Watson-Crick complemented."""
    cmap = COMP_MAP.to(ids.device)
    return cmap[ids].flip(dims=[1])

class RCEquivariantBlock(nn.Module):
    """Parameter-sharing Reverse-Complement Equivariant wrapper for any BiMamba/BiSSM layer.
    Maintains f(RC_hidden(x)) == RC_hidden(f(x)) EXACTLY by construction!
    """
    def __init__(self, core_seq_layer: nn.Module):
        super().__init__()
        self.core = core_seq_layer

    @staticmethod
    def _rc_hidden(h: torch.Tensor) -> torch.Tensor:
        # Reverse BOTH sequence axis (dim=1) AND channel order (dim=2)
        return h.flip(dims=[1, 2])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, L, D]
        return 0.5 * (self.core(h) + self._rc_hidden(self.core(self._rc_hidden(h))))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Exact Equivariance Check (Verify Numerically!):** A single misplaced absolute positional embedding, causal-only scan, or un-mirrored bias vector silently breaks RC equivariance! **Always** run a unit test asserting `|| model(RC(x)) - RC_out(model(x)) || < 1e-5` (in `float32`).
- **Channel-Mirror Bias Symmetry:** For `f(h.flip(-1)) == f(h).flip(-1)` to hold strictly inside linear layers and biases, `RC_hidden` paired blocks must share the mirrored weights (`W` + `W.flip()` or explicit `(h_fwd, h_rev)` twin streams); notice the symmetric wrapper `0.5 * (core(h) + rc(core(rc(h))))` guarantees exact equivariance for *any* arbitrary `core` module (including RMSNorm, MLPs, and BiMamba) at `2×` core FLOP cost, whereas Caduceus's fused **RCPS** parameter sharing avoids redundant forward overhead on inner projections.
- **Unidirectional vs. Bidirectional Tasks:** Next-token causal DNA models (`HyenaDNA`, `Evo 2` in `genomics-long-context-dna-pretraining`) shine for **generative sequence design**, whereas bidirectional RC-equivariant MLM (`Caduceus`) excels at **discriminative variant-effect calibration & regulatory classification**.
- **FFT Precision in Hyena:** Long implicit FFT convolutions under `fp16` frequently overflow or suffer phase drift; run FFT multiply-accumulate kernels in **`float32`**.

## Knobs & Hyperparameters

| Knob | Safe Default | Notes |
| --- | --- | --- |
| `tokenization` | Single-nucleotide (`A,C,G,T,N`) | Zero frame-shift distortion on SNPs and indels. |
| `rc_symmetry` | Exact RCPS (Caduceus) | Halves redundant hypothesis space vs. post-hoc augmentation. |
| `mask_ratio` (MLM) | `~0.15` (standard MLM) | Pair with long-context windows (`32K–131K` bp) for distal enhancers. |
| `fft_precision` (Hyena) | `float32` | Prevents spectral overflow on `100K–1M` bp sequences. |
| `eval_strand_check` | Verify exact forward/RC match | Catches subtle strand-bias bugs immediately. |

## 100-Step Smoke Test

1. **Exact RC Equivariance Unit Test:** Pass random nucleotide batch `x` and `reverse_complement_ids(x)`. Assert `max_abs_diff < 1e-4` (in `float32`) between `model(RC(x))` and `RC_expected(model(x))`!
2. **Base-Resolution SNP Sensitivity:** Flip 1 single nucleotide at the center of a 32K-bp sequence and verify non-zero localized representation delta (confirming no accidental over-smoothing).
3. **Long-Context Throughput Check:** Confirm memory scales *linearly* (not quadratically!) from `8K` to `128K` bp.

## When NOT to Use

- **When generating novel synthetic genomes/operons autoregressively:** Bidirectional MLM/RC-equivariant encoders are non-causal and cannot directly sample new DNA strings token-by-token; use causal hybrid DNA LMs like Evo 2 (`genomics-long-context-dna-pretraining`).
- **On protein amino-acid sequences:** Proteins are *single-stranded* (`N-terminus → C-terminus`) and have **NO** reverse-complement symmetry! Applying RC equivariance to proteins violates biochemistry—use `protein-language-model-pretraining-esm`.
