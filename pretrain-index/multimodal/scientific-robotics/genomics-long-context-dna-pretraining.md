---
id: genomics-long-context-dna-pretraining
name: "Single-Nucleotide Million-BP Genomic Pre-training (Evo 2 / StripedHyena 2)"
category: scientific-robotics
modalities:
  - bio-scientific
era: 2025
summary: "Pre-trains autoregressive multi-hybrid convolutional-attention foundation models (StripedHyena 2) at single-nucleotide resolution across trillions of DNA base pairs up to 1M-bp context windows via multi-stage context extension, reverse-complement awareness, and eukaryotic exon/intron loss reweighting."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
trades_off:
  - systems-throughput
  - stability
evidence_tier: T2_single_ablation
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
blast_radius: distributed-kernel
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - sequence-length-curriculum
    - hybrid-ssm-transformer-interleaving
    - context-parallelism-ring-ulysses
    - fp8-blockwise-training
    - rope-and-context-extension
  conflicts_with:
    - bpe-and-vocab-scaling
  evolved_from:
    - hyena-and-shortconv-hybrids
observations:
  - source_label: "Evo 2 7B & 40B Multi-Domain Genomic Pre-training"
    date: "2025-02"
    scale:
      params_total: "7B and 40B (StripedHyena 2)"
      tokens: "9.3T nucleotides (OpenGenome2, >128k species)"
      seq_len: "8192 -> 1048576 bp"
    outcome: positive
    metric: "brca1_zero_shot_variant_auroc"
    delta: ">90% AUROC zero-shot predicting clinical pathogenicity of BRCA1 coding and non-coding single-nucleotide variants directly from likelihood differences, plus de novo whole-mitochondrial and phage genome generation."
    source_url: "https://doi.org/10.1101/2025.02.18.638918"
    locator: "Abstract, Section 2, & Fig. 2-3"
  - source_label: "StripedHyena 2 vs. Pure Transformer & Hyena-1 Scaling"
    date: "2025-02"
    scale:
      params_total: "1B-40B"
      seq_len: "Up to 1M tokens"
    outcome: positive
    metric: "throughput_and_long_context_loss"
    delta: "Interleaving short explicit (SE), medium regularizing (MR), and long implicit Hyena-LI convolutions with periodic rotary attention matched or beat pure Transformer perplexity while scaling throughput cleanly to 1M-bp sequences."
    source_url: "https://doi.org/10.1101/2025.02.18.638918"
    locator: "Section 2.2 & Architecture Ablations"
  - source_label: "AlphaGenome (Nature 649, Jan 2026)"
    date: "2026-01"
    scale:
      seq_len: 1000000
    outcome: positive
    metric: "regulatory_variant_effect_prediction"
    delta: "Supervised 1-Mb sequence-to-function model predicting thousands of functional genomic tracks up to 1-bp resolution across expression, chromatin, TF binding, contact maps, and splicing; matches or exceeds strongest external models on 25 of 26 variant-effect evaluations"
    notes: "Complements unsupervised Evo 2 likelihood modeling; see alphagenome-regulatory-genomics-pretraining."
    source_url: "https://doi.org/10.1038/s41586-025-10014-0"
    locator: "Abstract & Results (Nature 649, 1206-1218)"
  - source_label: "AlphaGenome 2 Announcement (Google DeepMind, 2026)"
    date: "2026"
    outcome: positive
    metric: "cell_type_specific_variant_effect"
    delta: "Extends regulatory variant-effect modeling from broad tissues to hundreds of specific human cell types"
    notes: "Follow-on announcement blog; exact internal training details not disclosed."
    source_url: "https://deepmind.google/blog/alphagenome-2-deciphering-how-cells-read-dna-to-better-understand-disease/"
    locator: "Announcement blog"
assumptions:
  relies_on:
    - "Functional genomic signals span 6 orders of magnitude in distance: 3-bp codons, 100-bp splice sites, 10-kb operons, and 100-kb–1M-bp eukaryotic enhancer-promoter loops."
    - "Single-base insertions/deletions cause reading-frame shifts that subword BPE/k-mer boundary changes corrupt."
  why_it_stalled: "First-generation DNA LMs (DNABERT, Nucleotide Transformer) relied on 6-mer/BPE tokenizers with 512–6,000 bp context windows, missing distal eukaryotic enhancers and breaking exact single-nucleotide mutation scoring until multi-hybrid StripedHyena 2 + Context Parallelism unlocked 1M-bp single-base training."
sources:
  - title: "Genome modeling and design across all domains of life with Evo 2 (bioRxiv)"
    url: "https://doi.org/10.1101/2025.02.18.638918"
    kind: paper
  - title: "Genome modeling and design across all domains of life with Evo 2 (Nature)"
    url: "https://doi.org/10.1038/s41586-026-10176-5"
    kind: paper
  - title: "ArcInstitute/evo2 Reference Repository"
    url: "https://github.com/ArcInstitute/evo2"
    kind: repository
  - title: "Advancing regulatory variant effect prediction with AlphaGenome"
    url: "https://doi.org/10.1038/s41586-025-10014-0"
    kind: paper
  - title: "AlphaGenome 2: Deciphering how cells read DNA to better understand disease — Google DeepMind"
    url: "https://deepmind.google/blog/alphagenome-2-deciphering-how-cells-read-dna-to-better-understand-disease/"
    kind: blog
---

## Problem & Motivation

Genomic DNA operates simultaneously at microscopic and macroscopic scales: flipping **one single base pair** can create a premature stop codon or break a splice donor, while regulatory enhancers can sit **100,000 to 1,000,000 base pairs** away from the gene promoter they activate.

Naive adaptation of text-LLM pre-training fails on DNA for four structural reasons:
1. **BPE / k-mer boundary corruption:** Inserting or deleting 1 nucleotide shifts every downstream k-mer/BPE boundary across the entire gene, destroying zero-shot likelihood comparison between wild-type and mutant sequences.
2. **Eukaryotic repeat collapse:** Human and plant genomes are heavily composed of repetitive transposable elements (LINEs/SINEs/Alu repeats) and low-complexity introns. Standard unweighted cross-entropy achieves artificially low perplexity by copying repeats while under-learning sparse functional exons and regulatory motifs.
3. **DNA double-stranded symmetry:** A DNA sequence and its **reverse complement** (`A↔T`, `C↔G`, reversed) encode the exact same physical molecule.
4. **Extreme context length ($L = 10^6$):** Quadratic attention at $L = 1,048,576$ requires $>10^{12}$ attention pairs per layer per sequence.

## Mechanism & Clean-Room Architecture

### 1. Single-Nucleotide Byte Tokenization + Repeat/Phyla Curation
- Tokenize at **single-nucleotide resolution** (byte-level ASCII vocabulary: `A, C, G, T` uppercase for non-repetitive regions, optionally tracking soft-masked lowercase `a, c, g, t` repeats during data curation, plus phylogenetic lineage prompt tags like `|d__Eukaryota;...;s__Homo sapiens|`).
- **Two-stage data & loss weighting (Evo 2 / OpenGenome2):**
  - **Stage 1 (Base pre-training, 8,192 bp):** Train heavily on dense functional sequence—prokaryotic genomes, phages, metagenomes, and **eukaryotic coding + flanking regulatory windows** (excluding unannotated repeat-heavy intergenic deserts) so the model learns genetic code, splicing, promoters, and protein-coding grammar at maximum signal density.
  - **Stage 2 (Mid-training context extension, 8k → 32k → 128k → 512k → 1M bp):** Gradually introduce full multi-megabase eukaryotic chromosomal contigs while **down-weighting loss on repeat-masked lowercase nucleotides** (e.g., weight `0.1` on repetitive lowercase regions vs. `1.0` on non-repetitive functional regions) so long-range context extension does not wash out coding/regulatory sharpness.
- **Reverse-complement augmentation:** Randomly apply reverse-complement transformation with probability `0.5` during training (and average forward + reverse-complement log-likelihoods at variant-scoring inference time).

### 2. Multi-Hybrid Operator Backbone (StripedHyena 2)
Interleave four complementary sequence mixers within a Pre-LN RMSNorm + SwiGLU backbone:
- **Hyena-SE (Short Explicit depthwise convolution, kernel ~4–7 bp):** Captures codons, splice dinucleotides (`GT-AG`), and local motifs at near-zero FLOPs.
- **Hyena-MR (Medium Regularized convolution, kernel ~128 bp):** Captures nucleosome periodicity (~147 bp), promoter boxes, and local exon boundaries.
- **Hyena-LI (Long Implicit FFT/state-space convolution):** Propagates information across hundreds of thousands of base pairs in $O(L \log L)$ or $O(L)$ time.
- **Periodic Multi-Head Attention with RoPE (~10–15% of layers):** Provides exact content-addressed associative recall (e.g., matching a distal enhancer to a promoter or recalling an earlier gene in a phage genome), using YaRN/base-frequency scaling during 1M-bp extension.

```python
import torch
import torch.nn.functional as F

def dna_repeat_weighted_ce_loss(
    logits: torch.Tensor,          # [B, L, V]
    targets: torch.Tensor,         # [B, L] ASCII byte IDs
    is_repeat_mask: torch.Tensor,  # [B, L] bool (True for soft-masked lowercase repeats)
    repeat_weight: float = 0.1,
) -> torch.Tensor:
    """Down-weights repetitive intergenic DNA while preserving full gradient on functional bases."""
    B, L, V = logits.shape
    per_token_loss = F.cross_entropy(
        logits.view(-1, V), targets.view(-1), reduction="none"
    ).view(B, L)

    weights = torch.where(is_repeat_mask, repeat_weight, 1.0)
    return (per_token_loss * weights).sum() / weights.sum().clamp_min(1.0)

def zero_shot_variant_score(model, wt_seq: str, mut_seq: str, revcomp_fn) -> float:
    """Reverse-complement averaged log-likelihood delta (higher = more tolerated; negative = pathogenic)."""
    def log_prob(seq: str) -> float:
        ids = torch.tensor([list(seq.encode("ascii"))], dtype=torch.long)
        with torch.no_grad():
            logits = model(ids)[:, :-1, :]
            lp = F.log_softmax(logits, dim=-1)
            return lp.gather(-1, ids[:, 1:].unsqueeze(-1)).sum().item()

    delta_fwd = log_prob(mut_seq) - log_prob(wt_seq)
    delta_rc = log_prob(revcomp_fn(mut_seq)) - log_prob(revcomp_fn(wt_seq))
    return 0.5 * (delta_fwd + delta_rc)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Biosecurity screening at pre-training curation time:** Evo 2 explicitly excluded viral pathogens capable of infecting eukaryotic hosts (including human pathogens) from OpenGenome2 *prior to pre-training*—removing capabilities after pre-training is far less reliable than corpus-level exclusion.
- **Lowercase vs. uppercase token leakage:** If you keep lowercase repeat characters (`a, c, g, t`) as distinct input tokens rather than canonicalizing inputs to uppercase and passing `is_repeat_mask` only to the loss, the model learns to condition on RepeatMasker annotations that will not exist on raw user sequences at inference time (or use lowercase strictly as an optional control signal—decide explicitly and stay consistent!).
- **Single-byte entropy ceiling:** Pure random DNA has entropy `2.0 bits/base` (`ln(4) ≈ 1.386 nats`), and real eukaryotic genomes sit around `~1.2–1.7 bits/base`—far tighter margins than English text. Tiny numerical drift (e.g., naive FP8 without FP32 precision islands on long-convolution filters and norms) can erase 0.02 nats that represent real biological signal. Keep FFT/long-conv filters and short-conv weights in FP32/BF16 even when running linear projections in FP8.
- **RoPE base adjustment during 1M extension:** Just as in long-context text LLMs, extending the sparse attention layers from 8k to 1M bp requires increasing `rope_theta` aggressively (e.g., `10k → 10M+`) alongside Context Parallelism (`cp_size` up to 16–64 for 1M sequences).

## Knobs & Hyperparameters

| Knob | Typical Range | Default | Notes |
|---|---|---|---|
| Vocabulary | 4–512 (ASCII byte) | 512 (byte-level, padded for Tensor Cores) | Pad vocab to multiple of 64/128 for GEMM efficiency |
| Attention layer ratio | `10%–25%` of total layers | ~12.5% (1 in 8 layers) | Balances recall vs. 1M-bp throughput |
| Repeat-region loss weight | `0.05–0.25` | `0.1` | Crucial during eukaryotic 128k–1M extension |
| Context curriculum | `8k → 32k → 128k → 512k → 1M` | 5-stage geometric ramp | Allocate ~70–80% of tokens to 8k base stage |
| Reverse-complement prob | `0.5` | `0.5` | Enforces double-strand symmetry without doubling dataset size |

## 100-Step Smoke Test

1. **Entropy & coding-periodicity check (steps 1–100):** Confirm per-base cross-entropy drops strictly below `ln(4) = 1.386` within the first 50 steps. On a small prokaryotic coding validation slice, verify that every 3rd codon wobble position has measurably higher entropy than positions 1 and 2 (classic biological sanity check).
2. **Reverse-complement symmetry check:** Compute `|log_p(seq) - log_p(revcomp(seq))| / L` on 32 held-out sequences; confirm symmetry gap shrinks steadily over training.
3. **Zero-shot ClinVar / BRCA1 mini-probe (early checkpoint):** Score 100 known pathogenic vs. benign SNPs via `log_p(mut) - log_p(wt)` (with 8k flanking context); verify AUROC exceeds `0.55` very early and climbs smoothly with scale rather than saturating on repeat memorization.

## When NOT to Use

- **Pure protein-family fold design without genomic context:** Protein-space models (ESM-2 / ESM3) have 3× denser token efficiency (1 amino acid = 3 DNA bases) and direct structural supervision; use DNA models when non-coding regulation, splicing, promoters, operons, or whole-genome design matter.
- **Short (<1 kb) diagnostic amplicon classifiers:** Small CNNs or tiny fine-tuned k-mer encoders train in minutes on a single GPU without needing StripedHyena 2 or multi-node Context Parallelism.
