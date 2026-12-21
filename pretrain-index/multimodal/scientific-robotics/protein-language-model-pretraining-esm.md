---
id: protein-language-model-pretraining-esm
name: "Protein Language Model Pre-training & Multimodal Structure-Function Tracks (ESM-2 / ESM3)"
category: scientific-robotics
modalities:
  - bio-scientific
  - multimodal
era: 2023
summary: "Pre-trains masked and multimodal generative transformers over billions of evolutionary protein sequences (plus discretized 3D structure and function tracks in ESM3), inducing emergent atomic-resolution 3D folding representations directly from evolutionary co-variation."
optimizes:
  - sample-efficiency
  - downstream-inference
  - compute-efficiency
trades_off:
  - stability
  - systems-throughput
evidence_tier: T1_replicated_ablation
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - rope-and-context-extension
    - masked-diffusion-lm-pretraining
    - minhash-and-exact-deduplication
    - qk-norm
    - bpb-and-scaling-ladder-evals
  conflicts_with: []
  evolved_from:
    - bidirectional-mlm-pretraining
observations:
  - source_label: "ESM-2 Scaling Ladder (8M to 15B Parameters)"
    date: "2023-03"
    scale:
      params_total: "8M, 35M, 150M, 650M, 3B, 15B"
      tokens: "UniRef50 + UniRef90 sampling (~65M unique sequences)"
    outcome: positive
    metric: "atomic_structure_emergence_tm_score"
    delta: "Perplexity gains across the 8M→15B ladder drove a sharp phase transition in emergent 3D atomic structure prediction (ESMFold) directly from single sequences without MSAs, up to 60x faster than AlphaFold2."
    source_url: "https://doi.org/10.1126/science.ade2574"
    locator: "Fig. 1 & Fig. 2"
  - source_label: "ESM3 Multimodal Generative Protein LM (1.4B / 7B / 98B)"
    date: "2025-01"
    scale:
      params_total: "1.4B, 7B, 98B"
      tokens: "771B unique tokens (2.78B natural proteins across sequence/structure/function)"
    outcome: positive
    metric: "de_novo_functional_protein_generation"
    delta: "Joint masked generative pre-training across discrete sequence, VQ-tokenized 3D structure, and function tracks generated a bright functional fluorescent protein (esmGFP) with only 58% sequence identity to any known natural GFP."
    source_url: "https://doi.org/10.1126/science.ads0018"
    locator: "Abstract, Fig. 1, & Fig. 5"
assumptions:
  relies_on:
    - "Evolutionary mutations across homologous proteins preserve 3D fold stability and biochemical function, imprinting pairwise physical contact constraints into sequence co-variation."
    - "Single-residue tokenization (20 canonical amino acids) preserves exact residue alignment for contact-map extraction and zero-shot point-mutation scoring."
  why_it_stalled: "Early protein structure pipelines depended on slow Multiple Sequence Alignments (MMseqs2/Jackhmmer) at inference and failed on orphan proteins; scaling bidirectional MLM with UniRef50/90 cluster sampling and variable-rate multimodal masking overcame the single-sequence barrier."
sources:
  - title: "Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2)"
    url: "https://doi.org/10.1126/science.ade2574"
    kind: paper
  - title: "Simulating 500 million years of evolution with a language model (ESM3)"
    url: "https://doi.org/10.1126/science.ads0018"
    kind: paper
  - title: "ESM3 bioRxiv Preprint (Full Architecture & Training Details)"
    url: "https://doi.org/10.1101/2024.07.01.600583"
    kind: paper
---

## Problem & Motivation

Proteins are 1D chains of 20 amino acids that fold into precise 3D molecular machines. Pre-training a language model on natural proteins faces domain-specific constraints radically different from natural language:
1. **Extreme evolutionary redundancy:** Public databases (UniParc / metagenomic assemblies) contain millions of nearly identical sequences from common bacteria and SARS-CoV-2 alongside rare eukaryotic families. Uniform sampling wastes >90% of FLOPs memorizing clade duplicates.
2. **Bidirectional physical constraints:** Two residues 200 positions apart in sequence often touch in 3D space; causal left-to-right masking prevents earlier residues from attending to downstream folding partners during representation learning.
3. **Multimodal biological design:** Protein engineering requires arbitrary conditioning—for instance, fixing an active catalytic site in 3D coordinates + specifying a biochemical function keyword while generating the surrounding sequence and scaffold structure simultaneously.

## Mechanism & Clean-Room Architecture

### 1. Cluster-Stratified Evolutionary Sampling (ESM-2)
- Cluster the entire sequence database at **50% sequence identity (UniRef50)** and **90% sequence identity (UniRef90)** using MMseqs2.
- During pre-training, sample a **UniRef50 cluster uniformly** first, then draw a representative member from within that cluster's UniRef90 sub-clusters. This balances rare protein families equally against massive bacterial clades while still exposing the model to rich local evolutionary diversity (subtle point mutations).
- Use **single-residue tokenization** (vocab size ~33: 20 amino acids + rare/ambiguous `X/B/Z/U/O` + `<mask>`, `<cls>`, `<eos>`, `<pad>`). **Never apply BPE** if downstream tasks require residue-level contact extraction or zero-shot variant effect scoring.

### 2. Variable-Rate Generative Masked Pre-training Across Tracks (ESM3)
- ESM-2 uses fixed BERT-style 15% masking (`80% [MASK] / 10% random / 10% unchanged`), which builds strong representations but cannot sample full proteins from scratch.
- **ESM3** generalizes this to **masked diffusion / absorbing-state generative pre-training** over aligned per-residue tracks:
  - **Sequence track:** Discrete amino-acid tokens.
  - **Structure track:** A geometric VQ-VAE encodes each residue's local 3D neighborhood (relative N–Cα–C frames of nearest spatial neighbors, SE(3)-invariant) into a codebook of 4,096 discrete structure tokens.
  - **Secondary structure, SASA (solvent accessibility), and Function tracks:** Discretized annotations and InterPro/GO functional keyword tokens.
- For every training protein, sample an **independent masking rate** $r_m \in [0, 1]$ per modality track $m$ (from a mixture of noise schedules covering 0% to 100% masking) and sum the embeddings of all tracks per residue position before entering a single bidirectional Pre-LN + RoPE + QK-Norm Transformer (with geometric attention in layer 1 for continuous coordinates when provided).
- Optimize cross-entropy over masked positions across all tracks. At inference, iteratively unmask any subset of tracks conditioned on any other subset.

```python
import torch
import torch.nn.functional as F

def multimodal_protein_masked_loss(
    model,
    seq_ids: torch.Tensor,     # [B, L] amino acid tokens
    struct_ids: torch.Tensor,  # [B, L] VQ structure tokens (or mask_id if missing)
    has_struct: torch.Tensor,  # [B] bool (most metagenomic proteins lack 3D coords)
    mask_token_id: int,
) -> torch.Tensor:
    B, L = seq_ids.shape
    device = seq_ids.device

    # 1. Sample variable masking rates per example & per track (generative MLM / MDLM)
    #    Includes both partial masking and full-track masking for cross-modal generation
    r_seq = torch.rand(B, 1, device=device)
    r_struct = torch.rand(B, 1, device=device)

    seq_mask = torch.rand(B, L, device=device) < r_seq
    struct_mask = (torch.rand(B, L, device=device) < r_struct) | (~has_struct.unsqueeze(1))

    noisy_seq = torch.where(seq_mask, mask_token_id, seq_ids)
    noisy_struct = torch.where(struct_mask, mask_token_id, struct_ids)

    logits_seq, logits_struct = model(noisy_seq, noisy_struct)

    if seq_mask.any():
        loss_seq = F.cross_entropy(logits_seq[seq_mask], seq_ids[seq_mask])
    else:
        loss_seq = logits_seq.new_tensor(0.0)
    valid_struct_mask = struct_mask & has_struct.unsqueeze(1)
    if valid_struct_mask.any():
        loss_struct = F.cross_entropy(
            logits_struct[valid_struct_mask], struct_ids[valid_struct_mask]
        )
    else:
        loss_struct = logits_seq.new_tensor(0.0)

    return loss_seq + loss_struct
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Perplexity ≠ structure emergence without evolutionary de-duplication:** A model trained on raw unclustered UniParc achieves dramatically *lower* validation perplexity on random splits while scoring *worse* on CASP14/CAMEO 3D contact prediction and ProteinGym DMS mutational fitness. Always split validation sets by **sequence-identity clusters (e.g., <30% or <50% identity)**, never by random row splits!
- **QK-Norm is critical at multi-billion scale for bidirectional protein LMs:** Bidirectional full-sequence attention on repetitive structural motifs (e.g., collagen repeats, leucine-rich repeats, coiled coils) triggers severe attention logit spikes at >3B params. ESM3 explicitly adopts QK-Norm and SwiGLU + RoPE for stability up to 98B.
- **Missing structure-track bias:** Over 90% of natural sequence data lacks experimental PDB structures (though AlphaFoldDB/ESMAtlas predicted structures fill much of the gap). If predicted structures are lower-confidence (`pLDDT < 70`), mask out low-pLDDT residue structure tokens during loss calculation so the model does not memorize disordered-loop artifacts.
- **Zero-shot variant effect scoring trap:** When evaluating point-mutation fitness (DMS / ProteinGym), compute the **masked marginal** log-odds $\log p(x_i^{\text{mut}} \mid x_{\setminus i}) - \log p(x_i^{\text{wt}} \mid x_{\setminus i})$ with position $i$ masked—evaluating unmasked logits leaks the wild-type token and severely degrades Spearman correlation.

## Knobs & Hyperparameters

| Knob | Typical Range | Default | Notes |
|---|---|---|---|
| Sequence clustering | MMseqs2 50% / 70% / 90% | UniRef50 clusters → UniRef90 draws | Essential for fold diversity |
| Max sequence length | 1024–2048 residues | 1024 (pre-train), 2048 (ext) | >95% of single-domain proteins fit in 1024 |
| Masking schedule | Fixed 15% (ESM-2) vs. variable `[0, 1]` (ESM3) | Variable cubic/linear (ESM3) | Variable masking enables de novo generation |
| Structure VQ codebook | 1024–4096 tokens | 4096 | Trained on local SE(3)-invariant residue neighborhoods |
| Precision & stability | BF16 + QK-Norm + FP32 norms | BF16 + QK-Norm | Prevents repeat-protein attention explosions |

## 100-Step Smoke Test

1. **Cluster-leakage audit (step 0):** Run `mmseqs easy-search` between your train and validation sets; verify 0% validation sequences share >50% sequence identity with training (ideally <30% for hard fold generalization).
2. **Per-track masking & loss drop (steps 1–100):** Confirm amino-acid MLM loss drops smoothly from `ln(20) ≈ 3.00` toward `< 2.6` within a few hundred steps (and structure VQ loss drops from `ln(4096) ≈ 8.32`).
3. **Attention-map contact probe (early checkpoint):** Extract raw attention maps on 50 held-out PDB domains and apply APC (Average Product Correction) + logistic regression for long-range contact precision (`P@L`, sequence separation `|i - j| >= 24`). Even at 150M params, emergent contact signal should rise well above random (`> 0.25 P@L`) once perplexity drops below ~10.

## When NOT to Use

- **Small-molecule chemistry or protein-ligand / nucleic-acid complexes requiring exact all-atom coordinates:** Sequence-centric protein LMs lack explicit non-protein atom geometry; pair with or use an all-atom diffusion/pairformer architecture (e.g., AlphaFold 3 / Boltz / Chai).
- **Multi-megabase non-coding regulatory genomics:** Amino-acid protein LMs only see translated coding regions (CDS); use single-nucleotide genomic foundation models (Evo 2) for enhancers, promoters, splicing, and whole-operon modeling.
