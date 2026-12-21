---
id: alphagenome-regulatory-genomics-pretraining
name: "Long-Range Multi-Modal Regulatory Genomics Pre-training (AlphaGenome & AlphaGenome 2)"
category: scientific-robotics
modalities:
  - bio-scientific
era: 2026
summary: "Predicts thousands of functional genomic tracks (expression, chromatin accessibility, histone marks, TF binding, contact maps, splicing) at up to single-base-pair resolution from 1-Mb DNA sequence inputs, matching or exceeding specialist baselines on 25 of 26 variant-effect evaluations (AlphaGenome, Nature 2026), extended to single-cell-type variant effects in AlphaGenome 2."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - AlphaGenome
  - AlphaGenome 2
  - Regulatory Genomics Pre-training
scale_regimes:
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - genomics-long-context-dna-pretraining
    - protein-language-model-pretraining-esm
    - all-atom-pairformer-biomolecular-pretraining
  conflicts_with: []
  evolved_from:
    - genomics-long-context-dna-pretraining
observations:
  - source_label: "AlphaGenome (Nature 649, Jan 2026)"
    date: "2026-01"
    scale:
      seq_len: 1000000
    outcome: positive
    metric: "variant_effect_prediction_benchmarks"
    delta: "1-Mb input DNA sequence predicting thousands of functional genomic tracks up to single-base-pair resolution across gene expression, chromatin accessibility, histone modifications, TF binding, chromatin contact maps, and splicing; matches or exceeds strongest external models on 25 of 26 variant-effect evaluations"
    notes: "Trained on human and mouse genomes; accurately recapitulates mechanisms of clinically relevant variants near the TAL1 oncogene."
    source_url: "https://doi.org/10.1038/s41586-025-10014-0"
    locator: "Abstract & Results (Nature 649, 1206-1218)"
  - source_label: "AlphaGenome 2 Announcement (Google DeepMind, 2026)"
    date: "2026"
    outcome: positive
    metric: "cell_type_specific_variant_effect_prediction"
    delta: "Extends tissue-level regulatory variant effect prediction to hundreds of specific human cell types, bridging single-cell biology and human genetics"
    notes: "Follow-on blog announcement; exact training compute and architectural specifications are not detailed in the announcement post."
    source_url: "https://deepmind.google/blog/alphagenome-2-deciphering-how-cells-read-dna-to-better-understand-disease/"
    locator: "Announcement blog"
assumptions:
  relies_on:
    - "Experimental functional-genomic track supervision spanning human and mouse genomes across multiple biological modalities"
    - "Simultaneous 1-Mb sequence context and up-to-1-bp output resolution so distal enhancers and splice sites are modeled together"
  why_it_stalled: "Earlier sequence-to-function models traded off context length against prediction resolution, either losing distal enhancer-promoter interactions (>100 kb) or blurring nucleotide-level splice and motif effects."
sources:
  - title: "Advancing regulatory variant effect prediction with AlphaGenome"
    url: "https://doi.org/10.1038/s41586-025-10014-0"
    kind: paper
  - title: "AlphaGenome 2: Deciphering how cells read DNA to better understand disease — Google DeepMind"
    url: "https://deepmind.google/blog/alphagenome-2-deciphering-how-cells-read-dna-to-better-understand-disease/"
    kind: blog
---

## Mechanism

Purely self-supervised DNA language models (`genomics-long-context-dna-pretraining`, e.g., Evo 2) learn general sequence likelihoods across evolutionary diversity. **Multi-modal sequence-to-function regulatory pre-training (`AlphaGenome`)** directly supervises a unified model on **thousands of experimental functional genomic tracks** given **1 Mb (`1,000,000 bp`) of raw DNA sequence**, producing outputs up to **single-base-pair (`1 bp`) resolution**:

- **Multi-modality output heads:** Simultaneously predicts gene expression, transcription initiation, chromatin accessibility, histone modifications, transcription factor binding, 3D chromatin contact maps, splice site usage, and splice junction coordinates/strength.
- **Resolving the length-vs-resolution tradeoff:** Capturing both distal regulatory elements across `1 Mb` and exact `1-bp` splicing/motif perturbations allows one forward pass to score non-coding variant effects coherently across every molecular mechanism.
- **Cell-type scaling (`AlphaGenome 2`):** Shifts resolution from broad tissues toward hundreds of specific human cell types, bridging Human Cell Atlas–style single-cell biology and human disease genetics.

## Minimal Clean-Room Pseudocode

```python
import torch

def multi_resolution_variant_effect(
    wt_tracks: dict[str, torch.Tensor],
    mut_tracks: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Compute per-modality regulatory variant effect delta (mean log-fold change across tracks)."""
    scores = {}
    for mod in wt_tracks:
        wt = wt_tracks[mod].float().clamp_min(1e-6)
        mut = mut_tracks[mod].float().clamp_min(1e-6)
        scores[mod] = (torch.log(mut) - torch.log(wt)).abs().mean(dim=-1)
    return scores
```

## Hyperparameter Knobs & Safe Defaults

- **Multi-resolution supervision:** Keep both fine-grained `1-bp` signal tracks (transcription initiation, splicing, TF footprints) and coarser/2D outputs (contact maps) active jointly during training so gradients share representations across genomic scales.
- **Species split / homology hygiene:** When training jointly on human and mouse genomes, evaluate strictly on held-out genomic regions/loci to prevent sequence-homology leakage from inflating variant-effect metrics.
- **Log-scale delta stability:** Clamp predicted track rates above a small positive epsilon before computing log-fold variant scores to avoid `log(0)` infinities in sparse genomic tracks.

## 100-Step Smoke Test

- Verify **identical wild-type invariance**: passing `(wt_tracks, wt_tracks)` into `multi_resolution_variant_effect` must return exact `0.0` across every modality.
- Spot-check a known splice-site or promoter motif perturbation in a `1-Mb` window to verify variant-effect energy concentrates around the perturbed locus and relevant downstream gene rather than saturating uniformly.

## Tradeoffs, Failure Modes & Scale Behavior

- **Experimental assay coverage limit:** Unlike unsupervised DNA LMs that train on `>100k` species, supervised sequence-to-function pre-training is bounded by species, tissues, and cell types with rich functional genomics assays (e.g., human and mouse).
- **Disclosure boundary:** Exact closed-model training hyperparameters for `AlphaGenome 2` are not detailed in its announcement blog post; verify primary papers before quoting internal architecture figures.
