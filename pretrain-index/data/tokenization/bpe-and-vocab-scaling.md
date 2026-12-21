---
id: bpe-and-vocab-scaling
name: Byte-Level BPE, Pre-Tokenization Regex & Vocabulary Scaling Laws
category: tokenization
modalities:
  - text
  - multimodal
era: 2015
summary: "Scales BPE vocabulary size as a power law of non-embedding compute (32K -> 128K-256K for modern models) paired with careful digit/whitespace pre-tokenization regexes and fused cross-entropy to maximize compression (bytes/token) without starving rare-token embeddings."
optimizes:
  - sample-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - BPE
  - Vocab Scaling Law
  - Pre-tokenization Regex
  - Fertility Optimization
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - fused-chunked-cross-entropy
    - bpb-and-scaling-ladder-evals
  conflicts_with:
    - byte-latent-and-dynamic-patching
    - genomics-long-context-dna-pretraining
  evolved_from: []
observations:
  - source_label: "Scaling Laws with Vocabulary (Tao et al., NeurIPS 2024)"
    date: "2024-07"
    scale:
      params_total: "33M -> 3B (extrapolated to 70B+)"
      precision: "bf16"
    outcome: positive
    metric: "isoflop_bytes_per_token_and_loss"
    delta: "Optimal vocabulary parameters scale as a sub-linear power law of non-vocabulary parameters (N_v^opt ∝ N_nv^γ with γ ≈ 0.83 < 1), showing older 32K vocabs were severely under-sized (e.g., predicting >=216K for Llama 2 70B vs 32K; raising 3B vocab from 32K to 43K at 2.3e21 FLOPs lifted ARC-Challenge 29.1 -> 32.0)"
    notes: "Larger vocabularies shorten sequence lengths (fewer attention FLOPs and decode steps per document) while improving multilingual and code fertility."
    source_url: "https://doi.org/10.52202/079017-3626"
    locator: "Section 3-5, Figure 1-4"
  - source_label: "The Llama 3 Herd of Models (Meta — 32K -> 128K BPE)"
    date: "2024-07"
    scale:
      params_total: "8B / 70B / 405B"
      tokens: "15.6T"
      precision: "bf16"
    outcome: positive
    metric: "compression_ratio"
    delta: "Expanding tiktoken BPE from 32K (Llama 2) to 128K improved English compression from 3.17 to 3.94 characters/token (~20% fewer tokens per document)"
    notes: "Used 100K base tokens + 28K multilingual tokens with single/3-digit splitting rules to preserve arithmetic structure."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.2"
sources:
  - title: "Neural Machine Translation of Rare Words with Subword Units"
    url: "https://arxiv.org/abs/1508.07909"
    kind: paper
  - title: "Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies"
    url: "https://doi.org/10.52202/079017-3626"
    kind: paper
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
---

## Mechanism

Byte-level BPE builds a merge table over raw UTF-8 bytes so zero `<unk>` tokens ever appear. Two design choices dominate real-world pre-training quality:
1. **Optimal Vocab Size `V`:** Larger `V` packs more bytes into every token (cutting effective sequence length and decode latency by `15–30%`), but increases embedding/lm_head parameters (`2 * V * d`) and makes tail tokens sparser. Tao et al. (2024) established that optimal `V` scales smoothly with compute budget: `~32K–50K` for `<1B`, `~100K–150K` for `7B–70B` (Llama 3 = `128K`, Qwen3 = `151K`), and up to `256K` for heavy multilingual/multimodal models (Gemma 2/3).
2. **Pre-Tokenization Regex (High-Leverage Detail!):** Standard regexes prevent BPE merges across punctuation/whitespace boundaries and critically control **digit splitting**: splitting digits into **single digits** (`1-digit`, Llama 1/2/Gemma/DeepSeek) vs **3-digit chunks** (`\p{N}{1,3}`, GPT-4/Llama 3). Single-digit splitting makes multi-digit arithmetic more consistent at small scales; 3-digit chunking compresses numeric logs/tables faster.

## Minimal Clean-Room Pseudocode

```python
# Critical vocab-padding rule for Tensor Core & TP alignment
def pad_vocab_size(raw_vocab_size: int, multiple: int = 128) -> int:
    # Always pad V to a multiple of 64 or 128 (and divisible by TP_size) for peak lm_head GEMM MFU
    return ((raw_vocab_size + multiple - 1) // multiple) * multiple
```

## Hyperparameter Knobs & Safe Defaults

- **Always pair `V >= 100K` with `fused-chunked-cross-entropy`** (Apple CCE / Liger) so `[B*S, V]` logits never OOM GPU HBM.
- **Weight tying (`embed == lm_head`):** Helpful below `~1B–3B` where embeddings are `15–30%` of total params; untie above `~3B–7B` (or untie mid-training as in `modded-nanogpt`) to let input and output representations specialize.
- **Compare across tokenizers ONLY using `bpb-and-scaling-ladder-evals` (Bits-Per-Byte):** Raw per-token cross-entropy is meaningless across different `V` because bigger `V` mechanically raises per-token loss even when compression improves!

## 100-Step Smoke Test

- Audit tokenizer fertility (tokens per word / bytes per token) across English, Code (indentation whitespace!), Math digits, and target non-English languages, and verify zero under-trained "glitch tokens" exist in the merge table before tokenizing terabytes of data.

## Tradeoffs, Failure Modes & Scale Behavior

- Changing the tokenizer mid-project invalidates every pre-tokenized dataset shard and makes checkpoint continuation non-trivial—lock the tokenizer early using a `300M` BPB ablation across your target data mix.
