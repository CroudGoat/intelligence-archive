---
id: cross-tokenizer-embedding-transfer
name: "Cross-Tokenizer Transfer & Embedding Initialization (WECHSEL, FOCUS, ZeTT)"
category: tokenization
modalities:
  - text
era: 2021
summary: "Replaces or expands a pre-trained LLM's tokenizer for cross-lingual or domain continual pre-training while semantically initializing new embedding and unembedding rows—via aligned static word vectors (WECHSEL), sparsemax overlap combinations (FOCUS), or a hypernetwork predicting embeddings zero-shot (ZeTT)—avoiding billions of tokens of cold-start recovery."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - WECHSEL
  - FOCUS
  - ZeTT
  - Vocabulary Transfer
  - Tokenizer Surgery
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: data-pipeline
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - bpe-and-vocab-scaling
    - continual-pretraining-replay-and-scheduling
    - glitch-token-detection-and-regex-drift
    - multilingual-temperature-sampling-unimax
  conflicts_with: []
  evolved_from:
    - bpe-and-vocab-scaling
observations:
  - source_label: "WECHSEL (Minixhofer et al., NAACL 2022)"
    date: "2021-12"
    outcome: positive
    metric: "cross_lingual_transfer_sample_efficiency"
    delta: "Initializing target-language subword embeddings via aligned multilingual static embeddings substantially outperforms random initialization and matches or beats multilingual baselines during adaptation"
    notes: "Copies exact overlapping tokens and interpolates new ones using k-nearest source tokens in aligned FastText space."
    source_url: "https://arxiv.org/abs/2112.06598"
    locator: "Section 3-5"
  - source_label: "FOCUS (Dobler & de Melo, EMNLP 2023)"
    date: "2023-05"
    outcome: positive
    metric: "monolingual_specialization_and_cpt_loss"
    delta: "Sparsemax combinations over overlapping tokens in fast static embedding space outperform random and heuristic mean-subword init across languages with minimal alignment overhead"
    notes: "Eliminates the need for externally aligned bilingual word-embedding dictionaries required by WECHSEL."
    source_url: "https://arxiv.org/abs/2305.14481"
    locator: "Section 3-5"
  - source_label: "ZeTT: Zero-Shot Tokenizer Transfer (Minixhofer et al., NeurIPS 2024)"
    date: "2024-05"
    outcome: positive
    metric: "zero_shot_perplexity_after_tokenizer_swap"
    delta: "A trained hypernetwork predicts full embedding/unembedding matrices for arbitrary target tokenizers zero-shot, drastically shrinking the initial perplexity spike before continual pre-training"
    notes: "Especially effective when adapting across very different scripts or compression ratios."
    source_url: "https://arxiv.org/abs/2405.07883"
    locator: "Section 3-5"
assumptions:
  relies_on:
    - "Target tokenizer shares at least a modest lexical/byte overlap with source tokenizer (for WECHSEL/FOCUS) or matches ZeTT hypernetwork inputs"
    - "Budgeted continual pre-training recovery phase to re-align attention and residual dynamics to new token boundaries"
  why_it_stalled: "Naive vocabulary expansion copies random noise (or global mean) into new rows, causing catastrophic initial loss spikes and forcing billions of wasted tokens to rebuild basic lexical geometry."
sources:
  - title: "WECHSEL: Effective initialization of subword embeddings for cross-lingual transfer of monolingual language models"
    url: "https://arxiv.org/abs/2112.06598"
    kind: paper
  - title: "FOCUS: Effective Embedding Initialization for Monolingual Specialization of Multilingual Models"
    url: "https://arxiv.org/abs/2305.14481"
    kind: paper
  - title: "Zero-Shot Tokenizer Transfer (ZeTT)"
    url: "https://arxiv.org/abs/2405.07883"
    kind: paper
---

## Problem & Motivation

English-centric LLMs suffer catastrophic token fertility on non-Latin scripts (often 3–8x more tokens per sentence than English) and specialized scientific/code domains, inflating both training cost and serving latency. Replacing the tokenizer solves fertility, but **every non-overlapping token ID** loses its pre-trained input embedding (`wte`) and output projection (`lm_head`). Random initialization breaks internal residual-stream norms and causes massive early gradient shock that overwrites downstream reasoning knowledge before the new rows even converge.

Cross-tokenizer embedding transfer transplants semantic structure from the source embedding matrix into the target vocabulary before continual pre-training starts.

## Mechanism & Clean-Room Architecture

All three landmark methods follow the same interface—copy exact surface-match tokens verbatim, then synthesize every novel token row `e_target[t]` as a structured function of the source embedding matrix `E_source`:

1. **WECHSEL:** Align source and target static word embeddings (e.g., FastText) in a shared bilingual space. For each new target token, find its `k` nearest source tokens via cosine similarity and take a temperature-weighted softmax average of their LLM embeddings.
2. **FOCUS:** Train a cheap auxiliary FastText model over the target corpus tokenized with a *mixed* overlapping vocabulary (requiring no external bilingual dictionary). Represent each new target token as a sparse combination (`sparsemax`) of overlapping source tokens based on FastText similarity, preserving sharper semantic locality than dense softmax.
3. **ZeTT:** Train a hypernetwork (e.g., initialized with a small byte/char encoder or transformer over token strings/sub-embeddings) that directly predicts both `wte` and `lm_head` rows for any unseen tokenizer in a single forward pass—even working zero-shot when replacing the tokenizer completely.

```python
import torch

def focus_like_transfer(
    E_src: torch.Tensor,          # [V_src, d]
    aux_src_overlap: torch.Tensor, # [O, m] static vectors of overlapping tokens
    aux_tgt_new: torch.Tensor,     # [N_new, m] static vectors of new target tokens
    overlap_src_ids: torch.Tensor, # [O] indices into E_src
    top_k: int = 16,
    tau: float = 0.1,
) -> torch.Tensor:
    # Cosine similarity between new target tokens and overlapping anchor tokens
    q = torch.nn.functional.normalize(aux_tgt_new.float(), dim=-1)
    k = torch.nn.functional.normalize(aux_src_overlap.float(), dim=-1)
    sims = q @ k.T  # [N_new, O]
    top_vals, top_idx = torch.topk(sims, k=min(top_k, sims.shape[1]), dim=-1)
    # Softmax approximation of sparse support (swap for exact sparsemax if desired)
    weights = torch.softmax(top_vals / tau, dim=-1)
    anchors = E_src[overlap_src_ids].float()  # [O, d]
    E_new = torch.einsum("nk,nkd->nd", weights, anchors[top_idx])
    return E_new.to(E_src.dtype)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Untied `lm_head` mismatch:** Always transfer **both** `wte` and `lm_head` rows when embeddings are untied! Leaving `lm_head` randomly initialized causes immediate output-entropy explosion and ruins the warm start even when input embeddings are well aligned.
- **Scale/norm preservation:** Convex averages of high-dimensional vectors always have *smaller* L2 norm than individual vectors (especially when combining dissimilar anchors). Re-normalize or match row norms to the median source embedding norm before resuming training.
- **Tokenizer surgery creates unreachable slots:** Manually appending or deleting BPE merges without checking merge-priority order can silently produce unreachable ("ill-tokenization") slots or break special-token boundaries. Always run round-trip encode/decode verification (`glitch-token-detection-and-regex-drift`).
- **Tied vs. untied embedding LR during recovery:** A brief Stage-1 embedding-only warmup (or higher LR multiplier on newly initialized rows while freezing/dampening transformer body weights) often prevents catastrophic forgetting of the backbone before opening full-model gradients.
- **Special tokens:** Copy `<bos>`, `<eos>`, `<pad>`, and chat/FIM token vectors *by role/ID*, never via lexical similarity averaging.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Method choice | `FOCUS` (no external dict), `WECHSEL` (strong bilingual vecs), `ZeTT` (zero-shot) | Medium | `FOCUS` is simplest and most robust for domain/language specialization |
| `top_k` neighbors | `8 - 32` (or exact `sparsemax`) | Medium | Too large averages vectors into the isotropic mean |
| Row-norm rescaling | Match target new-row norm to median overlapping-row norm | High | Prevents attention/logit scale mismatch on step 0 |
| Stage-1 warmup | Optional embedding-only phase (`100M - 1B` tokens) | Medium | Reduces backbone drift during initial boundary shock |
| Replay mix | `5 - 20%` source-language data during recovery | High | Prevents losing source-domain reasoning |

## 100-Step Smoke Test

- Verify exact token-string overlap mappings copied `E_tgt == E_src` bitwise (including `<bos>`/`<eos>`).
- Measure step-0 validation **bits-per-byte (BPB)** on both source-language and target-language validation slices; compare against random init (must be dramatically lower) and untouched source model (sanity check for scale/norm errors).
- Confirm new-row L2 norms and cosine-to-mean match overlapping-row distributions before launching full continual pre-training.

## When NOT to Use

- Training a foundation model from scratch where you control the tokenizer from step 0—design the right multilingual/domain vocabulary upfront instead.
- Tiny domain vocabulary tweaks (`< 100` added control tokens) where simple mean-of-subwords initialization + SFT is already sufficient and avoids auxiliary static embedding pipelines.
