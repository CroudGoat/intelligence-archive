---
id: bidirectional-mlm-pretraining
name: "Bidirectional Masked Language Modeling (BERT, RoBERTa & ModernBERT)"
category: objectives-losses
modalities:
  - text
  - multimodal
era: 2018
summary: "Replaces causal next-token prediction with randomly masking input tokens and reconstructing them from full bidirectional context, with RoBERTa removing Next-Sentence Prediction and ModernBERT reviving encoder pretraining using RoPE, GeGLU, alternating local-global attention, and FlashAttention unpadding."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - MLM
  - Masked Language Modeling
  - BERT Pretraining
  - RoBERTa
  - ModernBERT
secondary_categories:
  - attention-mechanisms
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: regime-dependent
trades_off:
  - compute-efficiency
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - rope-and-context-extension
    - sliding-window-and-hybrid-local-global-attention
    - flash-attention-training-backward
    - document-packing-intra-doc-masking
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018)"
    date: "2018-10"
    scale:
      params_total: "110M-340M"
      seq_len: 512
      precision: "fp32"
    outcome: positive
    metric: "GLUE_and_SQuAD_finetuning"
    delta: "Established 15% random masking with 80/10/10 ([MASK]/random/unchanged) replacement as the dominant encoder pretraining recipe"
    notes: "Originally paired with Next-Sentence Prediction (NSP), later shown unnecessary or harmful by RoBERTa."
    source_url: "https://arxiv.org/abs/1810.04805"
    locator: "Section 3.1, Table 1-3"
  - source_label: "RoBERTa: A Robustly Optimized BERT Pretraining Approach (Liu et al., 2019)"
    date: "2019-07"
    scale:
      params_total: "125M-355M"
      seq_len: 512
      batch_tokens: "4M"
    outcome: positive
    metric: "GLUE_dev_score"
    delta: "Removed NSP, switched from static to dynamic masking per epoch, and scaled batch size and data to outperform BERT-Large substantially"
    notes: "Showed BERT was significantly undertrained and static masking created memorization across epochs."
    source_url: "https://arxiv.org/abs/1907.11692"
    locator: "Section 4.1-4.3, Table 2-4"
  - source_label: "ModernBERT: Smarter, Better, Faster, Longer (Warner et al., 2024)"
    date: "2024-12"
    scale:
      params_total: "149M-395M"
      tokens: "2T"
      seq_len: 8192
      precision: "bf16"
    outcome: positive
    metric: "encoder_classification_and_retrieval_benchmarks"
    delta: "Native 8,192-token bidirectional encoder with 30% MLM masking, RoPE, GeGLU, alternating local-global attention, and sequence unpadding"
    notes: "Demonstrated modern LLM architectural and kernel advances dramatically boost encoder throughput and long-context retrieval."
    source_url: "https://arxiv.org/abs/2412.13663"
    locator: "Section 2-4, Table 1-2"
assumptions:
  relies_on:
    - "Unidirectional generation is not required at inference (task is encoding, retrieval, reranking, or classification)."
    - "Token-level corruption rate stays low enough (15%-30%) that surrounding context remains informative."
  why_it_stalled: "Decoders replaced encoders for general-purpose generation because MLM only supervises 15%-30% of tokens per forward pass (wasting FLOPs relative to 100% causal AR supervision) and cannot generate fluently out-of-the-box; ModernBERT revived MLM specifically for high-throughput retrieval, classification, and embedding workloads."
sources:
  - title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    url: "https://arxiv.org/abs/1810.04805"
    kind: paper
  - title: "RoBERTa: A Robustly Optimized BERT Pretraining Approach"
    url: "https://arxiv.org/abs/1907.11692"
    kind: paper
  - title: "ModernBERT: Smarter, Better, Faster, Longer"
    url: "https://arxiv.org/abs/2412.13663"
    kind: paper
---

## Problem & Motivation

Autoregressive causal language modeling restricts each token position to attending strictly to its left context, which is ideal for generation but suboptimal for representation tasks like document encoding, classification, reranking, and extractive QA where the full sequence is available at inference time. Bidirectional Masked Language Modeling (MLM) solves this by corrupting a subset of tokens in the input sequence and asking a full bidirectional Transformer encoder to recover the original token identities using both left and right context simultaneously.

Despite the dominance of decoder-only LLMs for general reasoning and generation, encoder-only MLM models remain heavily deployed in production search, dense retrieval, and low-latency classification because their bidirectional representations are compact, fast to serve, and well-calibrated without causal position bias.

## Mechanism & Clean-Room Architecture

Given a token sequence $x = (x_1, \dots, x_L)$ and masking probability $p_m$ (typically `0.15` in BERT/RoBERTa, `0.30` in ModernBERT):

1. Sample a boolean mask $M \in \{0, 1\}^L$ independently per token (excluding special tokens such as `[CLS]`, `[SEP]`, or padding).
2. In BERT's classic 80/10/10 corruption rule, selected positions $i$ with $M_i = 1$ are replaced with:
   - `[MASK]` with probability `0.8`
   - a uniform random vocabulary token with probability `0.1`
   - left unchanged with probability `0.1`
   ModernBERT simplifies this by using a higher `0.30` masking rate while retaining strong regularization through massive single-epoch-style web/code scale (`2T` tokens).
3. Compute full bidirectional self-attention over the corrupted sequence $\tilde{x}$ (optionally alternating local sliding-window and global layers as in ModernBERT, packed with FlashAttention `cu_seqlens` unpadding).
4. Project **only the masked hidden states** $h_i$ ($M_i = 1$) through the tied or untied LM head to avoid wasting matmul FLOPs and HBM on unmasked tokens, and minimize mean cross-entropy strictly over masked indices:

$$
\mathcal{L}_{\text{MLM}} = -\frac{1}{\sum_i M_i} \sum_{i : M_i = 1} \log p_\theta(x_i \mid \tilde{x})
$$

```python
import torch
import torch.nn.functional as F

def mlm_corrupt_and_loss(
    input_ids: torch.Tensor,          # [B, L]
    special_mask: torch.Tensor,       # [B, L] bool, True for [CLS]/[SEP]/[PAD]
    encoder,                          # bidirectional Transformer returning [B, L, D]
    lm_head,                          # Linear(D, V), often tied to input embeddings
    mask_token_id: int,
    vocab_size: int,
    mask_prob: float = 0.30,
    use_80_10_10: bool = True,
):
    probs = torch.full_like(input_ids, mask_prob, dtype=torch.float32)
    probs.masked_fill_(special_mask, 0.0)
    mask = torch.bernoulli(probs).bool()
    if not mask.any():
        # Guard degenerate tiny batch with zero masked positions
        mask[:, 0] = ~special_mask[:, 0]

    corrupted = input_ids.clone()
    if use_80_10_10:
        r = torch.rand_like(probs)
        to_mask = mask & (r < 0.8)
        to_rand = mask & (r >= 0.8) & (r < 0.9)
        corrupted[to_mask] = mask_token_id
        corrupted[to_rand] = torch.randint(0, vocab_size, (int(to_rand.sum()),), device=input_ids.device)
    else:
        corrupted[mask] = mask_token_id

    hidden = encoder(corrupted)                  # [B, L, D]
    masked_hidden = hidden[mask]                 # [N_mask, D] — skip unmasked LM-head matmul!
    logits = lm_head(masked_hidden).float()      # [N_mask, V] in FP32
    targets = input_ids[mask]                    # [N_mask]
    return F.cross_entropy(logits, targets, reduction="mean")
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Running `lm_head` on all tokens is a massive hidden slowdown:** Naive implementations project `[B, L, D] -> [B, L, V]` and then pass `ignore_index=-100` to `cross_entropy`, burning 70–85% of LM-head FLOPs and HBM on tokens that contribute zero gradient. Always gather `hidden[mask]` first (saving ~3–5x LM-head compute).
- **Static vs. dynamic masking:** Pre-computing masked datasets on disk once (original BERT) causes the model to memorize the same mask positions across epochs. Always sample masks dynamically in the collator or on-GPU per step (RoBERTa).
- **Next-Sentence Prediction (NSP) hurts:** Classic BERT included NSP, which RoBERTa demonstrated degraded downstream performance compared to packing full continuous documents up to `max_seq_len`. Drop NSP in modern recipes.
- **Unpadding discrepancy:** Naive padded batches waste significant FLOPs on short sequences in classification/retrieval corpora. ModernBERT uses FlashAttention `varlen` unpadding; verify `cu_seqlens` masks out padding inside every layer (including RoPE position resets).
- **`[MASK]` mismatch at fine-tuning:** Using 100% `[MASK]` tokens without the 10% random / 10% unchanged mix can slightly reduce representation quality for unmasked tokens when fine-tuning directly on non-masked inputs, though the effect shrinks on very large corpora (`>1T` tokens).

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `mask_prob` | `0.30` (modern large corpora) / `0.15` (classic) | `0.15 – 0.40` | Higher rates improve tokens supervised per step (compute efficiency) up to ~30–40%; beyond 40% context degrades. |
| `use_80_10_10` | `True` (or `False` at huge scale) | `True / False` | Protects unmasked token representations when fine-tuning without `[MASK]`. |
| `local_global_ratio` | Alternating 2 local : 1 global (ModernBERT) | `1:1 – 3:1` | Pair with `sliding-window-and-hybrid-local-global-attention` for `8K+` sequence efficiency. |
| `max_seq_len` | `1024 -> 8192` two-stage curriculum | `512 – 8192` | Use higher RoPE `theta` (e.g., `160000`) on global layers during long-context stage. |
| `lr` / `adam_beta2` | Higher peak LR than AR (`5e-4 – 8e-4` for base), `beta2=0.98` | `beta2: 0.95 – 0.98` | RoBERTa showed `beta2=0.98` + `eps=1e-6` stabilizes large-batch MLM better than default `0.999`. |

## 100-Step Smoke Test

1. Confirm masked token fraction `mask.float().mean()` matches target `mask_prob` (excluding special tokens) and that special tokens (`[CLS]`, `[SEP]`, `[PAD]`) are **never** masked (`(mask & special_mask).sum() == 0`).
2. Verify `masked_hidden.shape[0] < B * L` so the LM head actually skips unmasked positions.
3. Track MLM loss drop from `~ln(V)` (~10.5–11.5 nats for 32K–50K vocab) down steadily over the first 100 steps; if loss flatlines immediately or drops to `~0.1` instantly, you leaked uncorrupted `input_ids` into the encoder or shifted target alignment by 1 token.

## When NOT to Use

- Do **not** use MLM if your primary deployment requires open-ended text generation, multi-turn chat, or in-context few-shot prompting — causal AR (`decoder-only`) trains on 100% of tokens per pass and supports KV-cached generation natively.
- Avoid MLM at frontier `100B+` parameter scale unless specifically targeting a specialized bidirectional encoder/embedding model; scaling laws strongly favor causal AR or hybrid `prefix-lm-and-unilm-masking` for general-purpose foundation models.
