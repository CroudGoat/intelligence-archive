---
id: document-packing-intra-doc-masking
name: Best-Fit Document Packing & Intra-Document Attention Masking (with RoPE Reset)
category: data-mixing-curriculum
modalities:
  - text
  - multimodal
era: 2024
summary: "Packs multiple variable-length documents into fixed context windows without truncating them mid-sentence (Best-Fit Packing) while masking causal attention and resetting RoPE position IDs at every <EOS> document boundary so unrelated documents never contaminate each other."
optimizes:
  - sample-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Intra-Document Attention Masking
  - Best-Fit Packing
  - Block-Diagonal Causal Mask
  - Varlen FlashAttention Packing
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - flash-attention-training-backward
    - rope-and-context-extension
    - sequence-length-curriculum
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Fewer Truncations Improve Language Modeling (Ding et al., AWS AI Labs, ICML 2024)"
    date: "2024-04"
    scale:
      params_total: "7B / 13B Llama-style"
      seq_len: 8192
      precision: "bf16"
    outcome: positive
    metric: "reading_comprehension_and_hallucination"
    delta: "Best-Fit Packing + intra-document masking improved reading comprehension (+4.7%), natural language inference (+9.3%), context following (+16.8%), and cut closed-domain hallucination by up to 58% vs concatenate-and-split"
    notes: "Concatenate-and-split arbitrarily chops documents across sequence boundaries, forcing models to predict completions from missing prefixes."
    source_url: "https://arxiv.org/abs/2404.10830"
    locator: "Section 3-4, Table 1-3"
  - source_label: "The Llama 3 Herd of Models (Meta — Cross-Doc Masking)"
    date: "2024-07"
    scale:
      params_total: "8B / 70B / 405B"
      tokens: "15.6T"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "long_context_stability"
    delta: "Applied intra-document attention masking across 8K-128K training; impact was minor on 8K short-context tasks but critical during 128K long-context extension"
    notes: "Prevents attention heads from learning spurious cross-document jump heuristics when packing dozens of short documents into a 128K buffer."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.3.1"
sources:
  - title: "Fewer Truncations Improve Language Modeling"
    url: "https://arxiv.org/abs/2404.10830"
    kind: paper
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
---

## Mechanism

To avoid wasting GPU compute on `<PAD>` tokens, classic LLM pre-training concatenates documents with `<EOS>` separators and slices them into fixed chunks (`concatenate-then-split`). That causes **two hidden bugs**:
1. **Cross-document attention contamination:** Token 5 of Document B attends to Document A right before `<EOS>`, and its RoPE position starts at `pos = 3127` instead of `0`!
2. **Mid-document truncation:** Up to 30%–50% of long documents get sliced in half, training the model to guess missing context (directly teaching hallucination!).

**Best-Fit Packing + Intra-Document Masking** fixes both with zero padding waste:
- Use an `O(N log L)` segment-tree Best-Fit Bin-Packing pass over buffered documents so complete documents pack tightly into `[0, S]` with minimal splitting.
- Pass cumulative document lengths `cu_seqlens` directly to `flash_attn_varlen_func` (or PyTorch `flex_attention` block mask) so attention is strictly block-diagonal per document (actually **faster** than full causal attention because cross-doc tiles are skipped!).
- **Reset `position_ids` to `0`** at the start of every packed document before applying `rope-and-context-extension`!

## Minimal Clean-Room Pseudocode

```python
import torch

def compute_doc_cu_seqlens_and_pos_ids(token_ids: torch.Tensor, eos_id: int):
    # token_ids: 1D packed sequence [S]; resets position_ids to 0 after every eos_id
    S = token_ids.numel()
    is_eos = (token_ids == eos_id)
    # Document boundaries immediately follow each EOS token
    ends = (is_eos.nonzero(as_tuple=False).flatten() + 1).tolist()
    if not ends or ends[-1] != S:
        ends.append(S)
    cu_seqlens = torch.tensor([0] + ends, dtype=torch.int32, device=token_ids.device)
    pos_ids = torch.cat([torch.arange(e - s, device=token_ids.device) for s, e in zip([0] + ends[:-1], ends)])
    return cu_seqlens, pos_ids
```

## Hyperparameter Knobs & Safe Defaults

- **Never use a dense `[B, 1, S, S]` mask tensor:** Always use `flash_attn_varlen_func(cu_seqlens)` or `torch.nn.attention.flex_attention` so you get **zero HBM mask overhead and faster FLOPs** (skipping zero cross-doc blocks!).
- **EOS alignment in speedruns:** Even `modded-nanogpt` aligns batch starts with `<EOS>` and sets a max doc length to maximize clean causal prefixes.

## 100-Step Smoke Test

- Pick a packed sequence `[Doc_A, <EOS>, Doc_B]`, corrupt every token inside `Doc_A`, and verify that **both** forward logits and gradients on `Doc_B` change by **exact `0.0`**! If `Doc_B` changes at all, either the attention mask or a `conv1d` / SSM state (in `mamba-2-structured-state-space` / `gated-deltanet-linear-attention`!) is leaking across `<EOS>`!

## Tradeoffs, Failure Modes & Scale Behavior

- **Subtle SSM/Hybrid gotcha:** In hybrid Mamba-2 / Gated DeltaNet models (`hybrid-ssm-transformer-interleaving`), masking attention isn't enough—you must ALSO reset the recurrent state (`alpha_t = 0`) and zero out the `conv1d` buffer across `<EOS>` document boundaries!
- **Cross-batch loss averaging bias:** Note that packed sequences vary in exact token count only if padded; with Best-Fit Packing, `< 1%` tail padding is masked via `ignore_index = -100`.
- **Conditional tradeoff with semantic / repo-level packing:** Applying strict per-document masking across 100% of tokens disables cross-document attention benefits of `in-context-pretraining-semantic-packing` (and multi-file `repository-level-code-packing-toposort`). These are **not** mutually exclusive—simply place `cu_seqlens` mask boundaries at **chain or repository boundaries** on those shards while keeping strict document boundaries on random-pack shards.
