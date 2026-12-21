---
id: single-digit-and-abacus-number-encoding
name: "Single-Digit Tokenization, Reversed Digits & Abacus Place-Value Embeddings"
category: tokenization
modalities:
  - text
era: 2024
summary: "Splits multi-digit numbers into individual digit tokens instead of variable BPE chunks, optionally paired with least-significant-digit-first (reversed) ordering and Abacus Embeddings that encode each digit's relative place value from the start of its number. Enables up to 99% accuracy on 100-digit addition from 20-digit training, trading 2-3x longer sequences on numeric text."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Single-Digit Tokenization
  - Abacus Embeddings
  - Reversed Digit Order
  - Right-to-Left Number Formatting
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
  - compute-efficiency
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - rope-and-context-extension
    - reasoning-cot-midtraining-corpora
    - pdf-latex-ocr-math-extraction
  conflicts_with: []
  evolved_from:
    - bpe-and-vocab-scaling
observations:
  - source_label: "Tokenization Counts: Arithmetic in Frontier LLMs (Singh & Strouse, 2024)"
    date: "2024-02"
    scale:
      params_total: "frontier APIs (GPT-3.5/4, Claude, PaLM 2, Llama 2)"
    outcome: positive
    metric: "multi_digit_arithmetic_accuracy"
    delta: "Enforcing right-to-left 3-digit grouping (e.g., via comma separators) substantially outperforms left-to-right 3-digit BPE chunking across frontier LLMs by aligning token boundaries with carry place values; single-digit tokenization (e.g., PaLM, Llama 1/2) is a separate symmetric alternative that eliminates multi-digit chunking artifacts"
    notes: "Single-digit tokenization itself predates 2024 (PaLM 2022, Llama 1 2023). Singh & Strouse show L2R 3-digit chunking induces stereotyped arithmetic errors, and that gap narrows with scale or CoT."
    source_url: "https://arxiv.org/abs/2402.14903"
    locator: "Section 3-4"
  - source_label: "Transformers Can Do Arithmetic with the Right Embeddings (McLeish et al., 2024)"
    date: "2024-05"
    scale:
      params_total: "small Transformer arithmetic models"
    outcome: positive
    metric: "length_extrapolation_addition_accuracy"
    delta: "Up to 99% accuracy on 100-digit addition when trained only on <=20-digit operands using reversed digits + Abacus Embeddings"
    notes: "Abacus adds a learned relative-position embedding indexed by each digit's offset within its contiguous numeric span."
    source_url: "https://arxiv.org/abs/2405.17399"
    locator: "Abstract / Section 3-4"
assumptions:
  relies_on:
    - "Pre-tokenization regex enforcing 1-digit splits (e.g., [0-9] never merged across adjacent digits)"
    - "For Abacus Embeddings, contiguous digit runs must be detected reliably before embedding lookup and training must shift start offsets randomly for length extrapolation"
  why_it_stalled: "Many frontier tokenizers prioritize throughput/compression on numeric logs and financial tables using 3-digit regexes (\\p{N}{1,3}), sacrificing exact place-value alignment."
sources:
  - title: "Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs"
    url: "https://arxiv.org/abs/2402.14903"
    kind: paper
  - title: "Transformers Can Do Arithmetic with the Right Embeddings"
    url: "https://arxiv.org/abs/2405.17399"
    kind: paper
---

## Problem & Motivation

When a tokenizer groups digits into arbitrary 1–3 digit chunks (e.g., `12345` → `123`, `45`, while `912345` → `912`, `345`), the same logical number has completely different token representations depending on its prefix length. Worse, decimal addition and multiplication operate from least-significant digit to most-significant digit (carry propagation), so standard left-to-right token generation forces the model to compute carries implicitly across variable-width chunks before emitting the first digit.

Single-digit tokenization makes every digit position structurally uniform. Pairing it with **reversed digit order** aligns generation with carry propagation, and **Abacus Embeddings** give every digit explicit place-value coordinates so attention heads can match ones-to-ones, tens-to-tens, and hundreds-to-hundreds regardless of total sequence position.

## Mechanism & Clean-Room Architecture

1. **Single-Digit Pre-Tokenization:** Split all ASCII digits individually (`[0-9]` as isolated tokens of length 1) so BPE never creates multi-digit tokens like `2024` or `100`.
2. **Optional Reversed Order (LSD-first):** For controlled arithmetic/scratchpad formats, reverse contiguous digit spans so `123` is emitted as `3 2 1`, allowing single-pass causal carry propagation.
3. **Abacus Embeddings:** Identify contiguous spans of digit tokens `[d_0, d_1, ..., d_{L-1}]`. Assign index `k_i = i + r` (where `r ~ Uniform(0, K_max)` is a random offset added *per number* during training so all place-value slots up to the extrapolation horizon receive gradients, and `r = 0` at inference), then add `abacus_emb(k_i)` directly to the token embedding.

```python
import torch
import torch.nn as nn

class AbacusEmbedding(nn.Module):
    def __init__(self, max_digits: int, d_model: int, max_train_shift: int = 100):
        super().__init__()
        self.emb = nn.Embedding(max_digits + max_train_shift + 1, d_model)
        self.max_train_shift = max_train_shift

    def forward(self, input_ids: torch.Tensor, is_digit_mask: torch.Tensor) -> torch.Tensor:
        # is_digit_mask: bool [B, T], True where token is a single digit [0-9]
        B, T = input_ids.shape
        # Compute 1-based offset within each contiguous digit span (vectorized cummax reset)
        idx = torch.arange(1, T + 1, device=input_ids.device).unsqueeze(0).expand(B, T)
        non_digit_pos = torch.where(is_digit_mask, torch.zeros_like(idx), idx)
        last_non_digit = torch.cummax(non_digit_pos, dim=1).values
        rel = (idx - last_non_digit) * is_digit_mask.long()

        if self.training and self.max_train_shift > 0:
            # Sample one random shift per number span (same value inside each run)
            starts = is_digit_mask & ~torch.nn.functional.pad(is_digit_mask[:, :-1], (1, 0), value=False)
            span_id = starts.long().cumsum(dim=1)
            shifts = torch.randint(0, self.max_train_shift + 1, (B, int(span_id.max().item()) + 1), device=input_ids.device)
            rel = torch.where(is_digit_mask, rel + shifts.gather(1, span_id), torch.zeros_like(rel))

        # Index 0 reserved for non-digit tokens (zeroed contribution)
        out = self.emb(rel.clamp(max=self.emb.num_embeddings - 1))
        return out * is_digit_mask.unsqueeze(-1).to(out.dtype)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Sequence length bloat on numeric corpora:** Switching from 3-digit chunking to single-digit splitting expands token counts by roughly 2–3x on CSVs, financial reports, logs, IP addresses, and scientific tables—raising attention FLOPs and decode latency proportionally.
- **General-purpose pre-training rarely reverses raw text:** Reversing all numbers inside natural pre-training prose confuses date/year priors and breaks human-readable copying unless confined strictly to explicit math scratchpads or tool-call formats.
- **Forgetting random shift `r` destroys extrapolation:** Without random per-number start offsets during training, Abacus indices above the training max digit length (e.g., index 21+) stay randomly initialized, killing extrapolation beyond the training length.
- **Decimal points, commas, and minus signs:** If the digit mask resets on commas or decimal points (e.g., `1,000.50`), place-value alignment breaks across the separator. Strip/normalize separators in arithmetic spans or handle fractional positions separately.
- **Zero-init / norm hygiene:** Initialize `AbacusEmbedding.weight` with small scale (or zero-init row 0 and mask non-digits) so adding it to token embeddings does not dominate early embedding norms, and exclude from aggressive weight decay on sparse high-index slots.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Digit regex rule | `1-digit` (`[0-9]`) vs. `3-digit` (`\p{N}{1,3}`) | High | Use 1-digit when math/counting accuracy outweighs numeric log compression |
| `max_train_shift` (Abacus) | Target max test length minus train length (e.g., `80 - 100`) | High | Must cover all inference digit indices |
| Digit order | Natural (LTR) for general text; Reversed (LSD-first) for scratchpads | High | Reversed order maximizes carry-propagation accuracy |
| Non-digit mask | Strictly exclude all non-digit tokens from adding Abacus embedding | Medium | Prevents corrupting standard semantic embeddings |

## 100-Step Smoke Test

- Verify tokenizer splits `"123456"` into exactly 6 tokens `["1","2","3","4","5","6"]` and never merges leading spaces with digits.
- Unit-test `AbacusEmbedding`: confirm non-digit positions return strictly `0`, and inside a digit run `"42"` preceded by `"x"` the relative offsets increment consecutively (`1, 2`, plus equal shift `r` during training).
- Check numeric-heavy slice fertility (`tokens/char`) to confirm sequence inflation fits your context and decode-latency budget.

## When NOT to Use

- Deployments dominated by numeric telemetry, JSON IDs, or financial ledgers where 2–3x token inflation severely harms latency/context utilization and arithmetic is delegated to code execution tools.
- Continual pre-training on a checkpoint already pre-trained with 3-digit chunking without budgeted embedding transfer and re-adaptation.
