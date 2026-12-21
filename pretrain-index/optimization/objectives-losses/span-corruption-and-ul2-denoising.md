---
id: span-corruption-and-ul2-denoising
name: "Span Corruption & UL2 Mixture-of-Denoisers (T5 & UL2)"
category: objectives-losses
modalities:
  - text
  - multimodal
era: 2019
summary: "Replaces contiguous input spans with unique sentinel tokens for encoder-decoder reconstruction (T5), and generalizes this into UL2's Mixture-of-Denoisers combining short-span (R), sequential prefix-LM (S), and extreme span-corruption (X) tasks keyed by explicit mode tokens."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - T5 Span Corruption
  - UL2
  - Mixture of Denoisers
  - MoD Denoising
secondary_categories:
  - attention-mechanisms
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - encoder-decoder-cross-attention
    - t5-relative-position-bias
    - prefix-lm-and-unilm-masking
  conflicts_with: []
  evolved_from:
    - bidirectional-mlm-pretraining
observations:
  - source_label: "T5: Exploring the Limits of Transfer Learning (Raffel et al., 2019)"
    date: "2019-10"
    scale:
      params_total: "220M-11B"
      seq_len: 512
    outcome: positive
    metric: "GLUE_SuperGLUE_SQuAD_average"
    delta: "15% corruption rate with mean span length 3 outperformed BERT-style i.i.d. masking and causal LM across encoder-decoder transfer tasks while shortening target decoder sequences"
    notes: "Emitting only corrupted spans plus sentinels drastically reduces decoder length and FLOPs relative to full-sequence reconstruction."
    source_url: "https://arxiv.org/abs/1910.10683"
    locator: "Section 3.3, Table 5-6"
  - source_label: "UL2: Unifying Language Learning Paradigms (Tay et al., 2022)"
    date: "2022-05"
    scale:
      params_total: "167M-20B"
      tokens: "1T (UL2-20B)"
    outcome: positive
    metric: "few_shot_and_finetuning_suites"
    delta: "Mixing R (short-span), S (prefix-LM sequential), and X (extreme long/high-rate spans) denoisers with mode tokens outperformed both T5 span corruption and causal-only objectives across SuperGLUE and generation benchmarks"
    notes: "Showed pure T5 span corruption struggles with open-ended generation/in-context learning until S-denoising is mixed in."
    source_url: "https://arxiv.org/abs/2205.05131"
    locator: "Section 3-4, Table 1-4"
assumptions:
  relies_on:
    - "Encoder-decoder architecture (or Prefix-LM) separates bidirectional context ingestion from autoregressive target emission."
    - "Tokenizer reserves ~100 dedicated sentinel tokens (`<extra_id_0>`..`<extra_id_99>`)."
  why_it_stalled: "Decoder-only causal LLMs simplified serving, KV-cache reuse, and distributed parallelism (no encoder/decoder pipeline imbalance), leaving T5/UL2 primarily used for specialized seq2seq, translation, summarization, and dense encoder-decoder tasks."
sources:
  - title: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)"
    url: "https://arxiv.org/abs/1910.10683"
    kind: paper
  - title: "UL2: Unifying Language Learning Paradigms"
    url: "https://arxiv.org/abs/2205.05131"
    kind: paper
---

## Problem & Motivation

Standard token-level MLM (`bidirectional-mlm-pretraining`) masks single tokens independently, leaving adjacent subwords visible as easy local clues, and forces the model to process a full-length sequence even when only 15% of positions have loss. T5 **span corruption** compresses each contiguous masked span into a single unique sentinel token (`<extra_id_k>`), forcing the model to reconstruct multi-token phrases autoregressively in a much shorter decoder target sequence.

However, pure T5 span corruption creates an awkward generation prior: trained solely to fill short blank spans, T5-style models underperform causal decoders on open-ended continuation and few-shot prompting. **UL2 (Mixture-of-Denoisers)** solves this by mixing three complementary denoising regimes inside one pretraining loop, explicitly tagged with mode prefix tokens (`[R]`, `[S]`, `[X]`).

## Mechanism & Clean-Room Architecture

Given a raw token sequence $x$:

- **T5 Span Corruption (`R`-denoiser):** Sample random contiguous spans with corruption rate $r \approx 0.15$ and mean span length $\mu \approx 3$. Replace the $k$-th corrupted span in the encoder input with sentinel `<extra_id_k>`. The decoder target lists `<extra_id_k> <original span k>` sequentially, ending with an extra sentinel / EOS.
- **UL2 Mixture-of-Denoisers:** Randomly sample each training example from three families and prepend a paradigm token:
  1. **R-denoising (`[R]`, Regular):** Short spans ($\mu \in \{3, 5\}$, $r = 0.15$) for local NLU and fill-in-the-blank structure.
  2. **S-denoising (`[S]`, Sequential):** Splits the document at a random boundary into prefix (encoder) and continuation (decoder), equivalent to causal/prefix-LM generation.
  3. **X-denoising (`[X]`, Extreme):** Very long spans ($\mu = 32$) or very high corruption rate ($r = 0.50$) bridging short span recovery and long-form generation.

```python
import numpy as np

def build_span_corruption_pair(
    tokens: list[int],
    sentinel_start_id: int,
    noise_density: float = 0.15,
    mean_span_len: float = 3.0,
    max_sentinels: int = 100,
    rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng()
    n = len(tokens)
    num_noise = int(round(n * noise_density))
    num_noise = min(max(num_noise, 1), n - 1)
    num_spans = min(max(int(round(num_noise / mean_span_len)), 1), max_sentinels, num_noise)

    # Sample random contiguous mask via shuffled span/non-span lengths
    mask = np.zeros(n, dtype=bool)
    noise_lens = np.maximum(1, rng.multinomial(num_noise - num_spans, np.ones(num_spans) / num_spans) + 1)
    non_noise_total = n - int(noise_lens.sum())
    if non_noise_total <= 0:
        return tokens, []
    pos = 0
    gap_lens = rng.multinomial(non_noise_total, np.ones(num_spans + 1) / (num_spans + 1))
    for i in range(num_spans):
        pos += int(gap_lens[i])
        end = min(n, pos + int(noise_lens[i]))
        mask[pos:end] = True
        pos = end

    enc_ids, dec_ids = [], []
    sid = 0
    in_span = False
    for tok, is_noise in zip(tokens, mask):
        if is_noise and not in_span:
            sent = sentinel_start_id + sid
            enc_ids.append(sent)
            dec_ids.append(sent)
            dec_ids.append(tok)
            sid += 1
            in_span = True
        elif is_noise and in_span:
            dec_ids.append(tok)
        else:
            enc_ids.append(tok)
            in_span = False
    if sid < max_sentinels:
        dec_ids.append(sentinel_start_id + sid)
    return enc_ids, dec_ids
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Mode-token omission breaks zero-shot prompts:** UL2 models degrade sharply if evaluated without matching the `[S]`/`[R]`/`[X]` mode prefix during downstream generation or fine-tuning. Always document and standardize the prompt prefix token per task type.
- **Sentinel ID overflow:** Packing very long sequences (e.g., `4096` tokens) with `noise_density=0.15` and `mean_span_len=3` produces `~205` spans — exceeding T5's default `100` sentinel tokens (`<extra_id_0>`..`<extra_id_99>`). Scale `max_sentinels` to sequence length or cap spans cleanly.
- **Decoder length mismatch under batching:** Different UL2 modes yield wildly different encoder/decoder sequence lengths (`S` has ~50/50 split; `R` has ~85/15 split). Mixing them naively inside padded batches wastes huge FLOPs unless you bucket or pack by denoiser mode.
- **Loss weighting across modes:** Token-level averaging weights `S`-denoising sequences ~3× heavier than `R`-denoising sequences because `S` targets contain far more tokens. Track per-mode loss separately to avoid silently drowning out `R`-denoising.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `noise_density` (`R`) | `0.15` | `0.10 – 0.25` | Matches T5 default; higher density reduces encoder length slightly and lengthens decoder target. |
| `mean_span_len` (`R` / `X`) | `3.0` (`R`), `32.0` (`X`) | `2 – 64` | Spans of length 1 reduce to MLM; long spans approach prefix-LM. |
| `ul2_mixture_weights` | Equal across 7 denoisers (or upweight `S` ~25–50% for generative focus) | `S: 0.2 – 0.5` | Higher `S` weight improves open-ended generation and ICL at slight NLU cost. |
| `num_sentinels` | `100` (`L<=512`) / `>= 0.1 * L` | `100 – 512` | Reserve as contiguous unmergeable special tokens in tokenizer before pretraining. |

## 100-Step Smoke Test

1. Decode 3 sample `(enc_ids, dec_ids)` pairs from every mode (`R`, `S`, `X`) back to text and visually confirm sentinel IDs match 1-to-1 in order with exact original span text between them.
2. Assert `max(enc_ids) < vocab_size` and zero sentinel collisions with BOS/EOS/PAD.
3. Log per-mode validation CE loss separately (`loss_R`, `loss_S`, `loss_X`); all three should decrease smoothly without `loss_S` stagnating or `loss_R` collapsing to near zero.

## When NOT to Use

- Do **not** adopt pure T5 span corruption for decoder-only causal LLMs or chatbots where zero-shot/CoT open-ended generation is the primary objective; use causal AR or UL2/Prefix-LM hybrids instead.
- Avoid encoder-decoder T5/UL2 pipelines if your infrastructure lacks balanced pipeline-parallel/serving support for separate encoder and decoder compute budgets.
