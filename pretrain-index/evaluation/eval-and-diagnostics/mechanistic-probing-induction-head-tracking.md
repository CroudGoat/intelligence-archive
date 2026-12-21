---
id: mechanistic-probing-induction-head-tracking
name: "Mechanistic Checkpoint Probing & Phase-Transition Tracking (Induction Heads & Pythia Protocol)"
category: eval-and-diagnostics
modalities:
  - text
  - modality-agnostic
era: 2022
summary: "Archives log-spaced and uniform intermediate checkpoints (Pythia protocol) and runs lightweight automated mechanistic probes—prefix-matching/copying scores for induction-head emergence and linear residual-stream probes—to spot abrupt capability phase transitions early in training before downstream benchmarks move off chance."
optimizes:
  - sample-efficiency
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - Induction Head Tracking
  - Pythia Checkpoint Protocol
  - Mechanistic Phase-Transition Probes
  - ICL Loss Bump
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - partial-key-offset-1layer-induction
    - training-telemetry-rank-entropy-update-norm
    - bpb-and-scaling-ladder-evals
    - smear-gate-embedding-mixing
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "In-context Learning and Induction Heads (Olsson et al., Anthropic, 2022)"
    date: "2022-09"
    scale:
      params_total: "Tiny 2-layer attention-only to 13B Transformers"
      precision: "fp32/fp16"
    outcome: positive
    metric: "phase_transition_icl_score"
    delta: "Identified an abrupt early-training phase transition where induction heads form synchronously with a sharp loss-curve bump and a jump in in-context learning (ICL) score—measurable via lightweight repeated-random-token copying probes"
    notes: "Tracks both prefix-matching attention score and late-minus-early token loss difference (ICL score)."
    source_url: "https://arxiv.org/abs/2209.11895"
    locator: "Section 2-4, Figure 1-6"
  - source_label: "Pythia (Biderman et al., EleutherAI, ICML 2023)"
    date: "2023-04"
    scale:
      params_total: "70M-12B (8 model sizes × 2 dedup regimes, 154 checkpoints/run)"
      tokens: "300B"
      precision: "fp16"
    outcome: positive
    metric: "training_dynamics_reproducibility"
    delta: "Established the open standard of saving log-spaced early + uniform late weight snapshots alongside exact reproducible dataloader orders to analyze circuit formation, memorization, and capability scaling across training"
    notes: "Lightweight weight-only snapshots (no optimizer state) keep long-term archival storage manageable."
    source_url: "https://arxiv.org/abs/2304.01373"
    locator: "Section 2-3, Table 1-2"
assumptions:
  relies_on:
    - "Dense early checkpoint sampling (especially log-spaced first 1B-10B tokens) because induction-head transitions happen abruptly early in training"
    - "Lightweight weight-only snapshots (separate from heavy full optimizer checkpoints) to control archival disk cost"
    - "Low-capacity linear probes on frozen residual streams to avoid memorizing probe labels"
  why_it_stalled: "Saving 150+ full optimizer checkpoints on 70B+ frontier models consumes petabytes, and while induction-head copying scores track early ICL emergence reliably, they correlate only loosely with late-stage multi-step reasoning or world knowledge."
sources:
  - title: "In-context Learning and Induction Heads (Anthropic, 2022)"
    url: "https://arxiv.org/abs/2209.11895"
    kind: paper
  - title: "Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling"
    url: "https://arxiv.org/abs/2304.01373"
    kind: paper
---

## Problem & Motivation

During the first ~10% of pre-training, downstream benchmarks (MMLU, GSM8K, HumanEval) sit flat at random chance—offering **zero diagnostic feedback** on whether an architectural tweak (like a new positional encoding, hybrid SSM/attention ratio, `qk-norm`, or attention-sink variant) actually helps or breaks algorithmic circuit formation!

By saving **log-spaced early snapshots (Pythia protocol)** and scoring cheap **mechanistic induction-head probes**, you can watch the exact step where in-context learning switches on—catching broken RoPE indexing, faulty SSM state decay, or delayed circuit emergence in **minutes** rather than waiting days for late-stage evals.

## Mechanism & Clean-Room Architecture

1. **Pythia Log-Spaced Early Checkpoint Schedule:** Save **weight-only BF16 snapshots** (stripping 2×–4× optimizer state!) at powers of two early on (`step = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000`), then uniform intervals (`every 1,000–2,000` steps) thereafter.
2. **Repeated-Random-Token Copying / ICL Score Probe:** Construct a synthetic batch `[A, B]` of **two identical concatenated random token sequences** of length `L` (e.g., `L = 256`, drawn uniformly from frequent vocab tokens excluding special tokens):
   - Measure **ICL Score**: `loss(pos 50) - loss(pos L + 50)` (how much better the model predicts token `t` on its *second* occurrence than its first!).
   - Before induction heads form: `ICL Score ≈ 0` (random-token sequence is incompressible).
   - The instant induction heads crystallize: **`ICL Score` leaps sharply upward** (`+3 to +8 nats`!)—simultaneously triggering a tiny bump in real-text validation loss curves!
3. **Prefix-Matching Attention Score (Optional Attention Hook):** For each head `(l, h)`, measure average attention weight placed by query position `L + i` onto key position `i + 1` (the exact token *following* the previous occurrence of the current token!). A head with score `> 0.5` is a functional induction head!

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def eval_induction_icl_score(model, vocab_size: int, seq_half: int = 256,
                             batch_size: int = 8, device="cuda",
                             token_low: int | None = None,
                             token_high: int | None = None) -> dict:
    """Synthetic repeated-random-token probe measuring induction-head emergence (zero corpus needed)."""
    model.eval()
    # Avoid special/glitch tokens at low indices [0..99] and high vocab tail IDs
    low = min(100, vocab_size // 4) if token_low is None else token_low
    high = min(vocab_size, max(low + 1, min(20000, vocab_size // 2))) if token_high is None else token_high
    half = torch.randint(low, high, (batch_size, seq_half), device=device)
    tokens = torch.cat([half, half], dim=1)  # [B, 2*L]: exact repeat!

    logits = model(tokens[:, :-1]).float()
    targets = tokens[:, 1:]
    per_tok_nll = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
    ).view(batch_size, -1)

    # Exact mirrored alignment:
    # nll_first predicts tokens[offset+1 .. L-1] (len = L - 1 - offset)
    # nll_second predicts tokens[L+offset+1 .. 2L-1] (len = L - 1 - offset)
    offset = min(32, seq_half // 4)
    nll_first = per_tok_nll[:, offset : seq_half - 1].mean().item()
    nll_second = per_tok_nll[:, seq_half + offset :].mean().item()
    return {
        "nll_first_half": nll_first,
        "nll_second_half": nll_second,
        "icl_copy_gain_nats": nll_first - nll_second,  # jumps sharply when induction heads form!
    }
```

*(Combine with a tiny frozen-residual linear probe—e.g. ridge/logistic regression on layer `l` hidden states—only when tracking specific semantic features like sentiment, code-language ID, or truth directions.)*

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Special-Token Contamination in Synthetic Sequences:** Sampling uniformly across `[0, vocab_size)` injects `<EOS>` / `<PAD>` / `<BOS>` / under-trained glitch tokens (`glitch-token-detection-and-regex-drift`), which reset sliding/document masks or explode logits! Sample from **verified frequent normal tokens** (e.g., mid-rank BPE IDs `[100..20000]`).
- **Missing the Transition Window:** Uniform checkpoints every `10,000` steps skip right past induction-head formation (which often completes between `1B–5B` tokens!). Always log-space early checkpoints—or run the 5-line `eval_induction_icl_score` inline every `100–250` steps!
- **Full-State Storage Bloat:** Saving 150 checkpoints *including AdamW FP32 optimizer states* multiplies storage cost by `~4×–6×`. Save lightweight **model-only BF16 snapshots** for mechanistic probes, separate from your recoverable optimizer checkpoints!
- **Hybrid SSM / Sliding-Window Blindspot:** If your model uses a local sliding window smaller than `seq_half` (`window < 256`), sliding-window layers *physically cannot* attend across the `L`-token repeat gap! Match `seq_half` both **inside** (`< window`) and **beyond** (`> window`) to test local vs long-range copying separately.
- **Over-Interpreting Copying Scores:** Passing the induction-head probe quickly proves algorithmic copying works (great sanity check for new positional encodings, RoPE bugs, or linear-attention states!), *not* that the model will excel at reasoning or factual recall.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `seq_half` (`L`) | `128 – 512` (test `< window` and `> window`) | Verifies both local and long-range retrieval across architecture changes. |
| `inline_probe_every` | `100 – 250` steps (first 20B tokens) | Negligible cost (~1 forward pass); catches exact emergence step without disk I/O. |
| `early_ckpt_schedule` | Powers of 2 up to `1024`, then uniform | Matches Pythia protocol for post-hoc circuit/scaling forensics. |
| `snapshot_dtype` | `bf16` weights only | Cuts archival disk usage by ~4×–6× vs full optimizer checkpoints. |
| `probe_batch_size` | `4 – 16` | Tiny variance on synthetic random tokens; low memory overhead. |

## 100-Step Smoke Test

1. Run `eval_induction_icl_score` at step `0` (random init): assert `nll_first_half ≈ nll_second_half ≈ ln(vocab_size)` and **`icl_copy_gain_nats ≈ 0.0 ± 0.1`**.
2. On a tiny 2–4 layer Transformer (`d=256`), train for ~500–2,000 steps and confirm `icl_copy_gain_nats` transitions abruptly from `~0` to **`> +3.0 nats`**!
3. If your model uses **linear attention / Mamba / RoPE / Partial Key Offset**, verify copying works across your target `seq_half` distances—a broken `state` recurrence or RoPE shift immediately stalls `icl_copy_gain_nats` near `0`.

## When NOT to Use

- Do **not** archive 150+ full optimizer checkpoints on giant `70B–671B` frontier runs solely for science—run the cheap **inline scalar probe** during training and archive only sparse weight-only snapshots if disk budget allows.
- Do **not** use induction-head scores as a proxy to pick final data mixes or judge late-stage annealing branches (`midrun-branching-annealing-ab-eval`).
