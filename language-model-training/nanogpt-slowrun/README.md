# NanoGPT Slowrun — Infinite Compute, Fixed Data

*Archive note: original synthesis for the Intelligence Archive on 2026-12-20. No upstream code, datasets, weights, or model artifacts are vendored. Sources and third-party notices are in `PROVENANCE.md` and `../THIRD_PARTY_NOTICES.md`.*

## The benchmark

Slowrun studies language-model training when the data budget is fixed but computation is not the limiting factor. It uses **100M FineWeb tokens** and optimizes for the lowest validation loss rather than wall-clock time. This is deliberately different from speedrun benchmarks that optimize time on fixed hardware with effectively unlimited data.

When computation is abundant, the useful design space can include larger or more heavily regularized models, expensive optimizers, ensembles, and evolutionary search. Those choices are not automatically excluded by a wall-clock constraint.

## Tracks and reported records

| Track | Compute cap | Best listed at verification |
|---|---|---|
| Tiny | One 8×H100 node, 15 minutes | 3.295 (2026-09-05) |
| Limited | One 8×H100 node, 1 hour | 3.183 (2026-09-05) |
| Two-hour | One 8×H100 node, 2 hours | 3.139 (2026-07-02) |
| Unlimited | Minimal restrictions; upstream suggests a practical bound of 64 H100s for 7 days | **2.987 upstream-reported; fork provenance unresolved** |

The initial baseline trains for approximately 47 minutes on 8×H100 GPUs (about $12) and reaches 3.402 validation loss. It uses a 2.7B-parameter transformer, Muon, dropout 0.1, and weight decay 1.6. The upstream authors describe the model as having a 1.2B-parameter trunk plus substantial embedding parameters; those early model-size details are later footnoted as stale.

## Baseline findings

Following Kim et al. (2025), “Pre-training under infinite compute” (arXiv:2509.14786), the upstream baseline development considered:

1. **Optimizer selection in a data-limited regime:** multiple epochs over the fixed 100M-token set; Muon outperformed AdamW, SOAP, and MAGMA in their tests.
2. **Scaling without adequate regularization:** a 1.4B model outperformed a 2.7B model, indicating diminishing returns from simply increasing capacity on limited data.
3. **Regularization:** heavier weight decay and dropout restored improving trends with scale. The upstream authors interpret this as evidence for a simplicity bias amplified by regularization; that interpretation is theirs, not a general theorem.

## Record highlights and provenance limits

- **Limited (1 hour):** 3.402 → 3.183 across 21 listed records. The progression includes U-Net architecture, layer repetition, exclusive self-attention, stochastic weight averaging, multi-token prediction, interleaved head attention, MuonEq-R, and first-order meta-gradients on MLP matrices.
- **Tiny (15 minutes):** 3.428 → 3.295 across 15 listed records, including recurrence and FP8/multi-token-prediction variants.
- **Two-hour:** 3.203 → 3.139 across six listed records.
- **Unlimited:** the upstream table lists 2.987 at record #12. However, that record's script link points to a `not-nonymous/slowrun` fork whose license contains placeholder copyright text. This archive does **not** include or rely on that fork's artifacts and does not present 2.987 as independently verified. Record #11 (3.001) is identified here as the latest entry with a main-repository script link in the pinned README; the complete upstream table remains the authoritative record of what was listed.

The full record tables and per-record script links are available in the pinned upstream README; see `PROVENANCE.md`.

## Relationship to other benchmarks

- Slowrun builds on ideas from nanochat and the modded-nanogpt speedrun, but it is a separate benchmark with a different objective.
- Related forward-only/zeroth-order work is **not in the same data regime**: Slowrun uses 100M tokens, the DUST minimal implementation uses 1M/10M budgets, and Noise uses 30M tokens. Compute-rich search methods can be studied in each setting, but their record values are not directly comparable. See `../../optimization/` and `../noise-no-backprop/`.
- Unlimited-compute Slowrun results are not comparable to fixed-time speedrun records because both the data budget and objective differ.

## Caveats

- All record values are upstream-reported; no training was run for this archive.
- The unlimited track's practical hardware/time bound is a convention stated by the upstream authors, not a hard rule in the track definition.
- The fork-linked unlimited record is explicitly marked unresolved rather than silently treated as verified. The main upstream README and its main-repository script links were pinned at commit `ee822184ef48d5dc7390f717fe61ae4df32f0526`.
