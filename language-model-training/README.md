# Language Model Training Benchmarks

This umbrella groups benchmark definitions, fixed setups, records, and caveats for related language-model training experiments. It does **not** imply that the benchmarks have identical rules.

## Contents

- [`nanogpt-speedrun/`](nanogpt-speedrun/) — FineWeb speedrun tracks, architecture and systems techniques, record history, and documented out-of-rules attempts.
- [`nanogpt-slowrun/`](nanogpt-slowrun/) — 100M FineWeb tokens, unlimited-compute/lowest-validation-loss tracks.
- [`noise-no-backprop/`](noise-no-backprop/) — 30M FineWeb tokens, one epoch, forward-only learning, and its three tracks.

## Comparison cautions

- Data budgets, compute limits, model/architecture rules, and metrics differ. Do not compare record values across folders without checking the setup.
- Conceptual optimization methods are kept in the separate top-level `optimization/` topic; serving topics are separate flat topics.
- Each child folder has its own `README.md` and `PROVENANCE.md`. Third-party notices and license limitations are collected in `THIRD_PARTY_NOTICES.md`.
