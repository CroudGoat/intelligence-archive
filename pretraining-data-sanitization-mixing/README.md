# Pretraining Data — Sanitization and Mixing

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

Pretraining data is usually treated as a fixed input. The primary
literature says otherwise: filtering, deduplication, decontamination,
and mixture proportions each move downstream results by amounts
comparable to architecture changes — and several popular beliefs
about them are contradicted by the ablations. This folder collects
what is actually documented.

## FineWeb / FineWeb-Edu (Penedo et al., arXiv:2406.17557)

15 trillion tokens from 96 Common Crawl snapshots; FineWeb-Edu is a
1.3T-token educational subset. Ablations used 1.71B Llama models
(28B tokens for filtering, 350B for deduplication, 2 seeds).

**Pipeline**: WARC + Trafilatura extraction (beat WET) → base
filtering (URL blocklist, FastText English ≥ 0.65, MassiveText
filters) → **per-crawl MinHash deduplication** → selected C4
filters → custom filters → PII anonymization at release.

**Deduplication findings**:
- MinHash over word 5-grams, 112 hashes in 14×8 buckets (≈75%
  similarity threshold).
- **Global cross-crawl deduplication was rejected**: keeping
  2013–48 data that global dedup would have removed was *worse*
  than the removed data; per-snapshot dedup (20T tokens) matched
  RefinedWeb.
- URL/line/3-line extra dedup all made things worse.

**Filtering findings**:
- The C4 terminal-punctuation filter (biggest single gain in C4)
  was **excluded** — it removed ~30% of tokens.
- Three custom filters kept (~22% removed): lines-ending-in-
  punctuation ≤ 0.12; duplicated-line characters ≥ 0.1; lines
  shorter than 30 characters ≥ 0.67.
- **No decontamination is documented** for FineWeb.

**FineWeb-Edu**: a Llama-3-70B-Instruct teacher scored 460k
documents 0–5 for educational value; a linear head on frozen
Snowflake-arctic-embed-m reproduces the scores (F1 82% vs. teacher
labels); threshold ≥ 3. At 350B tokens: MMLU 33% → 37%, ARC
46% → 57%.

**Sanitization is minimal**: PII = email + public-IP regexes only.
Toxicity = URL blocklist only; the authors state significant toxic
content remains. License: ODC-By v1.0 + CC terms of service.

## Decontamination

- Inherited default: GPT-3's **13-gram overlap** (reused by the
  Pile); GPT-4 reportedly used 50-character matching (both quoted
  second-hand — see provenance).
- **Dolma** (arXiv:2402.00159): Bloom-filter seeding mechanism;
  Paloma decontamination = exact paragraph > 13 tokens, drop the
  whole document (≤ 0.02% of docs removed; v1.0/1.5 only —
  **v1.6 is not decontaminated**). Downstream contamination was
  *audited* (WIMBD): 6 datasets 100% contaminated, HumanEval
  > 90% — excluded from evals, not removed.
- **Yang et al. (arXiv:2311.04850)**: paraphrase/translation
  evades n-gram and embedding detectors; a 13B model fine-tuned on
  rephrased MMLU hits 85.9 undetected. An LLM decontaminator
  (embedding top-k + GPT-4 judge) does better but costs much more.
  RedPajama/StarCoder: 8–18% HumanEval overlap.

## Data mixing: known vs. folklore

- **DoReMi** (arXiv:2305.10429): Group-DRO excess-loss proxy on a
  280M model → mixture for an 8B model, no downstream tasks used.
  On the Pile: +6.5 pp average, 2.6× faster, perplexity improved
  on all 22 domains — despite heavily downweighting Wikipedia and
  arXiv. Caveat: a 1B proxy finds a different optimum (local
  minima).
- **Data Mixing Laws** (arXiv:2403.16952): a fitted form
  `L_i(r) = c_i + k_i·exp(Σ_j t_ij·r_j)` predicting domain losses
  from mixture proportions, fit on small runs. A RedPajama 1B/100B
  model matched the default trained 48% longer. It is a fitted
  form on 3–5 domains, not a universal law.
- **RegMix** (arXiv:2407.01492): 512 models at 1M/1B tokens →
  regression → simulated mixtures. Beats human selection up to
  7B/100B; mixture spread can reach 14.6% on a single task.
- **SlimPajama-DC** (arXiv:2309.10818): RedPajama 1.2T → 627B via
  <200-char filter + **global** MinHashLSH (Jaccard 0.8, 13-grams).
  Full mix was best among SlimPajama configs, but RefinedWeb-only
  had the highest average *and* worst loss. "Global" dedup helps
  across *sources* (SlimPajama) but hurt across *crawls*
  (FineWeb) — scope matters.
- **Folklore contradicted by the above**: "upsample Wikipedia for
  quality" (DoReMi/RegMix downweight it); "global dedup always
  helps"; "lower loss = better downstream".

## PII, toxicity, licensing — the honest state

- **Dolma** is the most detailed: regex PII (email/phone/IP) —
  ≤ 5 spans replaced with `|||EMAIL_ADDRESS|||`-style tokens,
  ≥ 6 spans drops the document; `detect-secrets` for code.
  Toxicity: FastText hate/NSFW classifiers per sentence,
  threshold τ = 0.4 chosen over τ = 0.0004 (5.5–7.3% vs. 29–35%
  removed — an explicit scale-vs-safety trade-off). Books3
  avoided; permissively-licensed code only; ODC-By; the authors
  admit web crawls may contain undetectable copyrighted material.
- **The Pile** (arXiv:2101.00027): no PII filtering documented;
  toxicity only *measured* (profanity checker). Books3 came from
  a private tracker under a dated, contested fair-use argument —
  do not copy this approach.

## Caveats

- RedPajama v1's PII/toxicity/licensing specifics and Lee et al.'s
  deduplication paper were not verified in this pass (guessed
  arXiv IDs returned unrelated papers — do not cite them).
- Almost everything above is validated at ≤ 8B parameters and
  ≤ 350B ablation tokens. Scaling behavior beyond that is
  extrapolation, not evidence.
