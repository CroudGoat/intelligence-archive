# Provenance — pretrain-index data mirror

## Source and license

- **Repository:** [Sudhendra/pretrain-index](https://github.com/Sudhendra/pretrain-index)
- **Exact source commit:** `43d662b513b47cb68180d7b075171f3bba807f06`
- **Source license:** CC0 1.0 Universal. The pinned `LICENSE` states that the authors waived copyright and related rights in original content and code under CC0 1.0.
- **Source methodology:** the pinned `README.md` describes clean-room original synthesis with independent minimal pseudocode and no copy-pasted paper text.
- **CC0 legal text:** <https://creativecommons.org/publicdomain/zero/1.0/legalcode>

## Review method and rights decision

- **Scope:** only the included technique Markdown files in the categories below were mirrored. Filenames and category paths are unchanged; excluded entries are listed below.
- **Local review:** source inventory, Markdown/local-link checks, YAML frontmatter, fenced-Python syntax, and artifact scans were performed. No external paper, figure, dataset, weight, checkpoint, or external repository artifact was vendored.
- **Rights basis:** this mirror relies on the pinned source repository's CC0 declaration for original content and code and its clean-room/independent-pseudocode methodology. Inline Python blocks are part of the CC0 Markdown entries and are illustrative pseudocode; they were syntax-checked, not executed. This is not independent certification of code referenced by external citations or of third-party licenses.
- **Exclusions:** 4 assigned files were excluded for the confirmed reasons listed below; the remaining 29 files were included.

## Category accounting

| Category | Assigned | Mirrored | Excluded |
|---|---:|---:|---:|
| `tokenization` | 9 | 9 | 0 |
| `data-curation` | 13 | 12 | 1 |
| `data-mixing-curriculum` | 11 | 8 | 3 |
| **Total** | **33** | **29** | **4** |

## Mirrored files

Each destination matches the checked-out source and the pinned source-commit blob after CRLF/LF normalization. Raw checkout line endings can differ; no content other than line endings was changed. Paths below are repository-relative; source paths are relative to the pinned source repository.

- `pretrain-index/data/tokenization/bpe-and-vocab-scaling.md` — source `techniques/tokenization/bpe-and-vocab-scaling.md`
- `pretrain-index/data/tokenization/byte-latent-and-dynamic-patching.md` — source `techniques/tokenization/byte-latent-and-dynamic-patching.md`
- `pretrain-index/data/tokenization/cross-tokenizer-embedding-transfer.md` — source `techniques/tokenization/cross-tokenizer-embedding-transfer.md`
- `pretrain-index/data/tokenization/embedding-untie-and-sparse-row-updates.md` — source `techniques/tokenization/embedding-untie-and-sparse-row-updates.md`
- `pretrain-index/data/tokenization/glitch-token-detection-and-regex-drift.md` — source `techniques/tokenization/glitch-token-detection-and-regex-drift.md`
- `pretrain-index/data/tokenization/single-digit-and-abacus-number-encoding.md` — source `techniques/tokenization/single-digit-and-abacus-number-encoding.md`
- `pretrain-index/data/tokenization/smear-gate-embedding-mixing.md` — source `techniques/tokenization/smear-gate-embedding-mixing.md`
- `pretrain-index/data/tokenization/superbpe-cross-whitespace-tokenization.md` — source `techniques/tokenization/superbpe-cross-whitespace-tokenization.md`
- `pretrain-index/data/tokenization/unigram-lm-and-subword-regularization.md` — source `techniques/tokenization/unigram-lm-and-subword-regularization.md`
- `pretrain-index/data/data-curation/benchmark-decontamination-and-canary-probes.md` — source `techniques/data-curation/benchmark-decontamination-and-canary-probes.md`
- `pretrain-index/data/data-curation/ccnet-kenlm-perplexity-filtering.md` — source `techniques/data-curation/ccnet-kenlm-perplexity-filtering.md`
- `pretrain-index/data/data-curation/html-extraction-and-markdown-table-preservation.md` — source `techniques/data-curation/html-extraction-and-markdown-table-preservation.md`
- `pretrain-index/data/data-curation/importance-resampling-and-multidim-selection.md` — source `techniques/data-curation/importance-resampling-and-multidim-selection.md`
- `pretrain-index/data/data-curation/minhash-and-exact-deduplication.md` — source `techniques/data-curation/minhash-and-exact-deduplication.md`
- `pretrain-index/data/data-curation/model-based-quality-filtering.md` — source `techniques/data-curation/model-based-quality-filtering.md`
- `pretrain-index/data/data-curation/pdf-latex-ocr-math-extraction.md` — source `techniques/data-curation/pdf-latex-ocr-math-extraction.md`
- `pretrain-index/data/data-curation/pii-toxicity-and-opt-out-filtering.md` — source `techniques/data-curation/pii-toxicity-and-opt-out-filtering.md`
- `pretrain-index/data/data-curation/pretraining-capability-filtering-and-gradient-routing.md` — source `techniques/data-curation/pretraining-capability-filtering-and-gradient-routing.md`
- `pretrain-index/data/data-curation/propella-multilingual-annotation-filtering.md` — source `techniques/data-curation/propella-multilingual-annotation-filtering.md`
- `pretrain-index/data/data-curation/softdedup-and-d4-diversification.md` — source `techniques/data-curation/softdedup-and-d4-diversification.md`
- `pretrain-index/data/data-curation/synthetic-textbook-rephrasing.md` — source `techniques/data-curation/synthetic-textbook-rephrasing.md`
- `pretrain-index/data/data-mixing-curriculum/automated-domain-mixing-doremi-regmix.md` — source `techniques/data-mixing-curriculum/automated-domain-mixing-doremi-regmix.md`
- `pretrain-index/data/data-mixing-curriculum/document-packing-intra-doc-masking.md` — source `techniques/data-mixing-curriculum/document-packing-intra-doc-masking.md`
- `pretrain-index/data/data-mixing-curriculum/fill-in-the-middle-fim.md` — source `techniques/data-mixing-curriculum/fill-in-the-middle-fim.md`
- `pretrain-index/data/data-mixing-curriculum/in-context-pretraining-semantic-packing.md` — source `techniques/data-mixing-curriculum/in-context-pretraining-semantic-packing.md`
- `pretrain-index/data/data-mixing-curriculum/mid-training-annealing-cooldown.md` — source `techniques/data-mixing-curriculum/mid-training-annealing-cooldown.md`
- `pretrain-index/data/data-mixing-curriculum/online-dynamic-data-mixing.md` — source `techniques/data-mixing-curriculum/online-dynamic-data-mixing.md`
- `pretrain-index/data/data-mixing-curriculum/reasoning-cot-midtraining-corpora.md` — source `techniques/data-mixing-curriculum/reasoning-cot-midtraining-corpora.md`
- `pretrain-index/data/data-mixing-curriculum/repository-level-code-packing-toposort.md` — source `techniques/data-mixing-curriculum/repository-level-code-packing-toposort.md`

## Exclusions

**4 of 33 assigned files were excluded.**

- `data-curation/heuristic-and-url-rule-filtering.md` — Whitespace-only input with min_words=0 reaches a zero-word division.
- `data-mixing-curriculum/continual-pretraining-replay-and-scheduling.md` — Function returns counts rather than the sampled indices promised by its API and ignores rng.
- `data-mixing-curriculum/multilingual-temperature-sampling-unimax.md` — Infeasible budgets and zero counts are mishandled, undermining the hard-cap claim.
- `data-mixing-curriculum/sequence-length-curriculum.md` — Floor division does not preserve the claimed global tokens-per-step invariant.

Excluded files were removed from the destination; the pinned source files were not modified.

## Validation results

- Mirror integrity: **29/29** files match after CRLF/LF normalization; **0 content discrepancies**.
- YAML frontmatter: **29/29** entries parsed with required fields and matching IDs; **0 errors**.
- Fenced Python: **29** blocks passed syntax compilation; **0 syntax errors**. Snippets were not executed.
- General archive validation is run by the maintainer after this metadata update; final combined results are recorded in the PR description.
- External citation targets, external licenses, and technical claims were not comprehensively network-validated. The upstream npm validation suite was not run because dependencies were not installed.

## Unresolved issues and limits

The source's CC0/clean-room declaration is the rights basis for this mirror, not an independent legal certification. External papers, repositories, datasets, and other cited materials remain under their own terms. No external artifact was downloaded or vendored as part of this mirror. Source-global frontmatter references may point to techniques outside this pillar or to excluded entries; they are not standalone-resolvable links within this contribution.

## Citation version limits

- Citation URLs are preserved as written. This mirror does not independently verify external paper versions, repository commits, or third-party licenses.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer explicitly instructed “Mirror into our archive” in the current review session for the selected pretrain-index technique content.
- **Scope:** newly written archive metadata is provided under **MIT + NO CLAUDE License (MITNC-1.0)**. The source declaration covers its original content and code under CC0; this mirror does not independently certify every embedded snippet. MITNC-1.0 does not relicense third-party material.
- **Third-party materials:** cited papers, repositories, datasets, and other external works retain their original licenses. No external papers, figures, datasets, weights, checkpoints, or standalone third-party code artifacts are vendored by this contribution. Inline pseudocode is covered only by the source declaration described above and is not independently certified.
- **Attribution:** preserve the source commit, source links, file inventory, and license notices.

## Archive license source and scope

- **Archive repository:** `empero-org/intelligence-archive`
- **Archive baseline commit:** `8b3d4507b0152fabd880959b07f83f6ce4adb99f`
- **License path:** `LICENSE`
- **Commit-blob SHA-256:** `925c682bf1dc99bfc817a2e5163c38d4a5168f71dbea25ebda3e72b18bbaf108`
- **Checked-out CRLF file SHA-256:** `695d0b6adac688d3474c6cdc69afed3bb32561dbcef7294e2788256578be7927`
- **Scope:** the source CC0 declaration is retained for upstream original content and code; no third-party material is relicensed. Only newly written archive metadata is provided under MITNC-1.0.
- **Authorization reference:** maintainer instruction “Mirror into our archive” in the current review session, 2026-12-21.
