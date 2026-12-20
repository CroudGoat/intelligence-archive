# Provenance — `pretraining-data-sanitization`

## Source basis and verification scope

- Corrected from [PR #16](https://github.com/empero-org/intelligence-archive/pull/16), `refs/pull/16/head`, commit [`5fc68c00dcf0afb4d467bbe0d6a50b3e9b647fa3`](https://github.com/empero-org/intelligence-archive/commit/5fc68c00dcf0afb4d467bbe0d6a50b3e9b647fa3), especially `pretraining-data-sanitization-mixing/README.md` and its `PROVENANCE.md`.
- The general contamination-survey material was moved from [PR #17](https://github.com/empero-org/intelligence-archive/pull/17), `refs/pull/17/head`, commit [`737c9e1184140049dff5576084a1a3952281a703`](https://github.com/empero-org/intelligence-archive/commit/737c9e1184140049dff5576084a1a3952281a703).
- On 2026-12-20, arXiv abstract/version pages were checked. Selected full-text HTML for FineWeb, Dolma, Yang et al., WIMBD, and The Pile was also checked. No experiments or dataset audits were rerun.
- **Authors' claim (abstract only; not reproduced)** marks quantitative or performance statements taken from an abstract. Other detailed methods and results are attributed to the cited authors and pinned papers; they are not independently reproduced archive results.

## Sources and pins

| Claim area | Primary source | Exact link / version pin |
|---|---|---|
| FineWeb pipeline, MinHash, filters, FineWeb-Edu, PII/toxicity limits | Penedo et al., arXiv:2406.17557 | <https://arxiv.org/abs/2406.17557v2> |
| FineWeb and FineWeb-Edu dataset cards / license metadata | Hugging Face dataset cards | [FineWeb card at `9bb295ddab0e05d785b879661af7260fed5140fc`](https://huggingface.co/datasets/HuggingFaceFW/fineweb/blob/9bb295ddab0e05d785b879661af7260fed5140fc/README.md); [FineWeb-Edu card at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/README.md) |
| Dolma decontamination, PII/toxicity thresholds, licensing, WIMBD-based audit | Soldaini et al., arXiv:2402.00159 | <https://arxiv.org/abs/2402.00159v2> |
| Dolma dataset card / ODC-By metadata | Hugging Face dataset card | <https://huggingface.co/datasets/allenai/dolma/blob/7f48140530a023e9ea4c5cfb141160922727d4d3/README.md> |
| Paraphrase/translation evasion, 85.9 MMLU result, LLM decontaminator | Yang et al., arXiv:2311.04850 | <https://arxiv.org/abs/2311.04850v2>; [tool commit `931834aa0990d9558a06c5d34daf4ad3852a72ae`](https://github.com/lm-sys/llm-decontaminator/tree/931834aa0990d9558a06c5d34daf4ad3852a72ae) |
| WIMBD method context | Elazar et al., arXiv:2310.20707 | <https://arxiv.org/abs/2310.20707v2> |
| The Pile PII documentation gap, profanity proxy, Books3 provenance | Gao et al., arXiv:2101.00027 | <https://arxiv.org/abs/2101.00027v1> |
| General contamination definitions, evaluation risks, detection/prevention survey | Cheng et al., arXiv:2502.14425 | <https://arxiv.org/abs/2502.14425v2> |
| FineWeb license texts | ODC-By 1.0 and Common Crawl | <https://opendatacommons.org/licenses/by/1-0/>; <https://commoncrawl.org/terms-of-use> (terms page states last updated 2024-03-07) |

## Verification notes and unresolved sources

- The pinned FineWeb card and paper both state **ODC-By v1.0** and make use subject to the **Common Crawl Terms of Use**. This note uses the requested wording “ODC-By 1.0 plus Common Crawl Terms of Use”; it does not claim to clear the rights in every underlying crawled document.
- GPT-3's 13-gram and GPT-4's 50-character definitions are reported here as described by Yang et al.; the primary model reports were not fetched.
- RedPajama v1 PII/toxicity/licensing specifics and Lee et al.'s deduplication paper remain **unverified**. Previously guessed arXiv IDs that resolved to unrelated papers were discarded.
- No NuminaMath-CoT decontamination audit was verified. Its Apache-2.0 dataset-card pin is recorded in [rl-task-generation/PROVENANCE.md](../rl-task-generation/PROVENANCE.md); no dataset is vendored.
- FineWeb/Dolma dataset cards were used for license and revision metadata, not as substitutes for the papers' experimental results.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
