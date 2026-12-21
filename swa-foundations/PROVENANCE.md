# Provenance — swa-foundations

Original research synthesis and original toy code prepared on **2026-12-21**. The supplied archive checkout was inspected read-only at commit `124b653a2f84495d8a0f58dc4a9707856666239f` (`origin/main`); no files in that checkout were changed. The archive license text identifies **MIT + NO CLAUDE License (MITNC-1.0)**, SPDX `LicenseRef-MITNC-1.0`. The supplied contribution-rights template was read, and its authorization sentence was adapted for this new contribution as stated at the end.

This contribution contains original explanatory prose and an original standard-library sliding-window mask/count example with tests. It does not vendor upstream source code, datasets, weights, checkpoints, figures, result files, or model artifacts. Links below are for attribution and further reading; they do not imply that third-party material is relicensed by the archive.

## Primary paper pins and license verification

The versioned abstract pages were fetched on 2026-12-21. Unversioned abstract pages were also checked and identified the same current versions at that time. For each pinned abstract page, the license target was inspected in the page's `abs-license` element, not inferred from a repository badge or general arXiv policy. These are **paper-page notices**, separate from code and model-asset terms.

| ID | Paper and exact pinned version | Displayed paper-page license target |
|---|---|---|
| F1 | Albert Q. Jiang et al., *Mistral 7B*, **arXiv:2310.06825v1**, submitted 2023-10-10 | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| F2 | Iz Beltagy, Matthew E. Peters, and Arman Cohan, *Longformer: The Long-Document Transformer*, **arXiv:2004.05150v2**, revised 2020-12-02 | [arXiv non-exclusive distribution 1.0](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| F3 | Manzil Zaheer et al., *Big Bird: Transformers for Longer Sequences*, **arXiv:2007.14062v2**, revised 2021-01-08 | [arXiv non-exclusive distribution 1.0](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| F4 | Zihang Dai et al., *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context*, **arXiv:1901.02860v3**, revised 2019-06-02 | [CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/) |

The corresponding versioned HTML links used for technical inspection are:

- F1: [2310.06825v1 HTML](https://arxiv.org/html/2310.06825v1)
- F2: [2004.05150v2 HTML](https://arxiv.org/html/2004.05150v2)
- F3: [2007.14062v2 HTML](https://arxiv.org/html/2007.14062v2)
- F4: [1901.02860v3 HTML](https://arxiv.org/html/1901.02860v3)

### Rights caveat — Transformer-XL / F4

The maintainer elected on 2026-12-21 to retain the original paraphrased Transformer-XL discussion with an explicit caveat. F4 displays **CC BY-NC-SA 4.0**. This is not a legal determination that the adaptation is cleared: noncommercial and share-alike terms may restrict downstream use or adaptation, and the archive's MITNC-1.0 license does not relicense the paper. Any further reuse of the adapted methodological content requires separate rights review. No verbatim paper text, figures, code, checkpoints, datasets, or model artifacts are vendored.

## Submission-history verification

Dates below are UTC dates from the abstract-page submission histories. The pinned version is bold; earlier versions are listed to make the version check auditable rather than to imply that every version was read.

| ID | Version history checked |
|---|---|
| F1 | **v1 2023-10-10** |
| F2 | v1 2020-04-10; **v2 2020-12-02** |
| F3 | v1 2020-07-28; **v2 2021-01-08** |
| F4 | v1 2019-01-09; v2 2019-01-18; **v3 2019-06-02** |

Transformer-XL was initially opened at v2 during research; the unversioned abstract page identified **v3** as current, and v3 HTML was then fetched and used. No claim relies on the earlier v2 text.

## Technical source verification

The versioned HTML was converted to text with standard-library parsing for targeted searches. MathML `alttext` values were retained where present. The following records distinguish targeted inspection from a claim that every section, equation, table, figure, or proof was manually verified.

| ID | Material checked | Verification limit |
|---|---|---|
| F1 | Section 2 architectural details, causal local-window description, stacked-layer propagation, prefill/chunking discussion, and table 1 | HTML-only targeted check; no model execution or layer-by-layer backend audit |
| F2 | Sections 3.1–3.2 and 6.5: local/dilated windows, global tokens, complexity, implementations, and ablations | HTML-only targeted check; no upstream Longformer implementation was run |
| F3 | Section 2 and appendix D: local/random/global components, blockification, expressivity discussion, and hardware counterevidence | HTML-only targeted check; theorem proofs and experiments were not independently reproduced |
| F4 | Sections 3.2–3.3 and 4.2: segment recurrence, relative positions, memory reuse, and context fragmentation | HTML-only targeted check; no recurrence implementation or benchmark was run |

## Asset metadata and license scope

The Mistral model repository was inspected without downloading weights or tokenizer assets. The exact metadata revision is commit `27d67f1b5f57dc0953326b2601d68371d40ea8da`, obtained from the repository's `main` ref with `git ls-remote` on 2026-12-21.

| Material | Exact pinned link and observed result |
|---|---|
| Model card | [Pinned README.md](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/27d67f1b5f57dc0953326b2601d68371d40ea8da/README.md) |
| Model configuration | [Pinned config.json](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/27d67f1b5f57dc0953326b2601d68371d40ea8da/config.json) |
| Root license request | `LICENSE` at the same revision returned HTTP 404 with body `Entry not found`; no separate root license text was available to inspect |
| Asset license metadata | The model card's YAML front matter declares `license: apache-2.0`; it also contains an `extra_gated_description` field |
| Architecture metadata | The config declares `sliding_window: 4096` and `num_hidden_layers: 32` |

The F1 paper also says that its models are released under Apache 2.0, but that statement is not used as a substitute for inspecting asset metadata. The paper-page CC BY 4.0 notice, model-card Apache-2.0 declaration, and any upstream source-code terms are separate rights records. The absent root `LICENSE` file is recorded rather than inferred to have the same terms as the metadata. No conclusion is made about gated-access approval, weight terms at another revision, or legal compliance for a particular use.

A metadata discrepancy was observed and is not silently reconciled: F1 table 1 reports `context_len: 8192`, while the pinned config reports `max_position_embeddings: 32768`. The README therefore does not treat either value as a universal context guarantee or as a complete layer-mask specification. Weights and the reference implementation were not inspected to resolve the difference.

## Search and selection record

Searches were performed on 2026-12-21 using direct arXiv abstract/HTML requests and targeted text searches. This was a selected source map, not a systematic priority review.

- Unversioned abstract pages for F1–F4 were checked for current versions, followed by exact versioned HTML requests.
- F1 searches included `sliding window`, `arbitrary length`, `full attention`, and architecture-table terms.
- F2 searches included `sliding window`, `linear`, `global attention`, and `causal`.
- F3 searches included `block-sparse`, `random attention`, `global attention`, `linear`, and `causal`.
- F4 searches included `segment-level recurrence`, `fixed-length`, `positional encoding`, and `memory`.
- The model repository's `main` ref was resolved with `git ls-remote`; only model-card `README.md` and `config.json` metadata were used. A root `LICENSE` request was also made and its 404 response recorded.
- The shared GitHub API rate-limit issue and the repository verification method are recorded in the systems provenance (swa-systems/PROVENANCE.md). No foundation repository code was cloned or executed.

No upstream repository was cloned, no upstream implementation was executed, and no code, dataset, checkpoint, weight, figure, result artifact, or substantial paper text was copied into this contribution. Temporary research downloads were removed before final validation.

## Original example and test record

[swa.py](swa.py) and [test_swa.py](test_swa.py) were written for this contribution. They use only the Python standard library (`argparse` and `unittest`, plus standard typing/future features). The implementation is an original mask and analytical-count example, not a transcription of an upstream repository.

Environment: **Python 3.13.17**. No packages were installed and no downloads were needed for the tests.

From this topic directory, the following commands were run:

```sh
python -B -m unittest discover -s . -p "test_*.py" -v
python -B swa.py --length 1024 --window 64 --layers 4 --bytes 4
```

Observed unittest summary:

```text
Ran 10 tests
OK
```

Observed example output:

```text
length=1024, self-inclusive window=64
global causal pairs: 524800
causal SWA pairs: 63520
global score bytes if materialized: 2099200
SWA score bytes if materialized: 254080
maximum lookback after 4 pure local layers: 252
Analytical reference counts only; no kernel benchmark was run.
```

The tests verify tiny causal windows, Boolean-mask/key-set agreement, bottom-right alignment, explicit empty rows, noncausal bands, sequence-covering windows, brute-force pair counts, materialized-byte arithmetic, pure-stack receptive fields, and validation errors. These are correctness checks for the original toy code only. They do not test a complete language model, an upstream attention implementation, numerical kernels, or serving performance.

## Verification limits and non-claims

- This is a selected four-paper foundation map plus one asset-metadata check, not a systematic literature review. Together with the eight systems sources, the contribution uses 12 core primary sources.
- arXiv HTML is experimental. Targeted text and MathML annotations were checked; no claim is made that every equation, table, figure, or proof in every paper was manually verified or compared with a PDF.
- No upstream code execution, model training, checkpoint evaluation, serving benchmark, or independent empirical replication was performed.
- Numerical quality, retrieval, length-extrapolation, and throughput claims in papers remain authors' reports tied to their configurations. The README's combinatorial formulas and toy outputs are original analytical derivations, not measured speedups.
- License targets were verified as displayed metadata, not as a legal opinion about every use. CC BY, CC BY-NC-SA, and arXiv non-exclusive notices are recorded separately; arXiv open access is not treated as a general reuse license. Third-party rights remain with upstream authors.
- For F2 and F3, whose abstract pages display non-exclusive distribution notices, this contribution uses original synthesis and standard mathematical notation rather than redistributing full paper text or figures.
- The model-card declaration is not treated as a separately inspected root license file. The root `LICENSE` 404 and the paper/config context discrepancy are explicit unresolved evidence limits.
- The archive base and rights template were used only as supplied context. No archive checkout, Git ref, or pull request was modified; all contribution files are under the two authorized SWA topic folders.

## Final documentation validation

All remaining Markdown links were checked after the sibling-link cleanup; local targets exist, and no trailing whitespace, local absolute paths, local file URLs, editorial placeholders, or repository links lacking full commit pins were found. The earlier external-link check covered 43 unique arXiv, GitHub, and Hugging Face source links returning HTTP 200 on 2026-12-21. These checks validate presentation and link availability, not the legal or empirical claims.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this contribution contains original explanatory prose and an original standard-library sliding-window mask/count example with tests. No upstream source code, datasets, weights, checkpoints, figures, result files, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
