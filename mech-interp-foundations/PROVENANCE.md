# Provenance — Foundations of Mechanistic Interpretability

Original research contribution prepared 2026-12-21. The supplied archive
context was identified as `origin/main` commit `124b653` and inspected
read-only; no archive checkout, git state, pull request, or directory outside
this topic folder was modified. No upstream source code, datasets, weights,
checkpoints, figures, or model artifacts are vendored. The only executable
example is original code written for this contribution.

## 1. Verification convention

The final source register uses **[F] full text retrieved**: the arXiv HTML or
PDF, or the Transformer Circuits HTML article, was fetched and the relevant
abstract, equations, results, limitations, and license metadata were inspected.
This is not a claim that every page was read line by line or that any empirical
result was independently reproduced.

All ten sources in the final register have [F] status. Discovery-only search
results were not used as evidence for a claim. Numerical results from the
papers are not independently verified here; the README intentionally avoids
reporting model-performance numbers. The synthetic example's numbers are
explicitly identified as toy arithmetic, not empirical findings.

## 2. Source, version, and license register

Version dates below are the exact arXiv submission/revision dates or the HTML
publication dates shown by the source. License entries record the license link
or notice visible on the fetched source, not a legal determination about any
other material associated with a paper.

| ID | Source and exact pin | Verification | Upstream license metadata observed |
|---|---|---|---|
| S1 | Alain & Bengio, *Understanding intermediate layers using linear classifier probes*, [arXiv:1610.01644v4](https://arxiv.org/abs/1610.01644v4), v1 2016-10-05, v4 2018-11-22; [HTML v4](https://arxiv.org/html/1610.01644v4) | [F] HTML and abstract metadata; probe equation and scope checked | [arXiv perpetual non-exclusive license](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| S2 | Hewitt & Liang, *Designing and Interpreting Probes with Control Tasks*, [arXiv:1909.03368v1](https://arxiv.org/abs/1909.03368v1), 2019-09-08; [HTML v1](https://arxiv.org/html/1909.03368v1) | [F] HTML and abstract metadata; control-task and selectivity definitions checked | [arXiv perpetual non-exclusive license](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| S3 | Elhage et al., *A Mathematical Framework for Transformer Circuits*, [dated HTML, published 2021-12-22](https://transformer-circuits.pub/2021/framework/index.html) | [F] HTML; residual-stream and attention equations checked. No arXiv version was identified in the searches recorded below | No explicit reuse license was identified on the fetched HTML page; linked only |
| S4 | Elhage et al., *Toy Models of Superposition*, [arXiv:2209.10652v1](https://arxiv.org/abs/2209.10652v1), 2022-09-21; [PDF v1](https://arxiv.org/pdf/2209.10652v1); [dated HTML, 2022-09-14](https://transformer-circuits.pub/2022/toy_model/index.html) | [F] PDF text and HTML; linear-representation and superposition equations checked | [arXiv perpetual non-exclusive license](http://arxiv.org/licenses/nonexclusive-distrib/1.0/); the separate HTML page has no identified explicit reuse license |
| S5 | Olsson et al., *In-context Learning and Induction Heads*, [arXiv:2209.11895v1](https://arxiv.org/abs/2209.11895v1), 2022-09-24; [PDF v1](https://arxiv.org/pdf/2209.11895v1); [dated HTML, published 2022-03-08](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) | [F] PDF text, HTML, and abstract metadata; causal/correlational scope checked | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) on the arXiv record; the separate HTML page has no identified explicit reuse license |
| S6 | Marks & Tegmark, *The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets*, [arXiv:2310.06824v3](https://arxiv.org/abs/2310.06824v3), v1 2023-10-10, v3 2024-08-19; [HTML v3](https://arxiv.org/html/2310.06824v3) | [F] HTML and abstract metadata; linear structure, difference-in-means, transfer, interventions, and limitations checked | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| S7 | Nanda et al., *Progress measures for grokking via mechanistic interpretability*, [arXiv:2301.05217v3](https://arxiv.org/abs/2301.05217v3), v1 2023-01-12, v3 2023-10-19; [HTML v3](https://arxiv.org/html/2301.05217v3) | [F] HTML and abstract metadata; algorithm recovery and ablation checks checked | [arXiv perpetual non-exclusive license](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| S8 | Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models*, [arXiv:2309.08600v3](https://arxiv.org/abs/2309.08600v3), v1 2023-09-15, v3 2023-10-04; [HTML v3](https://arxiv.org/html/2309.08600v3) | [F] HTML and abstract metadata; SAE equations and limitations checked | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| S9 | Bricken et al., *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*, [dated HTML, published 2023-10-04](https://transformer-circuits.pub/2023/monosemantic-features/index.html) | [F] HTML; feature proxies, downstream effects, data/model ambiguity, and feature splitting checked. No arXiv version was identified in the searches recorded below | No explicit reuse license was identified on the fetched HTML page; linked only |
| S10 | Li et al., *Inference-Time Intervention: Eliciting Truthful Answers from a Language Model*, [arXiv:2306.03341v6](https://arxiv.org/abs/2306.03341v6), v1 2023-06-06, v6 2024-06-26; [HTML v6](https://arxiv.org/html/2306.03341v6) | [F] HTML and abstract metadata; probe/intervention distinction and limitations checked | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |

The table above is a register, not a license grant. An arXiv nonexclusive
license is not treated as an open reuse license, and CC BY applies only to the
material covered by that notice. No third-party code, data, weights, figures,
or other artifacts are included in this contribution.

## 3. Search and retrieval log

All web research was performed on 2026-12-21 UTC. Searches were discovery
steps; final claims were checked against the pinned sources in §2.

- Direct arXiv abstract metadata was fetched for `1610.01644`, `1909.03368`,
  `2209.10652`, `2209.11895`, `2310.06824`, `2301.05217`, `2309.08600`, and
  `2306.03341`. The fetched pages supplied titles, authors, submission history,
  version links, abstracts, and license links.
- arXiv title searches were run for:
  - `Understanding Intermediate Layers using Linear Classifiers` — resolved
    to `1610.01644` (the actual title ends in “linear classifier probes”).
  - `Designing and Interpreting Probes with Control Tasks` — resolved to
    `1909.03368`.
  - `Sparse Autoencoders Find Highly Interpretable Features in Language Models`
    — resolved to `2309.08600`.
  - `Inference-Time Intervention Eliciting Truthful Answers from a Language
    Model` — resolved to `2306.03341`.
  - `In-context Learning and Induction Heads` — returned related arXiv results,
    but the target was not established by that result set alone; OpenAlex and
    direct arXiv metadata were used to pin `2209.11895`.
  - `A Mathematical Framework for Transformer Circuits`, `Why Models Develop
    Linear Representations`, `A Structural Probe for Finding Syntax in Word
    Representations`, `Towards Monosemanticity Decomposing Language Models With
    Dictionary Learning`, `Interpreting GPT-2 Basic In-Context Learning
    Circuits and Induction Heads`, and `On the dominance of linear
    representations in high-dimensional neural networks` — no usable arXiv
    title result was obtained in these searches; the first and fourth were
    instead cited as dated HTML where available.
- An arXiv all-fields search for `Toy Models of Superposition` resolved to
  `2209.10652`. An OpenAlex discovery search for `In-context Learning and
  Induction Heads` pointed to `2209.11895`; an OpenAlex search for `Why Models
  Develop Linear Representations` returned the *Geometry of Truth* record and
  arXiv identifier `2310.06824`. Those records were then checked directly on
  arXiv before use.
- OpenAlex discovery queries also covered `A Structural Probe for Finding
  Syntax in Word Representations`, `A Mathematical Framework for Transformer
  Circuits`, `Scaling Monosemanticity`, `On the dominance of linear
  representations in high-dimensional neural networks`, `Superposition Memory
  and Replication in Neural Networks`, and `Towards Monosemanticity
  Decomposing Language Models With Dictionary Learning`. These were discovery
  attempts only and were not used as final evidence.
- The Transformer Circuits index was fetched and filtered for the exact titles
  *A Mathematical Framework for Transformer Circuits*, *Toy Models of
  Superposition*, *In-context Learning and Induction Heads*, and *Towards
  Monosemanticity: Decomposing Language Models With Dictionary Learning*. The
  index supplied the dated HTML URLs and publication dates used for S3–S5 and
  S9.
- Full-text retrieval used arXiv HTML for S1, S2, S6, S7, S8, and S10; arXiv PDF
  text for S4 and S5; and the original Transformer Circuits HTML for S3, S4,
  S5, and S9. The PDF text extraction was a research-only verification step;
  the included example has no PDF or third-party dependency.
- Additional discovery attempts through DuckDuckGo, Google, Bing, Semantic
  Scholar, and OpenReview were blocked, rate-limited, or required a challenge.
  Their results were not used as evidence. Some arXiv search/API requests also
  returned HTTP 429; no claim depends on a rate-limited response.
- This was a targeted, non-exhaustive search, not a systematic review. Guessed
  identifiers that did not match the requested title metadata were rejected;
  only identifiers in §2 are cited.

## 4. Dated HTML content pins

The Transformer Circuits pages are living HTML pages, not arXiv-versioned
papers. The following SHA-256 values identify the exact response bodies fetched
for this verification pass. They are reproducibility pins, **not official
semantic-version identifiers**, and later page updates can change them.

| HTML source | Response bytes | SHA-256 |
|---|---:|---|
| S3 framework | 6,426,186 | `5b072df765d9dc659068841083d1b1e6012f04ad37f9ea62c11908b30eb61350` |
| S4 toy models | 8,254,697 | `beebc71a46a601f5362760f648821e18c9b374bf0a1af5c8b3b0fabddc25e37f` |
| S5 induction heads | 4,618,957 | `bac2d0e67ccffe14acc7b697d58f397dfa83327860528bfb06b8e47227d35820` |
| S9 monosemanticity | 20,605,691 | `d3011059d4b3d55dd7347cb5c295e8d28cc8478c6caeabcceea177ddc6ce68fa` |

The S3 and S9 pages therefore have dated-HTML pins rather than claimed arXiv
versions. The S4 and S5 arXiv v1 links are the primary versioned citations;
their HTML alternatives are dated publication copies. Later follow-up notes,
comments, or corrections on living pages are not treated as part of the
original paper's claims.

## 5. Verification limits and claim controls

- **Scope:** the source list is a focused foundation map, not a comprehensive
  review of all mechanistic-interpretability literature. Later causal and SAE
  methods are deliberately outside this note's method coverage.
- **HTML fidelity:** arXiv HTML is experimental rendering, and live
  Transformer Circuits pages can change. Content hashes in §4 record what was
  fetched; they do not make a living page immutable.
- **Equations:** the README re-expresses equations in original notation. The
  residual update is explicitly schematic and suppresses normalization and
  biases. The toy-model equations are for Elhage et al.'s stated toy setup.
  The SAE equations are specifically for Cunningham et al.'s tied-weight
  setup, not every SAE variant.
- **Numerical claims:** no paper performance number is asserted in the README.
  Source dates and version numbers are metadata. The example's accuracy,
  dimensions, and residual values are synthetic and are checked by assertions.
- **Independent reproduction:** no model, dataset, checkpoint, or upstream
  implementation was downloaded or run. Papers' empirical results were not
  independently reproduced.
- **Archive license:** the supplied archive license text identifies **MIT +
  NO CLAUDE License (MITNC-1.0)**, SPDX `LicenseRef-MITNC-1.0`. The supplied
  contribution-rights template was also inspected; its authorization sentence
  is adapted accurately in §8 for this new original contribution.
- **License limits:** license links were read from source metadata. No legal
  review was performed, and no third-party material is relicensed by the
  archive's MITNC-1.0 license. ArXiv open access is not treated as a reuse
  license.
- **Search limits:** rate limits and challenge responses prevented some
  discovery searches. No claim is based on an inaccessible or unverified
  search result.

## 6. Original example and test results

[`examples/representation_limits.py`](examples/representation_limits.py) is
original, deterministic, standard-library-only code. It generates no data
files, downloads nothing, and performs no file I/O. It illustrates two logical
cautions with synthetic arithmetic:

1. a difference-in-means probe can decode a coordinate that the toy downstream
   readout ignores; and
2. an overcomplete dictionary can produce the same activation from coefficient
   vectors with different sparsity.

Run from this topic directory with Python 3.13.17:

```sh
python -B examples/representation_limits.py
```

Result: **exit 0; all assertions passed**. Exact output:

```text
Synthetic probe/decodability example (not a model experiment):
difference-in-means probe accuracy before ablation: 1.0
downstream outputs changed after removing the probed coordinate: 0 of 4

Synthetic superposition/non-identifiability example:
overcomplete dictionary: 3 directions in 2 dimensions
same activation from two coefficient vectors: (1.0, 1.0) (1.0, 1.0)
reconstruction residual: (0.0, 0.0)

All assertions passed.
```

The assertions check the synthetic probe accuracy, unchanged downstream
outputs, identical overcomplete reconstructions, zero residual, and the
different nonzero counts of the two coefficient vectors. These are tests of
the illustration, not tests of a neural network or of a paper's empirical
claims.

## 7. Documentation validation

- A standard-library static validation pass checked both Markdown files for
  local path/link patterns, prohibited labels, malformed source text, missing
  relative links, and missing citation definitions. It also verified exactly
  the S1–S10 source rows in each file, parsed the example with `ast`, and
  executed the example. Result: **pass**.
- A HEAD reachability check fetched 22 unique external URLs from the two
  Markdown files on 2026-12-21 UTC. All 22 returned HTTP 200 after redirects.
  This checks reachability only; it does not independently verify paper
  content or licenses.
- No third-party validation packages were used for the example or these
  static checks.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research
  contribution is authorized by the maintainer for contribution under the
  archive's MITNC-1.0 license; it is not an existing submission.
- **Scope:** this archive contributes original prose and an original
  standard-library illustration with attribution. No upstream source code,
  datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other
  third-party materials remain under their original licenses and are not
  relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license
  notices in this file and in the linked upstream materials.
