# Provenance — Titans and MIRAS neural memory

## Source and exact pins

- **Titans:** [arXiv:2501.00663v1](https://arxiv.org/abs/2501.00663v1), submitted **31 December 2024**, by Ali Behrouz, Peilin Zhong, and Vahab Mirrokni. **CC BY 4.0**. NeurIPS 2025 Main Conference, *Advances in Neural Information Processing Systems 38*; proceedings hash `a4ca07aa108036f80cbb5b82285fd4b1`; DOI `10.52202/085713-3786`.
- **MIRAS:** [arXiv:2504.13173v1](https://arxiv.org/abs/2504.13173v1), submitted **17 April 2025**, by Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, and Vahab Mirrokni. **CC BY 4.0**. ICLR 2026; proceedings hash `d55f39791f04745b2e0c8abebf3dd5d7`, pages 131306–131333.
- **Critical related paper:** [Titans Revisited](https://arxiv.org/abs/2510.09551v1), by Gavriel Di Nepi, Federico Siciliano, and Fabrizio Silvestri, **CC BY 4.0**, preprint.

## Verification performed

- Inspected the arXiv abstract and HTML full text for Titans, MIRAS, and Titans Revisited, including titles, authors, abstracts, venues, method descriptions, experimental scope, and code links.
- Confirmed that Titans reports a neural long-term memory module with fast parallelizable training and fast inference, and that MIRAS reports associative-memory design choices, attentional-bias objectives, retention gates, and memory learning algorithms, including Moneta, Yaad, and Memora.
- Confirmed that no official code link appears in the pinned Titans or MIRAS HTML and that targeted searches did not identify an official Titans repository. This is not proof that no implementation exists.
- Confirmed that Titans Revisited discusses missing official code and ambiguous design choices, chunking effects, and use of CC-News, ETTh1, and MovieLens 1M; its pinned HTML also did not expose a code repository link.
- Confirmed that the third-party `aryateja2106/neural-memory-reproduction` repository claims Titans/MIRAS reproduction and tests but is not an official implementation and reports license `Other`/`NOASSERTION`.
- Did not execute upstream training, tests, or independent reproduction.

## Reproducibility and verification limits

- No official code link appears in the pinned Titans or MIRAS HTML, and targeted searches did not identify an official Titans repository. This is not proof that no implementation exists.
- Titans Revisited explicitly discusses missing official code and ambiguous design choices, chunking effects, and use of CC-News, ETTh1, and MovieLens 1M; its pinned HTML also did not expose a code repository link.
- The third-party `aryateja2106/neural-memory-reproduction` repository is not an official implementation and reports license `Other`/`NOASSERTION`; it must not be relied upon for rights or reproducibility.
- No upstream training or tests were run for this note. Dataset licenses were not audited.
- NeurIPS HTML and Crossref report inconsistent page ranges and publication dates, so this note cites arXiv versions and proceedings hashes rather than page numbers.
- The arXiv CC BY license does not automatically extend to every proceedings artifact; the ICLR location separately reports no license.
- The existing `pretrain-index` entries `titans-and-miras-neural-memory.md` and `test-time-training-ttt.md` are **excluded** and must not be resurrected or mirrored. This note is a clean, original replacement, not an edit to those excluded entries.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested deeper research on n-gram and memory embeddings and PRs. This original research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written explanatory prose and provenance metadata only. It does not vendor or relicense paper text, figures, code, datasets, checkpoints, or third-party reproductions.
- **Upstream rights:** the papers remain under **CC BY 4.0**. Preserve the authors, arXiv identifiers, proceedings hashes, license notices, and verification limits. Do not extend the arXiv license automatically to every proceedings artifact.
- **Attribution:** cite Ali Behrouz, Peilin Zhong, and Vahab Mirrokni for Titans; Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, and Vahab Mirrokni for MIRAS; and Gavriel Di Nepi, Federico Siciliano, and Fabrizio Silvestri for Titans Revisited, with the exact identifiers above.
- **Verification boundary:** this is a source-verified research note, not an independent implementation or benchmark reproduction. Reported results remain author-reported rather than independently reproduced measurements.
