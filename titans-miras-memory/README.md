# Titans and MIRAS: test-time memorization and online optimization

This is an original research note about **Titans: Learning to Memorize at Test Time** and **It’s All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization** (MIRAS). It also references the critical related paper **Titans Revisited: A Lightweight Reimplementation and Critical Analysis of a Test-Time Memory Model**.

## Primary sources and exact pins

- **Titans:** [arXiv:2501.00663v1](https://arxiv.org/abs/2501.00663v1), submitted 31 December 2024, by Ali Behrouz, Peilin Zhong, and Vahab Mirrokni. **CC BY 4.0**. NeurIPS 2025 Main Conference, *Advances in Neural Information Processing Systems 38*; proceedings hash `a4ca07aa108036f80cbb5b82285fd4b1`; DOI `10.52202/085713-3786`.
- **MIRAS:** [arXiv:2504.13173v1](https://arxiv.org/abs/2504.13173v1), submitted 17 April 2025, by Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, and Vahab Mirrokni. **CC BY 4.0**. ICLR 2026; proceedings hash `d55f39791f04745b2e0c8abebf3dd5d7`, pages 131306–131333.
- **Critical related paper:** [Titans Revisited](https://arxiv.org/abs/2510.09551v1), by Gavriel Di Nepi, Federico Siciliano, and Fabrizio Silvestri, **CC BY 4.0**, a preprint discussing missing official code and ambiguous design choices, chunking effects, and use of CC-News, ETTh1, and MovieLens 1M.

## Method and reported findings

Titans introduces a neural long-term memory module that learns to memorize historical context and helps attention attend to the current context while utilizing long-past information. It reports fast parallelizable training with fast inference, and frames attention as short-term memory and neural memory as long-term, more persistent memory. Three architecture variants address how memory is incorporated. Experiments on language modeling, common-sense reasoning, genomics, and time series report better effectiveness than Transformers and recent modern linear recurrent models, including scaling to context windows larger than 2M with higher needle-in-haystack accuracy.

MIRAS reconceptualizes sequence architectures as associative memory modules that learn a mapping of keys and values using an internal objective called **attentional bias**. It reports that most existing sequence models use dot-product similarity or L2 regression objectives, then presents alternative bias configurations and effective approximations to stabilize training. Forgetting mechanisms are reinterpreted as retention regularization with novel forget gates. The framework has four design choices: associative memory architecture, attentional bias objective, retention gate, and memory learning algorithm. It introduces **Moneta, Yaad, and Memora**, which go beyond existing linear RNNs while maintaining fast parallelizable training. Experiments report that certain Miras instances achieve exceptional performance on language modeling, common-sense reasoning, and recall-intensive tasks, even outperforming Transformers and other modern linear recurrent models. MIRAS reports FineWeb-Edu/C4 experiments at 4K context and model sizes from 120M to 1.3B.

## Verification and reproduction limits

- No official code link appears in the pinned Titans or MIRAS HTML, and targeted searches did not identify an official Titans repository. This is not proof that no implementation exists.
- Titans Revisited explicitly discusses missing official code and ambiguous design choices, chunking effects, and use of CC-News, ETTh1, and MovieLens 1M; its pinned HTML also did not expose a code repository link.
- A third-party repository, `aryateja2106/neural-memory-reproduction`, claims Titans/MIRAS reproduction and tests, but it is **not an official implementation**, and GitHub reports license `Other`/`NOASSERTION`. It must not be relied upon for rights or reproducibility.
- No upstream training or tests were run for this note. Dataset licenses were not audited.
- NeurIPS HTML and Crossref report inconsistent page ranges and publication dates, so this note cites the arXiv versions and proceedings hashes rather than page numbers.
- The arXiv CC BY license does not automatically extend to every proceedings artifact; the ICLR location separately reports no license.
- The existing `pretrain-index` entries `titans-and-miras-neural-memory.md` and `test-time-training-ttt.md` are **excluded** and must not be resurrected or mirrored. This note is a clean, original replacement, not an edit to those excluded entries.

## License and attribution

The papers are **CC BY 4.0**. This note is newly written archive metadata under **MITNC-1.0**. It does not vendor or relicense paper text, figures, code, datasets, checkpoints, or third-party reproductions. Preserve the authors, arXiv identifiers, proceedings hashes, license notices, and verification limits.
