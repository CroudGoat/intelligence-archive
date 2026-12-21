# Provenance — RWKV

Original research synthesis prepared **2026-12-21 UTC**. This register records exact paper versions, implementation and asset revisions, license checks, discovery searches, verification limits, and tests of the original example. It does not report a new training run or an independent benchmark.

## Archive context and scope

- Read-only inspection of the archive checkout returned HEAD `124b653a2f84495d8a0f58dc4a9707856666239f`; the supplied repository context identifies this as `origin/main`. The checkout was clean at inspection and was not modified. No archive git refs, commits, pushes, or pull requests were changed.
- Output was confined to the RWKV topic directory. The existing linear-attention evaluation README, provenance, and accounting example were inspected read-only for overlap and were not modified.
- This contribution contains original prose and an original standard-library recurrence/accounting example with tests. No upstream source code, substantial upstream text, figures, datasets, weights, checkpoints, or model artifacts are vendored.
- Paper licenses, code licenses, model-card declarations, dataset terms, and the archive license are separate. ArXiv open access is not treated as a reuse license, and a repository or model-card license does not relicense associated datasets or third-party dependencies.

## Primary-source register

Dates below are UTC dates from the exact versioned arXiv records. License labels are the license URIs displayed on those exact abstract pages; they are not legal conclusions about linked code, models, datasets, or other assets. HTML links were fetched successfully for S1-S9. S10's versioned HTML URL returned 404, so its versioned arXiv source was inspected instead.

| ID | Exact version and displayed paper license | Versioned records | Inspection focus |
|---|---|---|---|
| S1 | arXiv:2305.13048 **v2**, 2023-12-11; v1 2023-05-22. **CC BY 4.0**, [displayed URI](http://creativecommons.org/licenses/by/4.0/) | [Abstract](https://arxiv.org/abs/2305.13048v2) · [HTML](https://arxiv.org/html/2305.13048v2) | Sections 3.1-3.3, 4, 5, 9 and Appendix D: token shift, WKV, training/inference split, scale, limitations, recurrence, and numerical scaling. |
| S2 | arXiv:2404.05892 **v4**, 2024-09-26; v1 2024-04-08. **CC BY 4.0**, [displayed URI](http://creativecommons.org/licenses/by/4.0/) | [Abstract](https://arxiv.org/abs/2404.05892v4) · [HTML](https://arxiv.org/html/2404.05892v4) | Sections 4.1-4.2, 8-9 and Appendices B/E: Eagle/Finch equations, dynamic decay, evaluations, kernels, and state accounting. |
| S3 | arXiv:2503.14456 **v2**, 2025-03-30; v1 2025-03-18. **CC BY 4.0**, [displayed URI](http://creativecommons.org/licenses/by/4.0/) | [Abstract](https://arxiv.org/abs/2503.14456v2) · [HTML](https://arxiv.org/html/2503.14456v2) | Sections 3-4, 7.3, 7.5-8, 10.1 and Appendices C/D/E/G: delta transition, output, expressivity assumptions, long context, kernels, precision, and pseudocode. |
| S4 | arXiv:2407.12077 **v1**, 2024-07-16. **CC BY 4.0**, [displayed URI](http://creativecommons.org/licenses/by/4.0/) | [Abstract](https://arxiv.org/abs/2407.12077v1) · [HTML](https://arxiv.org/html/2407.12077v1) | Sections 3 and 4.4 plus abstract: hybrid cache construction, prefill/decode complexity, long-context behavior, and fine-tuning caveats. |
| S5 | arXiv:2504.21463 **v2**, 2025-05-09; v1 2025-04-30. **arXiv non-exclusive distribution**, [displayed URI](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) | [Abstract](https://arxiv.org/abs/2504.21463v2) · [HTML](https://arxiv.org/html/2504.21463v2) | Sections 3.2.2, 4.2 and limitations: sparse-cache complexity assumptions, long-context evaluation, and slower sparse decoding. |
| S6 | arXiv:2407.05483 **v1**, 2024-07-07. **CC BY 4.0**, [displayed URI](http://creativecommons.org/licenses/by/4.0/) | [Abstract](https://arxiv.org/abs/2407.05483v1) · [HTML](https://arxiv.org/html/2407.05483v1) | Sections 3.2 and 5 plus abstract: set order, JRT-Prompt, and the separate JRT-RNN architecture. |
| S7 | arXiv:2405.06640 **v1**, 2024-05-10. **CC BY 4.0**, [displayed URI](http://creativecommons.org/licenses/by/4.0/) | [Abstract](https://arxiv.org/abs/2405.06640v1) · [HTML](https://arxiv.org/html/2405.06640v1) | Sections 2.3 and 6: SUPRA's Transformer-style linearization and persistent ICL/long-context limitations. |
| S8 | arXiv:2410.07145 **v4**, 2026-01-13; v1 2024-10-09. **CC BY-SA 4.0**, [displayed URI](http://creativecommons.org/licenses/by-sa/4.0/) | [Abstract](https://arxiv.org/abs/2410.07145v4) · [HTML](https://arxiv.org/html/2410.07145v4) | RWKV-specific passages, Sections 5.3 and 7: Mamba-2 focus, RWKV-5/6 passkey comparisons, state-size/forgetting argument, and RWKV-7 exclusion. |
| S9 | arXiv:2611.40596 **v1**, 2026-11-30. **CC BY 4.0**, [displayed URI](http://creativecommons.org/licenses/by/4.0/) | [Abstract](https://arxiv.org/abs/2611.40596v1) · [HTML](https://arxiv.org/html/2611.40596v1) | Sections 3.2-3.4, limitations, AI-use statement, and reproducibility statement: cue use, fine-tuning, synthetic proofs, and verification limits. |
| S10 | arXiv:2612.25687 **v1**, 2026-12-16. **arXiv non-exclusive distribution**, [displayed URI](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) | [Abstract](https://arxiv.org/abs/2612.25687v1) · [Source](https://arxiv.org/src/2612.25687v1) | Versioned `main.tex`: question ordering, model/task setup, results, and limitations. The HTML endpoint returned 404 and was not used as evidence. |

License destination pages were also fetched on 2026-12-21 with HTTP 200 responses: the CC BY 4.0 page identified **Attribution 4.0 International**, the CC BY-SA 4.0 page identified **Attribution-ShareAlike 4.0 International**, and the arXiv non-exclusive URI resolved to `license.html` titled **arXiv.org - Non-exclusive license to distribute**. These destination checks supplement the exact arXiv labels; no license text is vendored.

### Rights caveat — Stuffed Mamba / S8

The maintainer elected on 2026-12-21 to retain the original paraphrased state-size/forgetting discussion with an explicit caveat. S8 displays **CC BY-SA 4.0**. This is not a legal determination that the adaptation is cleared: downstream adaptation or sharing may carry share-alike obligations, and the archive's MITNC-1.0 license does not relicense the paper. Any further reuse of the adapted methodological content requires separate rights review. No verbatim paper text, figures, code, checkpoints, datasets, or model artifacts are vendored.

### Numerical-claim checks

- S1's **14B** model and **330B-token** one-epoch report was checked in the abstract and Section 4 model table. It remains an authors' report, not a replication.
- S2's model ranges, **1.12T-token** corpus, and kernel comparison were checked in the abstract and Section 9. The latter specifies batch size 8, model dimension 4096, and head size 64; it is not a serving result.
- S3's long-context values were checked in Section 7.5, its 16K kernel timings in Section 8, and precision sensitivity in Section 10.1. The theoretical expressivity claims were checked in Sections 3 and Appendices C/D, including their assumptions and deployed-model caveats.
- S4's cache/prefill statements were checked in the abstract and Section 3, including the full-model prefill-tail dependency. S5's complexity table was checked in Section 3.2.2 and its slower sparse decoding in the limitations section.
- S6's **11.0 ± 1.3-point** average was checked in the abstract and Section 3.2, together with the prompt-repetition and kernel qualifications.
- S9's **8% to 97%** cued-recall report was checked in Section 3.3 with its one-seed and 12,000-episode setup. S10's question-order result and exceptions were checked directly in `main.tex`, together with its one-task/two-model/recall-only/LoRA limitations.
- State formulas were cross-checked against S1 Appendix D and S2 Appendix E. The example's `3,244,032` matrix-plus-shift count also agrees with the corresponding `L = 24`, `D = 2048`, `N = 64` accounting in those papers; it is arithmetic, not a new empirical measurement.

## Implementation and asset register

Each Git commit below was obtained with `git ls-remote` against the named branch during this research. Files were fetched at the **full commit SHA**, usually from an in-memory codeload snapshot. Snapshot contents were inspected but not saved into the contribution. Hashes below identify the exact inspected license or metadata bytes; license texts are not reproduced here.

### Maintainer-linked code and packages

- **BlinkDL/RWKV-LM — [pinned tree](https://github.com/BlinkDL/RWKV-LM/tree/2eebb381a6160837ac45896c60d6963ef3cda929)**
  Commit `2eebb381a6160837ac45896c60d6963ef3cda929` (`main`). The 206-file snapshot contains RWKV-4 through experimental RWKV-8 material, CUDA sources, checkpoints, and dataset files. It is a multi-generation repository, not asserted to be the exact release for every paper.
  - [Root LICENSE](https://github.com/BlinkDL/RWKV-LM/blob/2eebb381a6160837ac45896c60d6963ef3cda929/LICENSE): **Apache License 2.0**, SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`.
  - Inspected recurrent/full-sequence files included `RWKV-v4/src/model_run.py`, `RWKV-v5/rwkv_v6_demo.py`, `RWKV-v7/rwkv_v7_demo_rnn.py`, and `RWKV-v7/rwkv_v7_numpy.py`. These established the conceptual state layouts and the distinction between persistent state and within-token activations.
  - Checkpoints and datasets visible in the snapshot were not downloaded for inclusion or executed.

- **BlinkDL/RWKV-CUDA — [pinned tree](https://github.com/BlinkDL/RWKV-CUDA/tree/9b17d5d80a0e9d2cbf090590725672464daa3aee)**
  Commit `9b17d5d80a0e9d2cbf090590725672464daa3aee` (`main`). The 56-file snapshot contains RWKV-4 through RWKV-7 kernel experiments and [README.md](https://github.com/BlinkDL/RWKV-CUDA/blob/9b17d5d80a0e9d2cbf090590725672464daa3aee/README.md), SHA-256 `42270430412e38f619ca80f2245c8b9a6e43771c3fd04fe53d2796e939f51cd6`.
  - **No `LICENSE` file was present in the enumerated snapshot.** No reuse grant was verified, and the repository was not labeled open source by inference from RWKV-LM.
  - No kernel was compiled or executed.

- **BlinkDL/ChatRWKV — [pinned tree](https://github.com/BlinkDL/ChatRWKV/tree/2e2bb1cd390cefbedae0a89f4a343f6f754d6621)**
  Commit `2e2bb1cd390cefbedae0a89f4a343f6f754d6621` (`main`). Both [root LICENSE](https://github.com/BlinkDL/ChatRWKV/blob/2e2bb1cd390cefbedae0a89f4a343f6f754d6621/LICENSE) and [rwkv_pip_package/LICENSE](https://github.com/BlinkDL/ChatRWKV/blob/2e2bb1cd390cefbedae0a89f4a343f6f754d6621/rwkv_pip_package/LICENSE) are **Apache License 2.0**, each SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`.
  - The pinned [pyproject.toml](https://github.com/BlinkDL/ChatRWKV/blob/2e2bb1cd390cefbedae0a89f4a343f6f754d6621/rwkv_pip_package/pyproject.toml), SHA-256 `61b4a72c84c48d14bf0cabd085c41c422f634a4c449955b771c8faa795dd6f85`, identifies package `rwkv` version **0.8.32** and ChatRWKV as its homepage.

- **PyPI `rwkv` 0.8.32 — [version page](https://pypi.org/project/rwkv/0.8.32/)**
  The inspected wheel was `rwkv-0.8.32-py3-none-any.whl`, SHA-256 `d3f0594810a4a7e91569f177003ec22294c3eabc91c5f8d0ff3511702d4b67c1`, matching PyPI's digest. Its internal `rwkv-0.8.32.dist-info/licenses/LICENSE` is **Apache License 2.0** text with CRLF bytes, SHA-256 `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6`; after CRLF-to-LF normalization its SHA-256 is `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`, matching the repository license bytes. The wheel was inspected in memory and not installed or executed.

- **BlinkDL/Albatross — [pinned tree](https://github.com/BlinkDL/Albatross/tree/545dd1870ea6cf424d7f7d4da16b7f87491405db)**
  Commit `545dd1870ea6cf424d7f7d4da16b7f87491405db` (`main`). The root [LICENSE](https://github.com/BlinkDL/Albatross/blob/545dd1870ea6cf424d7f7d4da16b7f87491405db/LICENSE), `faster2_251201/LICENSE`, and `faster_251101/LICENSE` were all inspected and are **Apache License 2.0**, each SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`.
  - The snapshot also contains evaluation datasets. Those assets were not vendored or executed, and this check is not a license review of every directory or dependency.

### Paper-linked and third-party implementations

- **recursal/GoldFinch-paper — [pinned tree](https://github.com/recursal/GoldFinch-paper/tree/4fbc70c674a95de2b9176b1a49540e2b6c967fa6)**
  Commit `4fbc70c674a95de2b9176b1a49540e2b6c967fa6` (`main`), linked by S4. This is a separate paper project rather than the RWKV-LM revision. Its [root LICENSE](https://github.com/recursal/GoldFinch-paper/blob/4fbc70c674a95de2b9176b1a49540e2b6c967fa6/LICENSE) is **Apache License 2.0**, SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`. No code or checkpoint was executed or vendored.

- **fla-org/flash-linear-attention — [pinned tree](https://github.com/fla-org/flash-linear-attention/tree/6481b9fa436b07911a227d12ba0b8f59cb6b0c96)**
  Commit `6481b9fa436b07911a227d12ba0b8f59cb6b0c96` (`main`). This is a third-party implementation collection, not an official RWKV reference release. Its [root LICENSE](https://github.com/fla-org/flash-linear-attention/blob/6481b9fa436b07911a227d12ba0b8f59cb6b0c96/LICENSE) is **MIT License**, SHA-256 `41a83c8187efc1e3ccc21909e806a9e52338e69448554d9754706c3d1cd610e7`.
  - The pinned [RWKV-7 layer](https://github.com/fla-org/flash-linear-attention/blob/6481b9fa436b07911a227d12ba0b8f59cb6b0c96/fla/layers/rwkv7.py), SHA-256 `da482d04c73487abf827f816baf4b6aa480cfb557fd3c4fc1c15cf37611c429c`, contains chunk and fused-recurrent paths and a runtime warning that the implementation may be buggy and should be cross-checked against the official repository.
  - The pinned [RWKV-7 operator tests](https://github.com/fla-org/flash-linear-attention/blob/6481b9fa436b07911a227d12ba0b8f59cb6b0c96/tests/ops/test_rwkv7.py) were inspected but **not executed**, because this research did not install dependencies or use a GPU.

### Hosted model asset

- **BlinkDL/rwkv7-g1 — [pinned repository](https://huggingface.co/BlinkDL/rwkv7-g1/tree/c7065857e53a6680ae48cfa0646a9143d02fa126)**
  Revision `c7065857e53a6680ae48cfa0646a9143d02fa126`, last modified 2026-12-19. The pinned [README.md](https://huggingface.co/BlinkDL/rwkv7-g1/raw/c7065857e53a6680ae48cfa0646a9143d02fa126/README.md), SHA-256 `e055bcad7f572a0cdc41782b77ef79bd19ce555cf3bab04a17d654b8bde60217`, has YAML `license: apache-2.0`.
  - The file list contains `.gitattributes`, `README.md`, and `.pth` checkpoints, but **no standalone `LICENSE` file**. The Hugging Face API's separate top-level `license` field was null even though `cardData.license` and the raw YAML contain `apache-2.0`. The declaration is therefore attributed to the raw model card, not presented as a separately inspected license file.
  - No checkpoint was downloaded. Model performance statements in the card were not used as evidence. The listed training datasets and linked third-party converters/serving projects have separate terms that were not reviewed.

The paper-linked `RWKV/RWKV-LM` namespace also resolved during discovery, but its `main` head was `846b08c1f192f93a72b1064c1637186f0e2c19af`, different from the BlinkDL pin above. No equivalence between those revisions or namespaces was inferred. This contribution uses the BlinkDL links reinforced by the inspected current README and model cards.

## Searches and verification performed

Research and verification were performed on 2026-12-21 UTC with read-only network requests and local inspection:

- **arXiv discovery:** web searches for `RWKV`, `"RWKV-7"`, `"RWKV-6"`, `"RWKV-5"`, and `"RWKV-8"`. These broad queries were used for discovery, not as a systematic review. An export-API attempt produced no parsed entries and was not relied upon.
- **Rejected identifiers:** direct records showed that `2212.10461` is *Go-tuning: Improving Zero-shot Learning Abilities of Smaller Language Models* and `2406.13317` is *M4Fog: A Global Multi-Regional, Multi-Modal, and Multi-Stage Dataset for Marine Fog Detection and Forecasting to Bridge Ocean and Atmosphere*. Neither is an RWKV source and neither appears in the contribution.
- **Exact paper checks:** direct abstract-page retrieval for all ten selected versions and their displayed license links. Versioned HTML was retrieved for S1-S9. S10's HTML request returned 404; its versioned gzip source and `main.tex` were retrieved and inspected in memory.
- **GitHub discovery and pins:** `git ls-remote` for the listed main branches. Guessed legacy names including `BlinkDL/rwkv_pip`, `BlinkDL/rwkv_cuda`, and `BLEALTan/rwkv_cuda` returned repository-not-found responses and were not used. GitHub API repository search returned HTTP 403 rate limiting, so it was not used as evidence.
- **Repository inspection:** codeload snapshots were read in memory. Selected model/recurrent files, test files, READMEs, and license files were inspected at the recorded commits. No upstream artifact was saved into the topic.
- **Package inspection:** PyPI JSON metadata and the 0.8.32 wheel were read in memory; wheel and internal license hashes were computed. The package was not installed.
- **Model-asset inspection:** Hugging Face model API metadata, file lists, and pinned raw README files were inspected. No weights or checkpoints were downloaded.
- **Local read-only checks:** the archive HEAD/status, contribution-rights template, and the linear-attention evaluation README, provenance, and example were inspected. No files outside the RWKV topic directory were written.

## Verification limits

- This was a targeted primary-source review, not a systematic literature review or a complete reading of every appendix, dataset card, dependency, and evaluation harness. Numerical claims were checked in the cited sections but were not independently replicated.
- Paper license labels are the exact arXiv pages' displayed license URIs. Code checks cover the named root or nested license files, not every file, subdirectory, model, dataset, or third-party dependency. This is not a legal review.
- No upstream training, inference, CUDA, Triton, serving, or evaluation code was run. No controlled iso-FLOP, iso-data, quality, or end-to-end serving comparison was performed. Inspected upstream tests are not represented as passing tests.
- S9 is a recent analysis with one-seed language-model fine-tuning and small synthetic proof-of-concept experiments. Its statement that code “will be released” was not treated as a verified code release. S10 is limited to one QA task, two models, recall-only measurement, and LoRA; neither recent paper was independently replicated.
- S10's HTML was unavailable, so its versioned source was used. arXiv HTML is experimental and can contain conversion artifacts; important equations were cross-checked against the official recurrent files where needed.
- Repository pins can become stale and do not prove that a pinned implementation is the exact code used for every reported experiment. The RWKV-LM snapshot includes experimental RWKV-8 material that is outside this paper-centered architecture map and is not treated as established peer-reviewed evidence.
- The hosted model card's Apache-2.0 declaration has no standalone license file at the inspected revision. Dataset and third-party asset terms remain unverified.
- The original example implements algebraic recurrences only. It does not implement RWKV-4's shared-log-scale numerical trick, the RWKV-7 current-token bonus/LayerNorm/output gating/value residuals, CUDA/Triton kernels, backward passes, model weights, or quality evaluation. Its counts are not bytes, FLOPs, latency, or information-capacity measurements.

## Original example test results

Final example: [examples/rwkv_recurrence_demo.py](examples/rwkv_recurrence_demo.py). Earlier vector-handling errors in this new example were caught and corrected; the results below are from the final file.

Interpreter: **Python 3.13.17**; standard library only; no installs or downloads; `-B` prevented bytecode caches.

Command from the topic directory:

```bash
python -B examples/rwkv_recurrence_demo.py
```

- Result: **exit code 0**, **5 tests passed**.
- `test_rwkv4_matches_direct_normalized_sum`: recurrent output matched an independently evaluated direct normalized sum at every tested position.
- `test_rwkv6_dynamic_decay_matches_direct_sum`: dynamic-decay matrix recurrence matched a direct sum at every tested position.
- `test_rwkv7_matches_expanded_transition_product`: state and simplified `r WKVᵀ` read matched the expanded transition product at every tested position. The current-token bonus, LayerNorm, output gating, and value residuals are not implemented.
- `test_state_accounting`: verified `245,760`, `196,608`, and `3,244,032` state scalars for the selected dimensions and rejected inconsistent head dimensions.
- `test_attention_cache_grows_with_context`: verified `402,653,184` and `805,306,368` KV scalars at 4,096 and 8,192 tokens.

A second independent discovery command also completed with **exit code 0** and **5 tests passed**:

```bash
python -B -m unittest discover -s examples -p "rwkv_recurrence_demo.py" -v
```

An AST parse with `python -B -c` also completed successfully. The example printed the same accounting values listed above. These are algebraic and arithmetic checks only, not performance or model-quality tests.

## Final validation

- A temporary standard-library validation script passed: both Markdown files contain source IDs S1-S10, all local relative links resolve, every required commit pin is present, and the authorization sentence matches exactly.
- The same validation found no local archive paths, file-scheme links, soft hyphens, or trailing whitespace in either Markdown file or the example.
- The example was rerun from the topic directory with `python -B examples/rwkv_recurrence_demo.py`: exit code 0 and all five tests passed. The independent unittest-discovery command also returned exit code 0 with five passing tests, and the AST parse succeeded.
- The final contribution contains only `README.md`, `PROVENANCE.md`, and `examples/rwkv_recurrence_demo.py`. Temporary research/validation helpers and bytecode caches were removed.
- Final read-only archive inspection returned HEAD `124b653a2f84495d8a0f58dc4a9707856666239f` and empty `git status --short`. No archive git refs, commits, pushes, or pull requests were changed.
- Versioned arXiv records and HTML/source links were fetched during the research as documented above. Final validation does not claim that every external URL will remain available at delivery time.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized by the maintainer on 2026-12-21 for contribution under the archive's MITNC-1.0 license; it is not an existing submission.
- **Scope:** this archive contributes original prose and an original standard-library recurrence/accounting example with tests and attribution. No upstream source code, substantial upstream text, figures, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, models, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
