# Provenance — `linear-attention-evaluation`

Original research synthesis prepared on **2026-12-21 UTC**. This register records the exact paper versions, implementation revisions, license checks, discovery searches, verification limits, and the test of the original accounting example. It does not report a new training run or an independent benchmark.

## Archive context and scope

- Read-only inspection of the archive checkout returned HEAD `124b653a2f84495d8a0f58dc4a9707856666239f`; the latest commit was dated `2026-12-20T21:53:21+01:00`. The supplied repository context identifies this as `origin/main`.
- No archive checkout files, git refs, commits, pushes, or pull requests were changed. No other directory was used as an output location.
- This contribution contains original prose and an original standard-library accounting example. No upstream source code, substantial upstream text, figures, datasets, weights, checkpoints, or model artifacts are vendored.
- Paper licenses and repository licenses are separate. A paper license does not relicense linked code, data, weights, or checkpoints; a repository license does not relicense its paper. ArXiv open access is not treated as a reuse license.

## Primary-source register

The following are the twelve primary papers used in the README. Dates are the UTC submission dates in the versioned arXiv submission histories. License labels are the license links displayed on the exact versioned abstract pages checked on 2026-12-21; they are not legal conclusions about third-party assets.

| ID | Exact paper version | Displayed paper license | Use in this contribution |
|---|---|---|---|
| S1 | [*Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*](https://arxiv.org/abs/2006.16236v3), arXiv:2006.16236 **v3**, 2020-08-31 | **arXiv non-exclusive distribution**, [displayed license URI](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) | Original linear-attention formulation and authors' reported autoregressive results. |
| S2 | [*Linear Transformers Are Secretly Fast Weight Programmers*](https://arxiv.org/abs/2102.11174v3), arXiv:2102.11174 **v3**, 2021-06-09 | **CC BY 4.0**, [displayed license URI](http://creativecommons.org/licenses/by/4.0/) | Fast-weight interpretation, capacity limitation, and delta-rule motivation. |
| S3 | [*Gated Linear Attention Transformers with Hardware-Efficient Training*](https://arxiv.org/abs/2312.06635v6), arXiv:2312.06635 **v6**, 2024-08-27 | **CC BY 4.0**, [displayed license URI](http://creativecommons.org/licenses/by/4.0/) | GLA, hardware-aware algorithm, length generalization, and training comparisons. |
| S4 | Beck et al., [*xLSTM: Extended Long Short-Term Memory*](https://arxiv.org/abs/2405.04517v2), arXiv:2405.04517 **v2**, 2024-12-06 | **CC BY 4.0**, [displayed license URI](http://creativecommons.org/licenses/by/4.0/) | sLSTM/mLSTM distinction, matrix memory, covariance update, and stabilization. |
| S5 | [*RWKV: Reinventing RNNs for the Transformer Era*](https://arxiv.org/abs/2305.13048v2), arXiv:2305.13048 **v2**, 2023-12-11 | **CC BY 4.0**, [displayed license URI](http://creativecommons.org/licenses/by/4.0/) | RWKV training/inference boundary and authors' scale/quality report. |
| S6 | [*Retentive Network: A Successor to Transformer for Large Language Models*](https://arxiv.org/abs/2307.08621v4), arXiv:2307.08621 **v4**, 2023-08-09 | **arXiv non-exclusive distribution**, [displayed license URI](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) | RetNet parallel, recurrent, and chunkwise-recurrent formulations. |
| S7 | Gu and Dao, [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752v2), arXiv:2312.00752 **v2**, 2024-05-31 | **CC BY 4.0**, [displayed license URI](http://creativecommons.org/licenses/by/4.0/) | Selective-SSM contrast and authors' throughput/model-size comparisons. |
| S8 | Arora et al., [*Simple linear attention language models balance the recall-throughput tradeoff*](https://arxiv.org/abs/2402.18668v2), arXiv:2402.18668 **v2**, 2025-03-07 | **CC0 1.0**, [displayed license URI](http://creativecommons.org/publicdomain/zero/1.0/) | Fixed-state recall tradeoff, BASED hybrid, and generation-throughput report. |
| S9 | [*Parallelizing Linear Transformers with the Delta Rule over Sequence Length*](https://arxiv.org/abs/2406.06484v6), arXiv:2406.06484 **v6**, 2025-01-15 | **CC0 1.0**, [displayed license URI](http://creativecommons.org/publicdomain/zero/1.0/) | DeltaNet sequence-parallel training and authors' scaling comparisons. |
| S10 | [*Linear Attention Sequence Parallelism*](https://arxiv.org/abs/2404.02882v3), arXiv:2404.02882 **v3**, 2025-05-16 | **CC BY 4.0**, [displayed license URI](http://creativecommons.org/licenses/by/4.0/) | Distributed sequence parallelism and very-long-sequence training. |
| S11 | Beck et al., [*Tiled Flash Linear Attention: More Efficient Linear RNN and xLSTM Kernels*](https://arxiv.org/abs/2503.14376v3), arXiv:2503.14376 **v3**, 2025-12-28 | **CC BY-SA 4.0**, [displayed license URI](http://creativecommons.org/licenses/by-sa/4.0/) | Tile/chunk kernels, arithmetic intensity, and mLSTM kernel comparisons. |
| S12 | Lu et al., [*ReGLA: Refining Gated Linear Attention*](https://arxiv.org/abs/2502.01578v3), arXiv:2502.01578 **v3**, 2025-08-08 | **arXiv non-exclusive distribution**, [displayed license URI](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) | GLA feature maps, normalization, gating saturation, and stability. |

### Rights caveat — TFLA / S11

The maintainer elected on 2026-12-21 to retain the original paraphrased TFLA kernel discussion with an explicit caveat. S11 displays **CC BY-SA 4.0**. This is not a legal determination that the adaptation is cleared: downstream adaptation or sharing may carry share-alike obligations, and the archive's MITNC-1.0 license does not relicense the paper. Any further reuse of the adapted methodological content requires separate rights review. No verbatim paper text, figures, code, checkpoints, datasets, or model artifacts are vendored.

S1 and S12 are paper-only sources in this map; no implementation license is inferred for them. For S8 and S9, CC0 is the paper's displayed dedication, not a license for their repositories or any associated assets.

### Claim-level HTML verification for S9–S12

The following versioned HTML pages were retrieved on 2026-12-21 and used for the mechanism-level claims in the README; section names identify the inspected material rather than implying independent replication:

- **S9:** [arXiv:2406.06484v6 HTML](https://arxiv.org/html/2406.06484v6), especially Sections 2.2–3.4 (DeltaNet, parallelization, and hybrids), Section 4 (empirical study), and Appendix B.1 (WY representation). The abstract and HTML also state the 1.3B/100B-token and hybrid-results scope.
- **S10:** [arXiv:2404.02882v3 HTML](https://arxiv.org/html/2404.02882v3), especially Sections 3.2–3.4 (LASP data distribution, forward/backward, and system engineering) and Section 4 (experiments). The abstract/HTML state the ring-style/right-product motivation and the 2K–4096K/128-GPU setup.
- **S11:** [arXiv:2503.14376v3 HTML](https://arxiv.org/html/2503.14376v3), especially Sections 2–3 (mLSTM and tiled formulations), Section 5.2 (kernel benchmark), and Section 5.3 (theoretical runtime and arithmetic intensity). Kernel results remain authors' measurements under their setup.
- **S12:** [arXiv:2502.01578v3 HTML](https://arxiv.org/html/2502.01578v3), especially Sections 3.1–3.3 (feature maps, normalization, and refined gating) and Section 5.1 (gating analysis). Results are authors' reports, not a universal stability or scaling law.

## Implementation references and exact license checks

The following repository entries are implementation provenance, not additional literature sources. Each commit was obtained with `git ls-remote` against the named branch during this research. Each README and license file was fetched at the **full commit SHA**, rather than relying on a moving branch URL. SHA-256 values below are hashes of the raw pinned license-file bytes; the license text itself is not reproduced here.

- **BASED — [HazyResearch/based](https://github.com/HazyResearch/based/tree/32c1bd4e09c8f7f718b0ed3f2e0a333908297879)**
  Commit `32c1bd4e09c8f7f718b0ed3f2e0a333908297879` (`main`). Pinned [LICENSE.md](https://github.com/HazyResearch/based/blob/32c1bd4e09c8f7f718b0ed3f2e0a333908297879/LICENSE.md) is **Apache License 2.0**, SHA-256 `02a07d1c2d809a328ecb3cf23945ec5d2fa4e3c0120e24f365b4742aaa97c26b`. The pinned README links arXiv:2402.18668. This code license is separate from S8's CC0 paper dedication.

- **xLSTM — [NX-AI/xlstm](https://github.com/NX-AI/xlstm/tree/b6ef486effc85e8160604a499c004abbd225b824)**
  Commit `b6ef486effc85e8160604a499c004abbd225b824` (`main`). Pinned root [LICENSE](https://github.com/NX-AI/xlstm/blob/b6ef486effc85e8160604a499c004abbd225b824/LICENSE) is **Apache License 2.0**, SHA-256 `4d3f0b6a8f229903270a1dcf7d8b0e59a50eed535140c4d5e3d07f469f9bdc0f`. The pinned README links arXiv:2405.04517, but also displays an NXAI community-license badge/link for certain materials. The root file check therefore does **not** establish that every asset in the repository is Apache-2.0; no assets are vendored here.

- **RWKV — [BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM/tree/2eebb381a6160837ac45896c60d6963ef3cda929)**
  Commit `2eebb381a6160837ac45896c60d6963ef3cda929` (`main`). Pinned root [LICENSE](https://github.com/BlinkDL/RWKV-LM/blob/2eebb381a6160837ac45896c60d6963ef3cda929/LICENSE) is **Apache License 2.0**, SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`. The pinned README links arXiv:2305.13048. The repository contains multiple RWKV generations; this pin is not asserted to be the exact code release for S5 v2.

- **RetNet/torchscale — [microsoft/torchscale](https://github.com/microsoft/torchscale/tree/4d1e0e82e5adf86dd424f1463192635b73fc8efc)**
  Commit `4d1e0e82e5adf86dd424f1463192635b73fc8efc` (`main`). Pinned root [LICENSE](https://github.com/microsoft/torchscale/blob/4d1e0e82e5adf86dd424f1463192635b73fc8efc/LICENSE) is **MIT License**, SHA-256 `c2cfccb812fe482101a8f04597dfc5a9991a6b2748266c47ac91b6a5aae15383`. The pinned README links arXiv:2307.08621. This is a broader implementation collection, not a RetNet-only release.

- **Mamba — [state-spaces/mamba](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa)**
  Commit `e9594ce1c732d97440f0332fdc43170a2294dbfa` (`main`). Pinned root [LICENSE](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/LICENSE) is **Apache License 2.0**, SHA-256 `760939b000194d04548ede6a857bbe735d1695d8422ec85955c8e2bd7f4b95c5`. The pinned README links arXiv:2312.00752. The current branch also contains later work; the pin is not represented as the exact S7 v2 release.

- **LASP — [OpenNLPLab/LASP](https://github.com/OpenNLPLab/LASP/tree/13f320a2d3e47aab240fc9816d8f7f81cf2fb378)**
  Commit `13f320a2d3e47aab240fc9816d8f7f81cf2fb378` (`main`). Pinned root [LICENSE](https://github.com/OpenNLPLab/LASP/blob/13f320a2d3e47aab240fc9816d8f7f81cf2fb378/LICENSE) is **MIT License**, SHA-256 `79d30b30ce6297ea41cc1d0e01d988dc1f4869dcc900cdb193584ad3f6b2d543`. The pinned README links arXiv:2404.02882.

- **TFLA/mLSTM kernels — [NX-AI/mlstm_kernels](https://github.com/NX-AI/mlstm_kernels/tree/12b08679bafb36830d27f579717a0c35a42d4af7)**
  Commit `12b08679bafb36830d27f579717a0c35a42d4af7` (`main`). Pinned root [LICENSE](https://github.com/NX-AI/mlstm_kernels/blob/12b08679bafb36830d27f579717a0c35a42d4af7/LICENSE) is a **custom NXAI Community License Agreement**, SHA-256 `8b78adbc3043303ea85f75e8386174f28f5210aaeba72443c7d8608e80106228`. The pinned README links arXiv:2503.14376. The same license file also contains MIT license text for specified components; the repository must not be labeled wholesale MIT or Apache-2.0, and asset-specific terms require review before reuse.

- **FLA implementation collection — [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention/tree/6481b9fa436b07911a227d12ba0b8f59cb6b0c96)**
  Commit `6481b9fa436b07911a227d12ba0b8f59cb6b0c96` (`main`). Pinned root [LICENSE](https://github.com/fla-org/flash-linear-attention/blob/6481b9fa436b07911a227d12ba0b8f59cb6b0c96/LICENSE) is **MIT License**, SHA-256 `41a83c8187efc1e3ccc21909e806a9e52338e69448554d9754706c3d1cd610e7`. The pinned README contains links to arXiv:2312.06635 and arXiv:2406.06484 among many other implementations. It is treated as a paper-linked collection, not as proof that every file corresponds exactly to S3 v6 or S9 v6.

- **Fast-weight transformers — [ischlag/fast-weight-transformers](https://github.com/ischlag/fast-weight-transformers/tree/ebe13ea2e6409da91d12d22175f4f6efe8bf2f0a)**
  Commit `ebe13ea2e6409da91d12d22175f4f6efe8bf2f0a` (`main`). Pinned root [LICENSE](https://github.com/ischlag/fast-weight-transformers/blob/ebe13ea2e6409da91d12d22175f4f6efe8bf2f0a/LICENSE) is **MIT License**, SHA-256 `531bbb88049340841662e5a4895e458f632296e15109b347fb7d13ac48b169b8`. The pinned README identifies the repository as accompanying arXiv:2102.11174.

Commit pins identify inspected revisions; they do not assert current maintenance, release correspondence, or that upstream code was executed for this contribution. Root license files do not rule out separate terms in subdirectories or third-party assets.

## Searches performed

Research and verification were performed on 2026-12-21 UTC with read-only network requests and local inspection:

- **arXiv API discovery:** `all:"gated linear attention"`, `all:"mLSTM"`, and `all:"linear attention"`. These broad queries were used for discovery, not as a systematic review. Exact-title API attempts were rate-limited (HTTP 429), so the selected records were verified by fetching their versioned arXiv abstract pages directly.
- **arXiv record checks:** direct abstract-page and submission-history retrieval for all twelve exact versions listed above, including license-link extraction. The CC0 links for S8 and S9 were checked explicitly; they are not inferred from open access.
- **GitHub discovery:** repository searches for `gated linear attention`, `linear transformers fast weight programmers`, `flash linear attention`, and `Gated Linear Attention Transformers Hardware Efficient Training`. Paper abstracts and pinned READMEs were used to check implementation linkage where a link was present.
- **Revision and license checks:** `git ls-remote` for the listed repository `main` branches, followed by raw README and license-file retrieval at each full commit SHA. GitHub API license metadata was used only as a cross-check where available; the pinned files are the authoritative checks recorded here.
- **Other metadata attempts:** Semantic Scholar and Crossref title lookups were attempted but returned HTTP 429 and were not relied upon. No dataset, checkpoint, weight, figure, or upstream artifact was downloaded for inclusion.

## Verification limits

- The numerical and comparative claims in the README are paraphrases of the pinned papers' **abstracts**. A full systematic reading of every paper, appendix, dataset card, and evaluation harness was not performed. Authors' results were not independently replicated.
- No controlled iso-FLOP, iso-data, or end-to-end serving comparison was run. Different papers use different model sizes, recipes, kernels, hardware, and evaluation protocols; the README does not merge their numbers into a leaderboard.
- Some arXiv, GitHub API, Semantic Scholar, and Crossref requests encountered rate limits. Direct versioned arXiv pages, raw GitHub files, and `git ls-remote` provided the recorded checks; unavailable metadata is not filled in by guesswork.
- License verification is limited to the displayed paper license and the named root license file at each pinned commit. It is not a legal review of every file, subdirectory, model, dataset, or third-party dependency. The NXAI custom/mixed-term notices are called out rather than flattened into a single license label.
- Repository pins can become stale and do not prove that the pinned code is the exact implementation used for every reported experiment. No upstream code was run, and no hardware/kernel or serving benchmark was executed.
- The accounting example is original arithmetic, not a measurement of FLOPs, bytes, latency, or quality. Its different count units are deliberately not compared as though they were a speedup.

## Original example test results

Command (from the topic directory):

```bash
python examples/accounting_demo.py
```

- Interpreter: **Python 3.13.17**; standard library only; no installs or downloads.
- Result: **exit code 0**; all accounting assertions passed.
- Assertion checks included `causal_score_positions(4) = 10`, `attention_kv_scalars(4, 2, 3, 3) = 48`, an unequal-dimension check `attention_kv_scalars(4, 2, 3, 5) = 64`, `linear_state_scalars(2, 3, 5) = 30`, and `linear_update_products(4, 2, 3, 5) = 120`.
- For the example's `tokens=4096`, `heads=8`, and `key_dimension=value_dimension=64` case, the original arithmetic printed `67,125,248` causal score positions, `4,194,304` attention KV scalars, `32,768` linear-state scalars, and `134,217,728` linear update products. These are counts in different units, not measured costs.
- A syntax-compilation check with `python -m py_compile` also completed successfully; generated cache files were removed from the contribution folder.

## Final validation

- A standard-library validation check examined both Markdown files for local archive paths and file-scheme links, resolved relative links, counted the twelve source IDs, and confirmed the authorization sentence.
- The example was rerun from the topic directory with `python -B examples/accounting_demo.py`: exit code 0 and all assertions passed.
- The final contribution contains only `README.md`, `PROVENANCE.md`, and `examples/accounting_demo.py`; temporary research/validation helpers and bytecode caches were removed.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and an original standard-library accounting example with attribution. No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
