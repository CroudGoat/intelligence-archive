# Provenance — NanoGPT Speedrun

Verified against the archive submission refs and primary upstream sources on **2026-12-20**. This file documents the consolidated original prose; `records.csv` is a mechanical transcription, not a newly invented dataset. No upstream source code, datasets, weights, checkpoints, vocabulary files, logs, or model artifacts are vendored in this contribution.

## Archive submission inputs

The following are the exact `refs/pull/{1,2,4,5,10,12,14,15}/head` inputs used for the rewrite. Full head SHAs are included so that no abbreviated archive pin is mistaken for a different commit.

| Archive PR | Ref and full head commit | Contribution folded into this topic |
|---|---|---|
| #1 | `refs/pull/1/head` = `6442c28f663009ca4d0e8152cf660352ec24cfb1` | Task, rules, tracks, current-instructions boundary |
| #2 | `refs/pull/2/head` = `395cd73f115520f16fbe196d81f37381ce854fb0` | Track 1 history and 94-row CSV |
| #4 | `refs/pull/4/head` = `e58d7e7e5ee57bf0ed3ba29e04ffc95ddd0d56dc` | Architecture techniques and attribution limits |
| #5 | `refs/pull/5/head` = `208b708c0ceaca07dfe74d62026847de95b22927` | Systems, precision, schedules, and normalized ablation |
| #10 | `refs/pull/10/head` = `58d47db9a80a977db1c9b14aae5e00c3472a8e4d` | Track 2 progression and discrepancy audit |
| #12 | `refs/pull/12/head` = `39bec377b649c98c27e180324520b6876aafc4df` | ANVIL and record-#92 sampled-softmax/hashed-n-gram detail |
| #14 | `refs/pull/14/head` = `7d9040fe1290835a0c4423156c7963d3a8f388be` | TokenMonster out-of-rules case, with corrected run/vocab pins |
| #15 | `refs/pull/15/head` = `612969b06477f661c6fb4354dee5d26d6d0551df` | Test-time-training case, with corrected author and timing account |

## Primary upstream source and license pins

| Claim area | Exact source/version pin | License treatment |
|---|---|---|
| Current task, rules, track tables, world-record CSV, and post-record instructions | [`KellerJordan/modded-nanogpt` README at `4ea6b937337a4889b8cfe3f38a93d120048d8f71`](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/README.md); [`track_1_short/config.py` at the same commit](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/config.py) | MIT © 2024 Keller Jordan. The complete notice is reproduced in the [shared notices](../THIRD_PARTY_NOTICES.md). |
| Exact record-#92 source, logs, statistics, and normalized ablation | [PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360); merge **`f9b6266f0b0aa3f4316b86394bce9304c84afdf8`**; head **`4f5270e5753b432a10d012bef3b2c4ca2d933707`**; `records/track_1_short/2026-08-30_ANVIL2/` | Same upstream MIT license. `4ea6b93` is not used as the record-#92 reproduction pin. |
| Record #29 document cap and FlashAttention-3 row | [PR #118](https://github.com/KellerJordan/modded-nanogpt/pull/118); merge **`265d55d5edb0ce1548600502926a1fb7526ecb65`**; head **`d07d773afb716aba2b647a350282859eb790e767`**; `train_gpt.py` | Same upstream MIT license. The table assigns 2048 `max_doc_len` to #29, not #26. |
| Track 2 table and pinned logs | `KellerJordan/modded-nanogpt` commit **`4ea6b937337a4889b8cfe3f38a93d120048d8f71`**, `records/track_2_medium/` | Same upstream MIT license. Record-specific PR pins are listed below. |
| TokenMonster run logs, embedded configuration, and run-time vocabulary | [`alexjc/nanogpt-speedrun` commit `5212caca3b5f279556802856bc866cb9e38e6e1b`](https://github.com/alexjc/nanogpt-speedrun/tree/5212caca3b5f279556802856bc866cb9e38e6e1b), especially `records/200125_TokenMonster/` and `data/english-28416-balanced-v1.vocab` | Its [`LICENSE` at that commit](https://github.com/alexjc/nanogpt-speedrun/blob/5212caca3b5f279556802856bc866cb9e38e6e1b/LICENSE) contains the same Keller Jordan MIT notice reproduced in the shared notices. |
| Later TokenMonster vocabulary comparison only | `alexjc/nanogpt-speedrun` commit **`e512cce6bbf92fd021821838f4846860a7ba6cb4`** | Same repository MIT text. This commit is **not** the run pin and its vocabulary hash is not presented as the run's pin. |
| Test-time training | [Upstream PR #205](https://github.com/KellerJordan/modded-nanogpt/pull/205), authored by **Sam Acquaviva (`@samacqua`)**; created 2026-01-23, closed unmerged 2026-01-29; head **`ca88efc0ce0eab35311dbd3fa42c9194429d94ba`** | `KellerJordan/modded-nanogpt` MIT license; no merge commit is claimed. |
| nanoGPT lineage | [`karpathy/nanoGPT` commit `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291) | MIT © 2022 Andrej Karpathy; [license pin](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/LICENSE). |
| `llm.c` lineage and baseline discussion | [`karpathy/llm.c` commit `f1e2ace651495b74ae22d45d1723443fd00ecd3a`](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a); [discussion #481](https://github.com/karpathy/llm.c/discussions/481) | MIT © 2024 Andrej Karpathy; [license pin](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/LICENSE). The discussion itself is not treated as a software license. |
| Related papers | FineWeb arXiv:2406.17557; RoFormer arXiv:2104.09864; Gemma 2 arXiv:2408.00118; Value Residual Learning arXiv:2410.17897; Cautious Optimizers arXiv:2411.16085; Polar Express arXiv:2505.16932; NorMuon arXiv:2510.05491 | Papers are linked by identifier only; no paper text is vendored. ArXiv open access is not treated as a Creative Commons or other reuse license. |

## Record-#92 reproduction boundary

- `4ea6b937337a4889b8cfe3f38a93d120048d8f71` is the pinned **post-record refactor** used for current upstream instructions, the world table, and the refactored `track_1_short/config.py`.
- Exact record-#92 claims use PR #360's merge **`f9b6266f0b0aa3f4316b86394bce9304c84afdf8`** and head **`4f5270e5753b432a10d012bef3b2c4ca2d933707`**. At those pins the trainer is `train_gpt.py`; the later package refactor is not silently substituted.
- The record-#92 statistics are author-reported: 39.914 ± 0.120 s and 3.27731 ± 0.00099 over 18 runs, versus record #89's 73.889 ± 0.137 s and 3.27828 ± 0.00205 over 9 runs. One leg's raw log was lost; its ledger result is included upstream.
- The ablation is **normalized and mostly n=2**. Its 164 ms/millinat conversion was chosen to make the rows total 33.98 s, within the author's empirical 120–250 ms/millinat band. It is not a set of pure measured savings or isolated causal effects.

## Track 2 full commit pins

Merge SHAs come from PR metadata; head SHAs were checked against `refs/pull/<n>/head`. They are distinct fields and are not interchanged.

| Upstream PR | Merge commit | Head commit |
|---|---|---|
| #119 | `3fe7e76b0f1f18577d3cbd7e660f5585de2911fd` | `59f52104372c28af122fcd549ecb794eeae0e332` |
| #124 | `34f5696a6c48e66532df7e5da3f23e130e031a07` | `f98384d57fce8ef8466c9316f000d0de7f2aae2a` |
| #128 | `7aae09695a6728e735e6ff0371a2fec64926f613` | `ce20e181f7f3de70605903cd3c0edb1ebb81280b` |
| #129 | `16a669053bf96752436b1915174a10b2cc52a194` | `8f2b72610ae853ee93f61385f6f3aa4323216c5d` |
| #137 | `1f5d3d78b23340d41682fbbb907c3b6705f2d054` | `0577d67ef5ade96750c8a22d923db09f6815d80b` |
| #139 | `bcbc2622503c7e466b26f2089adcbff5f7b11a6c` | `2c37e234fffe1c3c36536a58c6d93a80c0c12e96` |
| #151 | `f3214b91aecc9e299ab6569e2a7df39062cd70d2` | `662f7dfe0e9d6f08323835b4cd09b96a31a0cb68` |
| #157 | `9e7218468ea864a33053142c196d90bbf3ed48e1` | `11e277e876275bcaa10a9f61656e3537ce868298` |
| #188 | `d701163974e3e98d41b22aaece1cd2aa1ab41cd7` | `3b1ab58bf9ebd43644ed1a8b14584ed96693987c` |

The Track 2 evidence table in `README.md` contains all 18 rows and 19 actual pinned log files. At `4ea6b93`, the upstream table's #9 and #10 directory names are stale; the evidence table uses the actual tree paths `2025-08-28_Medium_NewValemb/` and `2025-09-11_GPT2MediumX01/`. The documented #9–#14 table/log/README-mean discrepancies, #11 ghost row, #17 old-config logs, and #1 baseline limitation are preserved rather than smoothed over.

## TokenMonster run evidence and vocabulary hashes

Run statistics were computed from the eight final log entries at commit `5212caca3b5f279556802856bc866cb9e38e6e1b`:

- mean final calibrated loss **3.2779** (range 3.2756–3.2816);
- mean train time **166436.25 ms** (range 166318–166552 ms), approximately 2.774 minutes;
- 1,393 iterations and 8× H100 80GB HBM3 as recorded in the run configuration/logs.

The eight source logs in `records/200125_TokenMonster/` are:

```text
36935da6-3721-41a3-a296-1328bcb7b7df.txt
4d639c8e-de54-4fda-b0f9-bd9ed9975067.txt
5e7bbaa8-d126-47a8-ae02-f47cc924c4b4.txt
79c2dc0e-90db-4631-a9ee-cbbb30e003d2.txt
7d8ae66a-b78e-4246-a7aa-2724dc78b58f.txt
aeb89a2a-0343-430f-9197-c5ac13ba179e.txt
c0504325-2bce-4285-bbbb-a0a131762200.txt
f313f658-3be7-4db2-b0aa-3fe6964901da.txt
```

The vocabulary path and hashes were checked independently at the two commits:

| Commit | Role | Vocabulary file | SHA-256 |
|---|---|---|---|
| `5212caca3b5f279556802856bc866cb9e38e6e1b` | Actual run pin | `data/english-28416-balanced-v1.vocab` | `25a84596d46479c8b07cc573c6f793c233ff1cc2919f95c340d3b90a31fe9605` |
| `e512cce6bbf92fd021821838f4846860a7ba6cb4` | Later comparison only | `data/english-28416-balanced-v1.vocab` | `7cf495836f9112c1d379d298d7a77f88fc43ec6717760cc8384f56905291e473` |

The embedded run configuration sets `vocab_size = 28416`, `val_tokens = 10485760`, and `val_ratio = 0.99011`. Its comments assert equivalent token density/text; **bytes-per-token equivalence was not independently verified** and is not presented as a measured fact.

## Track 1 evidence caveats retained

- **Record #14:** the record README reports **3.2777 (mean, n=40)**. The pinned directory has **38 `.txt` logs**, with final-loss mean **3.2776079**. These evidence sets are not conflated.
- **Record #66:** the upstream row has no log and no PR (`-` cells); the CSV preserves that gap.
- **Record #3:** no upstream log. **Records #1–#2:** wall times are README-only even though logs exist.
- **Record #21:** one linked log is above the later 3.28 gate and predates the current pool-significance rule; the CSV also preserves both later re-timings.
- **Record #90:** the CSV/README table value 1.13 min is preserved, while the record README/merge evidence reports 1.1682 min (70.094 s, n=4).
- **Record #92:** one raw certification log was lost; the affected result is ledger-only upstream.

## Third-party notices and unavailable sources

The complete **Keller Jordan MIT License** notice, including copyright and permission/warranty text, is reproduced verbatim in the shared [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md), under `KellerJordan/modded-nanogpt`. The same file carries the full Q Labs Slowrun and Noise notices required by the umbrella; their benchmark content is not folded into this speedrun topic.

The patched FlashAttention repository `devenpzak/flash-attn3-12864` returned **GitHub 404** during the audit. No artifact-availability or license claim is carried forward, and **no BSD notice is invented**. Record #29's upstream table/PR evidence is retained separately.

No standalone ANVIL paper or repository was found in the searched sources. That is a not-found result, not proof of non-existence. ANVIL map derivation/envelope claims remain README-only; code-level mechanics are tied to the record-#92 pin above.

## Validation performed

- `records.csv` has **94 data rows and 92 unique record numbers**; record #21 appears three times. Its SHA-256 is `651feda26534032913713639b90fd69a63930b6b14d3cdcbefa9984f68ac8a89`. It is byte-identical to the CSV blob at archive `refs/pull/2/head` and to the supplied `pr2-records.csv` snapshot.
- All **91 upstream-relative log links** in `records.csv` resolve to a file or directory in the `4ea6b937337a4889b8cfe3f38a93d120048d8f71` tree. They intentionally remain upstream-relative because logs are not vendored locally.
- The umbrella `README.md` and `THIRD_PARTY_NOTICES.md` were copied byte-for-byte from `training-shared`. Their respective SHA-256 values are `56cc9609d1279ebcd693c61e8522e5a865d4cc3c671be2a6a4ecaceb8358390c` and `fc50d8f238f91c7aed4cbd8cf0aedfbdfdde620a226a2604ef7919ed479f1be9`.
- The Track 2 table has 18 rows and links 19 pinned log files; all 19 were read successfully at `4ea6b93`. Track 1's #14 and #66 evidence gaps and the Track 2 discrepancies remain explicitly documented.
- Relative-link validation was performed on the consolidated tree. The companion Slowrun and Noise folders are supplied by their respective benchmark PRs; no local-only Markdown targets remain after those PRs are merged.
- No training or record reproduction was run. Log arithmetic reported here is limited to the stated means/ranges and the two-log Track 2 #18 average.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
