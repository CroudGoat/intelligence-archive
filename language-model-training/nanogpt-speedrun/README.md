# NanoGPT Speedrun

*Consolidated contribution, 2026-12-20. This is an original synthesis of intelligence-archive PRs #1, #2, #4, #5, #10, #12, #14, and #15. No upstream code, datasets, weights, checkpoints, or model artifacts are vendored. `records.csv` is the permitted mechanical transcription of the upstream Track 1 table. See [PROVENANCE.md](PROVENANCE.md) and the [shared third-party notices](../THIRD_PARTY_NOTICES.md).*

## Task, rules, and tracks

### Task and lineage

The task is to train a language model to **≤ 3.28 mean validation cross-entropy loss on FineWeb as fast as possible on 8× NVIDIA H100 GPUs**, without changing the underlying training or validation token streams. The target metric can be expressed as a probability model assigning probability at least `exp(-3.28 × 10,485,760)` to the first 10,485,760 tokens of the FineWeb validation set; evaluation sequence length may vary if that remains a valid probability model.

The 3.28 target is the reference point for Andrej Karpathy's GPT-2 (small) replication in `llm.c`, reported at about 45 minutes and 10B training tokens. The speedrun trainer descends from the `llm.c` PyTorch trainer and thus from nanoGPT:

| Stage | Role | Source |
|---|---|---|
| nanoGPT | GPT-2-scale PyTorch training lineage; its own default data is OpenWebText, not FineWeb. | [nanoGPT commit `3adf61e`](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291) |
| llm.c | C/CUDA GPT-2 replication and the speedrun baseline discussion. | [discussion #481](https://github.com/karpathy/llm.c/discussions/481); [repository pin `f1e2ace`](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a) |
| modded-nanogpt | The collaborative/competitive FineWeb speedrun and its record tables. | [pinned README](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/README.md) |

The data are plain FineWeb `sample-10BT`, **not FineWeb-Edu**. Official records use 8 H100s; there is no separate 10-minute target.

### Track 1 rules

New records must:

1. **Not modify the train or validation data pipelines.** Batch size, sequence length, and attention structure may change; the underlying token streams may not.
2. **Attain ≤ 3.28 mean validation loss.** Submissions need enough run logs to establish p < 0.01 that the mean is at or below the gate. The requirement is waived for submissions that only optimize systems performance without touching the ML.
3. **Not use extra `torch._inductor.config` or `torch.compile` flags.** This rule was introduced after record #21 because such flags can save seconds but add more than 30 minutes of compilation.
4. **Run faster than the prior record on the same hardware.**

Upstream also reserves discretion to reject changes that disproportionately hurt readability. It intentionally keeps the record roughly 0.001–0.002 below 3.28 as a validation buffer; otherwise, “anything and everything is fair game.”

### Timing change after record #21

After record #21 (2025-01-26), the old 10-step untimed grace period was replaced by an explicit untimed kernel-warmup section on dummy data, adding approximately 850 ms from 10 extra timed steps. `torch._inductor.config.coordinate_descent_tuning` was also banned: upstream estimates that this saves about 25 minutes of untimed pre-run compilation but adds about 3 seconds to runtime. Times before and after the change are therefore not perfectly comparable. The CSV preserves record #21's original 2.933-minute row and its later re-timings of 2.997 and 3.014 minutes.

### Tracks

| Track | Target and rules | Baseline | Status in the pinned upstream table |
|---|---|---|---|
| **Track 1 (short)** | ≤ 3.28 validation loss; fixed FineWeb token streams; 8× H100. | `llm.c` GPT-2 small, 45 min, 2024-05-28. | Record #92: **0.665 min** (2026-08-30), with the record-specific statistics and caveats below. |
| **Track 2 (GPT-2 Medium)** | ≤ 2.92 validation loss; otherwise the same rules; 8× H100. | `llm.c` 350M model, 5.8 h, 2024-05-28. | Record #18: **17.35 min** (2025-12-31), README-reported; the complete evidence and discrepancies follow below. |
| **Track 3 (optimization)** | Minimize steps with architecture, data, and batch size fixed and unlimited wall-clock budget. | — | Defined upstream under `records/track_3_optimization`; this consolidated topic does not reproduce the separate optimization benchmark. |

Upstream notes that `coordinate_descent_tuning` is allowed for Track 2 after its record 6. The configuration audit below preserves the fact that actual early and record-#18 settings were not uniform.

## Current upstream instructions are not the record-#92 reproduction pin

The [current pinned README at `4ea6b937337a4889b8cfe3f38a93d120048d8f71`](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/README.md) is a **post-record refactor**. Its paraphrased instructions are to clone `KellerJordan/modded-nanogpt`, install `requirements.txt` and the pinned `torch==2.10` cu128 build, download the first 900M training tokens with `data/cached_fineweb10B.py 9`, and run `./run.sh`. It notes roughly 7 minutes of first-run `torch.compile` latency, offers a Docker path for environment standardization, and says official records use 8 H100s supplied through PrimeIntellect.

Those current instructions are **not** an exact reproduction recipe for record #92. For the record itself, use [upstream PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360), merge commit **`f9b6266f0b0aa3f4316b86394bce9304c84afdf8`**, and head commit **`4f5270e5753b432a10d012bef3b2c4ca2d933707`**, together with `records/track_1_short/2026-08-30_ANVIL2/`. In particular, record-#92 code was in `train_gpt.py` at those pins, before the later `track_1_short/` refactor. Do not cite `4ea6b93` as the 39.9-second configuration.

## Record history (Track 1)

The companion [`records.csv`](records.csv) preserves all **94 data rows**: 92 numbered records, with record #21 appearing three times (the original and two re-timings). The table ran from **45 minutes** to the upstream-reported **0.665 minutes (39.9 seconds)**, a roughly **68×** reduction. Upstream also reports fewer than 330M training tokens for record #92 versus 10B for the baseline.

### Selected milestones

| Record | Time | Date | Upstream description |
|---|---:|---|---|
| 1 | 45 min | 2024-05-28 | `llm.c` baseline |
| 2 | 31.4 min | 2024-06-06 | Tuned learning rate and rotary embeddings |
| 3 | 24.9 min | 2024-10-04 | Introduced the Muon optimizer |
| 5 | 15.2 min | 2024-10-14 | Pad embeddings, ReLU², zero-init projections, QK-norm |
| 9 | 8.2 min | 2024-11-06 | Value and embedding skips, momentum warmup, logit softcap |
| 12 | 5.03 min | 2024-11-19 | 1024-context dense causal attention to 64K-context FlexAttention |
| 20 | 2.992 min | 2025-01-16 | Merged QKV, long-short attention, and other bundled changes |
| 21 | 2.933 min | 2025-01-26 | Reduced batch size |
| 29 | 2.731 min | 2025-09-03 | FlashAttention 3, 2048 `max_doc_len`, window-size schedule |
| 38 | 2.476 min | 2025-09-29 | Polar Express replacement for Newton–Schulz |
| 41 | 2.345 min | 2025-10-24 | NorMuon |
| 51 | 2.075 min | 2025-12-19 | Re-tie embedding to `lm_head`, re-tune FP8 scales |
| 53 | 1.988 min | 2025-12-22 | Multi-token prediction and bundled schedule/optimizer changes |
| 62 | 1.655 min | 2026-01-19 | Bigram hash embedding |
| 66 | 1.595 min | 2026-01-31 | PyTorch 2.10; **no log or PR is listed** |
| 72 | 1.496 min | 2026-02-10 | Minimum-LR increase and maximum-sequence-length schedule |
| 81 | 1.363 min | 2026-04-22 | MUDD skip connections |
| 85 | 1.271 min | 2026-05-27 | MUDD gates and lightweight dynamically composable MHA |
| 89 | 1.23 min | 2026-07-17 | MLP down-projection in FP8 with delayed scaling |
| 90 | 1.13 min* | 2026-08-03 | 128→96-dim QK, fused QK-norm/RoPE/key-offset, FP8 QKV and MLP backward |
| 91 | 1.126 min | 2026-08-06 | Mask logits for infeasible token continuations during validation |
| 92 | **0.665 min** | 2026-08-30 | Sampled softmax, full FP8 MLP, hashed n-gram table, ANVIL stack, depth reduction/mixed-width QK, and full training-step CUDA-graph capture |

\* Record #90's table value is preserved in the CSV. Its record README/merge report instead gives a measured mean of **1.1682 min** (70.094 s, n=4); see the evidence note below.

### Selected log and README evidence

These are not interchangeable measurements: a single log, a record-README pool, and the world-table value can have different samples or timing conventions.

| Record | README time | Evidence and discrepancy |
|---|---:|---|
| 5 | 15.2 min | Linked log: final loss 3.2741; 910.546 s. |
| 9 | 8.2 min | Linked log: final loss 3.2791; 493.742 s. |
| 12 | 5.03 min | Linked log: final loss 3.2783; 301.825 s. |
| 14 | 4.41 min | **README-reported: 3.2777 (mean, n=40).** The [pinned directory](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2024-12-04_ValueEmbed) instead contains **38 `.txt` logs**, whose final-loss mean is **3.2776079**. The n=40 statement is therefore not presented as a recomputation from 40 pinned logs. |
| 19 | 3.142 min | Linked log: final loss 3.2770; 188.512 s. |
| 20 | 2.992 min | Linked log: final loss 3.2785; 179.527 s. |
| 21 | 2.933 min | One linked log: 3.2808 and 176.003 s, above the later gate; it predates the current p<0.01 pool rule. |
| 29 | 2.731 min | Linked log: final loss 3.2755; 163.621 s. |
| 41 | 2.345 min | Linked log: final loss 3.2783; 140.525 s. |
| 53 | 1.988 min | Linked log: final loss 3.2783; 119.694 s. |
| 62 | 1.655 min | Linked log: final loss 3.2770; 98.031 s. |
| 81 | 1.363 min | Record evidence: 3.2780 (mean, n=10); 81.9146 s. |
| 90 | 1.13 min* | Record README/merge evidence: 3.274725 (mean, n=4); 70.094 s = 1.1682 min. |
| 92 | 0.665 min | PR #360 author-reported: 3.27731 ± 0.00099 and 39.914 ± 0.120 s, n=18; one leg's raw log was lost. |

Record #3 has no upstream log. Wall times for records #1–#2 are README-only even though logs exist. **Record #66 has no log and no PR** in the pinned table, so its 1.595-minute PyTorch 2.10 row remains an evidence gap; the CSV retains its `-` cells rather than inventing references.

### Record #92 in detail

[PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360) reports, on the same machine and in an interleaved session:

| Record | Runs | Wall-clock training time | Final validation loss |
|---|---:|---:|---:|
| #89 | 9 | 73.889 ± 0.137 s | 3.27828 ± 0.00205 |
| #92 | 18 | **39.914 ± 0.120 s** | **3.27731 ± 0.00099** |

The reported delta is **−33.98 s / −46.0% / 1.85×**. The author reports a one-sided p-value of 9.4e-10 against the 3.28 threshold. One of the 18 legs lost its raw log when a rented pod expired; its ledger result is included in the statistics and footnoted upstream. These are author-reported record statistics, not a new training run performed for this archive.

## Architecture techniques

The world-record table describes **bundles of changes**, not controlled one-factor experiments. The following are upstream-reported associations, not isolated effect sizes or proof that every technique was independently justified.

### Modernized core

- **Rotary position embeddings (RoPE)** appear with a tuned learning rate in record #2 (45 → 31.4 min). Related reading: [RoFormer, arXiv:2104.09864](https://arxiv.org/abs/2104.09864).
- **QK-norm** first appears in record #5's bundle with padded embeddings, ReLU², and zero-initialized projections. No QK-norm origin paper was verified in this audit.
- **ReLU² MLP activation** and **zero-init projections** are also part of that #5 bundle. Zero initialization is described upstream as muP-like; the record does not isolate its effect from the other changes.

### Attention structure

- Record #12 moved from 1024-context dense causal attention to 64K-context FlexAttention; record #20's bundle introduced a long-short attention pattern. Upstream describes that pattern as **inspired by Gemma 2**; this note does not claim to have verified a specific Gemma 2 passage or origin for every related technique. Related reading: [Gemma 2, arXiv:2408.00118](https://arxiv.org/abs/2408.00118).
- **Window-size warmup** appears in record #13, and dynamic YaRN incorporation in record #31.
- **Value embeddings** appear in record #14, with U-net, split, sparsified, and gated variants in later records. The upstream README cites [Value Residual Learning, arXiv:2410.17897](https://arxiv.org/abs/2410.17897) as inspiration.
- Other upstream-listed attention changes include the **sparse attention gate** (#28), **paired-head attention** (#58), **learnable XSA** (#82), and record #92's **depth reduction and mixed-width QK attention** (described upstream as 64-dim QK on most layers and half-width V on two layers).

### Residual-stream and skip patterns

- Embedding-to-block skips appear in record #9, with U-net-pattern skips in #11. Logit softcap is also in the #9 bundle and was lowered from 30 to 15 in #18.
- **Backout** reuses earlier-layer activations for later layers (#40; Track 2 #15). **Smear** shifts token embeddings one position forward (#34).
- **Partitioned hyperconnections** appear in #73 and were replaced by a single saved activation in #77. **MUDD skips** appear in #81 and were refined with gates and lightweight dynamically composable MHA in #85.

### Embedding and output tying

- Embedding/`lm_head` tying was untied in #8 and re-tied in #51. These are record descriptions, not evidence that either tying choice alone caused the time change.

### Attribution limits and scoped negative search

- QK-norm's origin paper was not verified; its evidence here is the record #5 description and linked source history.
- Gemma 2 attribution is an **upstream attribution**, not an independently audited claim of origin. The same caution applies to techniques mentioned in code comments.
- Inspection of the examined upstream `data/` and `track_1_short/` paths did **not identify** token healing, in-repo deduplication, or a data-quality curriculum. This is a scoped search result, **not proof** that such methods do not exist elsewhere or were never used.
- Upstream's own FAQ cautions that some techniques, particularly those imposing additional structure such as logit softcapping, may not transfer to frontier-scale training.

## Systems, precision, and implementation

### Precision

- **bfloat16 activations** appear in #10, bf16 cross-entropy in #37, and bf16 attention/MLP weights plus mixed-precision Muon in #57.
- **FP8 `lm_head`** appears in #19 with offset logits and an LR-decay change; asymmetric logit rescaling follows in #54. FP8 MLP down-projection appears in #89, FP8 MLP/QKV paths in #90, and full-stack FP8 in the #92 bundle.
- These precision changes are systems/implementation work in this document, not claims that every record gain isolates one precision setting.

### Kernels and compilation

- **FlexAttention** appears in #12 and **FlashAttention 3** in #29. Later fused Triton work includes symmetric Muon matmul (#27), ReLU² MLP (#59), softcapped multi-objective cross-entropy (#60), cross-entropy forward/backward fusion (#79), and fused QK-norm/RoPE/key-offset (#90).
- Record #92 reports full training-step CUDA-graph capture, including optimizer and FP8 weight refresh. `torch.compile` remains in use, while extra inductor/compile flags are restricted by the rules; current upstream instructions note about 7 minutes of first-run compilation.
- **Unavailable patched-repository claim:** the pinned upstream README and record-#92 source name `devenpzak/flash-attn3-12864`, but that GitHub repository URL returned **404** during the audit. This note does not rely on that repository, invent a BSD notice, or assert a license for it. Record #29's FlashAttention-3 use remains documented by the table and [PR #118](https://github.com/KellerJordan/modded-nanogpt/pull/118); the unavailable artifact's provenance remains unresolved.

### Distributed training and data loading

- **Distributed Muon** appears in #6. Records #22–#24 cover faster gradient all-reduce, compute/communication overlap, and reduce-scatter. Asynchronous data loading appears in #33 and sparse bigram-gradient communication in #71.
- Record #92 shards the hashed n-gram table across 8 GPUs. The author reports that only touched rows are pulled, gradient-communicated, and updated, making the cost much less sensitive to table size than a replicated-table implementation.

### Schedules, document caps, and virtual sequence caps

- **Batch-size schedules** appear in #46 and **maximum-sequence-length schedules** in #72. **Cautious Weight Decay** appears in #43 and was extended to Adam parameters in #50; related reading: [Cautious Optimizers, arXiv:2411.16085](https://arxiv.org/abs/2411.16085).
- Record **#26** is the EoS-aligned batch-start and cooldown-fraction change (**increase cooldown fraction to 0.45**). It is **not** the row that introduced the table's 2048 `max_doc_len` entry.
- The pinned world-record table assigns **2048 `max_doc_len` to record #29**, alongside FlashAttention 3 and the window-size schedule. At the record-#29 merge pin `265d55d5edb0ce1548600502926a1fb7526ecb65`, `train_gpt.py` sets `train_max_seq_len = 128 * 16`, i.e. 2048 tokens.
- The later refactored **`track_1_short/config.py` at `4ea6b937337a4889b8cfe3f38a93d120048d8f71`** explicitly distinguishes `TrainingStage.train_max_seq_len` (documents are cut to this many tokens) from **`VIRTUAL_SEQ_CAP = 2560`**. The virtual cap adds attention-segment boundaries; it does **not** cut the document or alter the token stream. The record-#92 source at `f9b6266` likewise distinguishes the document cap from its virtual attention cap. Current post-record configuration values must not be silently attributed to record #92.

### Training objectives and record-#92 implementation details

- **Multi-token prediction** appears in #53, and a **prefix-token prediction auxiliary loss** in #88. They are discussed here with the run's training objectives and implementation rather than as isolated architecture effects.
- **Sampled softmax** in record #92 uses a shared candidate set during early training, with stage-dependent candidate counts and a return to full softmax after a scheduled boundary. Validation remains full-vocabulary. The record-specific source uses all batch targets plus stride-drawn negatives.
- The **hashed n-gram table** has **84,602,880 rows × 768 dimensions = 65.0B logical elements**. It is sharded; no dense tensor of that full logical extent exists. Bigram and trigram channels share the table through an 8,192-row sign pool. Only touched rows are pulled, communicated, and Adam-updated.
- **ANVIL** is the record-#92 optimizer stack for the `qk_bank`, `vo_bank`, and `mlp_bank`; other parameter groups use Adam. Code inspection at the record pin describes twin-rail momentum, re-derived orthogonalization maps, lane-energy equalization, slow-rail-gated cautious decay, and terminal weight averaging (“ships”). No standalone ANVIL paper or repository was found in the searched sources; that is not proof of non-existence, and derivation/envelope claims remain README-only.

### Normalized ablation — mostly n=2 estimates, not pure measured savings

PR #360's ablation is mostly **n=2** and converts validation-loss differences to time using an estimated **164 ms/millinat** exchange rate chosen so the rows sum to 33.98 s. The author gives a measured conversion band of 120–250 ms/millinat. The table therefore contains **normalized estimates, not pure measured wall-clock savings**, and the bundled components do not isolate individual causal effects.

| Component | Normalized estimated net seconds saved |
|---|---:|
| Sampled-softmax training loss | +8.40 |
| Hashed n-gram embeddings | +7.05 |
| ANVIL optimizer stack | +5.08 |
| Full-stack FP8 | +4.96 |
| Mixed-width attention | +3.82 |
| Training-step graph capture | +2.99 |
| Sparse gradient communications and data loader | +1.20 |
| MUDD residual mix | +0.48 |
| **Total** | **+33.98** |

The PR's ANVIL decomposition further separates the update rule from the terminal “ships” endgame; the +5.08 s row should not be interpreted as a clean measurement of the update rule alone.

## Track 2 — GPT-2 Medium

Track 2 targets **≤ 2.92 validation loss** with a 350M-parameter model on 8× H100, against a **5.8-hour** `llm.c` baseline. The upstream table's latest row is **#18, 17.35 minutes (2025-12-31)**, “Bulk transfer short track features.”

### Complete 18-row progression and pinned evidence

The table below preserves every upstream row and provides actual log references at commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71`. **README times and individual log results are shown side by side; a single log is not automatically the table's pool mean.** Loss and train time are the final values in the linked log.

| # | README time / date | Upstream change | Pinned log evidence |
|---:|---|---|---|
| 1 | 5.8 h / 2024-05-28 | `llm.c` 350M baseline | [main.log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-01-18/main.log): no `val_loss` or wall-clock field; the baseline time rests on the external `llm.c` discussion. |
| 2 | 29.3 min / 2025-01-18 | Scale up the Track-1 speedrun | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-01-18/241dd7a7-3d76-4dce-85a4-7df60387f32a.txt): 2.9166; 1,756,892 ms (29.28 min). |
| 3 | 28.1 min / 2025-02-08 | Standard weight decay | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-02-08_WeightDecay/b01743db-605c-4326-b5b1-d388ee5bebc5.txt): 2.9182; 1,685,864 ms (28.10 min). |
| 4 | 27.7 min / 2025-02-14 | Tune Muon Newton–Schulz coefficients | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-02-14_OptCoeffs/1baa66b2-bff7-4850-aced-d63885ffb4b6.txt): 2.9193; 1,649,246 ms (27.49 min). |
| 5 | 27.2 min / 2025-03-06 | LR cooldown 40% → 60% | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-03-06_LongerCooldown/779c041a-2a37-45d2-a18b-ec0f223c2bb7.txt): 2.9184; 1,631,354 ms (27.19 min). |
| 6 | 25.95 min / 2025-03-25 | 2× MLP weight decay, QKV norm, all-reduce/optimizer-step overlap, optimized skip pattern | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-03-25_ArchOptTweaks/train_gpt-20250329.txt): 2.919423; 1,556,945 ms (25.95 min). |
| 7 | 25.29 min / 2025-04-16 | Remove FP8 head; ISRU softcap; sharded mixed-precision Muon; merge weights | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-04-16_Record7/223_3310d0b1-b24d-48ee-899f-d5c2a254a195.txt): 2.919352; 1,515,353 ms (25.26 min). |
| 8 | 24.50 min / 2025-04-22 | Cubic window-size schedule and 2× maximum window; upstream also notes a 24.84-min reproduction | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-04-22_Record8/075_640429f2-e726-4e83-aa27-684626239ffc.txt): 2.919750; 1,468,898 ms (24.48 min). |
| 9 | 24.12 min / 2025-08-28 | Add two value embeddings (three → five) | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-08-28_Medium_NewValemb/036_61ef4351-7b68-4897-b440-a99221a1a629.txt): 2.919093; 1,424,449 ms (23.74 min). Its record README reports a 37-run mean of 1427.704 s (23.80 min). |
| 10 | 24.07 min / 2025-09-11 | Second input embedding | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-09-11_GPT2MediumX01/000_592014ec-6781-4f59-b274-c4af68ccfe75.txt): 2.919956; 1,407,511 ms (23.46 min). Its record README reports a 19-run mean of 1412.449 s (23.54 min). |
| 11 | 23.45 min / — | Upgrade from Torch 2.7 to `2.10.0.dev20251210+cu126` | **No log, record directory, date, or contributor is listed.** The claimed Torch version does not appear in a log until #18. |
| 12 | 23.28 min / 2025-09-16 | Snoo outer optimizer around Adam and Muon | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-09-16_Snoo/000_01db7a67-f715-4114-a7b5-6bfe23bac1b1.txt): 2.919060; 1,405,181 ms (23.42 min). |
| 13 | 23.14 min / 2025-09-17 | EMA wrapper / update smoothing on Muon | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-09-17_UpdateSmoothing/001_8379f695-6bc3-4f76-b58b-8fadd3b6ebb0.txt): 2.919837; 1,402,624 ms (23.38 min). |
| 14 | 23.08 min / 2025-09-30 | Combine Snoo and EMA | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-09-30_SmoothedSnooMedium/101_5bc91cd0-cb46-428c-a5da-9d8d228f1f97.txt): 2.919161; 1,404,459 ms (23.41 min). |
| 15 | 23.03 min / 2025-10-04 | Backout from the two-thirds point to before `lm_head` | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-10-04_GPT2MediumLayerReuse/000_cc3943e4-02b5-4ae3-9441-839d32dfd9b2.txt): 2.919954; 1,385,433 ms (23.09 min). |
| 16 | 22.99 min / 2025-11-02 | Smear-MTP | [log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-11-02-Smear-MTP/000_3b50518d-d542-44bc-8566-3abf633f83ad.txt): 2.919281; 1,372,856 ms (22.88 min). |
| 17 | 22.98 min / 2025-11-12 | Remove redundant mask op | [Main log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-11-12_BlockMaskRedundantOp/000_3b22a9d4-b52e-4916-99bf-3d48b38747a7.txt): 2.918512; 1,496,063 ms (24.93 min), 5,960 steps. [Original-timing log](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-11-12_BlockMaskRedundantOp/original_timing.txt): 2.919649; 1,496,283 ms (24.94 min). |
| 18 | **17.35 min** / 2025-12-31 | Bulk transfer of short-track features | [Log A](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-12-31_BulkSmallTrackTransfer/354be270-7d41-44b7-8064-f040923f024f.txt): 2.9165; 1,041,071 ms. [Log B](https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-12-31_BulkSmallTrackTransfer/944dcfd9-55b5-4440-bce3-43740ededb33.txt): 2.9166; 1,041,483 ms. Both ran 4,740 steps. |

For #18, the arithmetic mean of the two logged times is **1,041,277 ms = 17.3546 min**, and the mean loss is **2.91655**. [PR #188](https://github.com/KellerJordan/modded-nanogpt/pull/188) was merged on 2026-01-01; its full merge and head pins are in `PROVENANCE.md`.

### Techniques distinctive to this scale

- **Snoo (#12):** an outer optimizer wrapping inner Adam+Muon. The record descriptions place it in #12–#16 and report that it was dropped in #18.
- **EMA/update smoothing (#13):** smoothing of Muon gradients and Newton–Schulz updates, also described in #13–#16.
- **Backout (#15):** a normalized, learned-weight contribution from an earlier layer is added before `lm_head`; it is retained in #18.
- **Second input embedding (#10):** another normed embedding is added through learned coefficients at every block. The record description says it costs more per step but reduces the required step count.
- **Configuration exception:** upstream says `coordinate_descent_tuning` is turned on after Track 2 record 6, but the configuration audit found it on in several early records, off in #3–#5, and off again in #18. The actual run configuration, not just the table note, matters.

### Discrepancies preserved

- **#17:** both committed logs use the old 5,960-step configuration and take about 24.93–24.94 min, slower than #16 and not cumulative on it. Their times differ by 220 ms, consistent with the reported micro-optimization delta; the table's **22.98 min** has no committed evidence.
- **#9–#14:** table times do not consistently match either the single committed log or the multi-run means in their record READMEs. For example, #9 is 24.12 min in the table versus 23.74 min for the linked log and 23.80 min for its 37-run README mean; #10 is 24.07 versus 23.46 and 23.54 min respectively.
- **#11 is a “ghost” row:** no log, directory, date, or contributor; its Torch-version claim is not evidenced in a log until #18.
- **#1:** `main.log` has neither wall-clock time nor `val_loss`; the 5.8-hour baseline relies on the external `llm.c` discussion.
- Early records **#2–#8** have one committed log each, so the repository alone does not demonstrate the p<0.01 multi-run mean requirement. Other rows can likewise differ because table values, single logs, and record-README pools are not identically defined.
- The upstream table's #9 and #10 directory names are stale at the pinned commit. The evidence table uses the actual pinned files under `2025-08-28_Medium_NewValemb/` and `2025-09-11_GPT2MediumX01/`.
- Table dates are run or PR-creation dates, not necessarily merge dates. PRs #119–#157 were merged in a later bulk sequence (2025-12-02 through 2026-01-01).

## Out-of-rules attempts

### TokenMonster — archive PR #14

On 2025-01-20, Alex Andonov (`@alexjc`) reported a **2.77-minute** FineWeb run on 8× H100, faster than the then-official 2.933-minute record #21. It is outside the speedrun rules because retokenization changes the fixed train/validation token streams.

The run pin is **`5212caca3b5f279556802856bc866cb9e38e6e1b`** in `alexjc/nanogpt-speedrun`. Its embedded configuration sets **28,416** vocabulary entries, 1,393 iterations, `val_tokens = 10485760`, and `val_ratio = 0.99011`. Eight logs in `records/200125_TokenMonster/` give:

- final calibrated validation losses **3.2756–3.2816**, mean **3.2779**;
- train times **166,318–166,552 ms**, mean **166,436.25 ms** (about **2.774 min**);
- 8× H100 80GB HBM3 hardware as recorded in the logs.

The run-commit vocabulary file is **`data/english-28416-balanced-v1.vocab`**, with SHA-256 **`25a84596d46479c8b07cc573c6f793c233ff1cc2919f95c340d3b90a31fe9605`**. A later commit, **`e512cce6bbf92fd021821838f4846860a7ba6cb4`**, has a different file at that path with SHA-256 **`7cf495836f9112c1d379d298d7a77f88fc43ec6717760cc8384f56905291e473`**. The later hash is **not** the run's vocabulary pin.

**Bytes-per-token equivalence remains unverified.** The upstream run code contains `val_ratio = 0.99011` with an “equivalent token density” comment and `val_tokens = 10485760` with a “fewer tokens but equivalent text” comment; the upstream README also repeats the equivalence assertion. These are upstream code comments/assertions, not an independent measurement. The smaller vocabulary is a proposed explanation for the speedup, not proof of improved data efficiency.

### Test-time training — archive PR #15 / upstream PR #205

**Sam Acquaviva (`@samacqua`)** proposed test-time training in [upstream PR #205](https://github.com/KellerJordan/modded-nanogpt/pull/205), created 2026-01-23 and closed unmerged on 2026-01-29. The record-specific head is **`ca88efc0ce0eab35311dbd3fa42c9194429d94ba`**.

The proposal splits each validation sequence into approximately 512-token chunks, evaluates loss **before** updating on that chunk, and takes one Adam-only gradient step with the model and optimizer reset per sequence and NorMuon frozen. Its title reports **1,600 → 1,570 steps (−3.4 s)**. The initial author-reported statistics were five runs at mean loss **3.2776** and mean time **95.6916 s**; a later post-fix comment reported three runs at **3.2771** and **95.5110 s**. These are **author-reported statistics, not a certified record**.

The initial PR statement said evaluation took **about 5 minutes**. After the author removed per-sequence optimizer-state synchronization across GPUs, a later comment said evaluation took **about 2 minutes**, including compilation and without the training run's kernel warmup. Those statements describe different implementations; the later figure is the post-fix result.

The maintainers accepted that evaluating before each update can define a valid probability model, but rejected the approach because it performs **untimed backward passes on the validation set**. They cited added compute cost, reduced testing convenience, and credibility concerns, and warned that an evaluation-time cap could invite per-sequence allocation hacks. The current upstream rule states: “While technically a valid probability model, we are not allowing untimed backward passes.” The reported step/time gains are therefore author-reported within that proposal's own accounting, not “real” certified speedrun results.

## Related archive folders

- [Language Model Training Benchmarks](../README.md) — umbrella overview and comparison cautions.
- [NanoGPT Slowrun](../nanogpt-slowrun/) — a separate **100M FineWeb-token**, unlimited-compute/lowest-validation-loss benchmark. It is not part of this speedrun's tracks or record history.
- [Noise — no backprop](../noise-no-backprop/) — a separate **30M FineWeb-token**, one-epoch, forward-only benchmark with its own three tracks. It is not part of this speedrun and its token budget and rules must not be conflated with Tracks 1–3 here.
- [Third-party notices](../THIRD_PARTY_NOTICES.md) — full upstream license texts and source limitations.

Conceptual optimizer methods remain in the separate top-level `optimization/` topic rather than being duplicated here. No training was run for this archive; unless a log calculation is explicitly shown, record claims are upstream-reported and were not independently reproduced.
