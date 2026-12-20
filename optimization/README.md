# Optimization: Muon, zeroth-order methods, and step-efficient training

*Corrected consolidated contribution for archive PRs #3, #7, #9, #11, #12, and #13, prepared 2026-12-20. Original synthesis; no upstream code, datasets, weights, checkpoints, or model artifacts are vendored. Exact source versions, licenses, and verification notes are in [PROVENANCE.md](PROVENANCE.md).*

## Scope and evidence

This note treats optimization as one connected topic: orthogonalized first-order updates, forward-only gradient estimation, activation perturbation, and benchmarks that separate step efficiency from wall-clock efficiency.

Except for the explicitly identified Track-3 log recomputation, experimental numbers below are **reported upstream claims**, not results reproduced for this archive. The sampled-softmax and hashed-n-gram systems material from the ANVIL record is deliberately not repeated here. That material, including the record's sampled-softmax schedule/code discrepancy, belongs to the [speedrun rewrite](../language-model-training/nanogpt-speedrun/README.md).

## 1. Muon and its successors (PRs #3 and #12)

### What Muon updates

Muon combines momentum with approximate matrix orthogonalization. The usual arrangement is Muon for hidden weight tensors and AdamW for embeddings, classifier/`lm_head` parameters, gains, and biases. The reference implementation's parameter predicate is **`p.ndim >= 2`**, not “only 2-D matrices.” In particular, a 4-D convolutional filter is flattened to a 2-D update matrix, orthogonalized, and reshaped back. Thus convolutional filters can be Muon parameters as well.

The reference defaults are momentum 0.95, Nesterov momentum enabled, and five Newton–Schulz steps. Typically the learning rate and weight decay need the most tuning; the upstream documentation recommends muP-style learning-rate scaling for transfer across model sizes.

### Orthogonalization is approximate

The usual quintic Newton–Schulz iteration maps

```text
X ← aX + (b·XXᵀ + c·(XXᵀ)²)X
```

with coefficients `(a, b, c) = (3.4445, -4.7750, 2.0315)`, using bfloat16 in the reference implementation. Its intentionally non-convergent coefficients maximize slope at zero to reduce the number of iterations; the result is not an exact SVD or exact `U Vᵀ`. The upstream writeup reports that the resulting singular-value spread is often acceptable in practice rather than requiring every singular value to converge to 1.

Bernstein and Newhouse, “Old Optimizer, New Norm” (arXiv:2409.20325), provide the related Newton–Schulz/Shampoo background. Muon is therefore best understood as a particular momentum-and-spectral-update construction, not as a drop-in exact polar decomposition at every step.

### Evidence and scaling context

- The modded-nanogpt history lists record #3 (2024-10-04, “Introduced the Muon optimizer”) at **24.9 minutes**, down from 31.4 minutes, with no shipped run log. This is a historical table entry, not a basis for calling it the “largest single drop.”
- The speedrun/Muon README's lower-memory-than-Adam, approximately 1.5× sample-efficiency, and under-2% orthogonalization-overhead figures are **scenario-specific upstream claims**, not universal constants; they were not re-measured here.
- Essential AI, “Practical Efficiency of Muon for Pretraining” (**arXiv:2505.02222v4**), reports that Muon retains data efficiency better than AdamW at large batch sizes. It studies models up to 4B parameters and batches up to 16M tokens, and also presents muP hyperparameter transfer with a telescoping correction. These are the paper's results, not an independent replication.
- Liu et al., “Muon is Scalable for LLM Training” (**arXiv:2502.16982v1**), identifies weight decay and consistent per-parameter update scaling as important scaling fixes. It reports approximately 2× compute efficiency versus AdamW under compute-optimal training and introduces the 3B/16B Moonlight MoE models trained on 5.7T tokens.

Two important successors are **Polar Express** (arXiv:2505.16932v5), which replaces the Newton–Schulz iteration with minimax-optimal matrix-sign polynomials, and **NorMuon** (arXiv:2510.05491v1), which adds row/column second-moment normalization. Their reported improvements should be read in their own experimental settings.

### ANVIL in the speedrun record

ANVIL is documented here only through the shipped record and its documentation; no standalone paper or repository was found in the searched sources. Upstream PR #360, which supersedes PR #349 and was merged on 2026-09-28, reports **39.914 ± 0.120 s** training-section wall time over 18 cold-cache runs and final validation loss **3.27731 ± 0.00099**. One of the 18 legs is ledger-only because its raw log was lost.

At merge commit `f9b6266f0b0aa3f4316b86394bce9304c84afdf8`, the ANVIL path applies to the sharded `qk_bank`, `vo_bank`, and `mlp_bank`; the other parameter banks use Adam. The implementation contains:

- fast and slow EMA velocity rails followed by a Nesterov lookahead;
- a six-map quintic spectral cascade in bfloat16;
- per-lane update-energy normalization at fixed Frobenius norm;
- cautious decay gated by slow-rail/weight sign agreement;
- bf16 storage with an fp32 shadow/uint16 mantissa representation; and
- terminal EMA/blend and related readout operations.

The code contains the six coefficient triples, but claims about how they were derived and their exact envelope are **README-level claims**, not something established merely by reading the shipped tensor operations.

The record's mostly `n=2` ablations separate the update rule from the endgame. The update-rule row is **−0.47 s wall and +4.9 millinats**, while the ships/anneal row is **+0.52 s wall and +20.2 millinats**. Their reported normalized net costs are +0.33 s and +3.82 s respectively, using an exchange rate chosen to make the table sum to the overall result. Those normalized nets are model-dependent and the rows are not strictly additive; they do not justify attributing the whole record gain to the update rule alone.

The record also bundles sampled-softmax and hashed-n-gram mechanisms. Their implementation details—and the sampled-softmax schedule/code discrepancy—are linked to the [speedrun rewrite](../language-model-training/nanogpt-speedrun/README.md), not duplicated in this optimization note.

## 2. Zeroth-order optimization (PR #9)

Zeroth-order (ZO) methods estimate updates from function values rather than backpropagated gradients. They can reduce activation and optimizer-state memory, but they do not automatically eliminate perturbation storage, extra forward passes, or sample-efficiency costs.

### SPSA versus MeZO: do not conflate the perturbations

Classical SPSA is often written with a Rademacher vector `Δ` whose coordinates are ±1. Its coordinate-wise two-sided estimate uses the **inverse perturbation**:

```text
ĝᵢ = [L(θ + εΔ) − L(θ − εΔ)] / (2εΔᵢ)
```

MeZO instead uses Gaussian `z ~ N(0, I)` and the direct multiplier `z`:

```text
ĝ = [L(θ + εz) − L(θ − εz)] / (2ε) · z
```

MeZO's paper explicitly notes that original SPSA perturbs by `1/z` and requires finite inverse moments, which rules out a zero-mean Gaussian perturbation. For Rademacher coordinates, direct and inverse multiplication happen to coincide numerically, but that does not make Gaussian-`z` MeZO identical to classical inverse-perturbation SPSA.

Nor is each two-point estimate an exact gradient. As `ε → 0`, MeZO's expression approaches the rank-1 reconstruction `zzᵀ∇L`; one draw still does not equal the full gradient. Useful gradient estimates come from the estimator's expectation, averaging, and the method's assumptions—not from exactness of each rank-1 draw.

### MeZO and MeZO-SVRG

Malladi et al., “Fine-Tuning Language Models with Just Forward Passes” (**arXiv:2305.17333v3**), introduce MeZO's in-place ZO-SGD: a random seed is retained and perturbations are regenerated on demand instead of storing a full perturbation vector. Optional whole-matrix perturbation can still add memory as large as the largest matrix.

The paper reports fine-tuning a 30B-parameter model on one A100 80 GB where Adam backpropagation fits only a 2.7B model, experiments up to 66B, up to 12× memory reduction, and performance within 1% of backprop fine-tuning on 7 of 11 OPT-13B tasks. It also reports compatibility with LoRA/prefix tuning and non-differentiable objectives. These are **pretrained-model fine-tuning results**, not evidence of competitive Transformer pretraining from scratch.

Gautam et al., “Variance-reduced Zeroth-Order Methods for Fine-Tuning Language Models” (**arXiv:2404.08080v1**), add SVRG-style control variates and full-batch snapshot corrections to reduce MeZO's small-batch instability and prompt dependence. The paper reports models up to 7B, “up to 20% increase in test accuracies” over MeZO (the paper's wording, not a universal 20-point gain), often half as many GPU-hours to MeZO's peak accuracy, and at least 2× memory savings for the considered autoregressive models. The implementation repository is **Apache-2.0**, distinct from MeZO's **MIT** license.

### EGGROLL and hyperscale evolution strategies

Sarkar et al., “Evolution Strategies at the Hyperscale” (**arXiv:2511.16652v2**), use structured low-rank weight perturbations and batched evaluation to reduce storage and improve arithmetic intensity relative to dense population perturbations. Individual low-rank search directions do not make each gradient estimate exact; the aggregate update can still have high rank.

The paper reports up to approximately 100× training-speed improvement for billion-parameter models at large populations and up to 91% of pure batch-inference throughput. Its from-scratch pretraining evidence is much narrower than its broad claims: a custom int8, 6-layer/256-wide GRU (“EGG”) on character-level minipile reaches 3.40 versus 3.58 bits/byte for the paper's backprop Transformer comparison, at roughly 180× the backprop GPU-hours and population `2^20 = 1,048,576`.

The RWKV-7/GRPO wording needs the same qualification. The abstract calls EGGROLL **competitive with GRPO** for post-training reasoning, not universally superior. The paper presents specific RWKV-7 fine-tuning experiments—for example, 35% versus 23% validation accuracy for GRPO on the 1.5B countdown setting at equal hardware and wall clock—and a 14B RWKV-7 fine-tune for which GRPO was infeasible because of optimizer memory. These are authors' results in particular setups, not a general RWKV-7/GRPO equivalence or a Transformer-pretraining result, and none was reproduced here.

### Weight and activation perturbation

Weight-space ZO methods perturb parameters and evaluate the induced loss change. Activation or node perturbation instead injects noise into hidden activations and uses the resulting loss change to construct an update. Dalm, van Gerven, and Ahmad, “Node Perturbation Can Effectively Train Multi-Layer Neural Networks” (**arXiv:2310.00965v8**), also call this activity-perturbed forward gradients and describe a two-forward-pass, derivative-free construction. Earlier node-perturbation work cited there required two to three orders of magnitude more training cycles than backpropagation in some settings.

Classical ZO theory still predicts dimension- and variance-related costs. Low-rank structure, variance reduction, and activation perturbation are ways to mitigate those costs, not a general proof that forward-only training scales like backpropagation. No fetched primary source in this note establishes competitive frontier-scale Transformer pretraining from scratch with ZO.

## 3. DUST: forward-only pretraining (PR #7)

Dahal, Mandal, Gülbahar, and Vegesna, “Dust: Pretraining Transformers Without Backpropagation” (Q Labs, October 2026), present DUST as a zeroth-order activation/node-perturbation method. It perturbs activations independently at every token, making each token a **virtual** population member whose evaluations can be processed in parallel. Credit assignment then converts loss differences into layer updates. This differs from weight-space evolution strategies, which perturb parameters and evaluate population members separately.

The paper's reported results are regime-dependent:

- At 100k and 1M tokens, DUST ends below tuned backprop loss from a few hundred and roughly a thousand draws respectively.
- At 10M tokens the fitted population limit is just above backprop. At 20M tokens the ladder is still falling at 16k draws; a power-law fit gives **4.431** (95% interval 3.89–4.58), below backprop's **4.633**, but the authors correctly treat this as a loosely constrained extrapolation rather than a measured limit.
- The claimed 10³–10⁴× efficiency advantage over a Transformer implementation of EGGROLL from 1M tokens upward is an **extrapolation from fitted ladders**, not a direct measurement at that factor.
- The paper reports that a 243M-parameter model outperforms a 120× smaller model at most tested population sizes, challenging the assumption that larger models necessarily require larger ZO populations.

**Adam caveat corrected.** The 1M-token Adam ladder does not support saying that DUST simply trailed backprop. Figure 3 fits DUST's limit at **5.248** (95% bootstrap interval 5.168–5.304), below backprop's **5.361**. The paper says DUST's estimate “already works with modern optimizers,” while noting that those optimizers were designed for backprop gradients. This remains a fitted-limit result at a particular token budget, not proof of universal Adam compatibility.

The minimal `qlabs-eng/dust` implementation preserves the paper's estimator and tuned defaults while omitting some execution optimizations. It uses an 8-layer, 512-wide Transformer, sequence length 2,048, batch size 8, FineWeb 1M/10M budgets, a fixed BPE-4096 tokenizer, and populations 256/1024/4096/16384. A backprop-SGD baseline is included for comparison. All results above remain the paper's claims; no training was run for this archive.

## 4. Track 3: step efficiency rather than wall-clock speed (PR #11)

The nanoGPT speedrun's Track 3 fixes the dataset, architecture, and batch size and seeks the fewest optimizer steps to validation loss below 3.28. Its statistical rule for `n` non-cherry-picked runs is

```text
(3.28 − mean_loss) · √n ≥ 0.004
```

with σ = 0.0013 and a one-sided significance requirement. Optimization algorithms, schedules, and initialization may change; wall-clock cost is intentionally allowed to be high.

The pinned baseline uses FineWeb shards under `fineweb10B/`, 10,485,760 validation tokens, a global batch of 524,288 tokens, sequence length 1,024, and a 12-layer/768-wide model. The listed tuned Muon + auxiliary AdamW baseline, result #36, reaches the target in **3,250 steps**.

### Microbatch accounting caveat

A recorded Track-3 “step” is an **optimizer step**, not necessarily one literal forward-backward pass. The pinned trainer sets `batch_size = 8·64·1024` and `mbs = 64`. On the record #46 **2×A40** setup, each rank receives four microbatches and executes **four `.backward()` calls before one optimizer step**—eight microbatches globally across the two ranks. On eight ranks the same global batch would instead give one microbatch per rank.

This setup-dependent accounting must be stated alongside the benchmark's “no more than one forward-backward pass per step” wording. It should not be silently rewritten as a single-pass-per-recorded-step result; upstream clarification of that wording remains open.

### Recomputed record #46 EMA and raw crossings

Record #46 was merged by upstream PR #328 at **`aa72e21ceaa40f583af6df4b03593628e7d84777`** (head `a855e31119d7085f8478237942a442c999e29f73`). Recomputing from all eight shipped logs gives:

| Readout | Step | Mean loss over 8 seeds | `(3.28 − mean) · √8` | Result |
|---|---:|---:|---:|---|
| Tail-EMA `val_ema_loss` | 2,685 | 3.278630 | 0.003875 | fails |
| Tail-EMA `val_ema_loss` | **2,690** | **3.278329** | **0.004727** | passes |
| Raw `val_loss` | 2,730 | 3.278736 | 0.003574 | fails |
| Raw `val_loss` | **2,735** | **3.278345** | **0.004681** | passes |

Thus **2,690 is the formal Tail-EMA crossing and 2,735 is the raw crossing of the same runs**. At step 2,690 the raw mean is 3.282428 and therefore does not pass; for seed 0, raw loss is 3.28208 versus EMA loss 3.27795.

The eval-only readout starts at step 2,400, excludes the token embedding, uses EMA horizon τ = 150, and evaluates `θ_eval = 0.4·θ + 0.6·EMA(θ)`. It changes validation weights, not the training updates.

The winning stack is not vanilla Muon. It combines SOAP-style covariance preconditioning before Muon orthogonalization on hidden matrices, geometry floors/radial constraints, cautious weight decay, schedules and an EMA-Nesterov wrapper, initialization changes, and the Tail-EMA readout. Upstream itself says several components—including the attention SOAP trust gate, parts of the momentum cooldown, and some initialization choices—have not been independently shown to help.

### Step and wall-clock arithmetic

Against result #36, the simple step-count difference is **3,250 − 2,690 = 560 steps**, and `560 / 3,250 = 17.2%`, not 20.8%. This is a comparison of listed results, not a controlled same-hardware ablation. The record's own same-hardware A40 comparison uses the PR #321 baseline (2,755 → 2,690, or 65 steps), which is a different baseline.

For a rough per-step scale, the logs report about **3.68 s/step** on 2×A40, while the ANVIL2 Track-1 record reports 39.914 s over 1,194 trained steps, or about 0.0334 s/step on 8×H100. The ratio is approximately **110× per recorded optimizer step**, not three orders of magnitude. This is only an indicative cross-hardware comparison: hardware, microbatch accounting, schedules, and total step counts differ, so whole-run wall times should not be compared directly.

Other accepted baselines include Adam at 5,625 steps, Shampoo at 4,100, and SpectralDescent at 8,225. They illustrate why fewest steps and fastest wall clock are different objectives. Also, a record can validly cross 3.28 at fewer steps without being pairwise-significantly better than its predecessor; some upstream `(!)` entries carry exactly that caveat.

## 5. CIFAR-10 Airbench and Muon's experimental context (PR #13)

`KellerJordan/cifar10-airbench`, pinned at commit **`4c1b6d1e3889b037efadcfd5c0ea65b246592362`**, provides CIFAR-10 speedrun-style baselines targeting 94% or 96% accuracy on one 400 W NVIDIA A100 with `torch==2.4.1`.

| Target | Upstream-reported result | FLOPs | Script |
|---|---:|---:|---|
| 94% | **2.59 s**, 94.01% mean accuracy | 0.29 PFLOPs | `airbench94_muon.py` |
| 96% | **27.3 s**, 96.00% mean accuracy | 3.1 PFLOPs | `airbench96_faster.py` |

The 94% script reports 200 trials. These are upstream timings, not reruns for this archive. Airbench itself notes that it is no longer the fastest known 94% method: the linked `hiverge/cifar10-speedrun` README reports **94.02% in 1.98 s** on an A100 SXM4 80 GB with PyTorch 2.4.0. That separate claim and its logs were not audited, and the current global status of the 96% result was not verified.

The modded-nanogpt provenance says that **many Muon design choices were worked out experimentally during CIFAR-10 speedrunning**, after Jeremy Bernstein supplied a draft of “Old Optimizer, New Norm.” The choices include applying Nesterov momentum before orthogonalization, using a quintic Newton–Schulz iteration, choosing non-convergent coefficients to reduce iteration count, and running the iteration in bfloat16.

The pinned `airbench94_muon.py` corroborates the coefficients `(3.4445, -4.7750, 2.0315)`, three Newton–Schulz steps, bfloat16 execution, and flattening of convolutional filters before the update. This makes CIFAR-10 an important experimental proving ground for Muon; it does **not** justify saying that Muon was “born” there or that the benchmark was its exclusive origin.

## Contribution rights and reuse

See [PROVENANCE.md](PROVENANCE.md) for the standard rights statement, upstream license notices, exact pins, and unresolved verification limits.
