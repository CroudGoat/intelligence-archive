# Model merging: task arithmetic, interference resolution, and coefficient search

*Original synthesis for the Intelligence Archive, 2026-12-21. No upstream code, weights, or model artifacts are vendored; the worked example at the end links to weights hosted elsewhere. See `PROVENANCE.md` for sources, licenses, and verification limits.*

Model merging combines several fine-tunes that share a common base into a single checkpoint of the same size, without further training. The unit of composition is the **task vector** `T_i = W_donor_i - W_base`: the weight delta a fine-tune learned relative to its base. The general form is

```
W_merged = W_base + sum_i lambda_i * T_i
```

Everything in this topic is a choice of how to pick the coefficients `lambda_i` and how to preprocess the `T_i` so that donors interfere as little as possible. Merging only makes sense for donors derived from the same base (same architecture and initialization lineage); deltas from unrelated bases do not live in a shared coordinate system.

## Method map

| Family | Core idea | Representative source | Qualification |
| --- | --- | --- | --- |
| Model soups | Average fine-tunes of one base; greedy soup adds a model only if validation improves | Wortsman et al., arXiv:2203.05482 | Originally hyperparameter-sweep siblings, not independently developed community models |
| Task arithmetic | Add scaled task vectors to compose capabilities; negate to remove one | Ilharco et al., arXiv:2212.04089 | A single global scale per vector; no interference handling |
| TIES-Merging | Trim small delta entries, elect a sign per parameter, average only sign-agreeing entries | Yadav et al., arXiv:2306.01708 | Trimming density and sign election are extra hyperparameters |
| DARE | Randomly drop a fraction `p` of delta entries, rescale survivors by `1/(1-p)`; composes with TIES | Yu et al., arXiv:2311.03099 | Stochastic; seed and drop rate belong in the recipe |
| SLERP / NuSLERP | Interpolate two checkpoints along a spherical arc instead of a straight line; NuSLERP normalizes task vectors first, optionally row-wise | mergekit implementations | Two-model operation; per-layer or per-module `t` schedules are common in practice |
| FrankenMoE / passthrough | Compose donors structurally: layer ranges from different models, or whole donors as routed MoE experts | mergekit passthrough and MoE recipes | Not weight arithmetic; MoE variants grow total parameters and need a router |
| Evolutionary recipe search | Search merging coefficients (and optionally layer-wise structure) against a fitness set | Akiba et al., arXiv:2403.13187; EvoGM, Jiang et al., arXiv:2605.29295 | Fitness-set overfitting is the central risk; search cost is real compute |
| In-the-wild merging | Merge community fine-tunes of a public base at increasing donor counts | Hitit et al., arXiv:2511.21437 | Reports pure task arithmetic as the only method that consistently beat the base in that setting |
| Breadcrumbs | Trim both tails of each task vector: tiny entries and large outliers | Davari and Belilovsky, arXiv:2312.06795 | Two trimming hyperparameters; composes with TIES |
| Model stock | Set the soup interpolation weight from task-vector geometry (pairwise cosines) instead of a sweep | Jang et al., arXiv:2403.19522 | Same-task fine-tunes (the soup setting), not diverse community donors |
| Permutation alignment | Permute hidden units of one model into another's basin before averaging | Ainsworth et al., arXiv:2209.04836 | For independently trained models; same-base fine-tunes usually skip this because they never left the base's coordinates |

## Why merging works, when it breaks, and what it predicts

Model merging rests on two conditions and one allocation. The conditions decide whether weight arithmetic is meaningful at all; the allocation decides what the merged model becomes. Most method differences reduce to how, and at what resolution, a method adjusts the allocation while staying inside the conditions.

### Condition 1: a shared coordinate system

Weight averaging is not generally valid. Independently trained networks can compute similar functions with hidden units in different orders, and their naive average can be far worse than either. The conjecture that permutation alignment restores a single basin (Entezari et al., arXiv:2110.06296) is proven only for one hidden layer and a single input; permutation search itself fails on deep networks, and there are non-SGD solutions that are not linearly mode connected under any permutation (Ainsworth et al., arXiv:2209.04836). Connectivity is a product of optimization bias, not of architecture, so "align the permutations and merge anything" is not an available claim.

Fine-tunes of one pretrained checkpoint are different. Fine-tunes from the same pretraining show no loss barrier between them, while models trained from the same random initialization do (Neyshabur et al., 2020), and from random initialization weight disentanglement does not exist at all, so task arithmetic falls to chance (Ortiz-Jimenez et al., arXiv:2305.12827, §6.2). Pretraining creates both the coordinate system and the disentanglement; merging only ever spends that inheritance. The practical preconditions follow: same architecture, same tokenizer and vocabulary layout, same base lineage, and key-layout alignment before extraction when donors differ in structure (for example `model.*` versus `model.language_model.*` in multimodal variants).

### Condition 2: staying inside the basin

A shared base is only half of the requirement. The other half is displacement size. Scaling a task vector beyond α=1 measurably increases disentanglement error (Ortiz-Jimenez et al., arXiv:2305.12827, Fig. 3), fine-tunes from one initialization can still land in separate basins (Juneja et al., arXiv:2205.12411, BERT on MNLI/QQP/CoLA), and donor training length is a first-order variable: expert merging quality peaks around 256 training steps and degrades by about 3% (full fine-tuning) to about 17% (LoRA with TIES) at 2,048 steps (Horoi et al., arXiv:2506.14126). DARE's premise is likewise small deltas (SFT deltas within about 0.002); continued-pretraining deltas around 0.03 break it (Yu et al., arXiv:2311.03099). A donor trained longer and harder is not a stronger donor; past a point it is a donor leaving the region where arithmetic works.

The sharpest measurement of this condition is distance from base. In the in-the-wild study of Hitit et al. (arXiv:2511.21437; 4 bases, 12 community fine-tunes each, 16 benchmarks), task arithmetic, TIES, and model stock keep the merged update norm ‖Δ‖₂ mostly below 50, while Iso-C and TSV-M reach 100–300 and degrade in strong correlation with that distance. This is correlation across methods, not a controlled causal test: no study we found holds merged distance fixed and varies only the method. We therefore state the distance budget as a falsifiable hypothesis, not a law: if merged distance is constrained to what plain averaging produces, interference-removal and subspace methods should stop degrading in the wild; if they still degrade at equal distance, the budget explanation is wrong.

### The allocation: shared versus donor-specific components

Inside the basin, merging is an allocation problem. Split each task vector into a component shared across donors and a donor-specific component. In a plain sum the shared component grows proportionally to the donor count N while donor-specific components, pointing in unrelated directions, grow only as √N. This asymmetry is a theorem, not a metaphor: under averaging, donor-specific singular values decay as O(1/√N), and the shared-to-specific ratio diverges as Ω(√N) under summation in a way no global coefficient α can undo (Skorobogat et al., arXiv:2506.16506, §3.1). Empirically, task arithmetic accuracy on ViT-B/32 falls 69.7% → 65.0% → 60.3% as tasks grow 8 → 14 → 20, and lifting the small singular values recovers 83.1% / 75.8% / 66.4% (same source). Two consequences follow. First, the coefficient sum is not a normalization detail: it selects how far the shared component is amplified, and the optimal sum should be governed by donor angles (the shared fraction) rather than donor count — near 1 for same-task soups, around 2 for heterogeneous experts (learned coefficient sums in AdaMerging, arXiv:2310.02575, and evolutionary merging, arXiv:2403.13187, both land near 2). This angle-dependence is a prediction; a direct measurement of optimal sum against N and angle does not exist yet. Second, "more donors help" and "more donors hurt" are both measured and do not contradict each other, because they use different criteria. General performance improves monotonically with N in the wild (Hitit et al.: base beaten in 100% of Qwen merges at N ≥ 6, average gain under one point), while expert retention degrades monotonically with N (Yadav et al., arXiv:2410.03617: retention 0.68 → 0.42 on 8B models, method differences vanishing at 64B). Merging buys shared-component amplification with donor-specific dilution; whether that trade is good depends on which criterion the merge is for. Under equal-weight normalization the general-performance gain saturates in a 1/k form, L = L_* + B·N^(−β) + A₀·N^(−γ)/(k+b) (Wang et al., arXiv:2509.24244), and weak donors still contribute — in Hitit et al. most single donors do not beat their base at all — which plain smoothing does not explain and amplification asymmetry does.

### Why the best method reverses between settings

Interference-removal methods assume that collisions measured in weight space proxy collisions in function space. That proxy is weaker than the method names suggest. Sign conflicts occur at similar rates within one task as across tasks and rise mechanically to about 80% as the kept fraction grows (Yadav et al., arXiv:2306.01708, Appendix §B.3–B.4), so conflict rate is not evidence of semantic opposition. Near-orthogonal task vectors can still destroy each other's capabilities when their magnitudes differ by 4–5×, so orthogonality is not non-interference. Across 28 candidate indicators, leave-one-task-out correlation with merge success reaches only 0.33–0.57, with subspace overlap and gradient alignment the only consistently useful signals (Zhou et al., arXiv:2601.22285). No single weight-space statistic currently certifies a merge in advance.

The reversal between controlled and in-the-wild settings then has a mechanism. Where donor roles are separated and evaluation is per-domain, trimming, sign election, and subspace methods preserve directions that correspond to real capabilities, and they win. Where roles overlap, the same operations block the cancellation that keeps plain averaging near the base, inflate the merged distance, and break Condition 2 — which is Hitit et al.'s own explanation for TIES plateauing near +0.17 points and subspace methods reaching 0% success at N=12 in the wild, while a homogeneous control (three mathematics and three medicine experts, merged at N=6) loses almost nothing. Alternative explanations remain open and should be stated with the result: fixed hyperparameters per method (TIES at λ=0.1, top 10%), a general-benchmark evaluation without chat templates that measures capability preservation rather than donor expertise, a donor pool where most checkpoints start below base, normalization asymmetries between methods, and the CLIP/T5-to-LLM domain gap for subspace methods. A related hypothesis from the same evidence: what interference-removal methods share is less direction selection than magnitude preservation after selection (DARE's rescaling, TIES's disjoint mean, breadcrumbs' two-tail mask with rescaling), so normalizing donor norms before removal should help in heterogeneous pools. That, too, is untested directly.

### Coefficient search is learning in a small subspace

Searching coefficients is training restricted to the span of the task vectors, and whether its gains survive held-out evaluation tracks the ratio of search freedom to fitness signal. With a 1,069-item fitness set and a separate 250-item test, evolutionary merging kept large gains held-out (MGSM-JA best single 30.0 → 52.0 → 55.2) while adding layer-group freedom bought nothing, so the simplest 6-freedom configuration was adopted (Akiba et al., arXiv:2403.13187). With label-free signal at scale, 1,248 layer-wise coefficients produced the largest jump and generalized to unseen tasks (AdaMerging, arXiv:2310.02575: 71.1% task-wise → 80.1% layer-wise on ViT-B/32, against 69.1% for task arithmetic). EvoGM (arXiv:2605.29295) searches donor coefficients only, on 200-item fitness sets. No direct measurement of fitness size against generalization gap exists yet, so the ratio claim is an inference from these points, not a curve. The worked example below sits at the small-signal end: a 110-item fitness set, roughly a tenth of Akiba et al.'s, where the fitness gain (0.603 → 0.764) shrank to within noise on a separate 180-item test (79.4% vs 77.8%), and search also selected shorter outputs (mean about 1,834 vs 3,180 tokens) — behavior the fitness set rewarded, intended or not.

Read this way, the coefficient-granularity ladder — global scale, per-donor, per-layer or per-module, per-parameter masks, structural choice — is increasing spatial resolution for adjusting the shared/specific allocation. Each rung pays only when the available signal clears its freedom; below that threshold it buys fit, not capability. Nothing in the literature supports climbing the ladder by default, and at 64B scale the rungs stop differing measurably at all (Yadav et al., arXiv:2410.03617).

### Predictions this account makes

1. At equal merged distance from base, in-the-wild method differences shrink, and distance-constrained TIES/subspace methods stop degrading.
2. In one donor pool, general-average score improves and expert retention degrades as N grows; a pool where both move together bounds the asymmetry's applicability.
3. The optimal coefficient sum tracks mean donor cosine, approaching 1 as donors align, more strongly than it tracks N.
4. Switching evaluation from per-domain to general-average weakens the correlation between weight-space conflict statistics and merge success in the same pool.
5. At fixed fitness size, held-out gain is an inverted U in search freedom (per-donor → per-layer), and the optimum moves up as fitness size grows.
6. Donor-norm normalization before interference removal improves heterogeneous and magnitude-imbalanced pools.

## Worked example: Baphomet-1.0 / 1.1-4B

One public, fully specified instance of the two simplest points in the space above: uniform task arithmetic, then the same donors with coefficients found by evolutionary search. Base `Qwen/Qwen3.5-4B`, eight community fine-tune donors, merged with [GoatMerge](https://github.com/CroudGoat/GoatMerge). Weights are hosted on Hugging Face ([1.0](https://huggingface.co/CloudGoat/Baphomet-1.0-4B), [1.1](https://huggingface.co/CloudGoat/Baphomet-1.1-4B)), not vendored here; recipes are `recipe-baphomet-1.0.yaml` and `recipe-baphomet-1.1.yaml`.

Donors: `InternScience/Agents-A1-4B`, `Jackrong/DeepSeek-V4-Pro-Qwen3.5-4B`, `empero-ai/Qwen3.8-4B-Distill`, `Jackrong/Qwopus3.5-4B-Coder`, `Jackrong/Qwopus3.5-4B-v3`, `BAAI/AREX-Turbo`, `TokenRhythm/NeoHorse-1-4B` (keys converted from `model.*` to `model.language_model.*` before extraction), `allenai/tmax-4b`.

**1.0 (uniform).** `lambda_i = 0.1375` for all eight donors, sum 1.10, `linear` with `density=1.0`, `normalize=true`, `rescale=true`. Small-sample evaluation under identical prompts/settings for base and merge: MMLU-Pro 71.3% -> 77.5% (n=80), GPQA-Diamond 42.0% -> 58.0% (n=50), BFCL non-live 96.0% -> 98.0% (n=50). Indicative only.

**1.1 (searched).** Same base and donors; per-donor coefficients from an EvoGM-style evolutionary search (dual MLP generators over winner/loser splits, `lambda_i in [-1, 1]`, about 13.7 kernel-hours on Kaggle T4x2). The search concentrated weight on three donors: `empero-ai/Qwen3.8-4B-Distill` 0.590, `Jackrong/Qwopus3.5-4B-v3` 0.297, `Jackrong/DeepSeek-V4-Pro-Qwen3.5-4B` 0.204; the other five are at most 0.032, one slightly negative. Sum of coefficients about 1.139. On the 110-item fitness set used for selection, score rose 0.603 (1.0 coefficients) -> 0.764 (1.1), which is optimistic by construction. On a separate 180-item paired test (MMLU-Pro / GPQA-Diamond / BFCL non-live), 1.1 scored 79.4% against 77.8% for 1.0 and 70.0% for the base; the 1.1-over-1.0 gain is within noise at this sample size and is not claimed as significant. The searched merge also produced shorter outputs on that test (mean about 1,834 vs 3,180 tokens), an example of coefficient search selecting for behavior the fitness set rewards, intended or not.

### The rest of the same author's merge catalog

The same account's other public merges cover most rows of the method map above. All are listed for completeness; benchmark status varies and is stated per model. Weights live on Hugging Face under [CloudGoat](https://huggingface.co/CloudGoat), not in this archive.

| Model | Base | Method | Notes |
| --- | --- | --- | --- |
| [Mephisto-4B-0725](https://huggingface.co/CloudGoat/Mephisto-4B-0725) | Qwen3.5-4B | DARE-TIES | `Agents-A1-4B` at density 1.0 plus `allenai/tmax-4b` at weight 0.7, density 0.3, on the hypothesis that tool-calling is localized while conversational ability is diffuse. JGLUE average 80.34% vs 80.67% for Agents-A1 alone (n=300 per task); GAIA Level 1 unchanged at 12/53 |
| [AgentHorse-4B](https://huggingface.co/CloudGoat/AgentHorse-4B) | Qwen3.5-4B lineage | SLERP, per-module `t` | `InternScience/Agents-A1-4B` with key-aligned `TokenRhythm/NeoHorse-1-4B`; attention and MLP get different `t` schedules. No benchmark on card |
| [Mephisto-1.0-4B](https://huggingface.co/CloudGoat/Mephisto-1.0-4B) | Qwen3.5-4B | SLERP x2, then DARE-TIES | Two pairwise SLERP fusions (Qwopus v3 + Coder; AREX-Turbo + Agents-A1) merged again with DARE-TIES. Benchmarks in progress |
| [Mephisto-1.5-4B](https://huggingface.co/CloudGoat/Mephisto-1.5-4B) | Qwen3.5-4B | NuSLERP + DARE-TIES + passthrough | Three stages: reasoning/code NuSLERP, three-way agent DARE-TIES at density 0.5, then layer-range passthrough (base layers 0-15, agent stage 16-23, reasoning stage 24-31). Benchmarks in progress |
| [Orythos-9B](https://huggingface.co/CloudGoat/Orythos-9B) | Qwen3.5-9B | DARE-TIES, per-layer weights | `empero-ai/Qwythos-9B-Claude-Mythos-5-1M` plus `ornith-ai/Ornith-1.5-9B`, density 0.2, per-layer weights (about 0.70-0.78 / 0.22-0.30) chosen by a statistical router over task-vector cosine, stable rank, and norms. HumanEval pass@1 89.0% as reported on card |
| [Qwen3.5-0.8B-JP-RoMM-Merged](https://huggingface.co/CloudGoat/Qwen3.5-0.8B-JP-RoMM-Merged) | Qwen3.5-0.8B | SLERP, per-layer `t` | Author's Japanese fine-tune with `Holy-fox/Qwen3.5-0.8B-JP`; per-layer `t` in about 0.43-0.57 from the same routing idea. No benchmark on card |
| [LFM2.5-1.2B-FusionJP](https://huggingface.co/CloudGoat/LFM2.5-1.2B-FusionJP) | LFM2.5-1.2B | NuSLERP, row-wise | `LiquidAI/LFM2.5-1.2B-JP-202606` plus `LiquidAI/LFM2.5-1.2B-Thinking`, equal weights. No benchmark on card |
| [Qwen3-Hydra-12B](https://huggingface.co/CloudGoat/Qwen3-Hydra-12B) | Qwen3-4B-Instruct-2507 | FrankenMoE | Structural composition rather than weight arithmetic: four 4B donors become routed experts with prompt-described gate modes. Total parameters grow, unlike the merges above |

The extracted task vectors behind Baphomet are also published as [Qwen3.5-4B-Finetune-Models-Task-Vectors](https://huggingface.co/CloudGoat/Qwen3.5-4B-Finetune-Models-Task-Vectors), which makes the uniform and searched merges above reproducible without re-downloading every donor.

## Evaluation guidance

A merge report that others can build on should state:

1. base identity (exact repo and, ideally, a weight fingerprint) and each donor's identity and license;
2. the full coefficient vector and its sum, plus any trimming, dropping, sign election, normalization, or rescaling, with seeds;
3. whether coefficients were hand-set or searched, and if searched, the fitness set size, search budget, and whether reported scores come from the selection set or a held-out set;
4. base and best-single-donor scores under identical conditions, not only the merged score;
5. sample sizes next to every percentage, and output-length or truncation behavior when generation is involved;
6. key-layout conversions or other donor-specific surgery needed before extraction.
