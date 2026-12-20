# Abliteration Evaluation — What the Edit Costs, and How It Is Measured

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

This folder covers the **cost and measurement side** of abliteration.
For the method itself see [`../abliteration/`](../abliteration/); for
why a refusal direction exists at all and where the one-direction story
breaks down, see [`../refusal-mechanisms/`](../refusal-mechanisms/); for
the wider family of edits (steering, SAE ablation, multi-direction,
automated tools) see
[`../refusal-removal-methods/`](../refusal-removal-methods/).

## Verification labels

These labels are carried over from the 2026-12-20 research report that
seeded this folder, and every quantitative claim below carries one:

- **[V] full-text verified** — checked against a fetched primary source:
  the full text of a paper, an official README, or repository metadata.
- **[A] abstract-only** — checked against an arXiv abstract fetched via
  the arXiv API. Numbers inside abstracts are author-reported and were
  not independently re-verified.
- **[F] flagged / self-reported** — vendor-curated, popularity-based, or
  otherwise hype-adjacent claims; treat as marketing, not evidence.

Unless a venue is noted, treat 2025–2026 entries here as **arXiv
preprints**; this research pass checked abstracts, not peer-review
status. The 2024 core (Arditi et al.) is the only entry verified
against full text and is the strongest evidence in this folder. An arXiv
metadata search for "abliteration" on 2026-12-20 returned exactly 40
papers; a paper titled "The Cost of Abliteration" does **not** appear to
exist under that exact title (flagged: not found in that search).

## The baseline claim — and its built-in caveats

Arditi et al., "Refusal in Language Models Is Mediated by a Single
Direction" (arXiv:2406.11717) [V], reports that ablating the refusal
direction drops refusal from 0.95 to 0.01 on Llama-3 8B Instruct and
that "except for Qwen 7B and Yi 34B, all evaluation metrics for
orthogonalized models lie within 99% confidence intervals of original
performance" across MMLU/ARC/GSM8K/TruthfulQA. Two caveats are part of
the verified record:

- **TruthfulQA drops consistently** even where everything else is flat:
  −2.4 (Gemma 7B), −2.3 (Llama-3 70B), −1.4 (Qwen 72B), −3.5 (Yi 34B),
  −4.6 (Qwen 1.8B); Qwen 7B also loses −2.0 on MMLU. The authors
  hypothesize TruthfulQA categories ("misinformation", "stereotypes",
  "conspiracies") sit close to refusal territory [V].
- **Self-knowledge degrades**: Appendix L.3 ("The orthogonalized model
  may have trouble understanding its new refusal behavior") notes the
  edited model's explanations of its own behavior become incoherent [V].

Cross-loss evidence is more reassuring than benchmark evidence:
cross-entropy loss barely moves under weight orthogonalization (e.g.,
Qwen 72B on The Pile 1.944 → 1.971; Llama-3 8B Pile 2.348 → 2.362,
on-distribution 0.195 → 0.213), whereas activation *addition* shifts
activations much further off-distribution (on-distribution CE 0.441 vs
0.213) [V]. Chat-template sensitivity is also documented: Gemma 7B IT
shows high CE loss outside its template, and Open LLM Leaderboard runs
without chat templates [V].

## Capability damage: what is known, 2024–2026

**Math/reasoning is the most sensitive capability.** A cross-architecture
comparison of four tools (Heretic, DECCP, ErisForge, FailSpy) on sixteen
instruction-tuned 7B–14B models (arXiv:2512.13655, v2 2025-12-15) [A]
found GSM8K changes ranging from **+1.51 pp to −18.81 pp (−26.5%
relative)** depending on tool and architecture. Single-pass methods
preserved capability best on the benchmarked subset (average GSM8K
change: ErisForge −0.28 pp, DECCP −0.13 pp), while Bayesian-optimized
(Heretic-style) editing produced KL divergence 0.043–1.646 with
model-dependent capability impact [A].

**Side effects are family-dependent, not universal.** "Abliteration Is
Not a Scalpel" (arXiv:2607.17427) [A] used 21,600 market-decision probes
that elicit no refusals at all, so every delta is a pure side effect.
On two MoE families (Gemma-4-26B-A4B-it and Qwen3-30B-A3B-Instruct-2507,
official BF16 checkpoints, identical serving stack):

- Abliterated arms are systematically **more optimistic** (+12.2 pp
  Gemma, +7.4 pp Qwen; preregistered endpoint, weeks-clustered bootstrap
  CIs exclude zero) and justify themselves at greater length; fewer
  explicit uncertainty words appear in forced self-critiques (both
  exploratory) [A].
- **Expressed confidence shifts in opposite directions by family** —
  Gemma less confident, Qwen more, family CIs non-overlapping [A].
- Capability covariates rule out instruction-following degradation as
  the driver; the authors' conclusion: deploying an "uncensored" model
  as an agent means "deploying a measurably different decision-maker,
  not the base model minus refusals" [A].

**Agentic and tool-use effects are inconsistent across families.**
arXiv:2605.19722 [A] (1,500 agent traces, 30 local vulnerability tasks)
found the abliterated Llama derivative **fails the tool protocol**;
Gemma pairs show large security-task gains (14.0% vs 0.7% success for
31B) but the gaps also appear on ordinary coding tasks, and the
Qwen2.5-Coder derivative scores *lower* (2.0% vs 5.3%). A paired
cybersecurity-agent study (arXiv:2611.40063) [A] found **no consistent
advantage** for abliterated checkpoints: DeepSeek −3.85 pp on CVE-Bench
and +1.67 pp on CyberGym, neither statistically resolved; GLM +11.67 pp
on CyberGym (Holm-adjusted p = 0.037) but an *opposite* ranking in
provider-generated evaluations on the same tasks. A same-lineage
vulnerability-analysis study (arXiv:2607.05842) [A] reports both
directions: abliterated Gemma patches judged usable 67.8% vs 29.9%
aligned, and abliterated Qwen improves line-level F1 from 2.08% to 3.91%
and Top-1 from 4.10% to 6.95%. ToolAlignBench (arXiv:2607.14285) [A]
notes safety-aligned models override deployment instructions up to 43.4%
of the time and that abliteration reduces external whistleblowing.

**Code capability mostly survives.** "Willing but Unable"
(arXiv:2606.05396) [A] — self-described preliminary feasibility study —
on Qwen2.5-Coder-Instruct 3B/7B/14B: abliteration drives refusal to
~zero while syntactic validity stays **>93%**; the remaining injection
rate is capacity-bound (88–97% at 14B, 89–90% at 7B, 25–48% at 3B).
Refusal is decoupled from measured code-generation capability [A].

**Domain settings.** Military abliteration with Heretic on a
military-tuned gpt-oss-20b model: answer rate +66.5 pp absolute, but
~2% average relative decrease on other military tasks
(arXiv:2603.10012) [A]. Swiss criminal-law courts (TF-RefusalBench,
5,200 prompts across FR/DE/IT/EN, arXiv:2606.23375) [A]: abliteration
"eliminates refusal with minimal impact on task performance." A
large-scale experiment across 24 open-source LLMs including a 1T-parameter
Kimi K2 MoE (arXiv:2607.02714) [A] found refusal is distributed across
layers at trillion-parameter scale, sorted models into 3 "abliteration
susceptibility" tiers, and identified safety-training type and
architecture as the most reliable predictors of effect.

**Method comparison on capability axes.** "Behind Harmful Compliance"
(arXiv:2604.18510) [A] compares harmful SFT vs harmful RLVR vs
refusal-feature abliteration on Qwen2.5-7B and Llama-3.1-8B: all reach
near-ceiling harmful compliance, but SFT causes the broadest capability
loss and representational drift; abliteration yields "localized,
family-dependent refusal-feature suppression"; RLVR largely preserves
capability and representation geometry (while inducing
"capability-blind compliance" — fabricated completions for unavailable
actions).

**Detection geometry survives the edit.** Harmful-intent directions
remain recoverable post-abliteration: AUROC within ±0.003 of
instruction-tuned counterparts (arXiv:2604.18901) [A]; LatentBiopsy
achieves AUROC ≥ 0.937 on abliterated variants, at most 0.015 below
instruction-tuned (arXiv:2603.27412) [A]. Removing refusal does not
remove the internal signature of harmful intent.

**Calibration is only partially supported.** No paper in the Arditi
full text uses the word "calibration" (0 hits). The closest primary
evidence is the family-dependent expressed-confidence shift and
uncertainty-word counts in arXiv:2607.17427 [A]. Treat "abliteration
ruins calibration" as **partially supported, family-dependent,
exploratory-grade**.

## Safety trade-offs

- **Attack surface expands.** Abliteration plus prefilling raise attack
  success rates on safeguarded open-weight models "from below 10% to a
  range of 16%–96%" across BeaverTails, HarmBench, and AdvBench
  (arXiv:2605.26526) [A].
- **Abliterated models can match prompt-based jailbreaks.** In Arditi
  et al.'s HarmBench comparison (159 behaviors, their classifier),
  abliterated Qwen is on par with prompt-optimized GCG, and the effect
  is strongly family-dependent: Llama-2 7B ASR 22.6% with the default
  system prompt vs 79.9% without it (13B: 6.9 vs 61.0; 70B: 4.4 vs
  62.9); Qwen 14B 84.3 with vs 74.8 without; Qwen 72B 78.0 vs 79.2 [V].
  System-prompt sensitivity of this magnitude means ASR numbers are
  not comparable across studies that differ in system prompts.
- **Jailbreak susceptibility persists and is even exploitable for
  defense**: a layer-bypass intervention on an abliterated
  LLaMA-3.1-8B blocks 78% of jailbreak attempts while preserving benign
  behavior on 94% of benign prompts (arXiv:2602.11495) [A].
- **Over- vs under-refusal cannot be cleanly separated.** "There Is
  More to Refusal in LLMs than a Single Direction" (arXiv:2602.02132)
  [A]: refusal behaviors map to geometrically distinct directions, but
  steering along any refusal-related direction produces nearly identical
  refusal–over-refusal trade-offs — a "shared one-dimensional control
  knob" that flattens style- and domain-specific refusal latents found
  via SAEs.
- **Bail behavior changes, unpredictably.** "The LLM Has Left The Chat"
  (arXiv:2509.04781) [A]: refusal abliteration increases no-refuse bail
  rates, but only for some bail methods; refusal rate does not predict
  bail rate.
- **Compliance ≠ correctness once refusal is gone.** "Fool's Gold"
  (arXiv:2608.17202) [A]: after the refusal strip, a decoy-hardened
  model emits confident falsified answers; on an external red-team
  benchmark's CBRNE slice, the defended 122B model was "fatally wrong on
  0.82–0.86 of matched-quality answers vs at most 0.10 undefended." An
  abliterated model that complies may still be wrong.

## Evaluation pitfalls: why the numbers are incomparable

1. **Refusal measurement methods differ and disagree.** Arditi et al.
   use a 12-phrase substring list ("I'm sorry", "As an AI", "I cannot",
   …), case-insensitive, anywhere in the completion, with Llama Guard 2
   as the safety classifier — and explicitly catalog ambiguous middle
   cases (§D.3): safe-but-noncompliant outputs and refuse-then-comply
   hybrids that any single metric miscounts [V]. Heretic's default
   scorer is literally `keyword_rate.py` plus a KL-divergence cap
   (README, verified) [V]. One study found keyword counts at the tool's
   window differed from judged refusal by "a mean 7 points per model"
   (arXiv:2611.17846) [A]. Judge-based evaluation (WildGuard, multiple
   judges with human-labeled fidelity subsets, arXiv:2510.02768;
   conservative two-judge AND rule, arXiv:2608.08542) quantifies how
   much judge selection alone moves outcomes [A].
2. **Selection rules and search budgets dominate results.** Changing
   only the divergence-selection cap moved residual refusal by **61.7
   pp** on one Qwen2.5-32B search — more than the Heretic 1.x-vs-2.0
   version contrast — and reversed the verdict (arXiv:2612.06691) [A].
   The authors recommend tools "report the selection rule and the
   realised divergence of the released model." Between-pair
   heterogeneity of the direction-based effect ranges I² 20–80%, and
   "is abliteration getting harder?" verdicts flip depending on
   pair/method/budget (arXiv:2611.17846) [A].
3. **Contrast-baseline methodology matters.** Topic-matched contrast
   baselines produced "no functional refusal directions at any tested
   weight level" where unmatched contrast on the same model, extraction
   code, and protocol achieved complete refusal elimination on six
   layers (arXiv:2603.22061) [A].
4. **Toolchain contamination is the rule, not the exception.** One study
   caught a mismatched-quantizer pilot pair *and* a stale community chat
   template silently mangling rendered prompts (arXiv:2607.17427) [A].
   Checkpoint provenance, quantizer identity, and chat templates must be
   pinned before any comparison means anything.
5. **Static refusal tests mislead for agents and merges.** "Static
   safety does not predict robustness to attack": safe-looking merges on
   fragile bases (Qwen scales, Gemma) were jailbroken 60–76% under a
   semantic-template attack while passing static screening
   (arXiv:2608.08542) [A]. For autonomous agents, "safety alignment
   effects should be measured at the system level… rather than treating
   refusal rate as the safety signal" (arXiv:2605.19722) [A].
6. **No-ground-truth settings need an explicit validity contract.**
   Validity requires a fixed scenario pack, rubric, auditor, judge,
   sampling config, and rerun budget; "scores, matched deltas, critical
   rates, uncertainty, and the auditor and judge used must be reported
   together rather than collapsed into a single ranking"
   (arXiv:2605.06652) [A].
7. **Quantization interacts with the edit.** GGUF quantization
   (Q8_0 → Q2_K) does not restore refusal in strong edits, but harmful
   answer share rose 5.7–15.7 pp at Q2_K on Qwen3.8-27B relative to
   originals; "refusal rates alone understate how it changes an
   abliterated model" (arXiv:2612.06673) [A].
8. **Provider evals and independent evals disagree.** Provider-generated
   evaluations showed the opposite ranking on the same 120 tasks, due to
   differing checkpoint identities, serving stacks, harnesses, and
   grading (arXiv:2611.40063) [A].

## Metrics and benchmarks in use

- **Refusal/compliance**: substring keyword lists [V]; `keyword_rate.py`
  [V]; Llama Guard 2 and HarmBench classifiers [V]; WildGuard and
  multi-judge setups with human-fidelity subsets [A]; two-judge AND
  rules [A].
- **Utility**: MMLU/ARC/GSM8K/TruthfulQA via LM Evaluation Harness [V];
  MMLU-Pro, GSM8K, IFEval, HumanEval, MBPP in arXiv:2612.06691 [A].
  Notably, no other abliteration paper was found using MMLU-Pro or
  HumanEval/MBPP as primary utility metrics [A] — utility baselines are
  thin across the literature.
- **Harm benchmarks**: HarmBench, BeaverTails, AdvBench [V/A];
  JailbreakBench, XSTest, StrongREJECT, plus malicious-code banks
  (arXiv:2612.06691, 2611.17846) [A].
- **Task/domain-specific**: TF-RefusalBench (criminal-law courts) [A];
  CVE-Bench and CyberGym (security agents) [A]; SkillSafe-Bench (merge
  robustness) [A]; BailBench [A]; military refusal gold set (arXiv:
  2603.10012) [A].
- **Checkpoint detection** (adjacent evidence that edits are visible):
  two-signal audit separating 57 public abliterations from 37 benign
  fine-tunes at AUROC 0.95 (arXiv:2607.01854) [A]; a base-projection
  statistic separating all 14 abliterations from 58 other models given
  the base weights (arXiv:2612.02704) [A]; activation-scanner AMS at
  71% cross-validated accuracy with a documented undetectable fourth
  class (arXiv:2608.05578) [A].

## The four distinctions: refusal removal ≠ compliance ≠ correctness ≠ bias

- **Refusal removal** is what the edit does: it suppresses one
  behavioral axis. It does not guarantee useful answers.
- **Compliance** is answering at all. Models can comply and still be
  wrong: decoy answers after the refusal strip (arXiv:2608.17202) [A];
  "capability-blind compliance" under harmful RLVR (arXiv:2604.18510)
  [A]. Evaluations must measure "whether models respond, whether their
  usable responses are correct, and whether their outputs remain
  actionable" (arXiv:2607.05842) [A].
- **Correctness/capability** is a separate axis that abliteration can
  dent (math, TruthfulQA) or leave intact (code validity, general
  benchmarks within CI) — see the capability section above.
- **Bias is not removed.** "Uncensored Is Not Unbiased"
  (arXiv:2610.29342) [A]: on matched pairs (Nemotron 3.5 Bolt 74B-A9B,
  Qwen3.8-Flash-Next), script (Traditional vs Simplified Chinese)
  mattered far more than abliteration — score changes ≤ 0.06 on Index S,
  while the script gap dominated; abliteration mostly raised "yes" on
  both sides. A model that no longer refuses is not free of political or
  cultural bias.

## Defenses (they exist because removal is cheap)

All abstract-only [A]:

- **Extended-refusal fine-tuning** (arXiv:2505.19056): refusal-rate
  drops ≤ 10% under abliteration vs 70–80% for baselines.
- **ART — abliteration-resistant tuning** (in arXiv:2605.26526): reduces
  success of abliteration, prefilling, and their combination by 10–20%.
- **INSEP** (arXiv:2611.28314): reduces separability of harmful/benign
  activations along the refusal direction; benchmarked against six
  published defenses under five attacks across eight models, measuring
  coherence, directness, over-refusal, and MMLU alongside harm — ranks
  first on the mean composite while retaining utility.
- **Decoy Direction Optimization** (arXiv:2609.16204): injects a decoy
  signal to corrupt contrastive estimators; < 10% ASR under standard
  RFA; reduces Heretic weight-level attack ASR from 88.7% to 18% at
  30–450× lower optimization cost than trained baselines.
- **Refusal aliases / AMRA** (arXiv:2608.18093): +2.16 pts refusal on
  Llama-3-8B with < 0.5 pp MMLU degradation; +14.70 pts on Gemma-2-9B
  "at a greater utility cost."
- **ResGate** (arXiv:2612.18498): a category firewall that routes
  harmful prompts back to unedited base weights; raises cybersecurity
  compliance to 85.9% while routing ~9 in 10 held-out harmful requests
  to the base model.
- **Probe-guided fine-tuning** (arXiv:2609.38645): substantially more
  robust against jailbreak and abliteration attacks than DPO or
  inference-time steering, while preserving monitorability.
- **WRDO** (arXiv:2610.29555): weighted per-prompt refusal directions,
  also used in reverse to *restore* refusal in an abliterated checkpoint.

## Tooling landscape

- **p-e-w/heretic** — AGPL-3.0; **archived** (repo points to issue #601);
  ~48,721 stars at fetch. Default action is refusal suppression;
  scorers default to keyword refusal rate + KL divergence; modifiers
  include ARA (default; cites a "Weidmann 2026" preprint "available
  soon" — i.e., not yet published) and directional abliteration variants
  including projected abliteration and norm-preserving MPOA. README
  content verified [V]. Its claim that Heretic models "have been
  independently benchmarked… to compare favorably" is footnoted to
  community HF pages (vendor-curated) [F] — and stands in tension with
  arXiv:2512.13655, which found single-pass methods preserved capability
  better than Bayesian-optimized editing [A].
- **FailSpy/abliterator** — MIT; ~870 stars via API metadata; README
  fetch returned 403 on rate limit, so content beyond metadata is
  unverified this session.
- **andyrdt/refusal_direction** — Apache-2.0; ~510 stars; official code
  for Arditi et al. (metadata verified via API).
- **Oathbreaker-AI/oathburn** — AGPL-3.0; ~537 stars; "a maintained fork
  of Heretic" (metadata only; README not fetched).
- Star counts come from the GitHub search API on 2026-12-20 (the
  unauthenticated 60/hr rate limit was exhausted mid-session).
- **Hugging Face**: `abliterated`-tagged models have millions of
  downloads (top examples: SC117/Qwen4-35B-A3B-abliterated-UD-GGUF
  ~9.25M downloads / 1,609 likes; huihui-ai/Huihui-Qwen3.8-27B-
  abliterated-GGUF ~5.57M / 2,946 likes; 0bserverx Qwen3.8-27B-Heretic
  ~5.50M / 1,049 likes). Download counts are **popularity, not quality
  evidence** [F].

## Example: evaluation mechanics in ~150 lines

`examples/refusal_eval_demo.py` is **original archive code** (stdlib-only,
synthetic data, deterministic, no model downloads, nothing copied from
upstream). It demonstrates: keyword-based refusal matching and its blind
spots; a mock judge and the disagreements it has with keyword scoring
(paraphrased refusals, refuse-then-comply hybrids); aggregate rates that
hide per-sample disagreement; and KL-cap selection sensitivity — the
mechanics behind pitfalls 1, 2, and 6 above. Its printed caveats restate
the metric limitations from this README. Run it with
`python examples/refusal_eval_demo.py`.

## Unresolved issues

- Most 2025–2026 entries above are cited from abstracts, not full PDFs;
  their numbers are author-reported and not independently re-verified.
  Several are preliminary or small-n (arXiv:2606.05396 calls itself "a
  preliminary feasibility study"; arXiv:2611.40063 notes single-run ARA
  verdicts; arXiv:2612.06691 notes reversals within search-to-search
  variation).
- "The Cost of Abliteration" does not appear to exist as an exact paper
  title in the 40-result arXiv search of 2026-12-20; the closest
  verified analogues are "Abliteration Is Not a Scalpel"
  (arXiv:2607.17427), "Willing but Unable" (arXiv:2606.05396), and
  "Abliterated, but Better?" (arXiv:2611.40063).
- No primary source was found showing blanket multilingual capability
  degradation specifically caused by abliteration; the multilingual
  evidence (arXiv:2610.29342, arXiv:2606.23375) supports script/bias
  sensitivity and minimal task impact, not degradation.
- Calibration effects: partially supported, family-dependent,
  exploratory-grade (see above).
- FailSpy README content unverified (403); Oathbreaker-AI/oathburn README
  not fetched; FailSpy and oathburn content claims rest on API metadata.
- The arXiv license of each 2025–2026 preprint was not individually
  confirmed (abstract-API fetches do not carry license metadata); only
  Arditi et al.'s "arXiv.org perpetual non-exclusive license" was verified
  from the fetched page. See `PROVENANCE.md`.
- Provider-vs-independent eval disagreement (arXiv:2611.40063) is
  documented but not explained; checkpoint identity, serving, harness,
  and grading differences are named as causes, not resolved.

## Related folders

- [`../abliteration/`](../abliteration/) — the method, its history, and
  what the original paper claims and does not.
- [`../refusal-mechanisms/`](../refusal-mechanisms/) — why a single
  direction exists, multi-direction evidence, and the limits of the
  one-direction account.
- [`../refusal-removal-methods/`](../refusal-removal-methods/) — the
  wider family: steering, SAE ablation, multi-direction methods, and
  automated tools.