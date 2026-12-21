---
id: reasoning-cot-midtraining-corpora
name: "Reasoning / Long-CoT Mid-Training Corpora & Reinforcement Mid-Training (RMT)"
category: data-mixing-curriculum
modalities:
  - text
  - multimodal
era: 2025
summary: "Adds a dedicated reasoning-focused mid-training stage beyond generic quality annealing: infuses structured step-by-step and long-CoT traces (Olmo 3, SmolLM3) and/or Reinforcement Mid-Training (RMT) combining dynamic token budgets, easy-to-hard curricula, and mixed RL + next-token loss to build RL headroom before post-training."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - Reasoning Mid-Training
  - Long-CoT Mid-Training
  - Reinforcement Mid-Training
  - RMT
  - Dolma 3 Reasoning Stage
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - compute-efficiency
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - late-stage-plateau
edges:
  requires:
    - mid-training-annealing-cooldown
  synergizes_with:
    - pdf-latex-ocr-math-extraction
    - single-digit-and-abacus-number-encoding
    - sequence-length-curriculum
    - wsd-schedule
  conflicts_with: []
  evolved_from:
    - mid-training-annealing-cooldown
observations:
  - source_label: "On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning LMs (Zhang et al., 2025)"
    date: "2025-12"
    scale:
      params_total: "controlled reasoning ablations"
    outcome: positive
    metric: "post_rl_reasoning_headroom"
    delta: "Controlled ablations proved RL only unlocks true capability gains when pre-/mid-training leave headroom at the model's edge of competence; overly long/unstructured teacher CoT traces create a learnability gap on smaller models"
    notes: "Separates raw base-knowledge acquisition from verifiable reasoning activation."
    source_url: "https://arxiv.org/abs/2512.07783"
    locator: "Abstract / Main Findings"
  - source_label: "Reinforcement Mid-Training (Tian et al., 2025)"
    date: "2025-09"
    scale:
      params_total: "mid-training reasoning models"
    outcome: positive
    metric: "reasoning_accuracy_and_rl_efficiency"
    delta: "Combining dynamic token budgets, easy-to-hard adaptive sampling, and mixed RL + NTP objectives during mid-training builds stronger reasoning capabilities and downstream RL efficiency than pure NTP annealing"
    notes: "Bridges standard pre-training and post-training RLVR."
    source_url: "https://arxiv.org/abs/2509.24375"
    locator: "Section 3-5"
  - source_label: "Olmo 3 Technical Report (AI2, 2025)"
    date: "2025-12"
    scale:
      params_total: "7B / 32B"
      tokens: "multi-stage Dolma 3 lifecycle"
    outcome: positive
    metric: "open_reasoning_midtraining_recipe"
    delta: "Documented dedicated Dolma 3 mid-training reasoning/code/math corpora feeding directly into open Think/Instruct post-training pipelines"
    notes: "Fully open data mix and training recipe."
    source_url: "https://arxiv.org/abs/2512.13961"
    locator: "Mid-training & Dolma 3 sections"
  - source_label: "SmolLM3 Multi-Stage Reasoning Recipe (Hugging Face, 2025)"
    date: "2025"
    scale:
      params_total: "3B"
    outcome: positive
    metric: "reasoning_and_long_context_midtraining"
    delta: "Staged mid-training curriculum combining high-quality STEM/code/reasoning data and long-context expansion enabled strong 3B reasoning performance"
    notes: "Open engineering blog detailing stage boundaries and token proportions."
    source_url: "https://huggingface.co/blog/smollm3"
    locator: "Mid-training / Reasoning section"
assumptions:
  relies_on:
    - "A strong foundational pre-training phase (general world knowledge, math/code syntax) already complete before concentrating on CoT/reasoning traces"
    - "Strict decontamination of reasoning/CoT corpora against math/code/science evaluation suites (GSM8K, MATH, AIME, LiveCodeBench)"
    - "Calibrated trace length matched to student capacity to avoid the small-model 'learnability gap'"
  why_it_stalled: "Classic mid-training annealing mixes upweighted generic Wikipedia/textbooks without explicit step-by-step verification/self-correction trajectories, forcing post-training RL to discover backtracking and long-horizon search from scratch."
sources:
  - title: "On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models"
    url: "https://arxiv.org/abs/2512.07783"
    kind: paper
  - title: "Reinforcement Mid-Training"
    url: "https://arxiv.org/abs/2509.24375"
    kind: paper
  - title: "Olmo 3 Technical Report"
    url: "https://arxiv.org/abs/2512.13961"
    kind: paper
  - title: "SmolLM3: smol, multilingual, long-context reasoner"
    url: "https://huggingface.co/blog/smollm3"
    kind: blog
---

## Problem & Motivation

Standard quality annealing (`mid-training-annealing-cooldown`) tilts the final 5–15% of pre-training toward clean encyclopedic prose, textbooks, and web-filtered STEM. While that sharply lowers perplexity and lifts factual QA (`MMLU`), it rarely teaches **explicit verification, backtracking, hypothesis branching, or extended multi-step scratchpads**—leaving post-training RL/SFT to induce long-horizon reasoning behaviors from cold starts.

Dedicated **reasoning mid-training** introduces curated step-by-step / long-CoT corpora (and optionally online verifiable RL signals via **Reinforcement Mid-Training, RMT**) into the late pre-training phase while retaining replay of broad web/code knowledge.

## Mechanism & Clean-Room Architecture

Modern reasoning mid-training runs as a distinct branch off the end of Stage-1 stable pre-training (often under WSD decay):

1. **Curated CoT / Verification Mix:** Blend verified math/code/science step-by-step solutions, synthetic backtracking/self-correction traces, and repository-level code reasoning alongside a replay anchor (`~40–70%` general high-quality web/code/knowledge) to preserve broad world knowledge.
2. **Difficulty & Length Curriculum:** Order reasoning problems from short/easy to long/hard, matching sequence-length expansion (`sequence-length-curriculum`) so early mid-training masters clean reasoning steps before absorbing 16K–64K multi-branch traces.
3. **Optional RMT Mixed Objective:** Alternate or blend standard next-token prediction (NTP) loss with group-relative verifiable RL updates on problems near the model's current **edge of competence** (`0 < pass_rate < 1`—skipping trivially solved and impossibly hard prompts!), using dynamic token budgets.

```python
def rmt_mixed_step(
    ntp_batch: tuple,
    rl_prompts: list,
    model,
    verifier_fn,
    lambda_ntp: float = 0.2,
    pass_bounds: tuple[float, float] = (0.1, 0.9),
) -> dict:
    # 1. Standard replay NTP loss keeps broad world knowledge & avoids entropy collapse
    ntp_loss = model.compute_ce_loss(*ntp_batch)

    # 2. Adaptive RLVR rollout filtering: keep only prompts at the model's edge of competence
    rl_loss_terms = []
    for prompt, gold in rl_prompts:
        rollouts = model.sample_group(prompt)
        rewards = [float(verifier_fn(prompt, r, gold)) for r in rollouts]
        pass_rate = sum(rewards) / len(rewards)
        if not (pass_bounds[0] <= pass_rate <= pass_bounds[1]):
            continue  # Skip already-mastered or impossible items to maximize gradient signal
        mean_r = pass_rate
        std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5 + 1e-6
        advs = [(r - mean_r) / std_r for r in rewards]
        rl_loss_terms.append(model.grpo_surrogate(prompt, rollouts, advs))

    if rl_loss_terms:
        total_loss = (sum(rl_loss_terms) / len(rl_loss_terms)) + lambda_ntp * ntp_loss
    else:
        total_loss = ntp_loss
    return {"loss": total_loss, "active_rl_prompts": len(rl_loss_terms)}
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **The small-model "learnability gap":** Dumping sprawling 20K-token frontier-teacher CoT traces (filled with tangled self-doubt loops) onto a `1B–3B` base model hurts worse than shorter, crisp step-by-step derivations. Match trace length and abstraction density to student capacity.
- **Over-annealing kills RL headroom:** Driving reasoning mid-training solely on narrow synthetic solutions until loss collapses can over-sharpen output distributions and shrink exploration entropy, reducing downstream RLVR gains (`pass@k` drops even while `pass@1` ticks up!). Always track **`pass@k` diversity** alongside `pass@1`!
- **Contamination magnet:** Public CoT and math-reasoning datasets heavily recycle competition problems (`MATH`, `GSM8K`, `AIME`, `GPQA`). Run strict n-gram + semantic decontamination (`benchmark-decontamination-and-canary-probes`) before branching mid-training.
- **General-knowledge forgetting:** Dropping general web/multilingual/factual replay too low during reasoning mid-training rapidly degrades trivia, reading comprehension, and non-STEM chat fluency.
- **Branch off a WSD stable checkpoint:** Because WSD keeps a flat-LR plateau before cooldown, always save a clean Stage-1 checkpoint so you can A/B test reasoning mid-training recipes cheaply without re-running Stage 1.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Mid-training token share | `5 - 15%` of total pre-training tokens | High | Scales with target reasoning budget |
| General-data replay fraction | `40 - 70%` | High | Prevents factual forgetting & entropy collapse |
| Edge-of-competence filter (RMT) | `pass_rate in [0.1, 0.9]` | Medium | Zero-variance groups waste RL rollout FLOPs |
| Trace-length curriculum | Ramp from short (`<=2K`) to long (`16K-64K`) | High | Prevents small-model learnability shock |
| Evaluation metric | Track **both** `pass@1` and `pass@16/64` | High | Catches premature entropy collapse before RLVR |

## 100-Step Smoke Test

- Verify **no exact/fuzzy overlap** between CoT mid-training shards and target math/code eval suites.
- Run a quick diagnostic comparing base vs. mid-trained checkpoints on **`pass@1` AND `pass@k` (k=16/32)** plus a general factual benchmark (e.g., HellaSwag/MMLU) to ensure reasoning gains aren't masking diversity collapse or factual forgetting.
- For RMT, confirm `active_rl_prompts / total_prompts` stays healthy (`> 30%`) and entropy doesn't collapse precipitously.

## When NOT to Use

- Base foundation models explicitly evaluated only on pure world-knowledge/perplexity benchmarks or serving as ultra-general non-reasoning backbones where sacrificing token budget away from broad web data hurts coverage.
- Early tiny-speedrun ablations (`< 500M` params, `< 20B` tokens) where Stage-1 foundational language learning hasn't yet converged.
