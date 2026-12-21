---
id: online-dynamic-data-mixing
name: "Online Dynamic Data Mixing (Skill-It, DoGE, ODM, Aioli)"
category: data-mixing-curriculum
modalities:
  - text
  - modality-agnostic
era: 2023
summary: "Dynamically adjusts domain sampling weights during pre-training rather than locking a static offline proxy recipe (DoReMi/RegMix): Skill-It schedules interdependent skills, DoGE uses bi-level gradient alignment, ODM runs a lightweight multi-armed bandit over training losses, and Aioli learns mixing laws on the fly via exponentiated gradient updates."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - ODM
  - Online Data Mixing
  - DoGE
  - Skill-It
  - Aioli
  - Bandit Data Mixing
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - late-stage-plateau
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - data-mixing-scaling-laws
    - domain-stratified-perplexity-paloma
    - stateful-dataloader-resumption-bugs
    - wsd-schedule
  conflicts_with: []
  evolved_from:
    - automated-domain-mixing-doremi-regmix
observations:
  - source_label: "Skill-It! (Chen et al., NeurIPS 2023)"
    date: "2023-07"
    scale:
      params_total: "small-mid LM ablations"
    outcome: positive
    metric: "skill_ordering_efficiency"
    delta: "Modeling directed skill-dependency graphs and scheduling prerequisite skills earlier outperformed static uniform mixing on compositional target suites"
    notes: "Highlighted that optimal data order depends on cross-skill transfer, not just static domain difficulty."
    source_url: "https://arxiv.org/abs/2307.14430"
    locator: "Section 3-5"
  - source_label: "DoGE (Fan et al., ICML 2024)"
    date: "2023-10"
    scale:
      params_total: "small-mid (proxy -> target transfer)"
    outcome: positive
    metric: "ood_and_target_perplexity"
    delta: "Bi-level gradient-alignment optimization reweighted domains whose gradients best reduced validation loss across all domains, improving generalization over DoReMi"
    notes: "Supports both online reweighting and proxy-to-target static transfer."
    source_url: "https://arxiv.org/abs/2310.15393"
    locator: "Section 3-4"
  - source_label: "ODM: Efficient Online Data Mixing (Albalak et al., 2023)"
    date: "2023-12"
    scale:
      params_total: "up to 1B+ class ablations"
    outcome: positive
    metric: "compute_overhead_and_perplexity"
    delta: "Treated domain mixing as a non-stationary multi-armed bandit using per-domain training loss rewards (near-zero extra FLOPs), matching or beating DoReMi without training a separate reference model"
    notes: "Practical low-overhead entry point for online reweighting."
    source_url: "https://arxiv.org/abs/2312.02406"
    locator: "Section 3-5"
  - source_label: "Aioli (Chen et al., 2024)"
    date: "2024-11"
    scale:
      params_total: "small-mid LM ablations"
    outcome: positive
    metric: "unified_online_mixing_loss"
    delta: "Unified offline mixing laws with online adaptation by estimating local domain-interaction mixing laws on the fly and applying exponentiated-gradient weight updates"
    notes: "Reduces oscillation compared to naive greedy bandit updates."
    source_url: "https://arxiv.org/abs/2411.05735"
    locator: "Section 3-5"
assumptions:
  relies_on:
    - "Pre-partitioned domain streams with a stateful dataloader capable of adjusting per-domain sampling probabilities mid-run without losing shard cursors"
    - "Probability floor p_min > 0 per domain so no domain ever hits zero sampling weight and suffers catastrophic forgetting"
    - "Smoothed loss/reward estimates across multiple steps (EMA) so LR schedule transitions do not masquerade as domain progress"
  why_it_stalled: "Distributed streaming dataloaders at frontier scale strongly prefer static pre-shuffled shard manifests for determinism, resume safety, and exact token-epoch accounting; oscillating online weights also complicate post-hoc debugging."
sources:
  - title: "Skill-It! A Data-Driven Skills Framework for Understanding and Training Language Models"
    url: "https://arxiv.org/abs/2307.14430"
    kind: paper
  - title: "DOGE: Domain Reweighting with Generalization Estimation"
    url: "https://arxiv.org/abs/2310.15393"
    kind: paper
  - title: "Efficient Online Data Mixing For Language Model Pre-Training (ODM)"
    url: "https://arxiv.org/abs/2312.02406"
    kind: paper
  - title: "Aioli: A Unified Optimization Framework for Language Model Data Mixing"
    url: "https://arxiv.org/abs/2411.05735"
    kind: paper
---

## Problem & Motivation

Offline data-mixing methods (`automated-domain-mixing-doremi-regmix`) run small proxy models once before training and lock a single static domain ratio vector `p = (p_1, ..., p_K)` for the entire trillion-token run. That ignores two fundamental dynamics:

1. **Non-stationarity:** Easy/low-entropy domains saturate quickly while hard domains (math, code, low-resource languages) continue yielding large marginal loss reductions late in training.
2. **Skill transfer & scale drift:** Optimal ratios change as the model gains capacity, crosses LR decay boundaries, or exhausts unique tokens in a smaller domain.

Online dynamic data mixing continuously updates `p(t)` using cheap training-loss, bandit-reward, or gradient-alignment signals directly inside the main training loop.

## Mechanism & Clean-Room Architecture

Across the four main variants, the controller runs every `M` steps (e.g., `M = 100–1000`):

- **ODM (Bandit, cheapest):** Maintain an EMA of per-domain training loss (or loss drop) as the bandit reward. Update domain logits via EXP3 / softmax with an exploration mix `gamma` and hard probability floor `p_min`.
- **DoGE (Gradient Alignment):** Periodically evaluate per-domain gradients `g_i` against target/average validation gradient `g_val` (on a small batch or LoRA/last-layer slice) and reweight domains with positive inner product `g_i · g_val`.
- **Skill-It!:** Estimate a directed transfer matrix `A_{i -> j}` (how much training on skill `i` lowers loss on skill `j`) on short probes and update sampling probabilities toward currently high-leverage prerequisite skills.
- **Aioli:** Periodically estimate local pairwise/linear mixing-law coefficients directly from recent training trajectory windows and update weights via regularized exponentiated gradient.

```python
import math

class OnlineDomainMixer:
    def __init__(
        self,
        n_domains: int,
        p_init: list[float],
        lr: float = 0.05,
        p_min: float = 0.02,
        irreducible_loss: list[float] | None = None,
    ):
        self.K = n_domains
        self.p = list(p_init)
        self.lr = lr
        self.p_min = p_min
        self.irreducible_loss = irreducible_loss
        self.ema_loss: list[float | None] = [None] * n_domains
        self.prev_ema_loss: list[float | None] = [None] * n_domains

    def update(self, domain_losses: dict[int, float], ema_beta: float = 0.9) -> list[float]:
        # Default reward: learning progress (EMA loss drop) or excess loss over baseline entropy,
        # avoiding raw-loss hijacking by noisy/incompressible domains.
        scores = []
        for i in range(self.K):
            if i in domain_losses:
                val = domain_losses[i]
                self.prev_ema_loss[i] = self.ema_loss[i]
                self.ema_loss[i] = val if self.ema_loss[i] is None else ema_beta * self.ema_loss[i] + (1 - ema_beta) * val
            cur = self.ema_loss[i]
            if cur is None:
                scores.append(0.0)
            elif self.irreducible_loss is not None:
                scores.append(max(0.0, cur - self.irreducible_loss[i]))
            elif self.prev_ema_loss[i] is not None:
                scores.append(self.prev_ema_loss[i] - cur)  # positive = faster recent drop
            else:
                scores.append(0.0)

        # Normalize reward scale so LR decay / loss magnitudes don't swing softmax wildly
        mean_s = sum(scores) / max(1, self.K)
        var_s = sum((s - mean_s) ** 2 for s in scores) / max(1, self.K)
        std_s = math.sqrt(var_s) + 1e-6

        # Exponentiated-gradient step with floor + smoothing (prevents collapse)
        log_p = [math.log(max(pi, 1e-12)) + self.lr * ((s - mean_s) / std_s) for pi, s in zip(self.p, scores)]
        m = max(log_p)
        raw = [math.exp(x - m) for x in log_p]
        Z = sum(raw)
        probs = [r / Z for r in raw]
        # Mix with uniform floor so no domain starves or forgets
        budget = 1.0 - self.K * self.p_min
        self.p = [self.p_min + budget * pr for pr in probs]
        return list(self.p)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **High-entropy noise hijacks loss-based mixers:** Pure raw-loss bandit rewards systematically dump 50% of your compute into the *noisiest* or most incompressible domain (e.g., encrypted blobs, raw web spam, random UUIDs) because its loss never drops! Always weight by **excess loss** (loss minus estimated irreducible entropy), **learning progress** (`loss(t - delta) - loss(t)`), or **gradient alignment** (`DoGE`), and cap max domain weights!
- **Forgetting the probability floor (`p_min`):** Letting an online controller drive `p_i -> 0` for a clean core domain induces severe catastrophic forgetting and destroys the final checkpoint. Enforce `p_min` (e.g., `0.02–0.05` or scaled to domain size) and explicit **epoch repetition caps** (`data-constrained-epoch-scaling`).
- **Dataloader resumption nightmares:** Dynamic per-domain sampling requires checkpointing exact `self.p` weights, EMA state, *and* independent per-domain shard cursors (`stateful-dataloader-resumption-bugs`)—otherwise restarting after a crash silently replays or drops domains.
- **Oscillation & overfitting during LR cooldown:** Updating mix weights aggressively while LR is decaying couples step-size changes with reward noise. Freeze or heavily dampen mix-weight updates during final cooldown/annealing phases (or swap intentionally to the target annealing mix in `mid-training-annealing-cooldown`).
- **DoGE full-gradient cost:** Computing full per-domain parameter gradients on a 70B model kills throughput; approximate on a tiny proxy run or restrict alignment inner products to a subset of parameters/layers.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Update interval `M` | `100 - 1,000` optimizer steps | Medium | Too frequent oscillates; too rare misses regime shifts |
| Mixing step size `lr` | `0.01 - 0.1` (normalized exponentiated gradient) | High | Keep conservative to prevent wild weight swings |
| Probability floor `p_min` | `>= 0.02` per domain (or proportional to min share) | High | Prevents domain starvation & forgetting |
| Max epoch cap per domain | `<= 4` epochs (`data-constrained-epoch-scaling`) | High | Prevents overfitting tiny domains given high online weight |
| Reward signal | Excess loss / loss delta / grad alignment (never raw noisy loss) | High | Raw loss gets hijacked by irreducible entropy domains |

## 100-Step Smoke Test

- Log domain sampling weights `p_i(t)`, cumulative epochs consumed per domain, and per-domain EMA loss at every mixer update.
- Assert all `p_i >= p_min`, `abs(sum(p) - 1.0) < 1e-6`, and zero noisy/random synthetic test domain captures runaway weight.
- Kill and resume a test run from step 50; confirm resumed `p(t)`, EMA buffers, and per-domain cursors match an uninterrupted run identically.

## When NOT to Use

- Frontier multi-node runs requiring fixed deterministic pre-built data manifests without dynamic per-domain streaming support.
- Corpora containing unfiltered high-entropy domains unless excess-loss baselines or gradient-alignment rewards are rigorously calibrated first.
