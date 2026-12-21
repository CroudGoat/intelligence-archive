---
id: branch-train-merge-and-mix
name: "Branch-Train-Merge (BTM) & Branch-Train-MiX (BTX) Parallel Expert Pre-training"
category: model-growth-transfer
modalities:
  - text
  - multimodal
era: 2022
summary: "Replaces synchronous multi-node gradient communication by branching a shared seed checkpoint into independent domain-specialized workers trained asynchronously, then merging weights/ensembling (BTM) or combining specialized FFNs into a sparse MoE with averaged attention/embeddings plus short router fine-tuning (BTX)."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Branch-Train-Merge
  - BTM
  - Branch-Train-MiX
  - BTX
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - moe-router-collapse
edges:
  requires: []
  synergizes_with:
    - diloco-and-low-comm-training
    - pretraining-checkpoint-merging-and-lmc
    - dense-to-moe-upcycling
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Branch-Train-Merge (Li et al., 2022)"
    date: "2022-08"
    scale:
      params_total: "multi-billion expert ensembles"
    outcome: positive
    metric: "parallelism_and_perplexity_efficiency"
    delta: "Trained independent domain-specialized LM experts asynchronously with near-zero inter-worker communication, outperforming compute-matched dense baselines via ensembling or parameter averaging"
    notes: "Showed branching from a shared seed checkpoint keeps experts inside the same linear loss basin long enough for effective merging/ensembling."
    source_url: "https://arxiv.org/abs/2208.03306"
    locator: "Abstract & BTM Experiments"
  - source_label: "Branch-Train-MiX (Sukhbaatar et al., 2024)"
    date: "2024-03"
    scale:
      params_total: "7B seed -> sparse MoE"
    outcome: positive
    metric: "moe_accuracy_and_training_throughput"
    delta: "Merged independently trained domain-expert copies into a unified sparse MoE (averaged attention/norms/embeddings + stacked specialized FFNs) followed by short MoE fine-tuning, achieving higher accuracy and throughput than synchronous MoE pre-training"
    notes: "Eliminates all-to-all expert communication during the heavy specialization phase; requires router initialization + short mixing fine-tune to recover seamless cross-domain routing."
    source_url: "https://arxiv.org/abs/2403.07816"
    locator: "Abstract & BTX Merging/Fine-tuning Method"
assumptions:
  relies_on:
    - "A strong shared seed checkpoint so all asynchronously branched workers remain within the same linear loss basin"
    - "Cleanly partitioned domain corpora (e.g., code, math, science, web, multilingual) for meaningful expert specialization"
    - "Bounded branch divergence (if branches train too far apart, weight averaging incurs loss barriers)"
  why_it_stalled: "Training branches too long without synchronization pushes attention/embedding weights out of the shared linear mode-connectivity basin, degrading BTM averaging and slowing BTX router healing; also requires choosing domain partitions upfront."
sources:
  - title: "Branch-Train-Merge: Embarrassingly Parallel Training of Expert Language Models"
    url: "https://arxiv.org/abs/2208.03306"
    kind: paper
  - title: "Branch-Train-MiX: Mixing Expert LLMs into a Mixture-of-Experts LLM"
    url: "https://arxiv.org/abs/2403.07816"
    kind: paper
---

## Problem & Motivation

Large-scale synchronous pre-training (`FSDP`/`TP`/`PP`/`EP`) hits severe cluster communication walls, straggler bubbles, and fault-tolerance fragility when scaling across thousands of GPUs or geographically distributed data centers. Standard sparse MoE training adds heavy **all-to-all token dispatch** traffic on every layer.

**Branch-Train-Merge (BTM)** and **Branch-Train-MiX (BTX)** turn parallelism *embarrassingly asynchronous*:
1. Start from a **single shared seed LLM** (`θ_seed`).
2. Fork `E` independent replica workers—each specialized on a distinct data domain (e.g., code, math, Wikipedia, web)—and train them completely independently with **zero gradient communication**.
3. Recombine:
   - **BTM**: average the expert weights into one dense model (or ensemble output probabilities at inference).
   - **BTX**: stack the `E` specialized **FFN blocks** into sparse **MoE expert layers**, **average** the shared attention/norm/embedding layers, attach a fresh MoE router, and run a brief **MoE fine-tuning ("MiX")** phase on a balanced mixture.

## Mechanism & Clean-Room Architecture

In **BTX** (`E` branches initialized from `θ_seed`, trained on domains `D_1 ... D_E`):
- **Non-FFN parameters** (token embeddings, `lm_head`, RMSNorm/LayerNorm, attention `Q/K/V/O`): $\theta_{\text{shared}} = \frac{1}{E} \sum_{e=1}^{E} \theta_e^{\text{shared}}$ (optionally weighted by domain token count or target eval mix).
- **FFN parameters**: Placed directly as the `E` distinct experts `{FFN_1, ..., FFN_E}` inside each Transformer layer's MoE block (no cloning loss, no symmetry problem—every expert is already genuinely specialized!).
- **Router initialization & MiX phase**: Initialize a top-`k` gating router (`Linear(d_model, E)`) per layer with small weights, then run a short synchronous MoE continued pre-training phase (`~5–15%` of branch tokens) over a mixed dataset containing all domains so attention/norms adapt to averaged weights and the router learns to dispatch tokens to the right expert.

```python
import copy
import torch
import torch.nn as nn

def btx_merge_checkpoints(branch_state_dicts: list[dict], ffn_key_markers=("mlp.", "ffn.")) -> dict:
    """Clean-room BTX merge: average shared parameters, keep branch FFNs as MoE experts."""
    n_experts = len(branch_state_dicts)
    assert n_experts >= 2
    merged = {}
    keys = branch_state_dicts[0].keys()

    for key in keys:
        marker = next((m for m in ffn_key_markers if m in key), None)
        if marker is not None:
            # Place each branch's specialized FFN into its dedicated MoE expert slot
            for e_idx, sd in enumerate(branch_state_dicts):
                expert_key = key.replace(marker, f"moe.experts.{e_idx}.", 1)
                merged[expert_key] = sd[key].clone()
        else:
            # Average attention, norms, embeddings, and lm_head across branches
            acc = sum(sd[key].float() for sd in branch_state_dicts) / float(n_experts)
            merged[key] = acc.to(branch_state_dicts[0][key].dtype)
    return merged
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Linear basin drift destroys naive BTM/BTX merges**: The shared seed checkpoint is non-negotiable! If branches train for too many tokens with too high a learning rate, their attention/residual subspaces rotate apart, causing severe loss barriers when averaging `θ_shared`. Check **pairwise cosine similarity / interpolated loss barrier** between branches before committing to the MiX stage.
- **Router collapse right after BTX assembly**: Because each branch's FFN saw *only* one domain, a freshly initialized router paired with a noisy loss spike can quickly collapse onto one "generalist" expert (often the web branch). Include load-balancing (`aux-loss-free-moe-balancing` or `moe-aux-load-balance-loss`), reset optimizer states cleanly, and train the MiX stage on a **well-balanced shuffle of all domains**.
- **Forgetting to save branch endpoints from the *same* seed LR phase**: Branching from a heavily cooled-down final checkpoint can reduce plasticity (see `plasticity-loss-in-extended-pretraining`); branching during a stable constant-LR phase (e.g., WSD plateau) keeps branches easier to specialize and re-merge.
- **Expert specialization vs inference load balance**: If domain lengths or token complexities differ wildly (e.g., code vs prose), the final MoE router may route disproportionately to one expert unless balanced carefully during the MiX phase.
- **Domain overlap helps stability**: Mixing a small replay fraction (e.g., `10–20%` general web/seed mix) into each specialized branch keeps attention/embedding weights anchored in the same basin without sacrificing FFN specialization.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `num_branches (E)` | `4–8` (BTX) | Matches natural domain partitions and target MoE expert count |
| `branch_replay_mix` | `0–20%` general seed mix | Prevents attention/embedding drift between branches |
| `mix_stage_tokens` | `~5–15%` of total branch tokens | Shorter leaves seam loss; much longer eats async throughput gains |
| `top_k` (BTX router) | `top-2` | Balances domain blending and sparse FLOP efficiency |
| `shared_merge_weights` | Uniform `1/E` or token-weighted | Tune weights offline on small validation mix if domains differ in size |

## 100-Step Smoke Test

- **Pre-merge basin check:** Evaluate validation loss of the **midpoint average** `0.5 * (θ_a + θ_b)` on a small mixed batch; if loss explodes far above `max(L_a, L_b)`, branches have drifted too far apart—lower branch LR or increase replay/periodic sync (`diloco-and-low-comm-training`).
- **Post-BTX smoke test:** Run 100–200 steps of the MiX stage logging router entropy and per-expert token fraction; confirm no single expert captures `> 60–80%` of tokens and mixed validation loss beats every individual branch checkpoint.

## When NOT to Use

- When your entire run fits smoothly on one high-bandwidth NVLink/InfiniBand cluster with negligible communication overhead and you want fine-grained (`64–256` experts) MoE routing from scratch (`moe-granularity-scaling-laws`).
- When your dataset cannot be meaningfully split into distinct domains (for homogeneous single-domain async training, use periodic-sync `diloco-and-low-comm-training` instead).
