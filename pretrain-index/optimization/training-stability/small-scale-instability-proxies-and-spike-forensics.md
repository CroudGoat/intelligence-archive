---
id: small-scale-instability-proxies-and-spike-forensics
name: "Small-Scale Instability Proxies & Frontier Loss-Spike Forensics"
category: training-stability
modalities:
  - text
  - multimodal
era: 2023
summary: "Operationalizes the OPT-175B, PaLM-540B, and BLOOM-176B spike investigations via Wortsman et al.'s proxy protocol: intentionally sweep aggressively high learning rates on cheap small models to reproduce large-scale attention-logit growth and output-logit divergence before launching frontier runs."
optimizes:
  - stability
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Small-Scale Stability Proxies
  - High-LR Instability Sweep
  - Loss-Spike Forensics
secondary_categories:
  - eval-and-diagnostics
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: config-only
symptoms_addressed:
  - loss-spike
  - logit-explosion
  - grad-norm-explosion
  - hp-transfer-failure
edges:
  requires: []
  synergizes_with:
    - qk-norm
    - z-loss
    - adam-beta2-095-eps-tuning
    - training-telemetry-rank-entropy-update-norm
    - batch-skipping-and-checkpoint-rollback
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Small-scale proxies for large-scale Transformer training instabilities (Wortsman et al., ICLR 2024)"
    date: "2023-09"
    scale:
      params_total: "20M-1B proxies predicting frontier behavior"
      precision: "bf16"
    outcome: positive
    metric: "reproduction_of_large_scale_instabilities"
    delta: "Sweeping learning rates 2x-10x above optimal on cheap small models faithfully reproduced large-scale attention-logit growth, output-logit divergence, and sensitivity to QK-Norm, z-loss, and AdamW beta2/eps"
    notes: "Showed small-scale architecture/optimizer stability tests predict frontier robustness far more reliably than running only at optimal proxy LR."
    source_url: "https://arxiv.org/abs/2309.14322"
    locator: "Abstract, Section 2-4"
  - source_label: "PaLM: Scaling Language Modeling with Pathways (Chowdhery et al., 2022)"
    date: "2022-04"
    scale:
      params_total: "540B"
      tokens: "780B"
      precision: "bf16"
    outcome: positive
    metric: "spike_mitigation_via_rollback"
    delta: "Documented ~20 loss spikes traced to fragile interactions between model weight state and specific data batches; rolling back ~100 steps and skipping ~200-500 batches restored smooth training"
    notes: "Same skipped batches did not trigger spikes when encountered at a different model state, refuting the myth that spikes are strictly 'bad data'."
    source_url: "https://arxiv.org/abs/2204.02311"
    locator: "Section 5.1 (Training Instability)"
  - source_label: "OPT: Open Pre-trained Transformer Language Models (Zhang et al., 2022)"
    date: "2022-05"
    scale:
      params_total: "175B"
      tokens: "180B"
      precision: "fp16"
    outcome: mixed
    metric: "manual_intervention_count"
    delta: "Documented severe instability, gradient spikes, and manual LR/clipping/rollback/re-init interventions during 175B FP16 training; motivated widespread move to BF16 and automated forensics"
    notes: "Highlighted early dynamic loss-scaling and activation-norm failures in FP16 at 100B+ scale."
    source_url: "https://arxiv.org/abs/2205.01068"
    locator: "Section 2.4 (Training Efficiency & Instability)"
  - source_label: "BLOOM: A 176B-Parameter Open-Access Multilingual Language Model (Scao et al., 2022)"
    date: "2022-11"
    scale:
      params_total: "176B"
      tokens: "366B"
      precision: "bf16"
    outcome: positive
    metric: "bf16_training_stability"
    delta: "Adopted BF16 and embedding LayerNorm to avoid FP16 underflow/overflow spikes seen in OPT-175B; achieved remarkably smooth loss curve (though later work noted embedding LN traded off some zero-shot quality)"
    notes: "Classic comparison point alongside PaLM-540B and GLM-130B."
    source_url: "https://arxiv.org/abs/2211.05100"
    locator: "Section 3 (Architecture & Stability)"
assumptions:
  relies_on:
    - "Primary failure mode is optimization/logit instability (attention entropy collapse, output logit explosion, `beta2`/`eps` mismatch) rather than hardware silent data corruption or low-bit quantization drift."
    - "Cheap proxy runs measure *safe LR margin* (loss vs. LR across a 2x-16x log-spaced grid), not just single-point optimal loss."
  why_it_stalled: "Never stalled — remains the gold-standard pre-flight methodology before launching 7B-1T+ runs, though practitioners still forget to run high-LR stress tests because optimal-LR proxy runs look falsely smooth!"
sources:
  - title: "Small-scale proxies for large-scale Transformer training instabilities"
    url: "https://arxiv.org/abs/2309.14322"
    kind: paper
  - title: "PaLM: Scaling Language Modeling with Pathways"
    url: "https://arxiv.org/abs/2204.02311"
    kind: paper
  - title: "OPT: Open Pre-trained Transformer Language Models"
    url: "https://arxiv.org/abs/2205.01068"
    kind: paper
  - title: "BLOOM: A 176B-Parameter Open-Access Multilingual Language Model"
    url: "https://arxiv.org/abs/2211.05100"
    kind: paper
---

## Problem & Motivation

Every frontier team's nightmare: a `100B+` training run looks spotless for the first 3 weeks, then abruptly explodes with a `10x` loss spike or NaN. Worse, naive small-scale ablation runs (`125M` at optimal LR) almost **never** spike — giving teams false confidence right before burning millions of GPU-hours!

Historical spike forensics (OPT-175B, PaLM-540B, BLOOM-176B) established two critical truths:
1. Most loss spikes arise from **fragile `model_state × data_batch` interactions** combined with creeping internal growth (attention logits, output `lm_head` logits, or optimizer second-moment lag) — rarely from a single "bad document."
2. **Wortsman et al. (2024)** proved you *can* reproduce those exact frontier failure modes cheaply at `20M–300M` scale simply by **sweeping aggressively high learning rates** (`2× – 16×` above optimal) and tracking internal logit/norm telemetry rather than loss alone!

## Mechanism & Clean-Room Architecture

### 1. Pre-Flight High-LR Stress Test Protocol (Wortsman et al.)
Before locking in an architecture/optimizer change for a large run:
1. Pick a cheap proxy model (e.g., `50M–300M` params, `5K–10K` steps).
2. Run a log-spaced sweep of **5–7 peak learning rates** spanning `0.5×` to `16×` the estimated optimal LR — comparing **Candidate A vs. Candidate B** (e.g., with vs. without `qk-norm`, `z-loss`, or `adam-beta2-095-eps-tuning`).
3. Measure:
   - **Maximum stable LR** (`lr_max_safe`, highest LR with zero spikes/divergence)
   - **Peak attention logit magnitude** `max(|Q K^T| / sqrt(d))` per layer
   - **Output `lm_head` logit z-norm** `mean(logsumexp(logits)^2)`
   - **Loss-sensitivity curve width** (flatter U-shaped `final_loss vs log(lr)` curve = dramatically safer at frontier scale!).

### 2. Spike Forensics Triage Checklist (When a Live Run Spikes)
Capture a rolling ring buffer of the exact pre-spike step telemetry so you classify the root cause in minutes instead of guessing:
- **Attention logit spike** (`max |QK^T| > 50–100`) -> add `qk-norm` or `logit-softcapping`.
- **Output logit drift** (`logsumexp(logits)` drifting far from `0`) -> add `z-loss`.
- **Embedding grad norm >> block grad norm** -> check `no_decay_embeddings` / `embedding-gradient-shrinking`.
- **AdamW gradient-to-RMS ratio spike** -> lower `beta2` (`0.999 -> 0.95`) or adjust `eps` (`adam-beta2-095-eps-tuning`).
- **One-off state × batch collision** -> `batch-skipping-and-checkpoint-rollback` (~100 steps back, skip ~200–500 batches).
- **Isolated node/GPU NaN with normal logits** -> suspect silent data corruption / NCCL bit-flip (`silent-data-corruption-and-straggler-mitigation`).

```python
import torch

@torch.no_grad()
def log_stability_proxy_metrics(
    logits: torch.Tensor,          # [B, L, V] output LM head logits
    attn_logit_maxes: list[float], # max |Q K^T / sqrt(d)| recorded per layer
    grad_norms_by_group: dict[str, float],
) -> dict[str, float]:
    lse = torch.logsumexp(logits.float(), dim=-1)
    return {
        "lm_head_max_abs_logit": float(logits.float().abs().max().item()),
        "lm_head_lse_mean": float(lse.mean().item()),
        "lm_head_z_loss_raw": float((lse ** 2).mean().item()),
        "attn_max_logit_global": max(attn_logit_maxes) if attn_logit_maxes else 0.0,
        "embed_to_block_grad_ratio": (
            grad_norms_by_group.get("embed", 0.0) / max(grad_norms_by_group.get("blocks", 1e-8), 1e-8)
        ),
    }
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **False negatives from precision/scale-only bugs:** Small-scale BF16 high-LR proxies catch *logit/optimizer* instabilities wonderfully, **but can miss**:
  - delayed **FP8/FP4 outlier amplification** that only triggers after `100B–500B` tokens (see `smooth-swiglu-fp8-outlier-mitigation`)
  - FP16 dynamic-range underflow/overflow at `100B+`
  - distributed NCCL/SDC bit flips or dataloader resumption bugs (`stateful-dataloader-resumption-bugs`).
- **Never judge stability by a single optimal-LR run:** Two recipes can have identical loss at `lr = 3e-4` while Recipe A crashes at `lr = 6e-4` and Recipe B stays rock-solid up to `lr = 3e-3`. At frontier scale, Recipe A will spike first!
- **Rolling back without checking the batch:** PaLM-540B's famous finding: skipping a batch only works if you roll back **before** the spike corrupted momentum `m, v` (rolling back ~100 steps) — resuming straight past the spike step fails because the poisoned AdamW state stays intact.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `proxy_lr_grid` | `[0.5x, 1x, 2x, 4x, 8x, 16x] * lr_opt` | 5–7 points log-spaced | Must include deliberate failure points to measure safe margin. |
| `proxy_steps` | `5K – 10K` steps | `2K – 20K` steps | Long enough for attention/output logits to drift and expose slow creep. |
| `telemetry_window` | Log every `10–50` steps | Ring buffer last `200` steps | Essential for post-mortem forensics without killing throughput. |

## 100-Step Smoke Test

1. Confirm your proxy logger records **non-zero** `attn_max_logit_global`, `lm_head_z_loss_raw`, and `embed_to_block_grad_ratio` without introducing GPU-CPU sync stalls on every step (log on rank 0 every `10–50` steps only!).
2. Verify an intentionally broken `100x` LR test actually trips divergence / `lm_head_max_abs_logit` growth alarm cleanly so you trust your monitoring hooks before a real run.

## When NOT to Use

- Do **not** assume passing a small-scale BF16 high-LR sweep guarantees zero spikes in **FP8/FP4** multi-trillion-token runs — pair with precision-specific outlier/dynamic-range monitoring and periodic canary checkpoints!
