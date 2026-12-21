---
id: puzzle-minipuzzle-blockwise-nas
name: Puzzle & miniPuzzle Hardware-Aware Blockwise NAS Compression
category: model-growth-transfer
modalities:
  - text
era: 2024
summary: "Uses blockwise local knowledge distillation (BLD) to build a library of compressed replacement variants for every Transformer/hybrid layer, then solves a hardware-constrained combinatorial search to assemble heterogeneous (Puzzle) or homogeneous (miniPuzzle) models maximizing quality at a target latency/memory budget."
optimizes:
  - downstream-inference
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Puzzle NAS
  - miniPuzzle
  - Blockwise Local Distillation NAS
secondary_categories:
  - scaling-laws
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: optimizer-loop
symptoms_addressed:
  - val-downstream-mismatch
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - minitron-structured-pruning-distillation
    - pretraining-logit-distillation
    - hybrid-ssm-transformer-interleaving
  conflicts_with: []
  evolved_from:
    - minitron-structured-pruning-distillation
observations:
  - source_label: "Puzzle: Distillation-Based NAS for Inference-Optimized LLMs (NVIDIA)"
    date: "2024-11"
    scale:
      params_total: "70B -> 51B"
      precision: "bf16"
    outcome: positive
    metric: "inference_throughput_at_matched_quality"
    delta: "Produced heterogeneous Llama-3.1-Nemotron-51B via parallel blockwise local distillation + hardware-aware MIP/search, dramatically cutting KV-cache and latency while preserving accuracy"
    notes: "Later applied in Llama-Nemotron Super 49B and Ultra 253B."
    source_url: "https://arxiv.org/abs/2411.19146"
    locator: "Abstract / Paper Overview"
  - source_label: "Nemotron-H Technical Report (miniPuzzle)"
    date: "2025-04"
    scale:
      params_total: "56B -> 47B"
      precision: "fp8"
    outcome: positive
    metric: "inference_speed_after_compression"
    delta: "miniPuzzle (homogeneous block constraint) compressed Nemotron-H-56B to 47B for +20% extra inference speed at near-identical accuracy"
    notes: "Demonstrates Puzzle family extends cleanly to hybrid Mamba-2 + Attention + MLP backbones."
    source_url: "https://arxiv.org/abs/2504.03624"
    locator: "Technical Report / Nemotron-H-47B"
  - source_label: "Llama-Nemotron Technical Report"
    date: "2025-05"
    scale:
      params_total: "Super 49B / Ultra 253B"
      precision: "bf16"
    outcome: positive
    metric: "production_adoption"
    delta: "Deployed Puzzle-compressed heterogeneous architectures across reasoning-tuned Llama-Nemotron Super (49B) and Ultra (253B)"
    notes: "Selects optimal per-layer attention/FFN variants including full skip/no-op layers for target GPU serving envelopes."
    source_url: "https://arxiv.org/abs/2505.00949"
    locator: "Architecture / NAS Overview"
assumptions:
  relies_on:
    - "A converged parent model whose layer-level activations can be cached or recomputed on a modest calibration corpus."
    - "Serving framework supports heterogeneous per-layer configs (Puzzle), or constrain search to uniform configs (miniPuzzle)."
  why_it_stalled: "Uniform structured pruning removes identical capacity from every layer even though different layers vary wildly in attention-vs-FFN redundancy and hardware KV-cache cost."
sources:
  - title: "Puzzle: Distillation-Based NAS for Inference-Optimized LLMs"
    url: "https://arxiv.org/abs/2411.19146"
    kind: paper
  - title: "Nemotron-H: A Family of Accurate, Efficient Hybrid Mamba-Transformer Models"
    url: "https://arxiv.org/abs/2504.03624"
    kind: report
  - title: "Llama-Nemotron: Efficient Reasoning Models"
    url: "https://arxiv.org/abs/2505.00949"
    kind: report
---

## Mechanism

Uniform pruning treats every Transformer layer as equally compressible, ignoring that early/late layers behave very differently from redundant middle attention or FFN sub-blocks—and ignoring real GPU serving bottlenecks (e.g., KV-cache memory vs GEMM latency).

**Puzzle** decomposes compression into three decoupled phases:

1. **Blockwise Local Distillation (BLD) Library Construction:** For every layer `l in [0, L-1]` of a frozen parent model, train a small menu of candidate replacement blocks **independently and in parallel** (e.g., skip/no-op, linearized/reduced-GQA attention, narrowed FFN width `0.5x/0.75x`, or unchanged). Each candidate `c` minimizes local MSE/cosine distance between its output and the parent layer's cached output given the exact same layer input:
   For each block $l$ and candidate variant $c$, minimize local MSE against the parent block output: $\mathcal{L}_{\text{BLD}}(l, c) = \| f_{l, c}(x_l) - f_l^{\text{parent}}(x_l) \|_2^2$.
2. **Hardware-Aware Profiling & Combinatorial Search:** Measure each candidate's real target-GPU latency, parameter count, and KV-cache footprint. Solve a constrained integer program (MIP) maximizing total estimated quality (minimizing summed block distortion scores) subject to exact budget constraints (e.g., target throughput, VRAM, or `batch=N` latency).
3. **End-to-End Recovery Distillation:** Stitch the winning per-layer block assignments into one model and run brief global logit distillation (`pretraining-logit-distillation`) to recover cross-layer interaction fidelity.

**`miniPuzzle`** constrains the search so selected blocks share a **homogeneous** shape across layers (simplifying kernel compilation, tensor parallelism, and hybrid Mamba-2+Attention deployment, as in `Nemotron-H-56B -> 47B`).

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def train_bld_candidate(candidate_block, parent_inputs: torch.Tensor, parent_outputs: torch.Tensor, lr: float = 1e-4):
    # Train a single replacement variant locally in parallel with zero end-to-end backprop
    opt = torch.optim.AdamW(candidate_block.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)
    pred = candidate_block(parent_inputs)
    loss = F.mse_loss(pred.float(), parent_outputs.float())
    loss.backward()
    opt.step()
    return float(loss.detach())

def greedy_hardware_nas_select(distortion: list[list[float]], cost_ms: list[list[float]], budget_ms: float) -> list[int]:
    # Placeholder greedy baseline (production Puzzle solves an exact MIP over latency + KV + memory budgets)
    L = len(distortion)
    chosen = [min(range(len(cost_ms[l])), key=lambda c: cost_ms[l][c]) for l in range(L)]
    total_cost = sum(cost_ms[l][chosen[l]] for l in range(L))
    while True:
        best_gain, best_move = 0.0, None
        for l in range(L):
            cur = chosen[l]
            for c in range(len(cost_ms[l])):
                delta_cost = cost_ms[l][c] - cost_ms[l][cur]
                delta_q = distortion[l][cur] - distortion[l][c]
                if delta_q > 0 and total_cost + delta_cost <= budget_ms:
                    ratio = delta_q / max(delta_cost, 1e-6)
                    if ratio > best_gain:
                        best_gain, best_move = ratio, (l, c, delta_cost)
        if best_move is None:
            break
        l, c, dc = best_move
        chosen[l] = c
        total_cost += dc
    return chosen
```

## Hyperparameter Knobs & Safe Defaults

- **Candidate menu per layer:** Include full parent block, no-op/skip, pruned FFN widths (`0.25x, 0.5x, 0.75x`), and cheaper attention variants (reduced KV/Q heads or linear/no-op attention).
- **Hardware objective:** Always profile **real wall-clock latency and KV-cache bytes** on the actual serving GPU + batch size + sequence length; theoretical FLOPs poorly predict decode bottlenecks.
- **Global recovery budget:** Run brief global logit KD after stitching to harmonize cross-layer distributional shifts (much cheaper than from-scratch pre-training).
- **Heterogeneous vs homogeneous:** Use **Puzzle** for maximum serving Pareto efficiency when your runtime (`vLLM` / `TensorRT-LLM`) supports per-layer configs; use **miniPuzzle** when strict uniform tensor shapes are required.

## 100-Step Smoke Test

- Confirm BLD candidates converge rapidly (`100` local steps lower block MSE significantly vs random/naive pruning) using cached `(x_l, y_l)` pairs from the frozen parent.
- Verify that the stitched model's measured target-hardware latency satisfies `total_cost <= budget_ms` *before* launching expensive global KD recovery.
- Check that no critical anchor layers (typically layer `0` or final output layer) are dropped by unconstrained search.

## Tradeoffs, Failure Modes & Scale Behavior

- **Serving-engine friction:** Heterogeneous per-layer dimensions from full **Puzzle** can complicate static tensor-parallel sharding and CUDA graph capture if the serving engine expects uniform layer shapes.
- **Non-additive distortion:** Summing independent per-layer BLD MSE scores ignores compounding errors when two adjacent layers are both heavily compressed; the global KD recovery step is mandatory.
- **Parent-bound ceilings:** BLD cannot discover genuinely novel layer types outside the hand-authored candidate menu or outperform the parent model's foundational knowledge.
