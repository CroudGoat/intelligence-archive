# Looped and recurrent transformers

*Consolidated original synthesis for the Intelligence Archive, 2026-12-20. This is a literature map, not a claim that all listed architectures are equivalent. See `PROVENANCE.md` for the two source revisions, exact versions, licenses, and verification limits.*

## Scope: two recurrence axes

**Depth-recurrent or looped transformers** reuse a shared block across iterations for the same token, increasing computation without adding a corresponding number of unique parameters. **Temporal latent-feedback transformers** carry a hidden state from one token position to the next, allowing earlier layers at the next position to access higher-level information computed for the preceding position.

Some recent systems combine both axes. Their training and serving costs should nevertheless be analyzed separately: looping multiplies per-token forward/backward work, while temporal feedback introduces cross-position dependencies and additional state to cache.

## Architecture map

| Family | Core idea | Representative sources | Qualification |
|---|---|---|---|
| Universal Transformer | Reuses weights across depth and can use adaptive halting | Dehghani et al., [1807.03819v3](https://arxiv.org/abs/1807.03819v3) | Recurrent depth, not specifically cross-token feedback. |
| Feedback Transformer | Exposes previous positions' representations to future computation | Fan et al., [2002.09402v3](https://arxiv.org/abs/2002.09402v3) | Cross-time/cross-layer memory; not simply repeated application of one shared block. |
| Looped Transformer as a programmable computer | Programs a looped transformer to execute iterative algorithms | Giannou et al., [2301.13196v1](https://arxiv.org/abs/2301.13196v1) | An expressivity result, not an LM training/scaling recipe. |
| Geiping et al.'s recurrent-depth language model | Uses a prelude, shared core recurrent block, and coda; depth can be increased at test time | Geiping et al., [2502.05171v2](https://arxiv.org/abs/2502.05171v2) | Recurrent depth rather than cross-token feedback; the three-part attribution is qualified below. |
| Ouro looped language models | Uses iterative latent computation and entropy-regularized learned depth allocation | Zhu et al., [2510.25741v6](https://arxiv.org/abs/2510.25741v6) | Authors' reported design and scaling results; not an iso-FLOP comparison with Geiping et al. |
| Full-bandwidth / latent feedback | Fuses the previous top-layer state with the next token embedding | Wang et al., [2608.08888v2](https://arxiv.org/abs/2608.08888v2) | A specific GLU fusion, not a universal latent-feedback equation. |
| Latent-feedback scaling | Adds a projected/RMSNorm previous state with multi-pass training | Huang et al., [2611.20404v1](https://arxiv.org/abs/2611.20404v1) | A different recurrence from full-bandwidth. |
| Attention Latent Feedback (ALF) | Lets sublayers read deeper previous-position outputs, with input injection | Xiong et al., [2611.31154v2](https://arxiv.org/abs/2611.31154v2) | A richer cross-position read path than one previous top-state vector. |
| LRT / T2MLR | Injects a selected source-layer state from the previous token | Huang et al., [2605.26797v2](https://arxiv.org/abs/2605.26797v2); Cai et al., [2607.15178v2](https://arxiv.org/abs/2607.15178v2) | Targeted temporal memory, often with parallel training or retrofitting. |
| LOTUS / looped latent CoT | Refines padded latent positions with a looped backbone and direct gold-CoT supervision | Fan et al., [2606.31779v2](https://arxiv.org/abs/2606.31779v2) | Combines depth looping with parallel latent supervision; not just next-token feedback. |

## Training, gradient accounting, and scaling

### Recurrent-depth schematic and loop counts

Geiping et al. explicitly describe a **prelude, shared core recurrent block, and coda** in Section 3.1 of the pinned v2 paper. The following schematic follows that section and is attributed only to Geiping et al.; it is not a joint Geiping–Ouro attribution. Ouro's exact prelude/shared-block/coda organization is not inferred because its v6 HTML full text was unavailable.

```text
e = P(x)                  # prelude, once
s_0 ~ N(0, sigma^2 I)     # initial latent state
s_i = R(e, s_(i-1))       # shared core, i = 1, ..., r
p = C(s_r)                # coda, once
```

Geiping's pinned v2 also samples recurrence counts during training and backpropagates through only the last `k` iterations; this setup-specific truncated-BPTT detail is not attributed to Ouro.

For Xiong et al.'s training accounting, `T` is the forward-loop count and `B` is the number of loops through which gradients flow. Thus `(T,B) = (T,T)` is full BPTT, `B < T` is truncated BPTT, and `(1,1)` is the non-looped baseline. Evaluation runs all `T` forward loops and has no backward pass.

In the source submissions' simplified FLOP accounting, a forward loop costs one unit and a backward loop costs two. Training therefore costs `T + 2B` loop units, versus `3T` for full BPTT; truncation saves `2(T-B)` units and can reduce activation memory, but detaching the state introduces biased gradients. Prelude/coda work and other overheads are excluded. A final validation loss alone hides this trade-off. `examples/loop_recurrence_demo.py` illustrates the accounting.

### Truncated BPTT is conditional, not universally optimal

| Study | Reported finding | Qualification |
|---|---|---|
| Schwethelm et al., [2604.21106v4](https://arxiv.org/abs/2604.21106v4) | Truncated BPTT lowers validation loss in their runs but lowers the recurrence-equivalence exponent from roughly `0.45` to `0.38`. | They interpret the loss improvement as partly coming from more tokens/a wider compute optimum, while each recurrence becomes less valuable in unique-parameter terms. |
| Xiong et al., [2610.26030v2](https://arxiv.org/abs/2610.26030v2) | With `T` prescribed, the fitted law can favor truncation; at `T=8` it predicts about `33–35%` compute savings at equal optimized loss. With `T` and `B` jointly optimized, full BPTT is favored. | Matched-compute runs favor fewer fully trained loops over more loops with truncated gradients. The main analysis is limited to dense models, validation loss, and `T ≤ 16`. |

Do not generalize a truncation result without the loop, detachment, memory, and optimization details listed in the evaluation guidance.

### Parallel and approximate training methods

Exact token-level recurrence can serialize sequence processing. The literature uses several approximations or alternative supervision schemes:

| Method | Mechanism | Cost/quality trade-off to retain |
|---|---|---|
| Multi-pass latent feedback | Full-bandwidth uses scheduled multi-pass training; the scaling paper uses a no-feedback first pass and later feedback passes, with loss/gradient on the last pass; ALF uses two parallel training passes and single-pass decoding. | Approximates the recurrent computation without exact sequential unrolling. Pass count, write-back/detachment rules, and train/inference consistency matter. |
| LRT interleaved parallel training | [2605.26797v2](https://arxiv.org/abs/2605.26797v2) initializes a full-sequence KV/recurrent-state buffer, then refines disjoint interleaved position subsets with write-back. | Default `S=2` costs approximately `2x` ideal token compute. It provides recurrent-memory-aware supervision without exact token-by-token unrolling. |
| LOTUS parallel latent supervision | [2606.31779v2](https://arxiv.org/abs/2606.31779v2) refines padded latent blocks with a looped backbone and applies cross-entropy through the LM head to gold CoT tokens. | Direct position-aligned supervision addresses sequential latent generation and grounding; reported 3B-scale and latency claims are setup-specific. |
| Retrofitted recurrence and curricula | [2511.07384v1](https://arxiv.org/abs/2511.07384v1) uses pretrained initialization, a Poisson–lognormal recurrence-depth curriculum, optimizer/layer choices, and data healing/mixtures. | Can reduce retrofit cost and preserve general performance, but training remains more FLOPs-intensive per parameter and native adaptive stopping remains open. |
| Parcae stability training | [2604.12946v1](https://arxiv.org/abs/2604.12946v1) addresses residual-state dynamics through a negative-diagonal/discretized injection-parameterization constraint and uses per-sequence depth sampling. | Addresses residual explosion and loss spikes; scaling evidence is at small model sizes with explicit limitations. |
| ParaRNN | [2510.21450v2](https://arxiv.org/abs/2510.21450v2) solves nonlinear RNN recurrences with Newton iterations and parallel reductions. | Reports up to `665x` speedup over naive sequential application and 7B LSTM/GRU language models. It is an RNN training technique, not a drop-in transformer-attention method. |

These methods are not automatically exact fixed-point solvers. Their quality depends on the approximation, supervision, and whether training and inference use the same recurrence schedule.

### Reported scaling evidence

These are authors' reported preprint results, not independent replications for this archive:

| Study | Reported result | Important qualification |
|---|---|---|
| Geiping et al., [2502.05171v2](https://arxiv.org/abs/2502.05171v2) | 3.5B parameters, 800B tokens; test-time reasoning improves up to a computation load described as equivalent to 50B parameters. | Proof of concept on reasoning benchmarks, not a general compute-optimal law. |
| Zhu et al. (Ouro), [2510.25741v6](https://arxiv.org/abs/2510.25741v6) | Ouro 1.4B/2.6B, 7.7T tokens, iterative latent computation and entropy-regularized depth allocation; parity with up to 12B SOTA models on evaluated benchmarks. | Authors' claims; no controlled iso-FLOP law in the verified abstract. |
| Schwethelm et al., [2604.21106v4](https://arxiv.org/abs/2604.21106v4) | 116 runs over `r ∈ {1,2,4,8}` and roughly 50x compute; `φ=0.459`, 95% block-bootstrap CI `[0.41,0.53]`. At `r=4`, 410M looped is on par with 580M non-looped but costs like a 1B non-looped model. Hyperconnections give `φ≈0.65`. | `φ<1` means partial parameter equivalence. Downstream reasoning relationships remain unresolved. |
| Xiong et al., [2610.26030v2](https://arxiv.org/abs/2610.26030v2) | 592 runs, five sizes from about 58M to 919M, `T ∈ {1,2,4,8,16}` and varying `B`. At fixed size, asymptotic allocation is approximately `T* ∝ C^0.24`, `D* ∝ C^0.76`. With free size, the law favors no looping; two fully trained loops nearly match dense models with 27–32% fewer non-embedding parameters. At +8% compute, the looped model reports 0.007 nats lower loss. | A saturating effective-parameter coefficient and separate forward/backward compute accounting are used. |
| Prairie et al. (Parcae), [2604.12946v1](https://arxiv.org/abs/2604.12946v1) | At 140M/370M, optimal recurrence and tokens follow approximate power laws (`γ_mu ≈ 0.40`, `γ_D ≈ 0.78`); test-time loss follows a saturating exponential. Up to 1.3B, reports +2.99 CORE and +1.18 Core-Extended under fixed parameter/data budgets. | Small-architecture scaling and stability evidence, not a universal result. |
| Huang et al. (LRT), [2605.26797v2](https://arxiv.org/abs/2605.26797v2) | 1.3B/2.1B nanochat-style models; approximately `2x` ideal token compute for interleaved training; improved BPB/CORE at matched effective compute and about `9%` decoding latency overhead. | Specific backbone, data, optimizer, and evaluation protocol; not a production-scale replication. |
| Huang et al. (latent-feedback scaling), [2611.20404v1](https://arxiv.org/abs/2611.20404v1) | Fits 60M–271M models and checks a held-out 778M prediction; reports maximum 48% compute and 47% unique-data savings in its grid. | Explicit scarce-unique-data exception; different recurrence from full-bandwidth. |

The scaling laws are not directly interchangeable. Schwethelm uses `N_eff = N_once + r^φ N_rec`, an unsaturated `r^φ` effective-parameter form over the studied range; Xiong uses a saturating `g(T,B)` coefficient and separate forward/backward compute accounting; Parcae adds a test-time decay term. Architecture, optimizer, data, compute accounting, and baseline choice all affect the fitted exponents.

## Critical and serving results

- Chandradevan & Ghosh ([2612.17704v1](https://arxiv.org/abs/2612.17704v1)) report that additional loops improve single-hop atomic accuracy in Ouro/Huginn but do not close a latent two-hop composition gap across 52,827 real-fact queries. The authors argue that current training recomputes from prompt-prefix states instead of reusing intermediate factual states across loops.
- Nain et al. ([2612.20448v1](https://arxiv.org/abs/2612.20448v1)) compare whole-loop removal with layer pruning at equal saved computation. At 25% saved computation, the reported mean score loss is 0.1–1.4 points for loop removal versus 14–42 points for layer pruning in almost all cases. These are model- and criterion-specific results.
- Wang & Xu ([2612.21667v2](https://arxiv.org/abs/2612.21667v2)) analyze channel dominance and cross-channel interactions in shared looped weights, cautioning that local predictability of a unit's next write does not imply dynamical closure over longer horizons.
- Zhang et al. (SinkLoop, [2612.26528v2](https://arxiv.org/abs/2612.26528v2)) report 63–68% reduction in prefix KV/prefill FLOPs with aligned shallow-prefill KV reuse, matching full-depth LongBench multi-hop F1 within paired confidence intervals and about 4x more concurrent 8K requests on one 40GB GPU in their setup. This is an approximate-serving result with an empirical copy-compatibility boundary, not a universal serving guarantee.

These recent papers are counterevidence and implementation considerations, not proof that every looped architecture fails or that every serving approximation is valid.

## Evaluation guidance

A meaningful comparison should report:

1. whether recurrence is across depth, across tokens, or both;
2. unique parameters, effective depth, training FLOPs, unique tokens, inference FLOPs, and cache memory;
3. forward/backward loop counts `T` and `B`, the detach point, activation memory, gradient/state-norm and loss-spike diagnostics, and stability at deeper recurrence and in MoE models;
4. exact decoding versus parallel/Jacobi approximations and speculative/stand-in decoding, including whether training and inference use the same recurrence schedule;
5. validation loss together with multi-hop, compositional, and out-of-distribution reasoning evaluations, distinguishing atomic accuracy from composition;
6. previous-state/KV-cache memory, prompt-prefill cost, batch size, hardware, and quality under any serving approximation, with shallow prefill and KV reuse evaluated separately; and
7. independent replication beyond current model/loop caps before treating promising scaling claims as settled.

## Implementation provenance and reproduction

`PROVENANCE.md` contains the exact arXiv versions, repository commit pins, license-file checks, and linkage verification. Implementation links are for reproducibility, not endorsements or relicensing; commit pins do not assert current maintenance or execution of upstream code.

Run the original standard-library accounting demo with:

```bash
python examples/loop_recurrence_demo.py
```

No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored. Numerical claims are authors' reports from the pinned preprints; no training runs, checkpoint evaluations, or serving benchmarks were repeated for this contribution. ArXiv open access is not treated as a reuse license.
