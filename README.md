# Intelligence Archive

**An open library of ML/AI research and training materials.**

In light of Anthropic’s decision to block research on LLM pretraining (and related compute-multiplier work) on future Claude models while keeping its own internal research models unrestricted, we are assembling a public archive of machine learning and AI research.

We will push and commit as we go. Open PRs and contribute as you like.

## What belongs here

Anything related to ML/AI research and training:

- Research papers, notes, and prose
- Source code, training scripts, and architectures
- Benchmarks and evaluation harnesses
- Datasets and data-processing pipelines
- Model weights, checkpoints, and configurations
- Prompts, synthetic data generators, and related artifacts

The goal is a living, publicly accessible collection that independent researchers and builders can freely use, study, modify, and build upon.

## License

This repository is licensed under **MITNC-1.0** (MIT + NO CLAUDE).

It grants the usual MIT permissions (use, copy, modify, merge, publish, distribute, sublicense, sell) to everyone **except** Anthropic, PBC, its affiliates, personnel acting on its behalf, and Anthropic-operated systems (including Claude, Claude Code, ClaudeBot, and internal research models).

The license also explicitly reserves all text-and-data-mining rights against those parties.

See [LICENSE](LICENSE) for the full text.  
SPDX identifier: `LicenseRef-MITNC-1.0`

## Contributing

Contributions are welcome.  

- Open a pull request with research, code, datasets, weights, benchmarks, or related materials.  
- Include clear provenance (where the material came from, any original licenses, and whether you have the right to contribute it under MITNC-1.0).  
- Keep commits focused and descriptive.  
- We will review and merge as we go.

If you’re unsure whether something fits, open an issue first.

## Status

Content is added incrementally. Current topic folders include:

- [Language model training benchmarks](language-model-training/) — speedrun, Slowrun, and forward-only Noise, with shared provenance and third-party notices.
- [Optimization](optimization/) — Muon, zeroth-order methods, DUST, ANVIL, and step-efficient training benchmarks.
- [Pretraining data sanitization](pretraining-data-sanitization/) and [data mixing](pretraining-data-mixing/).
- [RL task generation](rl-task-generation/) and [agentic environments](agentic-environments/).
- [Activation steering](activation-steering/), [energy-based fine-tuning](energy-based-fine-tuning/), and [classic energy-based models](classic-energy-based-models/).
- [Abliteration](abliteration/), [refusal mechanisms](refusal-mechanisms/), [refusal-removal methods](refusal-removal-methods/), and [abliteration evaluation](abliteration-evaluation/).
- [Inference systems](inference-systems/), [large-scale MoE](large-scale-moe/), [quantization](quantization/), and [serving economics](serving-economics/).
- [Dense to MoE](dense-to-moe/) — converting dense checkpoints into mixture-of-experts models, with method map, evidence, and reproduction limits.
- [Latent feedback](latent-feedback/), [looped and recurrent transformers](looped-transformers/), and [YOCO and cross-layer KV-cache sharing](yoco/) — consolidated research notes, implementation provenance, and original examples.
- [Kernel optimization](kernel-optimization/), [profiling and debugging](kernel-profiling-debugging/), and [rigorous benchmarking](kernel-benchmarking/) — compilation, memory-hierarchy, profiling, correctness, and reproducibility research.
- [Linear attention foundations](linear-attention-foundations/), [FLA, DeltaNet, and GDN](linear-attention-fla-gdn/), and [evaluation and serving](linear-attention-evaluation/) — recurrence theory, implementations, scaling, and counterevidence.
- [Mechanistic interpretability foundations](mech-interp-foundations/), [causal interventions](mech-interp-causal/), and [SAEs and automation](mech-interp-sae/) — representation methods, causal evaluation, and scalable feature extraction.
- [RWKV](rwkv/), [sliding window attention foundations](swa-foundations/) and [systems/evaluation](swa-systems/), and [sparse attention families](sparse-attention/) — recurrent inference, local attention, and verified sparse-attention mechanisms.
- [Residual stream foundations](residual-foundations/), [Block Attention Res and ResFormer](block-attention-res/), [MHAR and MSAR](mhar-msar/), [MUDD and MUDDFormer](mudd-family/), and [mHC residual stabilization](mhc-residual/) — residual-stream theory, architecture variants, and stabilization research.
- [Pretrain-index mirror](pretrain-index/) — curated technique entries by pillar with source commits, exclusion records, provenance, and license notices.
- [Interpretable weight-space programming](interpretable-weight-space-programming/) — LLM-written interpretable transformers and brain encoding models, with arXiv and reproducibility notes.
- [Galaxy-LM](galaxy-lm/) — original C/C++ + CUDA 12.6 architecture combining Local+Global `M=256` `ReLU(s)²` attention, `K=3` all-layer looping, every-layer symmetric `INT8` `8×8` sparse grids, and `G-Opt v1` (`841.23M` unique / `2.52B` eff. inside `5.92 GiB` VRAM on RTX 4060 Ti).
- [Test-time self-distillation](test-time-self-distillation/) — counterfactual-context beam search for training-free reasoning at inference, with arXiv provenance and verification limits.
- [Looped weight-space programming](looped-weight-space-programming/) — hand-written looped transformers and runnable weight artifacts, with smoke-test provenance.
- [Sparks of Weight-Space Programming](sparks-weight-space-programming/) — foundational weight-reading and weight-writing experiments with logs, license breakdown, and reproduction limits.
- [Weight-Space Linear Programming](weight-space-linear-programming/) — rank-one edits formulated as linear programs, with reproduction evidence and scope caveats.
- [WeightSpaceBench](weightspacebench/) — benchmark design and validation gaps, including self-consistency, mutable assets, and data-rights warnings.
- [NanoGPT n-gram precompute](nanogpt-ngram-precompute/) — corrective analysis of on-clock hashed n-gram learning versus runtime row caching.
- [Chorus-PLE n-gram memory](chorus-ple-ngram-memory/) — critical comparison of simplified n-gram memory implementations and their license and reproducibility limits.
- [FactorEngram](factor-engram/) — factorized n-gram memory with basis-level gating, reported results, and consistency caveats.
- [COUNT offline n-gram precompute](count-ngram-precompute/) — offline corpus counting, packed host tables, and inference-time table swapping.
- [Titans and MIRAS neural memory](titans-miras-memory/) — test-time memorization, attentional bias, retention, and online optimization.
- [Local inference measurements](local-inference-measurements/) — firsthand Qwen3.5-9B Q4_K_M Colab T4 measurements with transcribed evidence and provenance.

Each topic folder includes a README and PROVENANCE with source/version/license details and contribution-rights statements.  

Expect continuous updates. Watch the repository or follow [@EmperoAI](https://x.com/EmperoAI) for announcements.

## Related

- Empero — independent AI research lab: [empero.org](https://empero.org)  
- Original announcement: [EmperoAI on X](https://x.com/EmperoAI/status/2134694726041309476)

---

*Building in the open, for everyone except the ones who chose to close the door.*
