# Pretraining Data Mixing

*Archive note: corrected contribution derived from PR #16 (`refs/pull/16/head`). Original prose; no upstream code, datasets, weights, or other artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for source pins and unresolved issues.*

This folder is limited to selecting pretraining-domain mixtures: DoReMi, Data Mixing Laws, RegMix, and SlimPajama-DC. Document cleaning, deduplication scope, PII, toxicity, licensing, and contamination are covered in [pretraining-data-sanitization](../pretraining-data-sanitization/README.md).

## DoReMi

DoReMi uses Group-DRO excess-loss optimization on a small proxy model to infer domain weights without using downstream tasks, then resamples the data for a larger model.

**Authors' claim (abstract only; not reproduced):** on The Pile, a 280M proxy supplied weights for an 8B model; average few-shot downstream accuracy improved by 6.5 percentage points, baseline accuracy was reached with 2.6× fewer training steps, and perplexity improved across all 22 domains.

The full paper additionally reports that Wikipedia and arXiv were heavily downweighted. A 1B proxy produced different weights and did not continue the improvement seen from smaller proxies; the authors discuss possible local minima and optimization difficulties. Proxy choice is therefore not neutral.

## Data Mixing Laws

The proposed fitted form is `L_i(r) = c_i + k_i·exp(Σ_j t_ij·r_j)`, where `r` contains mixture proportions. It predicts domain or aggregate losses from small training runs.

**Authors' claim (abstract only; not reproduced):** the method optimized a 1B RedPajama model trained for 100B tokens to a performance comparable to the default mixture trained for 48% more steps.

This is a fitted empirical form, not a universal law. The paper examines two-, three-, and five-domain settings and small-scale fits; its own limitations discussion notes that a mixture that is better at small scales does not always remain better at large scales.

## RegMix

RegMix trains many small models on diverse mixtures, fits a regression model, and uses predicted performance to select a mixture for a larger run.

**Authors' claim (abstract only; not reproduced):** the main fit used 512 models **with 1M parameters each**, each trained for 1B tokens. RegMix consistently outperformed human selection in experiments involving models up to 7B and 100B training tokens.

The full paper reports that mixture choice changed single-task performance by as much as 14.6 percentage points. It also finds that general web corpora, rather than data perceived as high-quality such as Wikipedia, had the strongest positive correlation with downstream performance.

## SlimPajama-DC

**Authors' claim (abstract only; not reproduced):** SlimPajama reduces the 1.2T-token RedPajama dataset to 627B tokens.

The full paper specifies a low-length filter for documents under 200 characters and global MinHashLSH deduplication with Jaccard similarity 0.8 over preprocessed lowercase 13-grams. It reports that the full-mix DC-6 configuration had the best average among the SlimPajama configurations, while RefinedWeb-only DC-7 had the highest average overall but the highest training loss. Thus, lower training loss did not necessarily mean better downstream performance.

Here “global” means deduplication across data sources. This is not interchangeable with global deduplication across Common Crawl snapshots, which FineWeb rejected; see [pretraining-data-sanitization](../pretraining-data-sanitization/README.md) for the contrasting evidence and decontamination caveats.

## Practical caveats

- Do not assume “upsample Wikipedia for quality” is always optimal: DoReMi and RegMix can downweight it, and RegMix finds a stronger correlation for general web corpora.
- Do not assume global deduplication always helps; the unit of deduplication matters. See the sanitization folder for FineWeb's per-crawl result.
- Do not equate lower loss with better downstream performance; SlimPajama-DC provides a direct counterexample.
- Proxy scale, domain definition, fitted functional form, and training scale all affect transfer. Most numerical results above are authors' reported findings at the stated scales, not independently reproduced archive experiments.
