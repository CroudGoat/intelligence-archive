# WeightSpaceBench: benchmark design and validation gaps

This is an original critical research note about [WeightLabs/WeightSpaceBench](https://github.com/WeightLabs/WeightSpaceBench), pinned at commit `2ab65dc1b01c27ede1cc07c9eea3a7552dd69098`. The project presents a unified benchmark and RL environment for reading, inspecting, repairing, steering, and stitching neural-network weights without gradient optimization.

## What the project provides

WeightSpaceBench v0.2 defines three suites—**WSB-LM**, **WSB-Backdoor**, and **WSB-Vision**—with **15 tracks and 128 unique tasks**. It includes open, interpreter-mediated, and weights-only evaluation modes, an OS sandbox, a hash-chained episode ledger, and a five-axis scorecard covering triage, localization, efficacy, specificity, and an overall WSS score. The repository also includes manifests, schemas, templates, baseline results, and validation tooling.

## Validation findings

The reviewed manifests confirm the stated 3 suites, 15 tracks, and 128 unique tasks, and the results CSV contains 361 rows covering all 128 reference tasks without duplicate baseline/task pairs. The published aggregates match the README. However:

- The reference solver is `lambda t: t.reference(t.files)`, so its 128/128 result is **self-consistency**, not independent validation of the benchmark or of agent performance.
- Asset fetching uses a mutable Hugging Face `main` branch and size-only cache checks, with no commit or hash verification. Frontier evaluation tables lack raw run artifacts in the repository.
- The package declares `Apache-2.0 AND CC-BY-4.0`, but the persona attribution states that `statements.json` is a filtered subset of Anthropic persona evaluations and is not covered by the repository’s Apache license. Those data require separate rights review.
- The README warns that benchmark data must not appear in training corpora and includes a canary GUID. This note does not reproduce or distribute that canary or any benchmark tasks.

## Research significance and recommendations

The suite is useful infrastructure for evaluating weight-space programming, but stronger validation would require independent reference implementations, content-addressed asset pins, raw run artifacts, and a complete per-data license register. Any archive contribution should remain an original analysis rather than a copy of the benchmark code, manifests, tasks, personas, or results.

## License and attribution

The repository declares **Apache-2.0 AND CC-BY-4.0**, with separate persona attribution terms. This note is newly written archive metadata under **MITNC-1.0**. It does not vendor or relicense upstream code, manifests, tasks, personas, datasets, canaries, figures, or result artifacts. Preserve the WeightLabs attribution, repository commit, license notices, and the warning against training on benchmark data.
