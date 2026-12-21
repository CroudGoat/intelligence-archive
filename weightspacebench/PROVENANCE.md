# Provenance — WeightSpaceBench

## Source and exact pin

- **Repository:** [WeightLabs/WeightSpaceBench](https://github.com/WeightLabs/WeightSpaceBench)
- **Commit inspected:** `2ab65dc1b01c27ede1cc07c9eea3a7552dd69098` (2026-12-10)
- **Previous commit inspected for context:** `733276155cc3965c1df286c68efc4a03aea194c9`
- **Declared package license:** `Apache-2.0 AND CC-BY-4.0`
- **Persona attribution:** `wspb/data/persona/ATTRIBUTION.md` states that `statements.json` is a filtered subset of Anthropic persona evaluations and is not covered by the repository Apache license.

## Verification performed

- Inspected the repository README, package metadata, manifests, result CSV, validation tests, asset-fetching code, and persona attribution.
- Confirmed 3 suites, 15 tracks, and 128 unique tasks; the results CSV has 361 rows covering all 128 reference tasks with no duplicate baseline/task pairs, and recomputed aggregates match the README.
- Confirmed that the reference solver is `lambda t: t.reference(t.files)`, making its 128/128 result self-consistency rather than independent validation.
- Confirmed mutable Hugging Face `main` asset fetching with size-only cache checks and no commit/hash verification, and the absence of raw frontier run artifacts in the repository.
- Did not execute the benchmark suites or independently reproduce agent evaluations.

## Reproducibility and verification limits

- Reference-solver success is self-consistency, not independent validation. Frontier tables lack raw run artifacts in the repository.
- Asset versions are mutable and are not pinned by commit or content hash. Persona data have separate terms and require separate rights review.
- The README’s canary warning prohibits benchmark data from appearing in training corpora. This note does not reproduce the canary or any benchmark tasks.
- No independent benchmark execution or agent evaluation was performed for this note.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer requested deeper weight-space-programming research and PRs. This original critical research note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** the contribution contains newly written critical analysis and provenance metadata only. It does not vendor or relicense upstream code, manifests, tasks, personas, datasets, canaries, figures, or result artifacts.
- **Upstream rights:** the repository declares **Apache-2.0 AND CC-BY-4.0**, while persona data have separate terms. Preserve the WeightLabs attribution, repository commit, license notices, persona attribution, and the warning against training on benchmark data.
- **Attribution:** cite WeightLabs/WeightSpaceBench at commit `2ab65dc1b01c27ede1cc07c9eea3a7552dd69098` and its declared license and persona notices.
- **Verification boundary:** manifest and result-file consistency was checked, but independent benchmark validity and agent performance were not established.
