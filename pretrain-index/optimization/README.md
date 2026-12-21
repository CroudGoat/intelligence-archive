# pretrain-index optimization pillar mirror

This directory mirrors a curated subset of technique Markdown entries from [Sudhendra/pretrain-index](https://github.com/Sudhendra/pretrain-index) at commit `43d662b513b47cb68180d7b075171f3bba807f06`.

## Scope

| Category | Assigned | Mirrored | Excluded |
|---|---:|---:|---:|
| `objectives-losses` | 15 | 8 | 7 |
| `optimizers` | 24 | 18 | 6 |
| `schedules-batching` | 8 | 7 | 1 |
| `training-stability` | 8 | 8 | 0 |
| **Total** | **55** | **41** | **14** |

**14 confirmed defective or rights-review entries are excluded.** See [PROVENANCE.md](PROVENANCE.md) for the reasons and complete inventory.

Filenames and category paths are preserved for included entries under `pretrain-index/optimization/<category>/<filename>`. Frontmatter edges are preserved as source metadata and may reference excluded or unmirrored techniques. Only the remaining technique Markdown and its inline/code-fence pseudocode are included. External papers, figures, datasets, weights, checkpoints, and external repository artifacts are not vendored.

## Licensing and provenance

The source repository dedicates its original content and code to **CC0 1.0 Universal** and describes clean-room original synthesis with independent minimal pseudocode. This is a rights basis, not an independent technical or license certification. See [PROVENANCE.md](PROVENANCE.md) for the file inventory, exclusions, and review limits, and [NOTICE.md](NOTICE.md) for the CC0 notice and archive MITNC-1.0 notice/flow-down. Cited external works retain their own licenses.

## Validation

- Mirror integrity: **41/41** included files match after CRLF/LF normalization; **0 content discrepancies**.
- Frontmatter: **41/41** included entries parsed with the required fields and matching IDs.
- Fenced Python: **42** included blocks passed syntax compilation; the snippets were not executed.
- The general archive validator is run by the maintainer; final combined results are recorded in the PR description. External citation targets and technical claims were not comprehensively network-validated.
