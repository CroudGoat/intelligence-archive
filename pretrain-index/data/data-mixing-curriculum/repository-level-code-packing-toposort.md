---
id: repository-level-code-packing-toposort
name: "Repository-Level Code Packing via Dependency Topological Sorting"
category: data-mixing-curriculum
modalities:
  - text
era: 2024
summary: "Parses intra-repository import/dependency graphs across source code files, breaks cycles deterministically (minimal-in-degree / lexicographical tie-breaking), and concatenates files in definition-before-use order inside one training context (DeepSeek-Coder, StarCoder 2, Qwen2.5-Coder) to teach cross-file symbol resolution and repo-scale reasoning."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T3_production_adopted
aliases:
  - Repo-Level Packing
  - Dependency Topological Packing
  - Cross-File Code Packing
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: data-pipeline
symptoms_addressed:
  - long-context-degradation
  - val-downstream-mismatch
edges:
  requires:
    - minhash-and-exact-deduplication
  synergizes_with:
    - fill-in-the-middle-fim
    - sequence-length-curriculum
    - document-packing-intra-doc-masking
    - rope-and-context-extension
  conflicts_with: []
  evolved_from:
    - document-packing-intra-doc-masking
observations:
  - source_label: "DeepSeek-Coder (Guo et al., 2024)"
    date: "2024-01"
    scale:
      params_total: "1.3B / 6.7B / 33B"
      tokens: "2T"
      seq_len: 16384
    outcome: positive
    metric: "repo_level_code_completion"
    delta: "Concatenating entire repository files sorted by import-dependency DAG inside 16K contexts substantially improved cross-file code completion (CrossCodeEval) and project-level FIM"
    notes: "Used repository-level deduplication rather than file-level deduplication to avoid splitting imported dependencies."
    source_url: "https://arxiv.org/abs/2401.14196"
    locator: "Section 2.2-2.3"
  - source_label: "StarCoder 2 and The Stack v2 (Lozhkov et al., 2024)"
    date: "2024-02"
    scale:
      params_total: "3B / 7B / 15B"
      tokens: "3.3T - 4.3T"
    outcome: positive
    metric: "repo_context_packing_adoption"
    delta: "Packed related files from the same repository (plus issues, PRs, and notebooks) together during long-context training phases"
    notes: "Paired with creator opt-out registries and secret scanning."
    source_url: "https://arxiv.org/abs/2402.19173"
    locator: "Section 3-4"
  - source_label: "Qwen2.5-Coder (Hui et al., 2024)"
    date: "2024-09"
    scale:
      params_total: "0.5B - 32B"
      tokens: "5.5T"
    outcome: positive
    metric: "repo_level_and_agentic_coding"
    delta: "Adopted repository-level file organization with dependency-aware ordering and repo-level FIM during mid-/long-context pre-training stages"
    notes: "Supports full cross-file context learning up to 128K context."
    source_url: "https://arxiv.org/abs/2409.12186"
    locator: "Section 2-3"
assumptions:
  relies_on:
    - "Repository-level (not file-level!) deduplication so utility modules referenced by multiple files are not stripped out of their repo"
    - "Special file-boundary delimiter tokens encoding relative file path (e.g., <file_sep>path/to/file.py)"
    - "Cross-file causal attention enabled within a repository pack (resetting mask ONLY between distinct repositories)"
  why_it_stalled: "Early code datasets flattened GitHub into isolated, randomly shuffled single files and ran file-level dedup—making every cross-file import an unresolvable hallucination."
sources:
  - title: "DeepSeek-Coder: When the Large Language Model Meets Programming -- The Rise of Code Intelligence"
    url: "https://arxiv.org/abs/2401.14196"
    kind: paper
  - title: "StarCoder 2 and The Stack v2: The Next Generation"
    url: "https://arxiv.org/abs/2402.19173"
    kind: paper
  - title: "Qwen2.5-Coder Technical Report"
    url: "https://arxiv.org/abs/2409.12186"
    kind: paper
---

## Problem & Motivation

Real-world software engineering rarely lives inside a single isolated file. When code pre-training shuffles individual files randomly across batches and applies **file-level** deduplication, every `import foo from './utils'` points to unseen symbols. The model is forced to guess signatures, types, and helper semantics instead of learning to attend backward across earlier files in the context window.

Repository-level code packing reconstructs each project's import graph and serializes files in **definition-before-use** order so later callers can genuinely resolve symbols from earlier definitions inside the same causal attention window.

## Mechanism & Clean-Room Architecture

1. **Repo-Level Deduplication:** Deduplicate clones and forks at the *repository* granularity (e.g., MinHash over concatenated repo contents) so shared boilerplate files aren't blindly ripped out of an active repository.
2. **Import / Dependency Parsing:** Parse imports (`import`, `from ... import`, `#include`, `require`, `use`) per language via regex or tree-sitter AST into directed edges `dependency -> importer` (so definitions precede callers).
3. **Cycle-Safe Topological Sort:** Run Kahn's algorithm with a deterministic min-heap; whenever circular imports leave zero zero-in-degree nodes, break the cycle by popping the remaining node with the **lowest in-degree** (tie-breaking by shortest path/lexicographical path or file role—e.g., placing `README` / config early and `tests/` later).
4. **Packed Serialization with Repo-Boundary Masks:** Format each file with explicit path header tokens (`<repo_name>...\n<file_sep>src/utils.py\n...`). Keep cross-file causal attention **on** within one repo, and apply intra-document attention masking (`document-packing-intra-doc-masking`) **only between distinct repositories**.

```python
import heapq

def cycle_safe_toposort(files: list[str], deps: dict[str, set[str]]) -> list[str]:
    # deps[caller] = set of local repo files that `caller` imports
    file_set = set(files)
    in_deg = {f: 0 for f in files}
    adj = {f: [] for f in files}
    for caller, imported in deps.items():
        if caller not in file_set:
            continue
        for dep in imported:
            if dep in file_set and dep != caller:
                adj[dep].append(caller)
                in_deg[caller] += 1

    remaining = set(files)
    order: list[str] = []
    # Kahn's algorithm with minimal-in-degree cycle breaking
    while remaining:
        ready = [f for f in remaining if in_deg[f] == 0]
        if ready:
            heap = ready
            heapq.heapify(heap)
            while heap:
                u = heapq.heappop(heap)
                if u not in remaining:
                    continue
                remaining.remove(u)
                order.append(u)
                for v in adj[u]:
                    if v in remaining:
                        in_deg[v] -= 1
                        if in_deg[v] == 0:
                            heapq.heappush(heap, v)
        else:
            # Circular import: pick node with smallest in-degree, tie-break lexicographically
            u = min(remaining, key=lambda f: (in_deg[f], f))
            remaining.remove(u)
            order.append(u)
            for v in adj[u]:
                if v in remaining:
                    in_deg[v] = max(0, in_deg[v] - 1)
    return order
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **File-level dedup silently destroys repos:** If you run standard file-level MinHash before repo packing, common `__init__.py`, `utils.py`, or license/config templates vanish from 99% of repos, shattering dependency graphs. Switch to repo-level dedup for the repo-packing stage (and optionally keep single-file shards separately).
- **Mixing intra-doc mask granularity:** If your dataloader resets FlashAttention `cu_seqlens` at `<file_sep>` instead of `<repo_sep>`, you completely erase the cross-file attention signal you just paid to sort! Always reset `cu_seqlens` and RoPE positions strictly at **repository** boundaries.
- **Unbounded monorepos dominate early epochs:** A single giant monorepo (e.g., Chromium/Linux) can consume huge chunks of a batch. Split mega-repos into connected components / subpackages (`<= 4x` training context length) and cap per-repo sampling weight.
- **Format parity with post-training & inference:** Match `<repo_name>` / `<file_sep>` delimiter formatting with your repo-level FIM (`fill-in-the-middle-fim`) and coding agent prompt formats; include a fraction of *randomly ordered* repos too so the model handles caller-before-definition contexts robustly.
- **Static build artifacts & vendored dirs:** Exclude `node_modules/`, `vendor/`, `dist/`, lockfiles, and auto-generated protobuf outputs *before* building the dependency graph, or they'll flood the front of every topological sort.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Fraction of repo-sorted vs. file-shuffled code | `~20 - 50%` (often ramped up in long-context mid-training) | Medium | Preserves both short-snippet and cross-file skills |
| Sub-repo chunk cap | `16K - 128K` tokens (matching stage context length) | High | Prevents monorepos from causing massive truncation waste |
| Random-order repo augmentation | `10 - 20%` of repo packs | Low | Teaches retrieval when definitions appear *after* usage or in FIM |
| Repo delimiter tokens | Dedicated `<repo_name>`, `<file_sep>` special tokens | High | Ensure they never collide with real code text |
| Vendored / generated exclusion | Strip `node_modules/`, `*.min.js`, lockfiles, build dirs | High | Crucial for dependency cleanliness |

## 100-Step Smoke Test

- Pick 10 real multi-file Python/TS/Rust repos, run `cycle_safe_toposort`, and verify helper/type modules appear *before* entrypoints/tests (`main.py`, `test_*.py`) even when circular imports exist.
- Verify `cu_seqlens` / `position_ids` do **not** reset across `<file_sep>` within a repo, and **do** reset across distinct `<repo_name>` boundaries.
- Confirm vendored folders and huge generated files are excluded from top-sorted positions.

## When NOT to Use

- Short-context (`<= 2K`) tiny proxy runs where almost no multi-file dependency pairs fit inside a single context window.
- Purely competitive-programming or isolated single-function algorithm datasets with zero cross-file imports.
