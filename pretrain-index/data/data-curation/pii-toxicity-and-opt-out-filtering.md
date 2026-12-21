---
id: pii-toxicity-and-opt-out-filtering
name: "Web-Scale PII Scrubbing, Toxicity Filtering & Creator Opt-Out Pipelines"
category: data-curation
modalities:
  - text
era: 2024
summary: "Operationalizes privacy, safety, and licensing compliance at trillion-token scale using high-throughput regex PII redaction (replacing slow neural NER), secret/credential scanning and repository opt-out registries (StarCoder 2 / The Stack v2), and lightweight fastText toxicity/NSFW classifiers tagged as metadata rather than blunt keyword deletion."
optimizes:
  - downstream-inference
  - stability
evidence_tier: T3_production_adopted
aliases:
  - PII Scrubbing
  - Opt-Out Registries
  - Secret Scanning
  - Toxicity Tagging
  - Dolma PII Pipeline
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - sample-efficiency
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - heuristic-and-url-rule-filtering
    - benchmark-decontamination-and-canary-probes
    - goldfish-loss-memorization-mitigation
  conflicts_with: []
  evolved_from:
    - heuristic-and-url-rule-filtering
observations:
  - source_label: "Dolma (Soldaini et al., ACL 2024)"
    date: "2024-02"
    scale:
      tokens: "3T"
    outcome: positive
    metric: "throughput_and_pii_coverage"
    delta: "Replaced slow neural NER (e.g., Presidio) with fast compiled regex PII redaction (emails, phone numbers, IP addresses) and fastText NSFW/hate classifiers to process 3T tokens cheaply"
    notes: "Documented precision/recall trade-offs and published the full open toolkit."
    source_url: "https://arxiv.org/abs/2402.00159"
    locator: "Section 3.3-3.4"
  - source_label: "StarCoder 2 and The Stack v2 (Lozhkov et al., 2024)"
    date: "2024-02"
    scale:
      params_total: "3B / 7B / 15B"
      tokens: ">4T"
    outcome: positive
    metric: "compliance_and_secret_removal"
    delta: "Integrated creator opt-out registries (Am I in The Stack) plus automated secret/API-key detection and PII masking across repository-scale code corpora"
    notes: "Maintains auditable provenance for public code pre-training."
    source_url: "https://arxiv.org/abs/2402.19173"
    locator: "Section 2-3"
  - source_label: "RedPajama (Weber et al., NeurIPS 2024)"
    date: "2024-11"
    scale:
      tokens: "30T+ (RedPajama-V2)"
    outcome: positive
    metric: "metadata_driven_filtering"
    delta: "Shipped toxicity, safety, and quality signals as reusable per-document metadata annotations rather than baking irreversible hard deletions into the base corpus"
    notes: "Enables downstream researchers to calibrate thresholds without re-running raw crawls."
    source_url: "https://arxiv.org/abs/2411.12372"
    locator: "Section 2-3"
assumptions:
  relies_on:
    - "Pre-compiled linear-time regex engines (e.g., Rust regex / RE2) to avoid catastrophic backtracking on adversarial web strings"
    - "Calibrated placeholder tokens (e.g., |||EMAIL_ADDRESS|||) that do not collide with real syntax or code"
  why_it_stalled: "Blunt blocklist deletion erases medical, security, legal, and dialectal text while neural NER is far too slow for 10T-30T token crawls."
sources:
  - title: "Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research"
    url: "https://arxiv.org/abs/2402.00159"
    kind: paper
  - title: "StarCoder 2 and The Stack v2: The Next Generation"
    url: "https://arxiv.org/abs/2402.19173"
    kind: paper
  - title: "RedPajama: an Open Dataset for Training Large Language Models"
    url: "https://arxiv.org/abs/2411.12372"
    kind: paper
---

## Problem & Motivation

Public web crawls and source code repositories contain sensitive personal data (emails, phone numbers, home addresses, SSNs), live cloud credentials/API keys, legally opted-out domains/repositories, and extreme toxic or CSAM/malware content. Shipping raw sensitive strings into pre-training risks verbatim memorization, privacy/regulatory exposure, and safety failures—yet naive heavy-handed filtering (e.g., full neural NER on 30T tokens or deleting any document containing a sensitive keyword) is either orders of magnitude too slow or silently strips legitimate educational, medical, cybersecurity, and minority-dialect speech.

## Mechanism & Clean-Room Architecture

Production pipelines decouple **compliance gating**, **inline redaction**, and **metadata scoring**:

1. **Opt-Out & Provenance Gate (Hard Drop):** Filter URLs, domains, and Git repository IDs against versioned opt-out registries, `robots.txt`/license manifests, and hashes of previously removed records—keeping an immutable audit trail linking each retained document to its snapshot version.
2. **Linear-Time Regex PII & Secret Redaction:** Replace emails, phone numbers, IPv4/IPv6 addresses, credit cards (with Luhn check to cut false positives), and high-entropy API keys/PEM blocks with consistent typed placeholders (e.g., `<EMAIL>`, `<IP_ADDRESS>`, `<SECRET_KEY>`). Avoid dropping the entire document unless PII density exceeds a threshold (e.g., leaked CSV dumps).
3. **Lightweight Classifier Tagging (Soft Metadata):** Run fastText/linear NSFW, toxicity, and spam classifiers and attach continuous probability scores as per-document metadata (RedPajama-V2 style) rather than immediately deleting raw shards.

```python
import re

# Linear-time patterns (in production use Rust `regex` or Google `re2` to guarantee O(n))
PII_PATTERNS = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("IPV4", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b")),
    ("PEM_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
]

def scrub_pii_document(
    text: str,
    max_replacements: int = 10,
    placeholder_fmt: str = "|||{kind}|||",
) -> tuple[str | None, dict[str, int]]:
    counts: dict[str, int] = {}
    total = 0
    for kind, pattern in PII_PATTERNS:
        text, n = pattern.subn(placeholder_fmt.format(kind=kind), text)
        counts[kind] = n
        total += n
    # Drop extreme PII-dump documents (e.g. raw contact tables / leaked logs)
    if total > max_replacements:
        return None, counts
    return text, counts
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Placeholder token pollution in code & prose:** If your redaction placeholder (e.g., `EMAIL_ADDRESS`) is *not* rare or well-structured—or if you over-redact `1.2.3.4` version numbers (`v2.1.0.3` / software semver!) as IPv4 addresses—you teach the model to emit `<IP_ADDRESS>` inside technical documentation and changelogs. Require octet range validation (`0–255`) and exclude common placeholder/example domains (`example.com`, `127.0.0.1`, `0.0.0.0`).
- **Keyword toxicity lists systematically bias corpora:** Hard keyword blocklists delete African American English, LGBTQ+ discourse, breast-cancer articles, and cybersecurity write-ups alongside genuine abuse. Prefer calibrated multi-label classifiers saved as metadata scores and inspect false positives on medical/security/dialect test sets.
- **Regex backtracking DoS:** A single malformed minified JS line or 500 KB base64 blob can stall Python's backtracking `re` engine indefinitely on a distributed worker. Use non-backtracking engines (`re2` / Rust `regex`) and enforce per-document timeouts.
- **Secret false positives in code tests:** Unit tests contain dummy keys (`AKIAIOSFODNN7EXAMPLE`) and hex hashes; use prefix + entropy + length heuristics and allow-list known RFC/AWS documentation test fixtures.
- **Unrepeatable opt-out provenance:** Rebuilding shards later without pinning the opt-out registry snapshot version breaks exact reproducibility across ablations and continual pre-training replay buffers.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| Regex engine | `re2` or Rust `regex` (linear time) | High | Prevents worker hangs on pathological web text |
| Max PII hits before drop | `5 - 15` replacements per doc | Medium | Drops raw contact dumps without deleting articles with one author email |
| Version / loopback exclusion | Skip `127.0.0.1`, `0.0.0.0`, `example.com` | Medium | Avoids corrupting networking tutorials & code docs |
| Toxicity action | Metadata tagging first; calibrated threshold at mixing time | High | Preserves reversibility and protects specialized domains |
| Opt-out manifest | Snapshot-pinned SHA/registry ID | High | Required for compliance audits & replay consistency |

## 100-Step Smoke Test

- Run PII scrubbing over 1,000 mixed prose + code docs (including RFC docs, Python networking tutorials, changelogs with semver numbers, and synthetic fake credentials) and inspect every replacement diff.
- Verify **0** worker hangs on a pathological 1 MB repetitive string benchmark (confirms linear-time regex engine).
- Check the toxicity classifier's top-50 highest-scoring documents that contain legitimate terms (medical, legal, dialectal) to tune calibration before mixing.

## When NOT to Use

- Aggressive PII/IP redaction on synthetic coding/DevOps benchmarks where dummy RFC-1918 addresses (`10.0.0.1`, `192.168.1.1`) are part of valid config semantics (use allow-lists instead of blanket IP replacement).
- Relying solely on pre-training filtering for user-facing safety guarantees—pre-training hygiene reduces risk and memorization, but does not replace post-training alignment and serving guardrails.
