# Pretraining Data Sanitization

*Archive note: corrected contribution derived from PR #16 (`refs/pull/16/head`) and the contamination-survey material from PR #17 (`refs/pull/17/head`). Original prose; no upstream code, datasets, weights, or other artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for pins and verification limits.*

This folder covers FineWeb, decontamination, PII, toxicity, licensing, and contamination. Domain-mixture optimization is covered separately in [pretraining-data-mixing](../pretraining-data-mixing/README.md); task-generation and agentic-benchmark applications are cross-linked at the end rather than repeated here.

## FineWeb / FineWeb-Edu

**Authors' claim (abstract only; not reproduced):** the paper describes FineWeb as 15 trillion tokens derived from 96 Common Crawl snapshots and FineWeb-Edu as a 1.3-trillion-token educational subset.

The pinned full paper reports the following pipeline and ablations. These are the authors' reported results, not experiments reproduced for this archive.

- **Pipeline:** WARC + Trafilatura extraction (which outperformed WET in the ablation) → base filtering (URL blocklist, FastText English score ≥ 0.65, and MassiveText filters) → per-crawl MinHash deduplication → selected C4 filters → custom filters → PII anonymization at release.
- **MinHash:** word 5-grams, 112 hashes in 14×8 buckets, targeting documents at approximately 75% similarity. A transitive clustering step joins duplicate clusters.
- **Global deduplication was rejected:** in the 2013–48 slice, the globally deduplicated remainder performed worse than the data that global deduplication had discarded. Per-snapshot deduplication (20T tokens) matched RefinedWeb; additional URL, line, and three-line deduplication also performed worse.
- **C4 filtering:** the terminal-punctuation filter produced the largest single C4 gain but was excluded because it removed about 30% of tokens.
- **Custom filters:** together they removed about 22% of tokens. The paper says to drop documents with a lines-ending-in-punctuation fraction ≤ 0.12, duplicated-line character fraction ≥ 0.1, or lines-shorter-than-30-characters fraction ≥ 0.67.
- **FineWeb-Edu:** Llama-3-70B-Instruct scored 460,000 documents from 0–5 for educational value. A linear regressor over frozen Snowflake-arctic-embed-m embeddings was trained against those teacher labels (held-out F1 82% at the selected threshold), and a score ≥ 3 was selected. At 350B tokens, the authors report MMLU increasing from 33% to 37% and ARC from 46% to 57%.

### Sanitization limits and license

- **PII:** release-time anonymization uses regexes for email addresses and public IP addresses only; this is not comprehensive PII removal.
- **Toxicity:** URL-level filtering is used to reduce NSFW/toxic content, but the authors explicitly warn that a significant number of potentially toxic or harmful documents remain.
- **Decontamination:** benchmark decontamination is not documented as part of the released FineWeb pipeline. The paper also says its Paloma domain-fit evaluation intentionally did not perform decontamination. FineWeb therefore must not be assumed contamination-free.
- **License:** FineWeb is released under **ODC-By 1.0 plus Common Crawl Terms of Use**. This wording does not imply that every underlying web document is openly licensed.

## Decontamination and contamination

- **Inherited conventions:** Yang et al. describe GPT-3's 13-gram overlap convention and GPT-4's 50-character convention. The original model reports were not independently checked; these definitions are second-hand through Yang et al.
- **Dolma:** for Dolma v1.0/v1.5, exact paragraphs longer than 13 Unicode-segmented tokens that appear in Paloma are marked, and documents containing a marked paragraph are removed for OLMo-1B training (at most 0.02% of documents in the paper's main text). **Dolma v1.6 is not decontaminated.**
- **Dolma's WIMBD-based audit:** six PromptSource datasets were completely contaminated (100%), including the Winograd Schema Challenge, SICK, AX, SemEval Task 1, COPA, and AXb. OpenAI HumanEval, WIC, ESNLI, and SNLI had over 90% of their test sets represented. The contaminated datasets were excluded from Dolma's downstream evaluations, **not removed from the corpus**.
- **Evasion and detection:** Yang et al. show that paraphrasing and translation can evade n-gram and some embedding detectors. A 13B model fine-tuned on rephrased MMLU reached 85.9 while the rephrased cases were undetected by n-gram overlap. Their LLM decontaminator combines embedding top-k retrieval with a strong-LLM judge, improving detection at substantial computational cost.
- **Authors' claim (abstract only; not reproduced):** Yang et al. report 8–18% HumanEval overlap in RedPajama-Data-1T and StarCoder-Data.
- **General risk:** Cheng et al.'s survey explains how training/test overlap can inflate evaluation and reviews data updating, data rewriting, prevention, dynamic benchmarks, and white-/gray-/black-box detection approaches. Deduplication alone is not benchmark decontamination.

## PII, toxicity, and licensing across corpora

- **Dolma PII:** regexes cover email addresses, phone numbers, and IP addresses. Documents with five or fewer detected spans have the spans replaced with typed placeholders; documents with six or more spans are dropped. `detect-secrets` is also run on code.
- **Dolma toxicity:** FastText hate/NSFW classifiers operate per sentence. The “High” threshold τ = 0.4 removed 5.5–7.3% of content; the “Low” threshold τ = 0.0004 removed 29.1–34.9%. The authors adopted the High threshold to meet their minimum token-count requirement, while noting that Low better captured slight toxicity and generally gave better downstream performance in their ablations. This is a scale-versus-toxicity-removal/performance trade-off, not a universal safety threshold.
- **Dolma licensing caveats:** Books3 was avoided; code came from permissively licensed repositories; Dolma is ODC-By; and the authors acknowledge that large web crawls may contain copyrighted material that cannot be detected reliably at scale.
- **The Pile:** the paper does not document PII filtering (absence of documentation is not proof that none occurred). Toxicity was measured with a profanity checker as a proxy, not removed by a documented toxicity filter. Books3 came from a copy of a private Bibliotik tracker, and the paper's dated fair-use argument is contested; this is not a licensing approach to copy.

## Caveats and related folders

FineWeb's ablations used 1.71B models and 28B/350B-token runs. Small-scale filtering and deduplication results do not establish behavior at larger model and data scales. RedPajama v1 specifics and other unresolved source issues are recorded in [PROVENANCE.md](PROVENANCE.md), not presented as verified facts.

For mixture proportions, see [pretraining-data-mixing](../pretraining-data-mixing/README.md). For generated tasks and verifiable rewards, see [rl-task-generation](../rl-task-generation/README.md). For SWE/Web/desktop agent benchmarks, see [agentic-environments](../agentic-environments/README.md). No NuminaMath-CoT decontamination audit was verified; dataset licensing and task generation do not establish contamination-free status.
