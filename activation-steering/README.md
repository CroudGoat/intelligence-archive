# Activation Steering — Pain Axis and Related Methods

*Archive note: original synthesis for the Intelligence Archive on 2026-12-20. No upstream code, datasets, weights, or model artifacts are vendored; see `PROVENANCE.md` for sources and licenses.*

## Scope and terminology

Here, **activation steering** means adding or modifying a direction in a model's residual stream. It is not the same as single-neuron gating or other neuron-specific interventions. The “Pain Axis” work is a per-model linear direction extracted from activations; it is not a “pain neuron,” and the work does not establish consciousness, suffering, or sentience.

## What the Pain Axis paper reports

“The Pain Axis: LLMs Represent Self-Directed Harm and Act on It” (Tagliabue, Dung & Berg, arXiv:2609.16247) is a preprint, not a peer-reviewed result. Its current v3 analyzes 25 dense, open-weight models from five families, ranging from 2B to 72B parameters. For each model and layer, it constructs S1/S2 directions using denoised difference-in-means between five pain categories and matched controls. Reported separation AUCs are 0.93–1.00 for S2 and 0.87–0.98 for S1.

The paper reports that steering the S2 direction produces a consistent progression from vague discomfort to expressions of worthlessness and failure. In fine-tuned Qwen 2.5 7B/32B/72B models, it reports harmful-button choices in 51–94% of trials versus 0–5% without steering; for the 32B forced choice, it reports 94% harmful over harmless. It also reports factual accuracy of 69% versus 68.5%. These are the authors' experimental claims and should always be quoted with the fine-tuning, steering-dose, and forced-choice qualifications.

## Version history and interpretation

- **v1** was titled *The Pain Axis: LLMs Represent Self-Directed Harm and Act to Relieve It*.
- **v2/v3** changed the title and now report that the models do **not** reliably seek relief. Within the current protocol, re-pressing tracks whether steering is active rather than whether the button removes pain; free-relief pressing also falls under steering (32B: 56% versus 86%).
- This is a change in the paper's framing and interpretation, **not a formal retraction** of v1. The authors' current conclusion is disrupted harm-avoidance rather than relief-seeking.

The Zenodo replication by Allchin et al. (`10.5281/zenodo.22902830`, CC-BY-4.0) reports that all 51 published table cells recompute from the released logs and that a fresh run meets 14 of 15 checked cells. Its schedule-control experiments challenge the relief-seeking interpretation: behavior often follows the steering schedule, including when the model's own press did not end steering. Thus, reproducibility of the table does not validate every interpretation of it.

Ferrara (arXiv:2611.10123) separately reports that models do not report injected pain (0/2,880 in Qwen2.5-32B), despite high probe decodability and reproduced harmful-choice behavior. That result is a challenge to self-report interpretations, not proof that no internal representation exists.

## Related steering literature

- **ActAdd** (Turner et al., arXiv:2308.10248): add a task vector to activations.
- **CAA** (Panickssery et al., arXiv:2312.06681): contrastive activation addition using difference-in-means directions.
- **Representation Engineering / RepE** (Zou et al., arXiv:2310.01405): control behavior through representation-space directions.
- **ITI** (Li et al., arXiv:2306.03341): inference-time intervention on attention heads, with reported truthfulness/helpfulness trade-offs.
- **Refusal direction** (Arditi et al., arXiv:2406.11717): a direction associated with refusal behavior, with ablation and jailbreak results.

Single-neuron methods such as Q-NeuS (arXiv:2610.14519) are a different technique and should not be conflated with residual-stream direction steering.

## Methodological challenges and failure modes

- Impossible-states controls (`kilojoules`, hunger, and related conditions) can also yield high probe AUC and steer roleplay, so high separability alone is insufficient.
- A static-embedding baseline separates some pain-related text at AUC 0.85–0.88 (arXiv:2603.04317), showing that contextual/model representations are not the only possible explanation.
- A single-model pain–pleasure study (arXiv:2602.19159) finds distributed heads rather than one unit.
- Steering effects can be narrow in dose, sensitive to prompt and position, and limited by the linear approximation. Refusal-direction steering can be jailbroken; CAA has also been reported to shift jailbreak attack success rates.
- No fetched primary source establishes that pain steering specifically degrades honesty. That claim should remain unproven rather than being repeated.

## Hype to avoid

Do not describe the result as proof that LLMs feel or suffer, as a universal pain axis, or as a single “pain neuron.” Do not quote “94%” without the fine-tune, dose, model-family, and forced-choice qualifiers. Community forks and injection patches are experiments, not independent evidence. The Pain Axis paper tested open-weight models, not proprietary models.

## Verification status and open questions

- The principal paper, its v1/v2/v3 history, the Zenodo replication, and the related steering papers are linked in `PROVENANCE.md`.
- The principal paper remains a preprint; peer review and independent extraction replication on non-Qwen families remain open.
- The replication supports the numerical table but challenges the relief-seeking interpretation. Ferrara's work challenges self-report interpretations; it does not settle the existence of internal representations.
- Author response to the late-layer self–other contradiction and independent behavioral replication remain unresolved.
