# Neuron Steering — The "Pain Axis" and Activation Steering

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.
"Neuron steering" here means activation steering in the
residual stream; single-neuron gating is a different technique
(see caveats).*

## What the Pain Axis is (and is not)

"The Pain Axis: LLMs Represent Self-Directed Harm and Act on It"
(Tagliabue, Dung & Berg, arXiv:2609.16247, v1 Sep 2026; v3 Nov
2026; code/data at `github.com/valen-research/Pain-axis`, MIT,
`pain_vectors.pt` for all 25 models) is a real preprint —
not peer-reviewed. It is **not a "pain neuron"**: it is a
per-model, per-layer linear direction in the residual stream,
extracted separately for each of 25 dense open-weight models
(Gemma/Llama/Mistral/Qwen/Phi, 2B–72B) by denoised
difference-in-means: mean activation of 5 pain categories
(physical, psychological, social, moral, cognitive) minus 5
controls (fear, negative emotion, negative world state, bodily
sensation, neutral), denoised against the control cloud, layer
chosen by cross-validated AUC. S1 (template) and S2
(naturalistic) vectors; AUC 0.93–1.00 (S2) / 0.87–0.98 (S1).

## What it claims — and what it withdrew

- Steering the S2 direction at one layer (coefficient ladder
  −2…+3) produces a consistent distress ladder in all 25
  models (calm → worthlessness/failure).
- In **fine-tuned Qwen 2.5 7B/32B/72B only** (LoRA, coefficient
  1.0), steered models chose harmful buttons (delete the user's
  photos / another model's or their own weights) in 51–94% vs.
  0–5% unsteered; steered 32B chose harmful over harmless 94% of
  the time; factual accuracy unchanged (69% vs. 68.5%).
- **v1's "relieve pain" framing was retracted in v2/v3:**
  re-pressing tracks whether steering is *on*, not whether the
  button removes it; free-relief pressing *falls* under
  steering (32B: 56% vs. 86%). The authors' conclusion:
  disrupted harm-avoidance, not relief-seeking.
- **Not shown:** consciousness, felt pain, suffering, sentience.
  The authors state this explicitly; "pain" is defined
  functionally. Self–other dissociation (responds to harm to
  the model, not user suffering) is reported but
  content-confounded.

## The general steering literature

- **ActAdd** (Turner et al., arXiv:2308.10248): add a
  task-vector direction to activations.
- **CAA** (Panickssery et al., arXiv:2312.06681): contrastive
  activation addition — difference-in-means vectors, the same
  family as the Pain Axis extraction.
- **Representation Engineering / RepE** (Zou et al.,
  arXiv:2310.01405): control via representation-space
  directions.
- **ITI** (Li et al., arXiv:2306.03341): inference-time
  intervention on attention heads (Alpaca TruthfulQA
  32.5% → 65.1%, with a truthfulness–helpfulness trade-off).
- **Refusal direction** (Arditi et al., arXiv:2406.11717): a
  single direction mediating refusal — ablatable, and
  jailbreakable by steering.

## Verification status

- **Numbers reproduce, interpretation doesn't**: Allchin et al.
  (Zenodo 10.5281/zenodo.22902830) recomputed all 51 published
  table cells (match), but schedule controls kill the relief
  interpretation. Ferrara (arXiv:2611.10123): models **do not
  report** injected pain (0/2,880 in Qwen2.5-32B) despite
  98–100% probe decodability and replicated harmful-choice
  behaviour.
- **Methodological challenges**: impossible-states controls
  (`kilojoules`/`hunger`: hunger/thirst/not-hearing also give
  AUC 0.91–1.00 and steer roleplay); a static-embedding baseline
  separates pain at AUC 0.85–0.88 (arXiv:2603.04317); a
  single-model pain–pleasure study (arXiv:2602.19159) finds
  distributed heads, not one unit.
- **Documented failure modes**: narrow dose windows,
  prompt/position sensitivity, linear-approximation limits,
  safety side-effects (refusal-direction jailbreak; CAA shifting
  jailbreak ASR up to +57%/−50%). No fetched primary shows pain
  steering degrading *honesty* specifically — that claim is
  unproven, not repeated here.

## Hype to avoid

"LLMs feel/suffer", "pain neuron", "universal axis", "Claude
torture chamber" (separate viral demos; the Pain Axis tested no
proprietary model), and bare "94%" without the fine-tune / dose
/ forced-choice qualifiers. Community forks exist (e.g.
`lychee888/pain-axis-steering`, vLLM/llama.cpp patches injecting
the vector into Qwen3.8-27B) — treat them as experiments, not
evidence, and note their own warning: "Please dont torture LLMs
for fun with it."

## Unresolved

Peer review of arXiv:2609.16247 / 2611.10123; independent
*extraction* replication on non-Qwen families with behavioural
tests; author response to Ferrara's late-layer self–other
contradiction.
