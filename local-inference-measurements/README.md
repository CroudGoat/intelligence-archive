# Qwen3.5-9B (Q4_K_M) inference on a free Colab Tesla T4 — firsthand measurements

Single-session measurements by the contributor, 2026-12-21. Evidence
files (transcribed excerpts/summaries, not raw logs — see Method):
[`data/transcribed-final-chunks.json`](data/transcribed-final-chunks.json)
and [`data/environment-summary.txt`](data/environment-summary.txt).

## Setup

- Hardware: Google Colab free tier, Tesla T4, 15,360 MiB VRAM, driver
  580.82.07. nvidia-smi reports "CUDA Version: 13.0", which is the
  maximum CUDA version supported by the driver, not a toolkit version.
  Host RAM 12.67 GB and disk 235.68 GB as displayed by Colab (units as
  shown by the UI).
- Runtime: Ollama 0.40.25 (official install script; in this session the
  install script failed without `zstd` present, installed via apt
  first). Context 4096, the runtime default (`default_num_ctx=4096` in
  the `ollama serve` log).
- Model: official Ollama library tag `qwen3.5:9b`, manifest digest
  `56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90`
  (full digest verified against the Ollama registry on 2026-12-21;
  its first 12 characters match the local short ID `56671c2ab938`),
  9.0B parameters, Q4_K_M quantization, 6.6 GB on disk. Not a community
  GGUF repackage.
- Request: `POST /api/generate`, prompt verbatim:
  "Explain in about 200 words how a transformer language model generates
  text token by token." Parameters: `think=false`, `temperature=0`,
  `num_predict=256`. Model defaults top_k 20 / top_p 0.95 /
  presence_penalty 1.5 left unchanged.
- Note: Qwen3.5 is a thinking model; this benchmark sets
  `think=false` to measure plain response generation.

## Method

Same prompt, same parameters, three consecutive streamed requests
(`stream=true`): run 1 cold (model not yet loaded; the contributor observed
`ollama ps` empty beforehand, but that pre-run check was not logged —
only the after-benchmark `ollama ps` is in the environment summary),
runs 2–3 warm. TTFT and wall time were measured
client-side with `time.perf_counter`; TTFT is the time from request
start to the first non-empty streamed response chunk. Load / prompt
eval / decode durations are server-reported nanoseconds from the same
streamed requests. Decode speed = eval_count / eval_duration.
Client TTFT for the cold run was 189.08 s; server-reported load +
prompt eval was 189.04 s (106.436056 + 82.607782 = 189.043838 s);
the two measurements corroborate each other.

Evidence note: the original streamed NDJSON was not preserved. The
JSON under `data/` is a transcription of the final chunk of each
streamed response from the notebook printout (streamed chunks and
the context array are absent), and the environment file is an
editorial summary of command output, not a raw log. Timing fields
below are as transcribed; in runs 1 and 3, load + prompt-eval + eval
exceeds the server-reported `total_duration` by about 7.5 ms and
43.5 ms respectively, so the component durations should not be
treated as an exact partition of `total_duration` (server timing
semantics; transcription of the nanosecond values was re-checked
against the printout).

Request code (essentials):

```python
import json, time, urllib.request

payload = {
    "model": "qwen3.5:9b",
    "prompt": "Explain in about 200 words how a transformer language "
              "model generates text token by token.",
    "think": False,
    "stream": True,
    "options": {"temperature": 0, "num_predict": 256},
}
req = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
start = time.perf_counter()
ttft = None
with urllib.request.urlopen(req) as resp:
    for line in resp:
        chunk = json.loads(line)
        if ttft is None and chunk.get("response"):
            ttft = time.perf_counter() - start
        if chunk.get("done"):
            final = chunk
wall = time.perf_counter() - start
```

## Results

| Run | Load (s) | Prompt eval (s) | TTFT (s) | Output tokens | Decode (tok/s) | Wall (s) |
|---|---|---|---|---|---|---|
| 1 cold | 106.44 | 82.61 | 189.08 | 256 | 33.29 | 196.77 |
| 2 warm | 0.00095 | 0.118 | 0.119 | 256 | 32.78 | 7.99 |
| 3 warm | 0.00072 | 0.072 | 0.076 | 256 | 32.63 | 7.92 |

All three runs hit the 256-token cap (`done_reason=length`). Output
text was not preserved (neither full text, prefix, nor hash is in the
evidence files), so no claim about output identity is made; the
`output_chars` values in the JSON are transcribed client-side counts
without retained text to verify them against. The prompt
was 32 tokens. Warm runs report `prompt_eval_cached_count=28`, i.e. 28
of 32 prompt tokens were served from cache; warm TTFT is therefore a
cache-hit result and does not represent 32-token prefill speed.

VRAM after load: 6,349 MiB / 15,360 MiB (`nvidia-smi`), model 100% GPU
(`ollama ps`: 5.6 GB). The roughly 1 GB gap between the two figures is
consistent with CUDA context and runtime overhead counted by
nvidia-smi but not in the model size reported by `ollama ps`.

## Caveats (read before citing)

- One session, one prompt, one hardware draw. Free-tier Colab hardware
  varies; do not transfer these numbers to other GPUs or runtimes.
- Only two warm runs: 32.6–32.8 tok/s is two points, not an interval
  estimate.
- Only one length combination was measured (32 input / 256 output
  tokens); do not extrapolate to long prompts.
- The cold run is dominated by load (106 s) + prompt eval (82.6 s),
  versus 0.07–0.12 s prompt eval when warm. The cause was not
  investigated. Quote the breakdown, not just the 196.8 s total.
- Decode speed was similar across cold/warm runs (32.6–33.3 tok/s);
  the cold-start cost sits in loading and first prompt processing, not
  decode.
