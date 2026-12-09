# Demo audit: inference and agent path

2026-12-09. Friday demo: `tools/serve_openai.py` behind isolated OpenCode, 288 tasks,
the 26M browser demo, and the `dorm-runtime` binary. No git operations were run.

## Verdict

The server had four correctness bugs that change answers: silent left truncation,
no stop support, ignored `max_tokens`, and no model identity. It also dropped the
eighth concurrent connection. All are fixed and covered by tests. The agent loop
now caps identical calls and stops after five steps with no file change. One
retracted claim was still live on the deployed site: document packing `5.8x`.
The runtime is bit-identical to itself across kernels and threads (64/64), but
the default int8 path diverges from Python at token 29; only `--exact` is 64/64.
The browser and the binary ship different checkpoints.

## Bugs

| id | file:line | severity | bug | status |
|---|---|---|---|---|
| S1 | `tools/serve_openai.py:67` (old), now `:122`, `:304` | critical | prompt longer than `seq_len` was silently cut from the left, dropping the system prompt and early turns | fixed: `PromptTooLong`, HTTP 400 `context_length_exceeded` |
| S2 | `tools/serve_openai.py:164` | critical | generation slid the window and reset RoPE position, changing the answer | fixed: generation is clamped to `seq_len - prompt_tokens`; no slide |
| S3 | `tools/serve_openai.py:114`, `:300` | high | client `stop` sequence was ignored; only `<\|end\|>` and `<\|user\|>` stopped | fixed: string or list `stop` is forwarded and applied |
| S4 | `tools/serve_openai.py:278` | high | standard `max_tokens` was ignored; only `max_completion_tokens` was read | fixed: both accepted, validated, clamped |
| S5 | `tools/serve_openai.py:243-262` | high | malformed JSON, non-object JSON, bad `Content-Length` crashed the handler; client got `RemoteDisconnected` | fixed: 400/413 JSON errors; server stays up |
| S6 | `tools/serve_openai.py:273` | medium | `messages: []` returned 200 and generated from the system prompt | fixed: 400 |
| S7 | `tools/serve_openai.py:96`, `:229`, `:313` | medium | `/v1/models` said only `dormouse`; responses echoed any request model, so a run was not attributable | fixed: checkpoint digest in `model_id`, `system_fingerprint`, version, checkpoint name |
| S8 | `tools/serve_openai.py:315` | medium | `usage` was always zeros | fixed: real prompt and completion token counts |
| S9 | `tools/serve_openai.py:172`, `:335` | medium | `finish_reason` was always `stop`, including when the cap was hit | fixed: `stop`, `length`, or `tool_calls` |
| S10 | `tools/serve_openai.py:386` | high | `ThreadingHTTPServer` default listen backlog is 5; 8 concurrent requests dropped one connection | fixed: `_Server.request_queue_size = 64`, test asserts 8/8 |
| S11 | `tools/serve_openai.py:72-76`, `:402` | high | fp32 checkpoint load to CUDA needs about 5.7 GB; beside a co-tenant this OOMs. The demo server on 8124 was fp32 and did OOM during this audit | mitigated: CPU load first, `--dtype bf16` and `--device cpu` added; default is still fp32 |
| A1 | `tools/agentic/evaluate.py:314` | high | prompt was silently truncated to the last `seq_len` tokens | fixed: episode records `context_overflow` and stops |
| A2 | `tools/agentic/evaluate.py:348`, `:361-368` | high | no cap on identical calls and no no-progress stop | fixed: third identical call stops; five unchanged-workspace steps stop |
| A3 | `tools/agentic/run.py:238-273` | high | OpenCode path had no live repeat or no-progress detection; only the wall clock | fixed: live watcher kills on the third identical call or five unchanged steps |
| A4 | `tools/agentic/run.py:288-293` | none | per-task timeout already existed | verified: fake `opencode` sleeping 30 s returned `timeout after 1s` in <1 s |
| A5 | `tools/agentic/run.py:31` | low | `__all__` named undefined `Rollout` | fixed: `Job` |
| A6 | `tools/agentic/run.py:415` | medium | `--agent` defaults to none, so the config's `steps: 3` cap is not used unless passed | open: timeout is the only total-step bound |
| A7 | `tools/agentic/run.py:420` | low | per-task `task["timeout"]` is ignored; one CLI value is used | open |
| A8 | `tools/agentic/evaluate.py:430` (old), now `:408` | critical | `global OUT` after `OUT` was used in the `--out` default made the module a `SyntaxError`; no episode could run | fixed: declaration moved to the top of `main()` |
| W1 | `research.html:68` | high | deployed page claimed document packing `5.8x` after `ABLATION-MATRIX.md` retracted it to `1.05x` at equal tokens | fixed |
| W2 | `app.js:55-85` | medium | WebGPU adapter error and "no adapter" were both labelled "WebGPU too slow" | fixed: reason is named on the page |
| W3 | `app.js:112-118` | medium | prompt over `maxT` bytes could throw `RangeError` on CPU or corrupt KV on WebGPU | fixed: rejected with byte count and limit |
| R1 | runtime `--kernel int8` | medium | default int8 path matches Python for 29 of 64 greedy tokens, then diverges (`community` vs `company`); `--exact` matches 64/64 | open: documented as activation-quantisation drift, not a kernel bug |
| R2 | shipping | medium | `dorm` ships 8.20 MB / 26.35M parameters; the site ships 7.30 MB / 26,155,029 parameters, from different checkpoints | open |

## Reproduction (pre-fix and post-fix)

Old handler, `/tmp/opencode/demo-audit/serve_old.py`, which is the same handler as
`/mnt/.../tb/serve_half.py`:

```
$ .venv/bin/python /tmp/opencode/demo-audit/repro_old.py
malformed_json -> ('RemoteDisconnected', 'Remote end closed connection without response')
empty_messages -> (200, b'{"id": "chatcmpl-...", "model": "dormouse", ...')
max_tokens_7 -> (200, ...) engine_limit= None
models -> b'{"object": "list", "data": [{"id": "dormouse", ...}]}'
long_prompt_generate_returns -> 'AA' model_saw_prefix= [2, 3, 4, 5]
stop_parameter -> TypeError Engine.generate() got an unexpected keyword argument 'stop'
```

Fixed handler:

```
$ .venv/bin/python /tmp/opencode/demo-audit/repro_new.py
malformed_json -> (400, b'{"error": {"message": "invalid JSON body: ..."}}')
empty_messages -> (400, b'{"error": {"message": "messages must be a non-empty list"}}')
max_tokens_7 -> (200, ...) engine_call= (7, [])
stop_T -> (200, ...) engine_call= (None, ['T'])
models -> ... "id": "dormouse-test", "version": "0.2.1", "system_fingerprint": "fp"
long_prompt -> PromptTooLong prompt is 5 tokens; window is 4 and 2 completion tokens must also fit
```

Old input `[1,2,3,4,5]` with `seq_len=4` fed the model `[2,3,4,5]`; token 1 was
gone and no field said so.

## Measurements

### Server latency, 16 completion tokens, real demo server on 8124

The server ran `runs/sft_merged/ckpt.pt` fp32 on the shared GPU. Prompt was
"Say hello" (150 prompt tokens). It was stopped by its owner after the 8-concurrent
run; this is the only complete real-model measurement.

| concurrent | wall s | mean latency s | max latency s | completion tokens | tokens/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.394 | 1.394 | 1.394 | 16 | 11.48 |
| 4 | 5.842 | 3.634 | 5.840 | 64 | 10.95 |
| 8 | pre-fix: 1 of 8 got `RemoteDisconnected` | n/a | n/a | n/a | n/a |
| 8 | post-fix stub: 2.005 | 1.127 | 2.000 | 8 stubs, 0.25 s each | n/a |

At 4 concurrent the aggregate throughput is flat at about 11 tokens/s; the engine
lock serialises every request. The 8-connection failure was the listen backlog,
not the lock. After `request_queue_size = 64`, the stub accepted 8/8 with HTTP 200.

### One demo task, prompt to verdict

`runs/sft_agent/first8.jsonl`, checkpoint `runs/sft_agent/ckpt.pt` step 187,
`max_steps=1`, one held-out task per row, checker included:

| metric | value |
|---|---:|
| episodes | 8 |
| mean end-to-end | **5.13 s** |
| min | 3.68 s |
| max | 9.25 s |
| resolved | 0/8 |
| total | 41.1 s |

The OpenCode path on the 27B Bonsai reference model (536 recorded episodes) had
mean 38.2 s, max 240.0 s, and one timeout; the difference is model throughput, not
the checker. A full demo-checkpoint episode through OpenCode was not measured: the
only CUDA card was occupied and the fp32 demo server OOM'd.

### Repeated calls

Measured over 542 `bonsai-night` event logs: 514 episodes made tool calls,
33 episodes (6.4%) contained a duplicate call, 69 of 1178 calls (5.9%) were
duplicates, 8 episodes had consecutive identical calls, and the longest identical
run was 9 (`shell-042/r01`, nine `read` calls on the same file). The older
`bonsai` logs had 0 duplicates in 468 episodes.

### Timeout

`_run_agent` with a fake `opencode` that sleeps 60 s, `timeout=1`:

```
error == "timeout after 1s"; elapsed < 1.1 s; child process group killed
```

Tests: `tests/test_agentic_run.py::test_timeout_fires_and_kills_the_group`.

### Runtime parity

Same 64 greedy bytes on the 17k checkpoint exported with `tools/export.py`:

```
python bytes 64: " a series of the Armenian community in the United States and the"
packed 1 thread  : 64/64, sha256 7220a4dd5e6c
packed 8 threads : 64/64, sha256 7220a4dd5e6c
int8   1 thread  : 64/64, sha256 7220a4dd5e6c
int8   8 threads : 64/64, sha256 7220a4dd5e6c
--exact vs Python: 64/64
default int8 vs Python: first difference at token 29 (29/64 prefix)
```

So the "64/64" claim is runtime-against-runtime. Python parity holds only with
`--exact`. The shipped `demo26m.bin` is from a 9k-step checkpoint that no longer
exists locally; the surviving checkpoint is 17k (`ckpt.step=17000`), so the
shipped binary was not compared to its own Python weights.

### Site

Chromium via Playwright, no WebGPU:

```
back-end label: "CPU · local"
note: "no WebGPU adapter; using the CPU path."
300-byte prompt: "Prompt is 300 bytes; this model accepts 255 bytes before the 64 generated tokens. Shorten it."
```

Grep of deployed pages for `6/8`, `0.971`, `+33%`, `5.8x`:

| hit | meaning | action |
|---|---|---|
| `research.html:68` `5.8x` | live "what survived" claim | changed to `1.05x` at equal tokens, source `ABLATION-MATRIX.md` |
| `research.html:85` `+33%` | retraction row for scan speed | correct |
| `research.html:86` `6/8` | retraction row for NIAH | correct, replaced by 0/20 and 47.5% |
| `docs/dist/measurement/index.html:197` `+33%` | low-rank Muon loss, not scan throughput | false positive, unchanged |
| `0.971` | none | none |

## What remains broken

1. **Server throughput.** `Engine.generate` runs a full forward over the whole
   window for every token (`tools/serve_openai.py:128-137`). That is O(T^2) and
   caps the demo at about 11.5 tokens/s. `DecodeSession` already exists in
   `tools/agentic/evaluate.py`; the server should use it before the demo.
2. **Default fp32 load.** `--dtype bf16` works, but the default still allocates
   about 5.7 GB for the 399M checkpoint. The 8124 demo server was started fp32 and
   OOM'd while another job held the card.
3. **OpenCode step cap.** Without `--agent runner`, `run.py` does not pass the
   config's `steps: 3`; the live loop guard now catches duplicates and stalled
   workspaces, but a slow unique-step run is bounded only by `--timeout`.
4. **Runtime vs Python.** Default int8 activations diverge at token 29 of 64.
   `--exact` is 64/64. The README's 64/64 sentence should say runtime-vs-runtime,
   or the claim should be `--exact`.
5. **Two models in the demo.** Browser `model.bin` and runtime `demo26m.bin` are
   different checkpoints (26,155,029 vs 26.35M parameters). They will not produce
   the same text on stage.
6. **Server max-token default.** 64 tokens is short for a long tool-call JSON.
   `finish_reason: length` now makes the truncation visible, but the demo server
   should run with 256 or 512.

## Evidence commands

```
cd /home/sehaxe/dormouse2/train
uv run --no-sync python -m pytest tests/test_serve_openai.py tests/test_agentic_run.py -q
# 14 passed
uv run --no-sync ruff check tools/serve_openai.py tools/agentic/run.py \
  tools/agentic/evaluate.py tests/test_serve_openai.py tests/test_agentic_run.py
# All checks passed

cd /tmp/opencode/dorm-runtime
./dorm -m /tmp/opencode/demo-audit/demo17k.bin -p "The capital of France is" \
  -n 64 --greedy --quiet --kernel packed --threads 1
./dorm -m /tmp/opencode/demo-audit/demo17k.bin -p "The capital of France is" \
  -n 64 --greedy --quiet --exact --threads 1
```
