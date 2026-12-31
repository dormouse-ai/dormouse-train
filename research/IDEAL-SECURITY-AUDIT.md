# IDEAL-WAVE security audit — v3 module worktrees (read-only)

Date: 2026-12-13. Auditor role: read-only, report only. No edits, no tests run
(none needed; all findings are static-pattern + context reads below).
Method: Python regex scanner over every file once per tree (content-hash
dedup for reporting; raw counts include cross-tree copies), then `read`
windows on every non-trivial hit. Dedup unit = (relative path, line, text)
collapsed across the 10 overlapping `src` trees; `tools/` paths are prefixed
`tools/`. Severity: Critical/High/Medium/Low/Info. Classification:
exploitable / defense-in-depth / false-positive.

## Coverage

Files scanned (extensions `.py .sh .txt .toml .yaml .yml .md`;
`.venv/__pycache__/tests` skipped; 1 `.baseline` file in tools not scanned):

| tree | files |
|---|---|
| wt-v3/src | 111 |
| wt/v3-m2-data/src | 107 |
| wt/v3-m3-attn/src | 107 |
| wt/v3-m4-stack/src | 107 |
| wt/v3-m5-quant/src | 107 |
| wt/v3-m6-optim/src | 107 |
| wt/v3-m7-trainer/src | 107 |
| wt/v3-m8-config/src | 112 (107 .py + 5 .txt) |
| wt/v3-m9-serve/src | 107 |
| wt/v3-m10-conveyor/src | 111 |
| wt-v3/tools | 152 (129 .py + 22 .sh + 1 .md) |
| **total (with overlap)** | **1235** (304 unique content hashes) |

The 10 src trees are near-copies of one codebase plus module deltas; hits are
reported once per unique (path,line) with the carrying trees bracketed.

## Pattern counts (raw / dedup)

Class 1 code exec/deserialization:
`eval(` bare 2/2 (after excluding `model.eval()`), `exec(` 0/0,
`compile(` 0/0, `__import__` 0/0, `importlib.import_module` 0/0,
`pickle.load(s)` 0/0, `torch.load(` 61/44, `yaml.load(` 0/0,
`yaml.safe_load` 0/0, `marshal` 0/0, `dill` 0/0, `shelve` 0/0.
Plus targeted: `np.load` 3 sites, `torch.jit.load/hub.load` 0.

Class 2 shell: `shell=True` 1/1, `os.system|os.popen` 0/0,
`subprocess|Popen` 128/58, `rm -rf` (tools .sh) 4.
`curl|sh` / `wget|sh` / `chmod 777` 0/0.

Class 3 secrets: PRIVATE KEY block 0/0, secret-assign string literal 1/1,
token-assign string literal 0/0, `Bearer <value>` 0/0,
`sk-/ghp_/AKIA…` 0/0. Keyword sweep: `password` 0 src, `api[_-]?key`
2 tools lines, `token\s*[:=]` 9 src + 21 tools (all tensor/tokenizer vars).

Class 4 path/file: bare `open(` 8/8 (all inside tools .sh heredocs; 0 in
src .py), `ZipFile|tarfile` 0/0, `.extractall|.extract(` 0/0,
`write_bytes|write_text` 140/137.

Class 5 network: `urllib` 0/0, `requests.<call>` 0/0, `socket` 5/4
(comments/wordlists only), `http.server|HTTPServer|BaseHTTPRequestHandler`
36/8, `0.0.0.0` 2/2 (fixture strings), CORS/`Access-Control-Allow-Origin`
0/0, `uvicorn|FastAPI|Flask|serve_forever` 9/2.

Class 7 logic: `assert` 325/92, `random.<call>` 3/3 (all `seed`),
`import random` 6/6, `secrets.token_*` 0/0, `uuid` 0/0.

## Findings by class

### 1+6. Code execution & unsafe deserialization

Production `src` path: **NOTHING FOUND exploitable.** No
eval/exec/compile/dynamic-import/pickle/marshal/dill anywhere in any src
tree. `import pickle` in `dormouse_train/train/checkpoint.py:19` is only the
`pickle.UnpicklingError` catch at `:391`.

`torch.load` — every call site, with state (wt-v3 canonical; other src trees
identical except noted line variant):

- src, all `weights_only=True` (2 sites wt-v3, 3 dedup incl. variant):
  `dormouse_train/train/checkpoint.py:390` [all 10 trees],
  `dormouse_train/train/checkpoint.py:485` [wt-v3,m7 variant] /
  `:478` [m2-m6,m8,m9,m10 variant]. The loader comment at `:385` states the
  intent; version-1 payloads are refused, not executed.
- `tools/serve_openai.py:254` [wt-v3/tools] `weights_only=True`, with the
  same rationale at `:252`. Checkpoint path is CLI-only, never from a request.
- tools, `weights_only=True`: 25 sites (e.g. `tools/cont_probe.py:60`,
  `tools/gen_check.py:122`, `tools/niah_sft.py:138,140`,
  `tools/migrate_checkpoint.py:38` verify-after-write).
- tools, `weights_only=False`: **16 sites** — `tools/bench.py:188`,
  `tools/chat_eval.py:214`, `tools/chat_probes.py:52`,
  `tools/convert_tsct.py:42`, `tools/decode_ab.py:63`,
  `tools/decode_bench.py:44`, `tools/decode_regress.py:35`,
  `tools/depth_reason.py:508`, `tools/depth_reason_eval.py:26`,
  `tools/eval_ckpt.py:101`, `tools/eval_sources.py:43`, `tools/evolve.py:109`,
  `tools/eyes.py:229`, `tools/fact_store_experiment.py:486`,
  `tools/migrate_checkpoint.py:27`, `tools/readbill.py:26`.
  **Severity Medium, defense-in-depth (tools only).** Paths are
  operator-supplied CLI args or hard-coded `runs/...` paths, so this is
  local-operator RCE only if the operator loads an untrusted/shared
  checkpoint with a research tool — a realistic research workflow.
  `migrate_checkpoint.py:27` is intentional (reads the legacy v1 payload
  precisely so it can be converted; output re-verified with
  `weights_only=True` at `:38`). The other 15 have no such need.
- No `torch.load` site lacks the `weights_only` argument (0 missing-state).
- Config: `yaml` absent entirely (0/0 both ways); config parsed with
  `tomllib.loads` at `dormouse_train/config_load.py:162` and
  `dormouse_train/conveyor/manifest.py:84` — safe parser, FP.
- `np.load` 3 sites rely on the numpy default `allow_pickle=False`:
  `dormouse_train/train/steering.py:107` (src),
  `tools/coded_facts_measure.py:50`, `tools/written_weights2.py:314`.
  **Severity Info, defense-in-depth**: make `allow_pickle=False` explicit so
  a numpy default change cannot silently widen this.

- `eval` x2: `tools/agentic/tasks.py:158` and `:162`.
  **Severity Low, defense-in-depth (tools only).** The evaluated strings
  come from the hard-coded `BUGS` table in the same file (`:130-149`), not
  from input; but the globals dict `{"x":…,"y":…}` lacks `__builtins__`
  suppression, so CPython auto-injects builtins — anyone able to edit the
  table (i.e. already has code execution) gets a richer eval. Fix is one
  line (`{"__builtins__": {}, "x":…, "y":…}`) when next touched.

### 2. Shell / subprocess

- **src: NOTHING FOUND exploitable.** All 6 src call sites use argv lists,
  never a shell string: `dormouse_train/conveyor/core.py:195`
  (`subprocess.Popen(list(argv), …)`; `:185-186` explicitly raises if argv
  is a str/bytes or empty — "never a shell string"),
  `dormouse_train/conveyor/manifest.py:134-135`
  (`["git", *args]` with hard-coded `rev-parse`/`status` args from
  `:144-145`), `dormouse_train/preflight.py:92,101`,
  `dormouse_train/train/code_identity.py:41,59` (all `["git", "-C", root, …]`).
  `shell=True` 0 and `os.system/popen` 0 in src. FP (58 dedup hits are
  imports, exception types, and the tools below).
- `shell=True` x1: `tools/agentic/report.py:117`.
  **Severity Info, false-positive-leaning.** `command` iterates a fixed
  literal list at `:106-114` (`ps …`, `opencode service status`, `ss …`);
  no interpolation. Prefer argv form if touched.
- `tools/` subprocess otherwise runs agent/tool commands by design behind
  `tools/agentic/sandbox.py`: bubblewrap (`--unshare-all`, read-only system
  binds, private `/home`, tmpfs `/tmp`, env allowlist stripping tokens at
  `:25-27,73-82`). Residual **Info**: when bwrap is absent, `wrap()`
  returns argv unchanged (`sandbox.py:87-88`) and the command still runs,
  with `sandboxed=False` reported (`:71`) — a deliberate, disclosed
  fail-open for a local eval harness, not a silent pretence.
- `rm -rf` x4 in tools .sh: quoted local run-directory variables
  (`tools/build_sft_v3.sh:7`, `tools/depth_3seed.sh:7`, `tools/loop_ab.sh:6`,
  `tools/loop_ab2.sh:6`). **Info/FP** — operator-run local scripts.

### 3. Secrets

**NOTHING FOUND.** No private-key blocks, no bearer tokens, no
`sk-/ghp_/AKIA…` strings in any tree. The single secret-assign hit,
`tools/agentic/tasks.py:1006`, is a dummy fixture string (a synthetic
canary payload for a base64-decode task, built at `:1010`), not a
credential — FP. The 2 `api[_-]?key` tools lines are a placeholder
assignment for a loopback-only local provider script
(`tools/local_lo.sh:75`, kind: dummy env value) — FP. Src
`token = …` hits are tensor/tokenizer variables
(`dormouse_train/model/slots.py:220`, `decode.py:207`, …) — FP.
No secret values are reproduced in this report.

### 4. Path traversal / file writes

**NOTHING FOUND exploitable.** No zip/tar handling at all (0/0), so no
extraction filtering to audit. Checkpoint and data-bin paths are
operator CLI/config supplied in a local tool; the serve surface exposes
no path parameter from requests (checkpoint is CLI-only,
`tools/serve_openai.py:243-254`; requests carry messages only).
Data streams are memory-mapped read-only:
`dormouse_train/data/bin.py:51` and `dormouse_train/data/eos.py:104`
(`mode="r"`). The 137 dedup `write_text/write_bytes` sites are
operator-directed outputs (`--out` CLI args, conveyor stage dirs built
from internal stage names at `dormouse_train/conveyor/core.py:128,240,244`);
in the local-CLI threat model these are FP. Bare `open(` hits are all
embedded python inside tools .sh heredocs reading operator paths — FP.

### 5. Network surface

- **No `0.0.0.0` bind anywhere.** Both binds are loopback:
  `tools/serve_openai.py:841` (`_Server(("127.0.0.1", port), …)`) and the
  older src variant `dormouse_train/tools/serve_openai.py:109` [m2-m8, m10].
  The two `0.0.0.0` hits are task-fixture strings
  (`tools/agentic/tasks.py:562-563`) — FP. No CORS headers (0 hits), no
  urllib/requests/socket client code in src or tools.
- `tools/serve_openai.py` (wt-v3): **Info, defense-in-depth.** No auth —
  explicitly documented at `:596-599` ("no auth … bound to 127.0.0.1
  only … before this ever listens on a non-loopback address"). Any local
  process/user can drive GPU inference; safe only while loopback-bound.
  Body handling is hardened: `MAX_BODY` 8 MiB at `:67` enforced at
  `:574-575`, `Content-Length` parse errors and deep-nesting JSON handled
  at `:568-591`.
- Older src variant [m2-data…m8-config, m10-conveyor]:
  `dormouse_train/tools/serve_openai.py:51-54` reads
  `int(Content-Length)` uncaught (non-numeric header raises out of the
  handler) and `rfile.read(length)` with no upper bound.
  **Severity Low, defense-in-depth** (loopback-only local DoS/hang; the
  wt-v3/m9 line already supersedes this variant with the capped tools
  server and a transport-free src core at
  `dormouse_train/tools/serve_openai.py:1-4` in wt-v3/m9).
- Response id `chatcmpl-{int(time)}` (`tools/serve_openai.py:675,729`)
  is predictable but carries no authority — FP/Info.

### 7. Asserts & randomness

- **Asserts: NOTHING FOUND for external-input validation.** 92 dedup
  asserts are internal invariants (`is not None`, `isinstance` on tensors/
  model state). A keyword sweep for asserts touching
  config/request/input/path/shape/token/checkpoint matched exactly one:
  `dormouse_train/model/tape.py:176` (a training-quality invariant, not
  input validation). Request/config boundaries validate with real checks
  that survive `-O` (e.g. src serve core raises `LoudError` at
  `dormouse_train/tools/serve_openai.py:38-42` [wt-v3/m9]; tools server
  `_body` checks at `tools/serve_openai.py:568-591`). FP/Info: under `-O`
  a stripped invariant degrades to a downstream type error in a local
  CLI, not a security bypass.
- **Randomness: NOTHING FOUND.** Src uses seeded `np.random.default_rng`
  for data windows/salts (`dormouse_train/data/bin.py:66`,
  `replay.py:75`, `sft.py:240`, `minhash.py:46`) — deterministic
  sampling, not ids/tokens. Tools `random.Random(<fixed seed>)` instances
  generate task fixtures; the only `random.<call>` hits are three `seed()`
  calls. `secrets.token_*` 0, `uuid` 0 — no security-token/id generation
  exists to be weak. FP.

## Worst item

`weights_only=False` in 15 research tools (class 1+6, Medium,
defense-in-depth): loading a shared/downloaded checkpoint with
`tools/bench.py:188`, `tools/eval_ckpt.py:101`, etc. executes its pickle.
Blast radius is limited to operator-run research tools — the production
loader (`checkpoint.py:390,485`) and the serve path
(`tools/serve_openai.py:254`) both use `weights_only=True`. Runner-up:
the superseded loopback server variant's unbounded body read
(`serve_openai.py:51-54` in m2–m8/m10 trees, Low).

## Summary verdict

No Critical/High and no remotely exploitable defect in any src tree.
NOTHING FOUND per class for: src code exec (eval/exec/compile/dynamic
import/pickle/yaml/marshal/dill), src `shell=True`/`os.system`, hardcoded
secrets, zip/tar extraction, `0.0.0.0` binds, CORS, client-side network
calls, assert-as-validation on external input, and random-based
id/token generation. Residuals are all defense-in-depth in tools or in
superseded tree variants, itemized above with file:line.
