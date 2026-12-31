# WAVE1B security fix list (post-integration, verifier)

Date: 2026-12-13. Read-only audit; no code edited. Input: `IDEAL-SECURITY-AUDIT.md`.
Method: `git grep` over refs `v3` (= wt-v3 HEAD `2d9a17f`) and module branches
`v3-m1-step, v3-m2-data, v3-m3-attn, v3-m4-stack, v3-m5-quant, v3-m6-optim,
v3-m7-trainer, v3-m8-config, v3-m9-serve, v3-m10-conveyor` in the wt-v3 repo
(`train/` is a worktree of it), paths `src/` + `tools/`; context reads (`git show`)
at every hit; companion `torch.save` payload reads; empirical `weights_only=True`
round-trips of each payload shape with `train/.venv` torch (2.15.0+cu132, pyproject
pins `torch>=2.9`).

Headline: the 16 `weights_only=False` sites are identical (same file and line) on
all 11 refs and live only in `tools/`. Integration changes nothing there: flip them
once on the integrated tree. `src/` has zero `weights_only=False` and zero bare
`eval(`. Of 43 real `torch.load(` calls on `v3`: 27 already `weights_only=True`,
16 `False`, 0 missing the argument (one `False` grep hit is a comment at
`tools/serve_openai.py:252`, not a call).

Test legend for the tables: G = new AST gate test (below), PR = prod-payload
round-trip, DR = depth/fact own-payload round-trip, MB = malicious-pickle refusal.

## 1. `torch.load(weights_only=False)` sites (16, all `tools/`, all 11 refs)

| # | Site | Class / keys read after load | Severity | Fix sketch (<=2 lines) | Test to add |
|---|---|---|---|---|---|
| 1 | `tools/bench.py:188` | bench, prod ckpt via `--ckpt`; reads `["model"]` | Medium | `weights_only=False` -> `True` | G + PR + MB |
| 2 | `tools/chat_eval.py:214` | eval, prod ckpt; `["model"]` into `warm_start` | Medium | `weights_only=False` -> `True` | G + PR + MB |
| 3 | `tools/chat_probes.py:52` | probe, prod ckpt; `["model"]`, `.get("step")` | Medium | `weights_only=False` -> `True` | G + PR + MB |
| 4 | `tools/convert_tsct.py:42` | convert, prod dense ckpt (`--src`); `["model"]`, `source.get("step")` | Medium | `weights_only=False` -> `True`; v1 input refused, migrate first | G + PR + MB |
| 5 | `tools/decode_ab.py:63` | bench, hard-coded `runs/chat_v3/ckpt.pt`; `["model"]` | Medium | `weights_only=False` -> `True` | G + PR |
| 6 | `tools/decode_bench.py:44` | bench, ckpt arg; `["model"]` | Medium | `weights_only=False` -> `True` | G + PR + MB |
| 7 | `tools/decode_regress.py:35` | regress, ckpt arg; `["model"]` | Medium | `weights_only=False` -> `True` | G + PR + MB |
| 8 | `tools/depth_reason.py:508` | resume, own `out/ckpt.pt`; `["model"],["optimizer"],["step"],.get("curve")` | Medium | `weights_only=False` -> `True` (own payload at `:562`, see note B) | G + DR + MB |
| 9 | `tools/depth_reason_eval.py:26` | eval, own depth ckpt; `["model"],["step"],.get("curve")` | Medium | `weights_only=False` -> `True` (same payload as #8) | G + DR + MB |
| 10 | `tools/eval_ckpt.py:101` | eval, prod ckpt; `["model"]` | Medium | `weights_only=False` -> `True` | G + PR + MB |
| 11 | `tools/eval_sources.py:43` | eval, prod ckpt; `["model"]` | Medium | `weights_only=False` -> `True` | G + PR + MB |
| 12 | `tools/evolve.py:109` | eval loop; CLI ckpt, then trainer-written `out-*/ckpt.pt`; `["model"]` | Medium | `weights_only=False` -> `True` (prod payload both rounds) | G + PR + MB |
| 13 | `tools/eyes.py:229` | eval, prod ckpt; `["model"]`, `["model_average"]["model"]` | Medium | `weights_only=False` -> `True` (EMA state shape, note A) | G + PR + MB |
| 14 | `tools/fact_store_experiment.py:486` | resume, own `out/ckpt.pt`; `["model"],["optimizer"],["step"]` | Medium | `weights_only=False` -> `True` (own payload `:613`,`:690`, note B) | G + DR + MB |
| 15 | `tools/migrate_checkpoint.py:27` | migrate, intentional v1 reader; `["step"],["config"],["model"],["optimizer"]`; output verified `True` at `:38` | Medium (intentional) | Do NOT plain-flip. Allowlist only `PosixPath` (note C), keep `:38` verify | G (exempt this site) + v1-fixture test (note C) |
| 16 | `tools/readbill.py:26` | bench, hard-coded `runs/chat_v3/ckpt.pt`; `["model"]` | Medium | `weights_only=False` -> `True` | G + PR |

Note A (prod payload, rows 1-7, 10-13, 16): `checkpoint.save` payload at
`src/dormouse_train/train/checkpoint.py:186-211` is tensors + primitives + containers
only by construction (`_plain` at `:321` turns `Path` into `str`; `config` is
`_plain(asdict(config))`). Fields: `version/step` int, `model` state_dict,
`model_average` = EMA `state()` (`train/ema.py:146`: float,float,int + tensor dict),
`optimizer` state_dict, `param_names` list[str], `corpus` dict, `param_clip` =
`gradclip.py:180` floats/ints/list[tensor|None], `structure` str/list/dict literals
(`tools/selfmod.py:417ff`, `tools/selfgrow.py:342ff`), `code` dict, `rng` =
`{"torch": ByteTensor, "cuda": [ByteTensor]}` (`checkpoint.py:149-152`). The
production loader already reads it with `weights_only=True` (`checkpoint.py:390`,
`:485` on v3; `:478` on some module refs) and `tests/test_checkpoint.py` round-trips
it. Custom optimizer states checked: Muon/ADana/Flip/8-bit-AdamW hold tensors +
int/float state only (`optim/adana.py:45-47`, `optim/flip.py:103-108`,
`optim/eightbit.py:284-292` adds float row fields); empirical tiny Muon and AdamW
state_dict round-trips under `weights_only=True` passed. Caveat: a pre-v2 (v1) file
will now be refused with `UnpicklingError`; that is intended, run #15 first.
Hard-coded rows 5/16 break the same way if `runs/chat_v3/ckpt.pt` predates v2.

Note B (own payloads, rows 8, 9, 14): `depth_reason.py:562-580` saves
`{model, optimizer, step, task, passes, tape_cells, tape_read_mode, tape_read_alpha,
tape_alphas: list[float]|None, curve: list[dict]}`; `fact_store_experiment.py:613`
and `:690` save `{model, optimizer, step}` with a plain `torch.optim.AdamW`
(`:477`); depth uses AdamW or `build_optimizer` (`:393`,`:503`, Muon checked above).
All tensors/primitives; empirical round-trips of both shapes under
`weights_only=True` passed. `convert_tsct.py:73` output `{model, step, tsct: True}`
is likewise `True`-safe (its flips-side proof: `facts_in_weights.py:519`,
`forgetting.py:480` already load such shapes with `True`).

Note C (row 15, the one real exception): v1 payload (`37c5058:checkpoint.py:57`)
stored `config = dataclasses.asdict(config)` with raw `Path` leaves, the only
non-primitive global in a Linux v1 file (plus tensors/primitives in
model/optimizer). Sketch:

```python
from pathlib import PosixPath
with torch.serialization.safe_globals([PosixPath]):
    raw = torch.load(path, map_location="cpu", weights_only=True)
```

Empirically: no allowlist = refused; `[Path]` alone = still refused (the pickle
names `pathlib.PosixPath`); `[PosixPath]` = loads. If the load raises
`UnpicklingError` naming any other global, refuse and stop; never fall back to
`weights_only=False`. Keep the `:37-40` save-then-verify-`True` step unchanged.

Gate test G (one test file covers rows 1-14, 16): AST-walk `tools/**/*.py` and
`src/**/*.py`, assert every `torch.load(...)` Call has keyword `weights_only`
constant `True` (row 15 passes too after the allowlist flip, since the call itself
is `True`). PR: save a tiny prod-shaped payload via `checkpoint.save`, load with
`True`, assert keys (extends existing `tests/test_checkpoint.py:188` pattern).
DR: same for the exact depth/fact dict shapes above. MB: write a pickle-bomb
checkpoint (class with `__reduce__` touching a marker file), assert load raises
`UnpicklingError` and the marker is absent. Already-safe, no change:
`checkpoint.py:390,485`, `tools/serve_openai.py:254`, and 24 other `tools/` calls.

## 2. `eval()` in `tools/agentic/tasks.py` (2 sites, all 11 refs)

Sites: `:158` `eval(correct, {"x": x, "y": y})`, `:162` `eval(buggy, ...)`,
inside `fix_tasks()`. Strings come only from the hard-coded `BUGS` table
(`:120-148` observed entries, 26 total); no input reaches them. Severity Low
(tools, defense-in-depth). Correction to the audit's one-line suggestion:
`{"__builtins__": {}, ...}` alone breaks the harness, because 12 of 26 BUGS entries
use builtins (`abs, int, len, max, min, range, round, sorted, str, sum`; entry
indices 4,5,10,12,13,15,16,17,18,19,21,22) and would collapse to `good=None`,
tripping `SystemExit("bug i is not observable")` at `:167-168`.

Exact replacement (define once above `fix_tasks`, use at both sites):

```python
_BUG_GLOBALS = {"__builtins__": {}, "abs": abs, "int": int, "len": len,
                "max": max, "min": min, "range": range, "round": round,
                "sorted": sorted, "str": str, "sum": sum}
good = eval(correct, {**_BUG_GLOBALS, "x": x, "y": y})   # :158
bad = eval(buggy, {**_BUG_GLOBALS, "x": x, "y": y})      # :162
```

`__builtins__: {}` is load-bearing: without it CPython auto-injects full builtins.
Test to add: `fix_tasks()` returns all 26 bug tasks without `SystemExit`; plus
`eval("__import__('os')", {**_BUG_GLOBALS, "x": 1, "y": 2})` raises `NameError`.
No existing test calls `fix_tasks` (grep: only `tools/agentic/oracle.py:25`
imports `BUGS`).

## 3. Content-Length serve sites: bounded vs unbounded per tree

| Tree / file | State | Evidence |
|---|---|---|
| `tools/serve_openai.py` on v3 (blob `d751d1d`, 889 lines) | BOUNDED | `MAX_BODY = 8 MiB` `:67`; `_body` `:573`: `raw_length` `:574`, `ValueError` -> 400 `:578`, `length < 0 or > MAX_BODY` -> 413 `:580-581`, read `:583` |
| `tools/serve_openai.py` on m1-m10 (blob `724f6a2`, 883 lines) | BOUNDED | Same code, lines shifted -6: `:568`,`:572`,`:574-575`,`:577` |
| `src/dormouse_train/tools/serve_openai.py` on v3 and v3-m9-serve (blob `8979ed9`, 71 lines) | FIXED (no transport) | Transport-free core (`chat_completion` dict-in/dict-out, header `:1-4`); zero `Content-Length`/`rfile` hits |
| `src/dormouse_train/tools/serve_openai.py` on m1-m8, m10 (blob `c4d7b8d`, 162 lines) | STILL UNBOUNDED | `_body` `:50-54`: `int(handler.headers.get("Content-Length"))` `:51` uncaught, `handler.rfile.read(length)` `:54` with no cap |

CONFIRMED for integration: `git diff v3-m9-serve v3 -- src/dormouse_train/tools/serve_openai.py`
is empty, and v3's `tools/serve_openai.py` differs from m9's only by
`checkpoint_id` plumbing (`:285`, `:380-384` area), same bounded `_body`. So the
integrated tree takes src blob `8979ed9` (= v3 = m9) and tools blob `d751d1d`
(= v3): no serve code fix needed, provided merge resolution does not resurrect
blob `c4d7b8d`. Severity of the old src variant: Low (loopback-only DoS/hang:
non-numeric header raises out of the handler; huge length blocks the read).
Fallback sketch if the old file must survive a merge: replace its `_body` body
with the tools version (`try: int(...) except ValueError: return 400`;
`if length < 0 or length > MAX_BODY: return 413` before any read).
Test to add: integration guard asserting the integrated src serve file contains
no `rfile.read` (keeps blob `c4d7b8d` from returning); the tools-side cap is
already covered by `tests/test_serve_openai.py:410`
(`test_a_body_over_the_limit_is_refused_before_parsing`, asserts 413) and `:434`
(weights_only engine load).

## 4. `np.load` allow_pickle sites (3, all 11 refs)

| Site | Severity | Fix sketch | Test to add |
|---|---|---|---|
| `src/dormouse_train/train/steering.py:107` (`HallucinationSteering.from_npz`, caller `train/wiring.py:175`) | Info (src, defense-in-depth) | `with np.load(source, allow_pickle=False) as arrays:` | `from_npz` refuses an object-array npz (see below) |
| `tools/coded_facts_measure.py:50` | Info | `data = np.load(path, allow_pickle=False)` | G-style grep gate: no `np.load(` without `allow_pickle=False` in src+tools |
| `tools/written_weights2.py:314` | Info | `data = np.load(args.facts, allow_pickle=False)` | same gate |

All three rely on the numpy default `allow_pickle=False`; making it explicit
pins the behavior. Payloads are numeric, so `False` fits: steering saver is
`np.savez(path, honest=honest.numpy(), hallucinated=...)`
(`tests/test_steering.py:107`, `tests/test_trainer.py:396`); the tools sites read
int arrays (`value/value_len`; `entity/attr/...` from `tools/facts2.py:456` and
`tools/written_weights.py:195` `savez_compressed` of int arrays). Existing tests
`tests/test_steering.py:104,113` (load + missing-key refusal) stay green under
`False`. New test: save an npz whose `honest` is an object array
(`np.array([object()], dtype=object)`), assert `from_npz` raises `ValueError`
instead of unpickling.

## Post-integration order

1. Take serve files per section 3 (src `8979ed9`, tools `d751d1d`); verify with
   the `git diff` emptiness check above.
2. Flip rows 1-14, 16 in one commit each or one sweep; row 15 gets the
   `PosixPath` allowlist in the same sweep. Add gate test G + PR/DR/MB cases.
3. `tasks.py` eval allowlist (section 2) and the three `allow_pickle=False`
   pins (section 4) ride along; each is a one-spot change with its test above.
## Independent verifier (security flips) 2026-12-13 — PASS
1. Recount wt-v3@1054289 src+tools: grep `torch.load(` 43 lines = 42 AST calls + docstring `tools/migrate_checkpoint.py:3`; 42/42 `weights_only=True` constant, 0 False/missing; sole `safe_globals` is `tools/migrate_checkpoint.py:28` `[PosixPath]` wrapping True at `:29`; sole `weights_only=False` string in src+tools is serve comment `tools/serve_openai.py:252` (test string `tests/test_security_fixlist.py:89` out of scope).
2. Tests (train venv, threads=2): `tests/test_security_fixlist.py` 12 passed; by-name `test_malicious_pickle_is_refused` PASSED (plus migrate/eval tests PASSED).
3. Migrate probe own (/tmp/opencode/secprobe): PosixPath payload migrates (config `p`->str `/tmp/x`, step 7); direct safe_globals none/[Path] REFUSED UnpicklingError, [PosixPath] LOADED PosixPath; custom Evil `__reduce__`->eval/open-marker via migrate REFUSED UnpicklingError, marker absent, file unchanged (no downgrade).
4. Eval tasks own: BUGS 26 entries, 79 pairs, 0 gated-vs-plain mismatches (26/26); spot indices 0,3,9,12,20 equal; `__import__('os')` and `open('/etc/passwd')` under `_BUG_GLOBALS` REFUSED NameError; `fix_tasks()` len 26.
5. `np.load` src+tools: exactly 3 AST sites, all `allow_pickle=False` — `src/dormouse_train/train/steering.py:107`, `tools/coded_facts_measure.py:50`, `tools/written_weights2.py:314`; no unpinned/other site.
Verdict: PASS security-flips.
