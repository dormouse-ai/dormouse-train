# Dead-code verification — IDEAL-DEADCODE-AUDIT candidates

Read-only verification, 2026-12-13. Scope per symbol: wt-v3 (`/home/sehaxe/dormouse2/wt-v3`),
module worktrees `wt/v3-m{2-data,3-attn,4-stack,5-quant,6-optim,7-trainer,8-config,9-serve,10-conveyor}`,
main train tree (`/home/sehaxe/dormouse2/train`); subdirs `src/ tests/ tools/` for code.
Docs/research mentions counted separately (wt-v3 `docs+research`, main `docs+research` only).

Counting: "code refs" = non-def matching lines excluding the quoted `__all__` entry for that
name (those are listed as string/export refs). Def sites counted separately.

Verdicts: **DELETE-SAFE** = 0 code refs everywhere and not in `__all__`.
**KEEP** = ≥1 real code ref somewhere. **UNCLEAR** = 0 real refs but present in module
`__all__` (public import surface; no internal re-export chain, pyproject entry, or `getattr`
string found — internally delete-safe, but removal drops `from module import name`).

Global checks (all 11 trees): `pyproject.toml` `[project.scripts]` is only
`dorm-train = "dormouse_train.cli:main"`; no candidate is an entry point. Top-level
`dormouse_train/__init__.py` is a bare docstring; no submodule `__init__` re-exports any
candidate. No `getattr`/importlib string references to candidates found outside `__all__`.

## Results

| Symbol (wt-v3 def) | wt-v3 src/tests/tools refs | modules (9 trees agg.) src/tests/tools | main src/tests/tools | Def sites wt/mod/main (total) | Docs mentions wt-v3 / main | Verdict + evidence |
|---|---|---|---|---|---|---|
| `PatchScratch` `model/patch.py:166` | 0/0/0 | 0/0/0 | 0/0/0 | 1/9/1 (11) | 0 / 2 | **DELETE-SAFE** — 0 refs, 0 string refs; not in `patch.py:29 __all__=["PatchConfig","Patcher","Scratchpad"]` |
| `audio_frames` `model/patch.py:158` | 0/0/0 | 0/0/0 | 0/0/0 | 1/9/1 (11) | 0 / 2 | **DELETE-SAFE** — 0 refs, 0 string refs; not in `__all__` (sibling `image_bytes` unaffected) |
| `heldout_pass_curve` `eval/bpb.py:106` | 0/0/2 | 0/0/18 | 0/0/2 | 1/9/1 (11) | 0 / 5 | **KEEP** — `wt-v3/tools/pass_curve.py:22` import, `:95` call `curve = heldout_pass_curve(...`; same files in main + every module. Only other hit is `__all__` at `bpb.py:19` wt-v3 (`:30` main/most modules; wt-v3+m9 at `:106` def, rest `:131`) |
| `local_model` `model/local.py:94` | 0/0/0 | 0/0/0 | 0/0/0 | 1/9/1 (11) | 0 / 1 | **UNCLEAR** (export-only) — sole refs are `__all__` string `local.py:23` in all 11 trees; 0 real refs, no re-export/entry/getattr |
| `native_binarize` `model/lowbit.py:74` | 0/0/0 | 0/0/0 | 0/0/0 | 1/9/1 (11) | 0 / 1 | **UNCLEAR** (export-only) — sole refs are `__all__` string `lowbit.py:25` wt-v3 (`:26` main/most; def `:88` outside wt-v3/m5) |
| `stamp_structure` `train/checkpoint.py:477` | 0/0/4 | 0/0/36 | 0/0/4 | 1/9/1 (11) | 0 / 3 | **KEEP** — `wt-v3/tools/selfmod.py:36` import, `:236`, `:272`, `:552` calls; same in main + every module. `__all__` at `checkpoint.py:47` |
| `measure_usage` `train/selfmod.py:486` | 0/0/2 | 0/0/18 | 0/0/2 | 1/9/1 (11) | 0 / 1 | **KEEP** — `wt-v3/tools/selfmod.py:43` import, `:288` call; same in main + every module. `__all__` at `selfmod.py:36` |
| `set_step_code_cache` `model/quant.py:198` | 0/0/0 | 0/0/0 | 0/6/0 | 1/1/1 (3) | 0 / 1 | **KEEP** (main-only) — 6 calls in main `tests/test_step_code_cache.py:29,44,58,76,117,119` (untracked file in main worktree, `??` in git status). 0 refs in wt-v3+m5. Other 8 module trees have no def at all. `__all__` `quant.py:36` wt-v3/m5 (`:50` main) |
| `chat_completion` `tools/serve_openai.py:31` (src) | 0/0/0 | 0/0/0 | 0/0/0 (no def) | 1/1/0 (2) | 0 / 4 | **UNCLEAR** (export-only, no in-repo caller) — see dedicated section. `__all__` `serve_openai.py:14` wt-v3+m9 only |

Counts summary: DELETE-SAFE 2 (`PatchScratch`, `audio_frames`), KEEP 4
(`heldout_pass_curve`, `stamp_structure`, `measure_usage`, `set_step_code_cache`),
UNCLEAR 3 (`local_model`, `native_binarize`, `chat_completion`). Docs mentions are
overwhelmingly the audit/research prose itself, not code evidence.

## chat_completion — actual callers

- Def: wt-v3 `src/dormouse_train/tools/serve_openai.py:31`, byte-identical in v3-m9-serve
  (`diff -q` clean). Handler core only: docstring `:1-4` "no socket/argparse/checkpoint
  load: the caller owns transport". `__all__ = ["Reply", "chat_completion"]` `:14`.
- Absent in main: main `src/dormouse_train/tools/serve_openai.py` is a different file
  (full HTTP server, `__all__ = ["Reply", "serve"]`, `python -m dormouse_train.tools.serve_openai`),
  and absent in the other 8 module trees.
- Actual in-repo callers of the src handler core: **none** in any searched tree
  (src/tests/tools, all 11 trees). The M9 debugger probe was a direct out-of-tree
  import/call, not a caller in the tree.
- The live server is a separate script, `tools/serve_openai.py` (889 lines wt-v3:
  `class Engine` `:240`, `/v1/chat/completions` gate `:607`, `serve` `:844`, `main` `:850`).
  It does not import the src core. Its callers: `tools/agentic/base_fanout.sh:28` and
  `tools/local_lo.sh:90` run it as a script; `tools/stop_rate.py:27` does
  `from serve_openai import Engine`; `tests/test_serve_openai.py:22` and
  `tests/test_agentic_protocol.py:37` load it via `spec_from_file_location`.
- Verdict stands as UNCLEAR: internally delete-safe (plus `__all__` entry), but it is a
  deliberate library seam for a transport-owning caller; deleting it in wt-v3/m9 while
  main has already diverged to the full-server module needs a maintainer decision.

## native_ternarize — both bodies (wt-v3)

1. `model/quant.py:423` swaps `type(module) is nn.Linear` → `NativeTernaryLinear`, adds
   `scale = scale_for_rms(weight)` and `_register(module, "weight", weight, scale)`; no bits param.
2. `model/tsct.py:155` swaps `type(module) is FactorLinear` → `NativeFactorLinear` with a
   `bits ∈ {2,4}` gate (else `LoudError`); at bits=2 it adds `scale_u`/`scale_v` from `u`/`v`
   and registers both, at bits=4 it registers no scales.
3. Same class-swap pattern, different targets/contexts (dense weights vs FFN factors) —
   not a true duplicate; bug surface differs (tsct int4 arm has no scale registration,
   quant arm always registers weight+scale).

Callers (wt-v3): quant arm — `src/dormouse_train/model/block.py:193` (`quant.native_ternarize(self)`,
ternary_native branch) + `tests/test_quant.py:33` import / `:332` assert.
tsct arm — `block.py:194` and `:200` (`tsct.native_ternarize(self, bits=config.factor_bits)`,
ternary_native and int4_native branches) + indirect exercise via model construction in
`tests/test_quant.py:357-362`. Main adds quant caller `model/delta.py:98`.

## Surprises vs the audit

- Audit missed `tools/` callers: `heldout_pass_curve`, `stamp_structure`, `measure_usage`
  are live in `tools/pass_curve.py` / `tools/selfmod.py` in every tree — not dead.
- `set_step_code_cache` exists in only 3 of 11 trees (wt-v3, m5-quant, main) and is kept
  alive only by an untracked main-tree test file.
- `chat_completion` exists in only 2 of 11 trees and has no in-repo caller; the working
  live server (`tools/serve_openai.py` + agentic shell callers) is an independent implementation.
