# V3 M8 optimizer audit (measurements + queue)

Scope: `wt/v3-m8-config` @2baf6a3 rewritten config/load/validate/cli/preflight
(untouched during this audit). Probes: CPU, torch threads=2, no GPU.

## Baseline rows

| metric | value | protocol |
|---|---|---|
| LOC raw (config/load/validate/cli/preflight) | 336 / 201 / 1092 / 196 / 363 = 2188 | `wc -l` |
| LOC minimal (non-blank, non-comment) | 305 / 162 / 1081 / 176 / 327 = 2051 | line filter |
| load+validate production.toml | 104 ms min, 111 ms median | 5 runs, torch warm |
| load+validate masterpiece.toml | 95 ms min, 99 ms median | 5 runs, torch warm |
| load+validate train138m.toml | 158 ms min, 179 ms median | 5 runs, torch warm |
| cold `import dormouse_train.cli` | 3.85 s wall | `python -c "import dormouse_train.cli"` |
| torch import alone | 3.73 s | timed in-process |
| warm cli import (torch loaded) | 553 ms | in-process |
| preflight meta-build (production) | 388 ms min of 3, 17,778,607 params | `torch.device("meta")` build + numel sum |

CLI path grep: the only production entry is pyproject
`dorm-train = "dormouse_train.cli:main"`; there is no `__main__.py` and no src
importer of the cli module (tests only). `cli.py` imports torch, data, eval,
model and Trainer at module top, so every command — including `--help`, `plan`
and `doctor` — pays the full cold chain. These are the only cold-start sites.

## Queue (ranked by value/risk)

### Q1. CLI lazy imports — est −0 LOC, −3.5 s cold startup, low risk
Defer `Trainer`/`DormouseModel`/data/eval imports into the handlers that use
them; resolve the device default inside `main` instead of at parser build
(`DEFAULT_DEVICE` currently forces torch at import). Light commands
(`--help`, `plan`, `doctor`, `preflight`) then start in ~0.3 s; `train`/`eval`
pay the same total. No behavior change; parser tests use `main()` paths.

### Q2. Validate scalar-check compression — est −120…180 LOC, low-medium risk
201 raise sites (188 ValueError, 12 LoudError); 19 range checks and 21 enum
checks are mechanical `if bad: raise ValueError(msg)` blocks. A `_range`/
`_enum` helper with the message built only on failure (lambda or two-arg form)
compresses each 3–5 line block to 1–2 lines. Message texts stay verbatim —
47 `match=` assertions in tests/test_config.py pin them — so helpers must not
evaluate f-string messages eagerly (several reference divisions/moduli that
are only safe inside their guard).

### Q3. Validate full table-driven conversion — est −250…350 LOC total, HIGH risk
Converting every refused-list and structural block to data tables would reach
~750 lines but puts message order, first-refusal semantics and eager-template
hazards at risk across 201 raises. Only worth it if the blueprint enforces
the 1091 total including validate; Q2 captures most of the safe gain.

### Q4. Preflight cost — no action
Meta-build is 388 ms for production; the user-visible cost is Q1's cold chain,
not preflight itself. Journal/write path unchanged.

### Q5. Loader special cases — keep, est gain ≤10 LOC, negative value
Remaining specials: `LOADER_DEFAULTS` (5 omitted-key divergences),
`EXTRA_REQUIRED` (data.dtype), the `shadow_dtype` branch, and the type
dispatch. Each is compat load-bearing (old files load identical; explicit
fp32 must refuse while omitted fp32 loads). Folding divergences into
dataclass defaults would move the lie instead of removing it and change
direct-construction defaults other tests rely on. Skip.

### Q6. CONSUMER_ABSENT Phase1 fields — fork, recommend KEEP
14 fields (tape_address_mode, vision_encoder*, keystore_search/ivf_*,
step_jepa_*) are parsed and validated but have no model-side consumer at
2baf6a3; the enumerating test pins them absent by name.
- Keep (current): ~70 lines all-in (14 dataclass lines, generic loader 0,
  validate blocks ~55). Phase1 configs validate today; consumers land with
  the dirty-tree model code without config churn.
- Delete until consumers land: saves ~70 lines, but Phase1 configs then
  refuse on unknown keys and the fields must be re-added on merge — churn
  plus a union-spec violation for zero runtime gain (validation cost is
  inside the measured ~0.1 s load).
Recommendation: keep the hard-absent pin; delete only if the 1091 total
becomes a hard gate, and then delete Q6 fields together with Q3, not alone.

## Not queued
Load+validate at ~0.1–0.2 s is not a startup problem beside the 3.7 s torch
import; optimizing it further buys nothing measurable. Preflight disk/manifest
checks were not probed (filesystem-bound, outside the config module).

## edit pass Q1 (2026-12-13, wt/v3-m8-config @b88fc36, uncommitted)

Implemented: heavy imports (torch, TokenBin/SFTBin, check_eos/check_manifest,
bpb/heldout_*, DormouseModel, preflight, checkpoint FILENAME/load, Trainer)
moved from cli.py top level into their handlers (`heldout_loader`, `_doctor`,
`_evaluate`, `main` branches); `--device` defaults to None and resolves lazily
(`_default_device` for eval, Trainer's own resolution for train). A PEP 562
module `__getattr__` keeps the deferred names reachable as `cli.<name>`
attributes (`cli.SFTBin` patches in tests keep working). TYPE_CHECKING imports
only, no runtime cost. Diff: cli.py only, +73/−14.

Measured (CPU threads≤2, median of 3 subprocess runs):
- cold `from dormouse_train.cli import main`: 3.696 s → 0.112 s (0.136 s final)
- `--help` via main: 3.612 s → 0.215 s
- fresh `import sys; from dormouse_train.cli import main; 'torch' in sys.modules`: True → False
- torch import itself: 3.73 s (dominant term, removed from light paths)

Gates: ruff check+format and mypy clean on cli.py. Tests
(test_cli_doctor + test_cli_eval + test_preflight + test_config_m8):
210 passed, 1 skipped (env corpus), 0 failed. First run caught one
surface break (`cli.SFTBin` AttributeError in test_cli_eval) fixed by the
PEP 562 layer; no test files edited. Light handlers exercised via tests:
plan/doctor/smoke-plan paths in cli_doctor/cli_eval, preflight suite 8/8.
Verdict: ready for re-debug.

## Correction note (2026-12-13, IDEAL-CLAIMS-AUDIT #29-#31)
- Five-file totals at b88fc36 (preflight byte-identical restore) = 2203 raw / 2056 code, not 2188 / 2051 above. Own recount via `git show b88fc36:<path>`: config 305/336, load 162/201, validate 1081/1092, cli 176/196, preflight 332/378 (code/phys). Current HEAD 69b6bf7 (lazy CLI) = 2262 raw / 2094 code (cli 214/255).
- preflight.py sha256 19eb08441dac... is now identical in wt/v3-m8-config, wt-v3 and train (own hash, 14657 B each), superseding the earlier NOT-byte-identical disclosure.
- test_config_m8 collected count is basis-dependent: audit P1 ran against main-tree src (188 config fields) and collected 194; own collect-only in wt/v3-m8-config @69b6bf7 (187 fields, 7 `def test_` parametrize-expanded) collects 193. Passed split not rerun.
