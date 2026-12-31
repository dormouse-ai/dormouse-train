# IDEAL-DEADCODE-AUDIT — v3 spectator trees (read-only census, 2026-12-13)

Scope: 10 trees `wt-v3`, `wt/v3-m2-data`, `m3-attn`, `m4-stack`, `m5-quant`,
`m6-optim`, `m7-trainer`, `m8-config`, `m9-serve`, `m10-conveyor`; each
`src/` + `tests/` (`*.py`) + `configs/*.toml` + `pyproject.toml`.
Method: CPU-only AST parse + word-boundary index over src+tests per tree
(`*.pyc` in `__pycache__` ignored). No edits, no test runs.

## Coverage

| measure | count |
|---|---|
| trees | 10 |
| src `*.py` files (tree-instances) | 111+111+107×8 = 1,078 |
| src lines (tree-instances) | ≈254,800 |
| test `*.py` files (tree-instances) | 224–236 per tree |
| functions parsed (all nesting) | 8,499 (top-level 3,981) |
| top-level defs+classes scanned for dead refs | 5,138 tree-instances |
| largest-5-files defs scanned (per brief) | 388, dead = 0 |
| `__all__` symbols scanned | 3,616 tree-instances (2,850 naming an in-file def/class) |
| config dataclass fields tested | 1,798 tree-instances (191 unique in wt-v3/m8 variant, 177 in others) |
| TOML configs checked | 19 per tree ×3 trees (wt-v3, m8, m10), 80 leaf keys each |

Trees are near-copies of one codebase: vs wt-v3 each other tree differs in
27–34 src files; m2–m9 lack the 4-file `conveyor/` package (wt-v3 and m10
have it, 111 vs 107 files). Cross-tree "duplicates" below therefore split
into (a) true within-tree duplication and (b) same-path divergence.

## 1. Duplicate implementations

True identical-body duplicates (AST hash, docstring/annotations stripped):

| name | copies | evidence |
|---|---|---|
| `_pow2` | 2 per tree ×10 trees, byte-identical 2L | `model/fp4_bwd.py:38` + `model/lowbit_mm.py:107` (wt-v3/m5); `:482`+`:333` in the other 8 trees. Body: `return 1 << max(0,(k-1).bit_length())` |
| `_triton_ok` | identical 6L | `model/packed.py:198` (all trees) + `model/actstore.py:71` (**m5-quant only**, its sole extra copy) |
| `mode`, `ok` | identical 3L stubs, different paths | `mode`: `model/fused.py:72` + `model/lowbit_mm.py:79`; `ok`: `data/eos.py:59` + `data/manifest.py:43` (boilerplate properties) |

Same name, similar-but-distinct bodies (name/semantics collisions):

| name | evidence (wt-v3 lines) |
|---|---|
| `native_ternarize` | `model/quant.py:423` (11L; 15L in 8 trees) swaps `nn.Linear`→`NativeTernaryLinear`; `model/tsct.py:155` (20L) swaps `FactorLinear`→`NativeFactorLinear` with `bits∈{2,4}` gate. Same class-swap pattern, different targets — not copies |
| `_levels` | `model/packed.py:69` (7L, signed-level table keyed by device) vs `model/actstore.py:42` (7L, E2M1 table keyed by (device,dtype)) |
| `_git` | `conveyor/manifest.py:132` (8L) vs `train/code_identity.py:56` (11L), both subprocess git shims, different arg order/timeout handling |
| `tree_sha256` | `conveyor/manifest.py:63` (8L, hashes conveyor dir `*.py`) vs `train/code_identity.py:199` (5L, delegates to `_scan` over tracked files) |
| `load_config` | `config_load.py:157` (20L, builds+validates `Config`) vs `conveyor/manifest.py:81` (11L, raw TOML/JSON dict reader) |
| `_record` (same file) | `model/model_loss.py:100` (18L) and `:353` (15L), different hashes (two classes) |

Journal writers: single implementation per concern. `preflight.py:179`
`_write_journal` (3L, `Journal.open(...).write("preflight",...)`) is the only
preflight writer; `train/checkpoint.py` `truncate_journal` unique.
`merge_journals` in wt-v3/m10 only: `conveyor/core.py:108` is a 2L wrapper
delegating to `conveyor/manifest.py:272` (23L real impl) — reuse, not a copy.

Serve servers: **divergent same-path implementations**, not two modules.
`tools/serve_openai.py` is an HTTP server (`serve()`, `do_POST`,
`load_for_generate`) in m2–m8+m10, but a transport-free handler core
(`chat_completion`, `Reply`) in wt-v3+m9-serve. Part of 155 same-path
function groups whose body hash differs across ≥8 trees (expected for
worktree branches; listed here because the brief named serve servers).

## 2. Config fields (config.py dataclasses: Model/Data/Train/AntiHalluc/Config)

Every field grepped by word in its own tree's src+tests; other-config
modules (`config_load.py`, `config_validate.py`) contain no dataclass fields.

- **Truly unread (zero mentions beyond the definition line): 0 of 1,798.**
- **No functional-src reader (validator/loader/tests only): 68 instances,
  18 unique fields.** All 18 are pinned by name in `tests/test_config_m8.py`
  (`VALIDATOR_ONLY` 4 + `CONSUMER_ABSENT` 14, comment: "parsed and validated
  here, no consumer in this checkout's model/train code yet. Remove a name
  when its consumer lands."). Loader reads every field generically via
  `dataclasses.fields(cls)` in `config_load.py:_build`, so they round-trip.

| field (class.field) | trees | where read (wt-v3 counts) |
|---|---|---|
| `TrainConfig.research` | all 10 | validator 2 (`config_validate.py:613,618`), tests 24 |
| `ModelConfig.loop_scan_incompatible` | all 10 | validator 2, tests 2 |
| `AntiHallucConfig.eval_set` | all 10 | validator 4, tests 12 |
| `AntiHallucConfig.sft_grounding` | all 10 | validator 1, tests 4 |
| `ModelConfig.tape_address_mode` | wt-v3, m8 | validator 6, tests 4 |
| `ModelConfig.vision_encoder` / `vision_marker` / `vision_image_size` / `vision_patch` | wt-v3, m8 | validator 2–5, tests 1–3 |
| `ModelConfig.vision_encoder_dim` / `vision_encoder_layers` | wt-v3, m8 | **tests only** (1 each, `tests/test_config_m8.py:55,56` string keys); zero validator refs |
| `ModelConfig.keystore_search` / `keystore_ivf_clusters` / `keystore_ivf_probes` | wt-v3, m8 | validator 4–5, tests 1–4 |
| `ModelConfig.step_jepa_weight` / `_var_weight` / `_cov_weight` / `_contrast_weight` | wt-v3, m8 | validator 2–9, tests 1–2 |

The 14 wt-v3/m8-only fields are exactly the 191-vs-177 ModelConfig delta
(132 vs 118 fields). TOML side: 0 orphan keys — all 80 distinct leaf keys in
`configs/*.toml` (wt-v3:19 files, m8, m10) name a declared config field.

## 3. Dead exports / functions

Largest-5-files spot scan: 388 top-level defs, 0 dead. Full scan of all
5,138 top-level defs+classes: **20 tree-instances = 2 unique symbols dead in
all 10 trees**, neither in its module's `__all__`:

| symbol | location (wt-v3) | refs in src+tests+configs |
|---|---|---|
| `audio_frames` (function) | `model/patch.py:158` | definition line only |
| `PatchScratch` (class) | `model/patch.py:166` | definition line only (siblings `PatchConfig`/`Patcher`/`Scratchpad` are the exported ones) |

`__all__`-exported functions with zero references outside def+`__all__`
(54 instances, 7 unique):

| symbol | location (wt-v3) | trees |
|---|---|---|
| `heldout_pass_curve` | `eval/bpb.py:106` | all 10 |
| `local_model` | `model/local.py:94` | all 10 |
| `native_binarize` | `model/lowbit.py:74` | all 10 |
| `stamp_structure` | `train/checkpoint.py:477` | all 10 |
| `measure_usage` | `train/selfmod.py:486` | all 10 |
| `set_step_code_cache` | `model/quant.py:198` | m5-quant, wt-v3 |
| `chat_completion` | `tools/serve_openai.py:31` | wt-v3, m9-serve (handler-core variant) |

Caveat: word-boundary census cannot see dynamic dispatch (`getattr` by
string). Each name above was verified to occur in `.py` files only at its
def line and `__all__` line. A further 400 tree-instance `__all__` symbols
(constants/classes) have no outside-file ref but are used inside their own
module, so they are not claimed dead.

## 4. Dependencies (pyproject) — PARTIAL (manual import scan)

Runtime deps identical in all 10 trees: `dormouse-core`, `numpy>=2.0`,
`tokenizers>=0.23`, `torch>=2.9` — **0 unused** (each imported in src).
Optional `kernels` extra = `dormouse-kernels` wheel URL; `dev` extra =
datasets, dormouse-kernels, mypy, pytest, pytest-cov, ruff.
Src also imports `bitsandbytes` (1×, `optim/eightbit.py:652`), `fla`
(1×, `model/parallax.py:98`), `triton` (15 sites) and `dormouse_kernels`
(2×) without a runtime dep entry; these sit behind optional/guarded paths
(`_triton_ok`-style probes), consistent with the `kernels` extra. Labeled
PARTIAL: probe guards were spot-checked, not every call site traced.

## 5. TODO/FIXME/XXX + commented-out code

- `TODO|FIXME|XXX|HACK` in src+tests: **0 in every tree** (10/10).
- Commented-out code blocks ≥10 consecutive `#` lines with ≥⅓ code-like
  lines: **0 in every tree**.

## Verdict

Dead with evidence: `_pow2` copy, `_triton_ok` m5 copy, `PatchScratch`,
`audio_frames`, 7 exported-but-unreferenced functions. Validator-only
config fields: 18 (all test-pinned by name; 2 of them tests-only).
Everything else in scope is either single-implementation or same-name
divergent-branch code, not duplication.
