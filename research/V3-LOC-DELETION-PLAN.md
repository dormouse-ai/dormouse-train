# V3 LOC deletion plan

Read-only planning document, 2026-12-13, CPU only. No code was edited and nothing was
committed.

Trees:

- **new**: `/home/sehaxe/dormouse2/wt-v3`, v3 engine, HEAD `8700ea8` plus uncommitted edits
  to `train/dist.py` and `train/graph.py` (working tree measured).
- **old**: `/tmp/compare-old-f9c22f5`, the `f9c22f5` oracle checkout (plain directory, no
  `.git`).

Counter: `measure()` in `train/tools/compare_engines.py:394-404`, a line counts when
`strip()` is non-empty and does not start with `#`, applied to `src/dormouse_train/**/*.py`.
Docstring lines count as code under this rule; blank and comment-only lines do not.
Reproduce:

```bash
awk -F: '{s+=$2} END {print s}' <(grep -r --include='*.py' -cv -e '^[[:space:]]*$' -e '^[[:space:]]*#' src/dormouse_train)
```

## 0. Headline

| | files | code LOC |
|---|---:|---:|
| old `f9c22f5` | 107 | 21,155 |
| new v3 | 112 | 22,534 |
| delta | +5 | **+1,379** |

Target `new <= 21,155` means cutting **1,379** lines, or **1,479** with a 100-line margin.

**Verdict: LOW + MEDIUM deletions alone clear the target** (conservative sum 1,632,
1,652 with the export-only APIs; upper 1,743, 1,789 with them). No HIGH deletion is
needed. The cheapest real bundle is the seven zero-config scaffolds
(mod/mor/tape/scratch/vision/slots/selfcost), which no shipped config enables; keystore
and the multi-pass loop machinery are HIGH (shipped configs use them) and are left alone.

## 1. Per-file inventory

All 44 changed files are in the measurement; the 68 unchanged files contribute 0 delta.
The table is sorted by `|delta|` descending (the 30 largest movers), signed delta shown.
The remaining 14 changed files are listed after it.

| delta | old | new | file | reason |
|---:|---:|---:|---|---|
| +416 | 0 | 416 | `conveyor/core.py` | new conveyor package (M10 orchestrate driver, `5dc5426`, `5cffe14`, `e2edde6`); imported by nothing outside `conveyor/` |
| -348 | 510 | 162 | `config_load.py` | M8 rewrite to a generic dataclass loader (`f932a78`) |
| +331 | 0 | 331 | `train/dist.py` | DDP greenfield: collectives probe + trainer wiring (`9df7ffb`, `b6d0b96`) |
| +327 | 0 | 327 | `conveyor/manifest.py` | new conveyor package, manifest/merge journals |
| +255 | 409 | 664 | `train/graph.py` | DDP world>1 wiring plus zero-sync step/graph module (`81b3dbf`, `b6d0b96`) |
| +234 | 443 | 677 | `train/checkpoint.py` | checkpoint sharding: T1 schema + planner and pair-window atomic publication (`8700ea8`, `6e071eb`) |
| +160 | 191 | 351 | `model/fused.py` | GLU packed-GEMM epilogue variant-(b) plus SiTU/NoPE flags (`e6a8d5c`, `67f919a`) |
| +111 | 808 | 919 | `train/trainer.py` | DDP T2: rank0 writes, per-card lock (`b6d0b96`) |
| +107 | 983 | 1090 | `config_validate.py` | MoE `expert_ffn` split (`669b1f2`), tau validation (`704431d`), M8 rewrite |
| -103 | 325 | 222 | `optim/muon.py` | M6 optim consolidation (`1162481`) |
| +93 | 0 | 93 | `conveyor/__main__.py` | conveyor CLI |
| -73 | 395 | 322 | `model/kda.py` | M3/M5 rewrites and mypy narrowing (`a52e568`) |
| +73 | 148 | 221 | `train/step.py` | zero-sync step (`81b3dbf`), DDP counters (`b6d0b96`) |
| -70 | 341 | 271 | `model/packed.py` | M5 quant rewrite (`67f60cc`) |
| -67 | 247 | 180 | `optim/flip.py` | M6 optim consolidation (`1162481`) |
| +64 | 163 | 227 | `cli.py` | lazy CLI imports (`69b6bf7`, `550969b`) |
| -64 | 407 | 343 | `model/fp4_bwd.py` | M5 quant rewrite (`67f60cc`) |
| +60 | 533 | 593 | `optim/eightbit.py` | zero-sync eightbit (`81b3dbf`), betas unification (`e43722b`) |
| -42 | 568 | 526 | `model/lowbit_mm.py` | M5 quant rewrite (`67f60cc`) |
| -39 | 329 | 290 | `data/sft.py` | M2 fd-leak and guard fixes (`cf601c2`) |
| +32 | 413 | 445 | `model/decode.py` | M9 serve/decode rewrite |
| -31 | 390 | 359 | `model/quant.py` | M5 wave1b fixes (`8c45718`) |
| +30 | 0 | 30 | `conveyor/__init__.py` | conveyor package surface |
| -28 | 142 | 114 | `eval/bpb.py` | M9 serve/eval/decode rewrite (`72acf1c`) |
| +27 | 161 | 188 | `model/actstore.py` | fp4 activation store work (M5) |
| -26 | 175 | 149 | `model/tsct.py` | M5 quant rewrite (`67f60cc`) |
| +24 | 139 | 163 | `train/gpulock.py` | DDP per-card lock (`b6d0b96`) |
| -22 | 146 | 124 | `model/lowbit.py` | M5 quant rewrite (`67f60cc`) |
| +18 | 113 | 131 | `data/bin.py` | M2 data rewrite |
| -17 | 107 | 90 | `optim/rowlr.py` | M6 optim module rewrite (`eb34394`) |

Remaining 14: `tools/serve_openai.py` -18, `model/block.py` -12, `model/model.py` -11,
`train/gradclip.py` -11, `eval/sft.py` -9, `model/gqa.py` -7, `model/loops.py` -4,
`data/tokenizer.py` -3, `model/kda_fla.py` -3, `optim/adana.py` +2, `tools/pass_sweep.py` +4,
`model/moe.py` +4, `config.py` +7, `model/bits.py` +8.

File-size ratchet (`tools/file-size.sh`, cap 660 physical lines): 7 files are over the cap
today: `train/trainer.py` 1121, `config_validate.py` 1101, `model/model.py` 849,
`train/checkpoint.py` 832, `train/graph.py` 760, `model/loops.py` 747, `optim/eightbit.py`
721. This plan lowers several of them but does not bring all under 660; the baseline update
stays a separate reviewed diff.

## 2. Candidate deletions

### 2.1 Dead code (LOW / MEDIUM-U)

Evidence rule: word-boundary scan over `src/`, `tools/` and `tests/` in wt-v3, excluding the
definition line; `__all__` membership checked; config-reachability checked against every
`configs/**/*.toml` key.

| symbol | file:line | code LOC | refs outside def | in `__all__` | config-reachable | class |
|---|---|---:|---|---|---|---|
| `audio_frames` | `model/patch.py:158-163` | 6 | 0 | no | no | LOW proven dead |
| `PatchScratch` | `model/patch.py:166-197` | 29 | 0 | no | no | LOW proven dead |
| `local_model` | `model/local.py:94-101` | 8 | 0 | yes | no | MEDIUM-U export-only |
| `native_binarize` | `model/lowbit.py:74-82` | 9 | 0 | yes | no | MEDIUM-U export-only |
| `set_step_code_cache` | `model/quant.py:198-200` | 3 | 0 | yes | no | MEDIUM-U export-only |
| `glu_packed` | `model/fused.py:371-397` | 26 | tests only | yes | no | MEDIUM-U, keep unless the unwired epilogue is dropped |

`cli.py:40 __getattr__` shows 0 refs but is the lazy-import hook Python calls through the
module protocol, so it is not dead.

This matches the earlier audits: `IDEAL-DEADCODE-AUDIT.md` §3 and
`IDEAL-DEADCODE-VERIFY.md` found the same two truly dead symbols plus export-only names.
There are few truly dead defs; that is why the plan leans on flag-only mechanisms, not on
dead-code archaeology.

### 2.2 Duplicate implementations

| named pair | v3 status | candidate |
|---|---|---|
| StepJEPA x2 | already resolved: no `step_jepa*.py` in v3; only 4 validator-only config fields and the checkpoint key prefix remain | delete the leftovers, see 2.3 |
| serve x2 | `src/dormouse_train/tools/serve_openai.py` (112) is a transport-free handler core; the live server is `tools/serve_openai.py` (outside src, not counted) | delete the src copy (112), rewrite `tests/test_wave1b_m9.py`; MEDIUM |
| AdamW8Bit x3 | three arms: `_step_per_parameter` (CPU reference), `_step_batched` + `_update_chunk` (CUDA without triton), `_step_fused` (triton, production) | delete the batched arm, see below; MEDIUM |
| `_pow2` | byte-identical 2-line copies at `model/fp4_bwd.py:38-39` and `model/lowbit_mm.py:107-108` | keep one, import it in the other; LOW, saves 2 |
| `native_ternarize` x2 | `model/quant.py:428` swaps `nn.Linear`, `model/tsct.py:155` swaps `FactorLinear` with a bits gate; different targets and different scale registration | not a true duplicate, keep both, 0 |
| `_triton_ok` | identical 6-line copies at `model/actstore.py:71-76` and `model/packed.py:198-203` | keep one, import it in the other; LOW, saves 6 |

AdamW8Bit batched arm, exact code LOC (spans from AST):

| span | code LOC |
|---|---:|
| `optim/eightbit.py:118-130` `_chunked` | 13 |
| `:133-138` `_by_dtype` | 6 |
| `:141-143` `_padded_sizes` | 3 |
| `:146-153` `_slots` | 8 |
| `:156-170` `_lay_out` | 14 |
| `:173-191` `_quantise_into` | 19 |
| `:429-459` `_step_batched` | 28 |
| `:462-517` `_update_chunk` | 50 |
| **total** | **141** |

The fallback at `optim/eightbit.py:636-638` calls `_step_batched` when per-parameter step
counts differ; after deletion it must call `_step_per_parameter`. `build_8bit:711-718`
selects `mode="batched"` only on CUDA without triton. Risk MEDIUM: production (CUDA +
triton) and CPU tests keep their arms; only the no-triton CUDA fallback loses the fused
helper.

### 2.3 Config fields prod-absent

188 fields exist: ModelConfig 133, DataConfig 8, TrainConfig 39, AntiHallucConfig 8. Using
`configs/README.md` as the definition of the shipped surface (19 `configs/*.toml`) and
`configs/archive/` (183 files) as non-production:

| reachability | count |
|---|---:|
| set in at least one shipped config | 82 |
| archive-only (0 shipped, >=1 archive) | 82 |
| never set anywhere | 24 |
| **prod-absent total (shipped=0)** | **106** |
| of those, no functional-src reader (validator/loader/tests only) | 18 |

The 18 validator-only fields, with line refs (config.py / config_validate.py):

| field | config.py | validate |
|---|---:|---|
| `loop_scan_incompatible` | 108 | 212, 216 |
| `tape_address_mode` | 116 | 168, 170, 173, 175, 178, 181 |
| `vision_encoder` | 152 | 976, 979, 994, 995 |
| `vision_marker` | 153 | 982, 984, 992, 994, 995 |
| `vision_image_size` | 154 | 987, 990 |
| `vision_patch` | 155 | 987, 989 |
| `vision_encoder_dim` | 156 | none (tests only) |
| `vision_encoder_layers` | 157 | none (tests only) |
| `keystore_search` | 169 | 254, 256, 259, 262, 284 |
| `keystore_ivf_clusters` | 170 | 265, 267, 275, 278 |
| `keystore_ivf_probes` | 171 | 270, 272, 275, 277 |
| `step_jepa_weight` | 172 | 1027, 1029, 1042, 1044, 1047, 1057, 1060, 1062, 1064 |
| `step_jepa_var_weight` | 173 | 1033, 1038 |
| `step_jepa_cov_weight` | 174 | 1034, 1038 |
| `step_jepa_contrast_weight` | 175 | 1035, 1038 |
| `TrainConfig.research` | 267 | 614, 619 |
| `AntiHalluc.eval_set` | 291 | 940-943 |
| `AntiHalluc.sft_grounding` | 292 | 946 |

The 82 archive-only fields, with the number of archive configs naming each (grouped by
mechanism, so the list is also the "what breaks if deleted" record):

- mod/mor/tape/scratch/vision: `mod(1), mod_capacity(1), mod_every(1), mod_aux_coef(1),
  mor(1), mor_aux_coef(1), tape_cells(1), vision(1), vision_tokens(1)`
- slots: `slot_bits(5), slot_dim(1), slot_key_dim(1), slot_corpus_write(4),
  slot_copy_weight(2), slot_copy_sample(2), slot_scheme(1), slot_n_attr(1),
  slot_attr_base(1), slot_marker(1)`
- keystore/memory: `memory_ffn_rows(8), memory_ffn_shards(5), memory_ffn_act_before(5),
  memory_ffn_hybrid(4)`
- selfcost: `self_cost(13), self_cost_param_weight(3), self_cost_loop_weight(3),
  self_cost_form(3)`
- loop extras: `loop_streams(4), adaptive_loop(1), adaptive_threshold(1), loop_bias_start(24),
  loop_bias_end(24), loop_depth_sampling(4), loop_depth_min(2), loop_depth_cascade(1),
  cascade_easy_frac(1), cascade_entropy_threshold(4), pass_attention(3), loop_pass_film(3),
  loop_pass_signal(4), loop_pass_mix(3), loop_halt_head(1), loop_halt_weight(1),
  loop_halt_threshold(1), loop_loss_norm(10), loop_krylov_step(2), loop_omega(4),
  loop_anchor(11), loop_self_distill(1), loop_residual_stop(1), loop_lipschitz(5),
  loop_lipschitz_every(1), loop_contract(2)`
- quant/attn misc: `hbit_bits(2), rope(5), ffn_act(1), delta_topk(2), delta_balance(1),
  attn_parallax(1), kda_gamma(2), patch_size(6), patch_width(3), token_merge_ratio(7),
  token_merge_window(7), sleep_chunks(1), mtp_tokens(5), mtp_mode(2)`
- optim/train: `warmup_start(2), lr_muon(2), lr_adamw(2), flip_gamma(1), flip_tau(1),
  flip_budget(1), flip_cautious(1), omega(6), torch_compile(7), gate_lr(20)`
- antihalluc: `sft_grounding(1), verifier(1), hallucination_steering(1),
  steering_strength(1), steering_layer(1)`

The 24 never-set fields: `weight_bits_schedule, lowbit_backward, moe_capacity,
moe_expert_ffn, loop_scan_incompatible, tape_read_mode, tape_read_alpha, tape_address_mode,
scratch_cells, vision_encoder, vision_marker, vision_image_size, vision_patch,
vision_encoder_dim, vision_encoder_layers, keystore_search, keystore_ivf_clusters,
keystore_ivf_probes, step_jepa_weight, step_jepa_var_weight, step_jepa_cov_weight,
step_jepa_contrast_weight, AntiHalluc.eval_set, AntiHalluc.calibration`.

LOC estimate for the config prune (line mentions are upper bounds; shared guard lines are
counted once per file):

| file | code LOC | lines naming the 106 | lines naming the 18 |
|---|---:|---:|---:|
| `config.py` | 306 | 121 | 18 |
| `config_validate.py` | 1090 | 341 | 50 |
| `config_load.py` | 162 | 0 (generic loader) | 0 |

Deleting a field usually deletes its reader too, so these lines are not additive with the
mechanism bundles: they are counted inside each mechanism's shared-file estimate below.

### 2.4 Scaffolds default-off in production

Defaults in `config.py` and shipped-config usage were read directly; the M4 structural
column is from `V3-M4-OPTIMIZER.md` §1 (model.py + block.py block estimates on
v3-m4-stack, where model.py was 727 code vs 739 here).

| mechanism | fields | shipped configs enabling | module (code LOC) | shared refs (mentions) | M4 structural | class |
|---|---|---|---:|---:|---:|---|
| mod | `mod, mod_capacity, mod_every, mod_aux_coef` | 0 | `model/mod.py` 118 | 31 | ~25 | MEDIUM flag-only |
| mor | `mor, mor_aux_coef` | 0 | `model/mor.py` 174 | 31 | ~40 | MEDIUM flag-only |
| tape | `tape_cells, tape_read_mode, tape_read_alpha, tape_address_mode` | 0 | `model/tape.py` 151 | 43 | ~18 | MEDIUM flag-only |
| scratch | `scratch_cells` | 0 | `model/scratchpad.py` 40 | 22 | ~13 | MEDIUM flag-only |
| vision | `vision, vision_tokens, vision_encoder, vision_marker, vision_image_size, vision_patch, vision_encoder_dim, vision_encoder_layers` | 0 | `model/vision.py` 32 | 73 | ~26 | MEDIUM flag-only |
| slots | 10 `slot_*` fields | 0 | `model/slots.py` 392 | 54 | ~20 | MEDIUM flag-only |
| selfcost | `self_cost, self_cost_param_weight, self_cost_loop_weight, self_cost_form` | 0 | `model/selfcost.py` 304 | 54 | ~15 | MEDIUM flag-only |
| keystore | `keystore_bits, keystore_search, keystore_ivf_clusters, keystore_ivf_probes` | 2 (`keystore_k0` sets 0, `keystore_k1` sets 4) | `model/keystore.py` 557 | 78 | ~35 | HIGH active-behind-config |
| loops | `loop_passes` and the loop extras | `loop_passes` in 16 shipped (>1 in `masterpiece` 12, `chat_v3` 8, `train_100m_loop2` 2, `train_100m_sft_v2` 2, `train_fp4_rank256` 2) | `model/loops.py` 606 | core | ~110 core | HIGH core, MEDIUM extras (~218) |

Seven-scaffold subtotal (mod/mor/tape/scratch/vision/slots/selfcost): **1,211 module lines**
exact plus **303 shared mention lines** (union; per-mechanism sum 308, overlap 5). Of the 303,
125 are in `config.py`/`config_validate.py` and 178 elsewhere.

Shared refs by file (union): `config_validate.py` 92, `model/model.py` 83, `config.py` 33,
`model/loops.py` 25, `train/trainer.py` 21, `model/model_loss.py` 14, `model/patch.py` 7,
`tools/turing.py` 6, `train/resume.py` 6, `train/wiring.py` 5, `model/decode.py` 3,
`preflight.py` 3, `model/__init__.py` 2, `model/keystore.py` 1, `optim/muon.py` 1,
`train/graph.py` 1.

Representative ranges (merged, code lines only):

- mod: `model/model.py:84-86,215-216,296-317,401-402,466-468,618,716`; `model/mod.py:1-118`.
- mor: `model/model.py:85-86,131-144,297,406,613-668,715,826-847`; `model/mor.py:1-174`.
- tape: `model/model.py:26,112-118,421-424,721`; `model/loops.py:114,355,670-710`;
  `model/tape.py:1-151`.
- scratch: `model/model.py:26,122-123,414-417,674-675`; `model/loops.py:358,715`;
  `model/scratchpad.py:1-40`.
- vision: `model/model.py:190-202,292,342-345,434-435,499,546-550`;
  `model/loops.py:639-664`; `model/model_loss.py:40,61,67,90-92,120,404`; `model/vision.py:1-32`.
- slots: `model/model.py:264-280,805-811`; `model/model_loss.py:149-159`;
  `train/trainer.py:697-758,847`; `train/resume.py:117-122`; `train/wiring.py:46,52`;
  `model/slots.py:1-392`.
- selfcost: `model/model.py:224-225,529-530,647-650`; `model/loops.py:134,179-182,226-228`;
  `model/model_loss.py:35,246-249`; `train/trainer.py:381-388,761-825,875,973-979,1019`;
  `train/wiring.py:146-149`; `model/selfcost.py:1-304`.

Loop helpers gated by the same flags (code LOC, `model/loops.py`): `apply_tape` 40,
`apply_scratchpad` 31, `project_vision` 26 die inside the tape/scratch/vision bundles above
(the mention counts see only part of these bodies, so they push the bundle toward its upper
range). Independently gated extras, zero shipped configs: `run_dual` 70, `PassAttention` 24,
`StreamExchange` 39, `measure_lipschitz` + `calibrate_lipschitz` 22, `token_entropy` +
`pass_map` 23, `distill` 20 = **198** MEDIUM lines not included in the Phase 4 subtotal. The
core `run_loop` (186-406) stays because production runs it at `loop_passes=1`.

### 2.5 Tools not in src

No. `tools/` is outside the measured root (`src/dormouse_train`), so deleting or moving
tool code does not move this metric. `tools/turing.py` is under `src/dormouse_train/tools/`
and is counted, but it is a CLI-unreachable library module (see 2.6).

### 2.6 Unreachable-from-CLI modules (policy bucket, not required)

Import-graph BFS from `cli.py` in the MINIMAL audit classifies these as DELETE-CANDIDATE
(importers are tests/tools only or none). v3 still has them:

| module | code LOC |
|---|---:|
| `conveyor/` (4 files) | 866 |
| `model/coded_facts.py` | 502 |
| `train/selfmod.py` | 463 |
| `eval/abstention.py` | 402 |
| `posttrain/es.py` + `reward.py` | 219 |
| `eval/verifier.py` | 157 |
| `model/pyramid.py` | 153 |
| `data/minhash.py` | 87 |
| `data/grounding.py` | 82 |
| `model/memory.py` | 70 |
| `tools/turing.py` | 119 |
| `tools/pass_sweep.py` | 59 |
| `train/rate.py` | 28 |
| **total** | **3,207** |

These are not in the LOW/MEDIUM arithmetic: tools and tests import several of them, so
deleting them is a product decision (or a tools migration), not a proven-dead cleanup.
They are optional headroom only.

### 2.7 Comments and blank lines

Not counted by the counter, so no candidate. There are also no commented-out code blocks
(0 in every tree per `IDEAL-DEADCODE-AUDIT.md` §5).

## 3. Deletion plan, in removal order

### Phase 1, LOW (43 lines, no behaviour change)

| # | candidate | file:line | LOC |
|---|---|---|---:|
| 1.1 | `PatchScratch` + `audio_frames` | `model/patch.py:158-197` | 35 |
| 1.2 | one `_pow2` copy | `model/fp4_bwd.py:38-39` or `model/lowbit_mm.py:107-108` | 2 |
| 1.3 | one `_triton_ok` copy | `model/actstore.py:71-76` or `model/packed.py:198-203` | 6 |

### Phase 2, MEDIUM fallback (141 lines)

| # | candidate | file:line | LOC |
|---|---|---|---:|
| 2.1 | AdamW8Bit batched arm | `optim/eightbit.py:118-191,429-517` | 141 |

Also edit `optim/eightbit.py:636-638` (fallback to `_step_per_parameter`) and
`:711-718` (drop the `"batched"` mode). Keep `_step_per_parameter` (CPU reference) and
`_step_fused` + `optim/eightbit_triton.py` (production fast path).

### Phase 3, MEDIUM validator-only fields (~30 lines)

| # | candidate | file:line | LOC |
|---|---|---|---:|
| 3.1 | StepJEPA leftovers | `config.py:172-175`; `config_validate.py:1027-1064`; `train/checkpoint.py:709-725` | ~20 |
| 3.2 | `TrainConfig.research` | `config.py:267`; `config_validate.py:614-619` | ~3 |
| 3.3 | `AntiHalluc.eval_set/sft_grounding` | `config.py:291-292`; `config_validate.py:940-946` | ~7 |

No shipped config sets any of the three (`research` appears only in a comment at
`configs/cont_v1.toml:26`); the single archive config naming `sft_grounding` is the only
config consumer.

### Phase 4, MEDIUM flag-only scaffolds (1,423 to 1,514 lines)

Order is least-coupled first; each bundle is module + shared refs + its config fields.

| # | bundle | module | shared refs | estimate |
|---|---|---|---:|---:|
| 4.1 | vision | `model/vision.py:1-32` | 73 (model, loops, model_loss, config, validate) | 105 |
| 4.2 | tape | `model/tape.py:1-151` | 43 (model, loops, preflight, config, validate) | 194 |
| 4.3 | scratchpad | `model/scratchpad.py:1-40` | 22 (model, loops, decode, config, validate) | 62 |
| 4.4 | mod | `model/mod.py:1-118` | 31 (model, loops, graph, decode, config, validate) | 149 |
| 4.5 | mor | `model/mor.py:1-174` | 31 (model, graph, decode, config, validate) | 205 |
| 4.6 | selfcost | `model/selfcost.py:1-304` | 54 (model, loops, model_loss, trainer, wiring, preflight, config, validate) | 358 |
| 4.7 | slots | `model/slots.py:1-392` | 54 (model, model_loss, trainer, wiring, resume, preflight, config, validate) | 446 |
| | **subtotal** | **1,211** | **308 (union 303)** | **1,519 (union 1,514), low 1,423 at 70%** |

Consequence for archive configs (refusal by name is the intended behaviour): mod 1, mor 1,
tape 1, vision 1, slot_bits 5, self_cost 13 configs would fail with a LoudError naming the
key. No shipped config sets any of them.

### Phase 5, MEDIUM-U export-only APIs (policy, 20 to 46 lines)

| # | candidate | file:line | LOC |
|---|---|---|---:|
| 5.1 | `local_model` + `__all__` entry | `model/local.py:94-101` | 8 |
| 5.2 | `native_binarize` + `__all__` entry | `model/lowbit.py:74-82` | 9 |
| 5.3 | `set_step_code_cache` + `__all__` entry | `model/quant.py:198-200` | 3 |
| 5.4 | optional: `glu_packed` + `__all__` entry (tests keep passing via `glu_gate_up`) | `model/fused.py:371-397` | 26 |

These are public import surface with zero in-repo callers. Removing them is an API decision.

### Optional Phase 6 (not needed for the target)

`memory_ffn` bundle: `model/memory_ffn.py` 203 + `model/hybrid_ffn.py` 90 +
`model/memory_rows.py` 124 + shared refs (~30) = ~447. No shipped config sets
`memory_ffn_rows`.

## 4. Arithmetic

Required: 1,379 (parity) + 100 (margin) = **1,479**.

| class | item | low | high |
|---|---|---:|---:|
| LOW | Phase 1 (exact) | 43 | 43 |
| MEDIUM | Phase 2 AdamW batched (exact spans) | 141 | 141 |
| MEDIUM | Phase 3 config-only fields (mentions) | 25 | 45 |
| MEDIUM | Phase 4 seven scaffolds (module exact + 70-100% of shared) | 1,423 | 1,514 |
| **LOW + MEDIUM** | | **1,632** | **1,743** |
| MEDIUM-U | Phase 5 export-only APIs | 20 | 46 |
| **with policy items** | | **1,652** | **1,789** |

Honest reading:

- **LOW + MEDIUM alone suffice**: the conservative sum is 1,632, or 1,652 with the
  export-only APIs, against 1,479 required. Even at 50% realization of the Phase 4 shared
  lines the total is 1,572 (1,211 module lines alone are 82% of the requirement).
- **HIGH deletions are not needed** for this target. Keystore (557 module + 78 shared, 2
  shipped configs), the multi-pass loop extras (~198 module, archive configs only), delta
  experts (32 in production), the format head (3 shipped configs), fp4 backward and the
  triton AdamW path are mechanisms the user may want kept. Deleting them is a policy
  call, not a requirement of the LOC target.
- If the user rejects the AdamW batched arm, the conservative total is 1,491: it still
  clears 1,479 but by only 12, so the 100 margin is gone. Adding the optional memory_ffn
  bundle (~380) restores it. That is the only combination where the plan is tight.

## 5. What each deletion must prove afterwards

Per bundle, in the same change:

1. **Tests still pass.** `make check` (ruff check, ruff format --check, mypy src,
   `pytest --cov`, `fail_under=93`) green with exact counts, 0 skipped. Tests of a deleted
   mechanism are deleted with it and named in the change; no other test may be weakened,
   skipped or deleted. Named suites per bundle: Phase 1 `test_patch, test_fp4_pair_pack,
   test_actstore`; Phase 2 `test_eightbit, test_eightbit_arms, test_eightbit_resume_cast`;
   Phase 3 `test_config, test_config_m8, test_checkpoint`; Phase 4 `test_model, test_loops,
   test_tape, test_slots, test_selfcost, test_trainer, test_memory_ffn`; Phase 5
   `test_serve_openai, test_wave1b_m9, test_glu_epilogue`.
2. **No config broken.** All 19 shipped configs load and `dorm plan` output is unchanged on
   `production.toml` and `train138m.toml`. Archive configs that name a deleted field must
   fail with a LoudError naming the key (documented per bundle in §3), never silently
   ignore it.
3. **SWAP rows unchanged except LOC.** Rerun `train/tools/compare_engines.py` with old root
   `/tmp/compare-old-f9c22f5` and new root wt-v3: every REGISTRY row (`step`, `graph`,
   `trainer`, `eightbit`, `gradclip`, `kda`, `quant/lowbit`, `checkpoint`, `journal(core)`,
   `config`) and the dtype/bench/ckpt rows keep their status and result; only `code_loc`
   and `raw_lines` move.
4. **Numerics.** Seeded 20-step logits diff 0 on `production.toml` and `train138m.toml`
   (CPU), and a CPU `warm_start` load of the cont_v2 checkpoint: state-dict keys unchanged
   for the production lineage, because every deleted constructor was only built when its
   flag was on.
5. **Ratchet.** `tools/file-size.sh` baseline is updated only as its own reviewed diff; no
   silent `--update`.

## 6. What must not be deleted

From `MINIMAL-ENGINE.md:326-338`, still binding: the one-host-read NaN guard in
`train/step.py`, `train/gradclip.py` `nan_to_num_` plus per-param ceilings,
`model/clamp.py` `alpha_clamped` journaling, `train/wiring.py` MissingReport counters (the
pattern stays even when a scaffold's row goes), `train/resume.py` overwrite refusal,
`train/code_identity.py`, and config-load refusals (including the CUDA-graph + fp4dx
segfault refusal). The EMA-off speed lever is not a deletion candidate.

## 7. Open policy decisions for the user

1. Phase 5 export-only APIs: keep the public surface or remove it?
2. Phase 2 batched AdamW arm: keep the CUDA-without-triton fallback?
3. The seven scaffolds: delete now, or keep as experiments (they cost 1,211 module lines
   plus shared branches forever)?
4. Optional bigger cuts if a lower target is wanted: `conveyor/` 866, the tools-only modules
   3,207, keystore 557, loop extras ~198.

## 8. Sources

- `MINIMAL-ENGINE.md` (module classification, duplicates, config surface, must-not-delete)
- `IDEAL-DEADCODE-AUDIT.md`, `IDEAL-DEADCODE-VERIFY.md` (dead symbols, export-only APIs)
- `V3-M4-OPTIMIZER.md` (scaffold structural estimates, production flag table)
- `ENGINE-V3-BLUEPRINT.md` (budgets, counter method)
- `train/tools/compare_engines.py:394-404` (counter), `tools/file-size.sh` (ratchet)
- wt-v3 git log at HEAD `8700ea8` (per-file reasons)


## 9. Re-verification (subagent, 2026-12-13)

1. Scope: FAIL strict. The deletion set is present as listed, but the same tree also carries non-deletion work: `train/dist.py`, `train/graph.py`, `model/lowbit_mm.py` (`force=` caching, `_live_code`), `tools/selfmod.py` (checkpoint-config shim), `tests/test_dist_t1.py` (int64 presence).
2. Untouched set: PASS. Diff empty for mod/mor/tape/scratchpad/vision/slots/selfcost, keystore.py, loops.py, delta.py, format_head.py, eightbit_triton.py, actstore.py, fused.py, train/checkpoint.py; fp4_bwd.py carries only the allowed `_pow2` move (2+/4-).
3. Deadness: PASS. 0 refs in src+tools+tests for audio_frames, PatchScratch, local_model, native_binarize, set_step_code_cache, _step_batched, _update_chunk, _chunked, _by_dtype, _padded_sizes, _quantise_into, _lay_out, CHUNK_ELEMENTS; `_pow2` one def (lowbit_mm.py:107) plus import (fp4_bwd.py:21); `_triton_ok` one def (actstore.py:71) plus import (packed.py:20).
4. Config fields: PASS. step_jepa_weight/var_weight/cov_weight/contrast_weight, research and eval_set have 0 refs in src+tools+tests+configs; sft_grounding survives only in configs/archive/selfmod_anchor.toml:143 and is refused by name (verified LoudError, config_load.py:201).
5. AdamW batched arm: PASS, a true second implementation (same dequantise, moments, bias correction, rounding and encode; `_foreach` batching only). No shipped config names an arm; 10 shipped configs set optimizer="adamw8bit". eightbit.py:536-543 selects loop on CPU, triton on CUDA+triton (production), loop on CUDA without triton (was batched).
6. Tests: PASS. Removals only for deleted fields/arm (test_config, test_config_m8, test_eightbit_arms, test_eightbit_resume_cast); the test_anneal case was retargeted to int4_native while keeping "needs weight_qat=ternary_native"; the dense refusal is kept; no skip was added; the targeted run passed 5 tests.
7. Issue: shipped keystore_k0/k1 set weight_qat="none" without research; they were already refused at HEAD (research defaults false) and are still refused (shadow_dtype gate first). Not a regression, but removing research closes the only escape.
8. Issue minor: stale "batched" wording remains at eightbit.py:99, dist.py:16 and tools/optim_arms.py:146.

## 9. Re-verification (independent, 2026-12-13)
- cont_v2 CPU warm_start: PASS - 395 keys, state digest 7b4ab8c2... identical to the HEAD build (git archive), resume `_changed_config` [].
- Seeded 20-step losses/logits: PASS - production.toml and train138m.toml bitwise identical (loss digests, logits digests, final weights), subprocess PYTHONPATH isolation.
- AdamW8Bit: PASS - loop arm pre==post bitwise (4 params x 3 rounds); HEAD loop==batched bitwise; mixed-step fallback (batched -> loop) identical.
- Shipped configs: PASS - 11/19 load with every surviving value identical (only the 7 removed fields drop); 8/19 refuse with identical messages.
- src LOC via harness `src_loc_total`: PASS - 22,309 code LOC in 112 files, exactly the claim (HEAD 22,492).
- Verdict: PASS. Read-only check; no code changed, nothing committed.
- Evidence: /tmp/opencode/reverify-head.json, /tmp/opencode/reverify-wt.json, /tmp/opencode/v3_compare.py
