# V3 LOC budget: 6,800 code lines

Date: 2026-12-13. Read-only planning for `/home/sehaxe/dormouse2/wt-v3`.
No code edits, no commit. CPU only.

Inputs: `ENGINE-V3-BLUEPRINT.md` (budgets, module map), `wt-v3/research/REPO-STRUCTURE.md`
(the earlier 10k audit, budgets and cut classes), the 19 shipped configs in
`wt-v3/configs/*.toml` (`configs/README.md` defines the shipped surface), and the
source under `wt-v3/src/dormouse_train` plus `wt-v3/v3/kernel`.

## 0. Verdict

- The package allocation requested here sums to exactly **6,800**:
  model 2,400 + train 1,100 + data 650 + kernel 1,300 + serve 450 + core 900.
- The config layer is folded into `core` at **900** (arithmetic in §2), so the total
  does not grow. `dormouse_core` itself is a separate repo and is outside this envelope.
- The plan is reachable only with the give-up list in §6: 21 whole model modules,
  conveyor, posttrain, the Muon/Flip/Adana optimizer arms, self-mod, steering and the
  abstention/verifier eval go to sandbox. Every one of them is either importer-free or
  absent from all shipped configs, except keystore, nvfp4 compute, multi-pass loops and
  spectral, which are shipped and are kept at a trimmed size.
- The nominal total is 6,800, but the reserve is thin: 190 lines in model, 4 in data,
  0 in train, config, kernel and serve. If the five largest shipped mechanisms may not
  be trimmed below today's size, the total rises by about **1,800** and the honest
  shortfall is about **1,800** (§7).

Note on the allocation: the on-disk blueprint §1.1 splits the same 6,800 as
core 1,000 / data 650 / model 2,200 / kernel 1,200 / train 1,300 / serve 450.
This document uses the split given in the task (model 2,400, train 1,100, kernel 1,300,
core 900) because the task calls it binding. The difference is allocation only, net 0.

## 1. Counting method and baseline

Counter: `measure()` in `train/tools/compare_engines.py:400-410`, the same function the
repo uses everywhere here: a code line is a non-blank line whose stripped form does not
start with `#`. Docstrings and inline comments after code count, as they do in every
number below.

Baseline measured today (2026-12-13):

| tree | code lines | files |
|---|---:|---:|
| `wt-v3/src/dormouse_train` (all packages + top-level config layer) | **22,243** | 112 |
| `wt-v3/v3/kernel` (untracked, `git status` shows `?? v3/kernel/`) | **54** | 3 |
| total including kernel | 22,297 | 115 |

The 22,243 matches the number in the task exactly. Package split of the src total:

| package | code lines |
|---|---:|
| model | 10,265 |
| train | 5,517 |
| data | 1,069 |
| optim | 1,243 |
| eval | 711 |
| conveyor | 866 |
| tools | 290 |
| posttrain | 220 |
| top-level config layer (`config` 299, `config_validate` 1,041, `preflight` 332, `cli` 227, `config_load` 162, `__init__` 1) | 2,062 |
| **sum** | **22,243** |

How `v3/kernel` is counted: it sits outside `src/dormouse_train`, so
`src_loc_total()` does not see it. I ran the same `measure()` over its three files and
count its 54 lines in the kernel package. The 6,800 envelope therefore contains it:
src-only remainder = 6,800 - 1,300 = 5,500 if the kernel stays outside src, or 6,800
in total once the final layout puts kernel under `src/`.

## 2. Config layer budget proposal

The blueprint assigns config/CLI/preflight to `core`, but the task treats the config
layer as unbilled. I propose to bill it inside `core`'s 900, because core is already
one of the six packages and the 6,800 total must not grow:

| file | today | proposed | technique |
|---|---:|---:|---|
| `config.py` | 299 | 180 | keep only fields a shipped config names or whose default is on |
| `config_load.py` | 162 | 100 | table-driven field readers, delete legacy `LOADER_DEFAULTS` shape |
| `config_validate.py` | 1,041 | 349 | one refusal table for shipped fields; delete refusal blocks of dead mechanisms |
| `cli.py` | 227 | 120 | READY commands only (`doctor`, `status`, `plan`, `train`, `eval`); refusal stubs stay short |
| `preflight.py` | 332 | 150 | keep journal claim + corpus/reference check; drop declared-config discovery |
| `__init__.py` | 1 | 1 | unchanged |
| **config layer** | **2,062** | **900** | |
| core runtime (Counters, Journal, errors) | outside this repo (`dormouse_core`) | 0 here | separate repo, `api.txt` frozen |

Arithmetic: 180 + 100 + 349 + 120 + 150 + 1 = **900**. Total unchanged:
2,400 + 1,100 + 650 + 1,300 + 450 + 900 = **6,800**.

Field evidence for the cut: `ModelConfig` has 129 fields, `TrainConfig` 38,
`DataConfig` 8, `AntiHallucConfig` 6, `Config` 4 (185 total). Shipped configs name
80 distinct fields. `AntiHallucConfig` is absent from all 19 shipped configs, so its
6 fields and the whole `[antihalluc]` refusal surface can go.

## 3. Package allocation

"Today" is the measured 22,297 mapped onto the blueprint packages. The mapping moves
lines between packages (serve out of model, quant ops out of model, optim into kernel
and train), so the package rows are not the raw directory rows of §1.

| package | today (mapped) | target | net cut |
|---|---:|---:|---:|
| model | 7,533 | 2,400 | 5,133 |
| train | 5,721 | 1,100 | 4,621 |
| core (config layer) | 2,062 | 900 | 1,162 |
| data | 1,069 | 650 | 419 |
| kernel | 2,810 | 1,300 | 1,510 |
| serve | 644 | 450 | 194 |
| non-shipped remainder (optim 597, eval 597, conveyor 866, tools 178, posttrain 220) | 2,458 | 0 | 2,458 |
| **total** | **22,297** | **6,800** | **15,497** |

Against the task's 22,243 (kernel excluded): cut 15,443 from src, and the kernel tree
carries 54 lines. 22,243 - 15,443 = 6,800.

Risk classes used below:

- **L**: no shipped config names it and no src importer, or a pure dev tool.
- **M**: shipped config names it, but it is an isolated file or a flag-off default.
- **H**: on the production default path, or arithmetic/dispatch is touched; needs a
  20-step logits diff of 0 on `production.toml`.

## 4. Per-target plans

### 4.1 model package: 10,265 -> 2,400

Moves out of model: serve 532 (`decode.py` 445, `generate.py` 87), kernel ops 2,200
(`quant` 355, `lowbit_mm` 526, `fused` 351, `fp4_bwd` 342, `bits` 145, `lowbit` 114,
`hbit` 105, KDA chunk 262 of `kda.py` 322). Sandbox 3,351. Trim inside keepers 1,782.
Check: 2,400 target + 532 serve + 2,200 kernel + 3,351 sandbox + 1,782 trim = 10,265.

| file | today | target | class | disposition |
|---|---:|---:|---|---|
| `model.py` | 739 | 400 | H | keep stack; delete branches for vision, slots, mor, mtp, selfcost, token merge, pass signals, mod |
| `keystore.py` | 557 | 300 | H | keep exact-search 4-bit store; drop diag reserve, soft read, observe, budget |
| `loops.py` | 606 | 300 | H | keep one residual/pure loop with spectral and loss passes; drop adaptive, cascade, dual, streams, pass attention, tape, scratchpad, vision, distill |
| `kda.py` | 322 | 40 | H | protocol/projection glue; chunk+recurrent math to kernel (split is an estimate) |
| `model_loss.py` | 340 | 200 | H | CE + pass loss; drop sleep loss and MTP loss |
| `actstore.py` | 188 | 90 | M | keep fp4/bf16 store+load; drop error statistics |
| `packed.py` | 266 | 130 | M | keep ternary and int4 pack/gemv; drop reference helpers |
| `block.py` | 236 | 140 | M | one block composition |
| `gqa.py` | 241 | 120 | M | dense GQA only; drop parallax |
| `moe.py` | 168 | 70 | M | keep E=1 shared fastpath + capacity dispatch |
| `tsct.py` | 149 | 80 | M | keep rank-256 product path |
| `passes.py` | 184 | 60 | M | keep pass bookkeeping used by multi-pass |
| `loss.py` | 118 | 60 | M | CE chunk |
| `projections.py` | 99 | 50 | M | latent q/k/v/o |
| `delta.py` | 62 | 40 | M | delta experts (production 32) |
| `embed.py` | 54 | 40 | M | factored embed (rank 128) |
| `format_head.py` | 46 | 40 | M | format head (3 SFT configs) |
| `clamp.py` | 30 | 20 | M | clamp signal |
| `scalars.py` | 18 | 15 | L | device scalar helpers |
| `__init__.py` | 21 | 15 | L | trim exports |
| reserve | - | 190 | | contingency |
| `coded_facts.py` | 502 | 0 | L | sandbox; no importer in src |
| `slots.py` | 392 | 0 | L | sandbox; `slot_*` fields absent from shipped configs |
| `selfcost.py` | 304 | 0 | L | sandbox; `self_cost` default -1 |
| `memory_ffn.py` | 203 | 0 | L | sandbox; `memory_ffn_rows` default 0 |
| `mor.py` | 174 | 0 | L | sandbox; `mor` default false |
| `patch.py` | 164 | 0 | L | sandbox; `patch_size` default 1 |
| `mtp.py` | 154 | 0 | L | sandbox; `mtp_tokens` default 0 |
| `pyramid.py` | 153 | 0 | L | sandbox; no importer |
| `tape.py` | 151 | 0 | L | sandbox; `tape_cells` default 0 |
| `passsignals.py` | 138 | 0 | L | sandbox; `loop_pass_signal` default off |
| `ivf.py` | 137 | 0 | L | sandbox; `keystore_search` default exact |
| `memory_rows.py` | 124 | 0 | L | sandbox; only memory_ffn imports it |
| `mod.py` | 118 | 0 | L | sandbox; `mod` default false |
| `token_merge.py` | 110 | 0 | L | sandbox; `token_merge_ratio` default 0 |
| `parallax.py` | 101 | 0 | L | sandbox; `attn_parallax` default 0 |
| `hybrid_ffn.py` | 90 | 0 | L | sandbox; `memory_ffn_hybrid` default false |
| `scan.py` | 85 | 0 | L | sandbox; `loop_scan` false in every shipped config |
| `local.py` | 76 | 0 | L | sandbox; only `patch_size > 1` builds it |
| `memory.py` | 70 | 0 | L | sandbox; no importer |
| `scratchpad.py` | 40 | 0 | L | sandbox; `scratch_cells` default 0 |
| `kda_fla.py` | 33 | 0 | M | sandbox; no shipped config reaches the FLA fallback |
| `vision.py` | 32 | 0 | L | sandbox; `vision` default false |
| `decode.py` | 445 | 0 | H | move to serve |
| `generate.py` | 87 | 0 | M | move to serve |
| `quant.py` | 355 | 0 | H | move to kernel |
| `lowbit_mm.py` | 526 | 0 | H | move to kernel |
| `fused.py` | 351 | 0 | H | move to kernel |
| `fp4_bwd.py` | 342 | 0 | H | move to kernel |
| `bits.py` | 145 | 0 | M | move to kernel |
| `lowbit.py` | 114 | 0 | M | move to kernel |
| `hbit.py` | 105 | 0 | M | move to kernel |
| **sum** | **10,265** | **2,400** | | |

Concrete reductions with line ranges:

- `model.py:150-205`: constructor branches for pass attention, pass signals, streams,
  halt head, patch/local encoder-decoder, pass mix, pass film. All default off in every
  shipped config. Delete with the modules; keep the delta-experts branch.
- `model.py:364-441` (`_arm_counters`): arm only counters for mechanisms that remain
  (KDA/GQA/TSCT/delta/keystore/loop). Dead counters are how a dead mechanism hides.
- `model.py:494-679` (`_hidden`): per-pass tape/scan/mor/slots branches collapse to one
  pass loop plus the residual form.
- `model.py:755-794` (`_full_loop`), `826-849` (`_run_mor`): keep the pass loop, delete
  MoR.
- `loops.py:409-484` (`run_dual`), `541-567` (`PassAttention`), `570-612`
  (`StreamExchange`), `615-636` (`distill`), `639-664` (`project_vision`),
  `667-712` (`apply_tape`), `715-747` (`apply_scratchpad`), `487-538`
  (entropy/pass-map/Lipschitz helpers): sandbox with their modules.
- `loops.py:186-406` (`run_loop`): keep one pass body; delete cascade, depth sampling,
  halt, stagger, self-distill branches. Multi-pass remains (chat_v3 8, masterpiece 12).
- `keystore.py:306-331` (`_reserve_diag`), `504-535` (`read_soft`), `537-558`
  (`observe`), `641-660` (`budget`): diagnostics and an unused soft path. Keep
  `read`/`read_all`/`write`/`write_pair` and the gate stats.
- `actstore.py:194-231` (`error_stats`, `fp8_error`, `fp4_error`): measurement helpers,
  no production caller.
- `model_loss.py:323-396` (`_sleep_loss`): `sleep_chunks` is 0 in all shipped configs.
- `packed.py:319-324`: reference helpers move to tests.

Must stay, with shipped evidence:

| mechanism | evidence |
|---|---|
| KDA + GQA pattern | `configs/production.toml` `attn_pattern = ["kda","kda","gqa"]`, `c_lat = 64`, `kda_chunk = 64` |
| multi-pass loop, spectral | `configs/masterpiece.toml:31` `loop_passes = 12`, `:13` `loop_spectral = 0.9`; `configs/chat_v3.toml` 8 passes |
| key store | `configs/keystore_k1.toml:17` `keystore_bits = 4` |
| nvfp4 compute | `configs/sft_agent.toml:17` `lowbit_mode = "nvfp4"`; `configs/production.toml` `activation_store = "fp4"` |
| ternary / int4 weights | `configs/production.toml` `weight_qat = "ternary_native"`; `configs/train_fp4_rank256.toml` `int4_native`, `factor_bits = 4` |
| TSCT FFN | `configs/production.toml` `ffn_tsct_rank = 256` |
| delta experts | `configs/masterpiece.toml:14` `delta_experts = 32` |
| format head | `configs/sft_format.toml:20` `format_rank = 64` |
| MoE capacity | `configs/cont_v1.toml:47` `moe_experts = 1`, `moe_dispatch = "capacity"` |

### 4.2 train package: 5,517 -> 1,100

Today mapped adds `eval/bpb.py` 114 and `optim/rowlr.py` 90, both shipped, for 5,721.
Sandbox 813 (`selfmod` 463, `steering` 154, `paramtail_triton` 196). Trim 3,808.
Check: 1,100 + 813 + 3,808 = 5,721.

| file | today | target | class | disposition |
|---|---:|---:|---|---|
| `trainer.py` | 919 | 170 | H | one compiled step; drop split/eager duplication, probes, selfmod hooks |
| `checkpoint.py` | 677 | 140 | H | one journal layout; drop shard planner arms and backup/truncate helpers not used |
| `graph.py` | 637 | 150 | H | keep capture + replay report; drop split capture, eager tail, split report |
| `dist.py` | 331 | 30 | M | keep topology + GradSync; move bandwidth probes to tools |
| `step.py` | 221 | 60 | H | one train_step |
| `resume.py` | 221 | 50 | H | one restore path |
| `code_identity.py` | 209 | 40 | M | one tree digest |
| `gradclip.py` | 197 | 40 | M | per-param clip stays (param_clip shipped) |
| `spectral.py` | 172 | 30 | M | bound stays (loop_spectral 0.9) |
| `paramtail.py` | 167 | 40 | M | CPU path stays |
| `wiring.py` | 166 | 40 | M | counter wiring for remaining mechanisms |
| `gpulock.py` | 163 | 30 | M | one lock claim |
| `schedule.py` | 145 | 50 | M | wsd + cosine (both shipped) |
| `gate.py` | 144 | 30 | M | base gate (gate_every 25 shipped) |
| `ema.py` | 138 | 34 | M | weight average (0.995 shipped) |
| `health.py` | 63 | 20 | L | one health check |
| `freeze.py` | 57 | 30 | M | all/format/frozen/last_block (shipped) |
| `stopflag.py` | 48 | 20 | M | SIGTERM stop |
| `rate.py` | 28 | 15 | L | rate formatting |
| `__init__.py` | 1 | 1 | L | unchanged |
| from `optim/rowlr.py` | 90 | 30 | M | row-LR for `cont_v1` |
| from `eval/bpb.py` | 114 | 50 | M | BPB is the only engine eval |
| `selfmod.py` | 463 | 0 | L | sandbox; no shipped config field |
| `steering.py` | 154 | 0 | L | sandbox; `[antihalluc]` absent from all shipped configs |
| `paramtail_triton.py` | 196 | 0 | L | sandbox; optional Triton tail |
| **sum** | **5,721** | **1,100** | | |

Concrete reductions:

- `graph.py:436-487` (`_capture_split`), `489-517` (`_after_forward`), `613-678`
  (`_report_split`): the split step is the second graph arm. Keep `_capture` 362-434
  and `_report_replay` 552-611.
- `checkpoint.py:215-397` (`plan_shards`): one shard plan for the journal layout;
  `530-539` (`_backup`), `542-569` (`truncate_journal`), `766-832`
  (`realign_optimizer`): collapse once there is one optimizer and one journal.
- `trainer.py:326-1121` (`_run_loop`): delete the eager-vs-graph duplication
  (`662-745`), the distributed probe branch (`302-310`), and keep the gate
  (`431-448`) and spectral (`456-490`) boundaries.
- `dist.py:214-229`, `232-256`, `268-300`: bandwidth/ping-pong/topology probes move
  to a tool; keep `108-135` and `307-393`.
- `step.py:100-276`: one path, no accumulator duplication.
- `resume.py:195-289`: one restore.

Must stay: `cuda_graph = true` (`configs/production.toml`), `optimizer = "adamw8bit"`
(`configs/cont_v1.toml:100`), `row_lr = 1e-3` (`configs/cont_v1.toml:79`),
`weight_average = 0.995` (`configs/production.toml:75`), `gate_every = 25`
(`configs/sft_agent_v2.toml:82`), `trainable = "last_block"` and friends,
`ckpt_every`/`init_from` (7 shipped configs), `grad_clip = 1.0` (all 19).

### 4.3 config layer: 2,062 -> 900

Trim 1,162, no moves. Per-file targets are in §2.

- `config_validate.py:22-32` (mechanism->predicate table), `70-73` (MTP),
  `159-183` (tape), `185-209` (scratchpad), `211-245` (scan), `254-290` (IVF search),
  `288-305` (keystore conflicts), `307-357` (self-cost), `359-373` (patch),
  `459-474` (MoE), `493-527` (distill, Lipschitz, pass signal): refusal blocks for
  mechanisms that move to sandbox. One refusal table keyed by the shipped field set
  replaces them.
- `config.py:41-173` (`ModelConfig`, 129 fields): keep the 80 fields named by shipped
  configs plus defaults that are on (`rope`, `ffn_act`), refuse the rest by name.
  `281-291` (`AntiHallucConfig`): delete the class.
  `237-279` (`TrainConfig`): keep the fields in §4.2 evidence; drop flip/muon/adana/
  omega/gate_lr/warmup_start.
- `config_load.py:1-52` (legacy defaults), `107-118` (`_shadow_dtype` arm): delete;
  `132-154` (`_build`) becomes a table walk.
- `cli.py:40-48` (lazy `__getattr__`), `203-258` (`_dispatch`): keep the five READY
  commands and the refusal text for `run`, `tokenize`, `serve`, `export`, `audit`.
- `preflight.py:112-125` (`_reference`), `128-134` (`_declared_config`),
  `148-162` (`_claim_holder`), `184-378` (`preflight`): one claim and one corpus check.

Must stay: every key a shipped config names (80 fields). If `AntiHallucConfig` is
deleted, an old `[antihalluc]` section must be refused by name, not silently ignored.

### 4.4 data package: 1,069 -> 650

Trim 419. No moves.

| file | today | target | class | disposition |
|---|---:|---:|---|---|
| `sft.py` | 290 | 170 | M | one masked batch path; drop eval helpers |
| `manifest.py` | 258 | 150 | M | table-driven checks |
| `bin.py` | 131 | 90 | M | memmap window |
| `eos.py` | 110 | 60 | M | one EOS policy |
| `minhash.py` | 87 | 50 | L | offline builder, keep minimal |
| `grounding.py` | 82 | 50 | L | offline builder |
| `replay.py` | 75 | 50 | M | replay slice (SFT configs) |
| `tokenizer.py` | 35 | 25 | M | ids only |
| `__init__.py` | 1 | 1 | L | unchanged |
| reserve | - | 4 | | |
| **sum** | **1,069** | **650** | | |

Concrete: `sft.py:216-244` and `295-325` (eval byte/token helpers) move to the eval
harness; `manifest.py:66-93` (`_source_shares`) and `104-137`
(`_check_bytes_per_token`) become one table of checks. SFT stays:
`kind = "sft"` in 9 shipped configs (`configs/sft_agent.toml:34` and others).

### 4.5 optim + eval: 1,954 -> 0 in place (220 to kernel/train, 1,194 sandbox, 540 trimmed)

| file | today | target | class | destination |
|---|---:|---:|---|---|
| `optim/eightbit.py` | 448 | 100 | H | kernel: bucket step |
| `optim/eightbit_triton.py` | 108 | 40 | M | kernel: fused launch |
| `optim/rowlr.py` | 90 | 30 | M | train: row-LR (`cont_v1`) |
| `optim/muon.py` | 222 | 0 | L | sandbox; no shipped config sets `optimizer = "muon"` |
| `optim/flip.py` | 180 | 0 | L | sandbox; no shipped config sets a flip key |
| `optim/adana.py` | 177 | 0 | L | sandbox; no shipped config sets `optimizer = "adana"` |
| `optim/__init__.py` | 18 | 0 | L | dispatch dies with the arms |
| `eval/abstention.py` | 402 | 0 | L | sandbox; `[antihalluc]` absent everywhere |
| `eval/verifier.py` | 157 | 0 | L | sandbox; same |
| `eval/bpb.py` | 114 | 50 | M | train: BPB |
| `eval/sft.py` | 37 | 0 | L | sandbox; eval harness outside engine |
| `eval/__init__.py` | 1 | 0 | L | dies with the package |
| **sum** | **1,954** | **220** | | |

Check: 220 kept (100 + 40 + 30 + 50) + 1,194 sandbox + 540 trim = 1,954.
Concrete: `optim/eightbit.py:489-498` (`_bnb`, the bitsandbytes arm) deletes;
`299-341` (`_step_per_parameter`) deletes once the fused path is the only step;
`501-546` (`build_8bit`) shrinks to the one optimizer. `eval/bpb.py:106-138`
(`heldout_pass_curve`) moves to the research harness; `heldout_loss` stays.
Must stay: `optimizer = "adamw8bit"` (10 shipped configs), `optimizer = "adamw"`
(`configs/keystore_k0.toml`), `row_lr = 1e-3` (`configs/cont_v1.toml:79`),
`eval_every`/`eval_batches` (all 19).

### 4.6 conveyor + serve: 1,510 -> 450

| file | today | target | class | disposition |
|---|---:|---:|---|---|
| `conveyor/core.py` | 416 | 0 | L | sandbox; stdlib-only pipeline runner, no engine importer |
| `conveyor/manifest.py` | 327 | 0 | L | sandbox |
| `conveyor/__main__.py` | 93 | 0 | L | sandbox |
| `conveyor/__init__.py` | 30 | 0 | L | sandbox |
| `model/decode.py` | 445 | 300 | H | serve: one decode session |
| `model/generate.py` | 87 | 70 | M | serve: one generate |
| `tools/serve_openai.py` | 112 | 80 | M | serve: one HTTP entry |
| **sum** | **1,510** | **450** | | |

Check: 450 + 866 sandbox + 194 trim = 1,510.
Concrete: `decode.py:79-172` (`PrefixCache`) keeps the block table but drops the
snapshot/restore arms; `417-473` (`_snapshot`/`_restore`) and `475-521`
(`prefill_cached`) trim to the single cached path. `524-541` (`capture`) stays (the
blueprint's captured decode step). Conveyor moves to the top-level `tools/` tree or
sandbox: it imports no engine module, and no Makefile/deploy target references it
(grep over the tree finds only src, tests and research mentions).
Must stay: the decode tools load `configs/chat_v3.toml` (`configs/README.md`), and
`serve_openai` is the OpenAI-compatible entry.

### 4.7 kernel package: 2,810 -> 1,300

| file | today | target | class | disposition |
|---|---:|---:|---|---|
| `v3/kernel` (`rmsnorm`, `ternary`, `__init__`) | 54 | 120 | M | grows: real op implementations |
| `model/quant.py` | 355 | 180 | H | ternary/int4 STE only |
| `model/lowbit_mm.py` | 526 | 220 | H | fp4/i8/fp8 quant + matmul |
| `model/fused.py` | 351 | 160 | H | one impl per fused op |
| `model/fp4_bwd.py` | 342 | 150 | H | fp4 backward |
| `model/bits.py` | 145 | 70 | M | bit packing |
| `model/lowbit.py` | 114 | 60 | M | low-bit dispatch |
| `model/hbit.py` | 105 | 50 | M | int4 codes |
| `model/kda.py` (chunk part) | 262 | 150 | H | KDA chunk kernel |
| `optim/eightbit.py` | 448 | 100 | H | bucket step |
| `optim/eightbit_triton.py` | 108 | 40 | M | fused launch |
| **sum** | **2,810** | **1,300** | | |

Trim 1,510 (including the 66-line growth of `v3/kernel`). Concrete:
`lowbit_mm.py:124-152` CPU quantise stays as the reference; `200-230` duplicate
fp8/i8 kernels collapse to one; `_LowBitLinear` 362-483 keeps forward + the two
backward directions that shipped configs use. `fp4_bwd.py:68-216` three quant
kernels collapse to the pair actually launched (`quantise_rows`, `quantise_pair`).
Must stay: nvfp4 (`configs/sft_agent.toml:17`), ternary (`production.toml`), int4
(`train_fp4_rank256.toml`), 8-bit Adam (`cont_v1.toml:100`).

## 5. Total proof

| package | target |
|---|---:|
| model | 2,400 |
| train | 1,100 |
| data | 650 |
| kernel | 1,300 |
| serve | 450 |
| core (config layer) | 900 |
| **total** | **6,800** |

Arithmetic: 2,400 + 1,100 = 3,500; + 650 = 4,150; + 1,300 = 5,450; + 450 = 5,900;
+ 900 = **6,800**. The total is exactly the target, with no slack outside the
per-package reserves listed in §4.1 and §4.4.

## 6. Give-up list (what leaves the shipped surface)

Sandboxed or deleted, with the reason:

| mechanism | files | config evidence it is not shipped |
|---|---|---|
| MTP | `mtp.py` | no shipped config sets `mtp_tokens` |
| tape / scratchpad | `tape.py`, `scratchpad.py` | no shipped config sets `tape_cells`/`scratch_cells` |
| slot memory | `slots.py` | no shipped config sets `slot_*` |
| self-cost | `selfcost.py` | `self_cost` default -1 |
| memory FFN / rows | `memory_ffn.py`, `memory_rows.py`, `memory.py` | no shipped config sets `memory_ffn_*` |
| MoR / MoD | `mor.py`, `mod.py` | `mor`/`mod` default false |
| patch / local | `patch.py`, `local.py` | `patch_size` default 1 |
| token merge | `token_merge.py` | `token_merge_ratio` default 0 |
| parallax | `parallax.py` | `attn_parallax` default 0 |
| loop scan | `scan.py` | `loop_scan` false everywhere |
| pass signals / film / mix / attention | `passsignals.py` + `loops.py` arms | defaults off |
| adaptive / cascade / halt / distill / Lipschitz / stagger / streams | `loops.py` arms | defaults off |
| vision | `vision.py` | `vision` false everywhere |
| coded facts | `coded_facts.py` | no importer, no config field |
| pyramid / IVF | `pyramid.py`, `ivf.py` | `keystore_search` default exact |
| KDA FLA fallback | `kda_fla.py` | no shipped config reaches it |
| Muon / Flip / Adana | `optim/*` | no shipped config sets them |
| self-mod | `train/selfmod.py` | no shipped config field |
| steering / abstention / verifier | `train/steering.py`, `eval/*` | `[antihalluc]` absent from all 19 configs |
| posttrain ES / reward | `posttrain/*` | blueprint DELETE class |
| conveyor | `conveyor/*` | no Makefile/deploy target, stdlib-only |
| Triton param tail | `train/paramtail_triton.py` | optional path |

Kept despite being shipped, at a trimmed size: keystore (300), multi-pass loop
(300), spectral (30), nvfp4 compute (kernel share 840), MoE E=1 (70), format head
(40), 8-bit Adam (100), graph (150), SFT data (170), serve decode (300).

## 7. Risk register and shortfall

| risk | class | effect if it fails |
|---|---|---|
| keystore must stay at today's 557 | H | +257 |
| multi-pass loop must stay at today's 606 | H | +306 |
| nvfp4 compute arm at today's 1,833 vs 840 | H | +993 |
| MoE at today's 168 vs 70 | M | +98 |
| spectral at today's 172 vs 30 | M | +142 |
| trainer/checkpoint/graph trims cannot reach 170/140/150 | H | +300 to +600 |
| config tests force fields back into the schema | M | +100 to +200 |

The five mechanism keeps alone add 1,796: 6,800 + 1,796 = 8,596, a shortfall of
1,796. In that case the mechanisms that would have to be given up to stay at 6,800
are named in §6 (keystore, nvfp4 compute, multi-pass loops, spectral, MoE routing),
which changes shipped behavior for `configs/keystore_k1.toml`,
`configs/sft_agent.toml` and the nvfp4 SFT set, `configs/masterpiece.toml` and
`configs/chat_v3.toml`.

The all-shipped-unchanged floor from the earlier audit was 9,806
(`REPO-STRUCTURE.md:§1`), which is 3,006 above 6,800. This plan closes that gap by
single-path deletion and sandboxing, not by new mechanisms.

## 8. Test implication

Baseline today, exact: **1,929 tests collected** with
`uv run --no-sync python -m pytest --collect-only -q` in `wt-v3` (2026-12-13).
The v3 reference unittest suite (`v3/check.sh` step 3) is separate and not in that count.

Whole test files that move to sandbox with their modules (299 tests):

| tests | count | tests | count |
|---|---:|---|---:|
| `test_adaptive.py` | 51 | `test_abstention.py` | 26 |
| `test_coded_facts.py` | 19 | `test_steering.py` | 18 |
| `test_mtp.py` | 15 | `test_muon.py` | 15 |
| `test_conveyor.py` | 15 | `test_adana.py` | 14 |
| `test_pass_signals.py` | 12 | `test_wave1b_m10.py` | 10 |
| `test_es.py` | 10 | `test_memory_ffn.py` | 8 |
| `test_verifier.py` | 8 | `test_patch.py` | 7 |
| `test_parallax.py` | 7 | `test_ivf.py` | 6 |
| `test_flipopt.py` | 6 | `test_slots.py` | 6 |
| `test_pyramid.py` | 5 | `test_selfcost.py` | 5 |
| `test_reward.py` | 5 | `test_tape.py` | 4 |
| `test_loop_stagger.py` | 4 | `test_selfmod.py` | 3 |
| `test_token_merge.py` | 3 | `test_local.py` | 3 |
| `test_kda_fla_parity.py` | 3 | `test_loop_omega.py` | 3 |
| `test_loop_bias.py` | 3 | `test_lsh_ffn.py` | 3 |
| `test_self_cost_linear.py` | 2 | | |

Config tests: 615 today across `test_config_m8.py` 187, `test_config_defaults.py` 182,
`test_config_keys.py` 133, `test_config.py` 78, `test_config_budget.py` 35. They are
generated from the schema, so the count follows the field set. With 80 named fields
plus on-by-default fields kept and about 90 fields refused, the estimate is about 300
remaining (range 250 to 350). `test_config_budget.py` is rewritten against 6,800.

Expected engine suite after: 1,929 - 299 - (615 - ~300) = about **1,315**, range
1,265 to 1,365. Mixed files that shrink but stay: `test_loops.py` 21,
`test_model.py` 35, `test_trainer.py` 21, `test_graph.py` 21, `test_checkpoint.py` 30.
The exact count must be re-collected after the field set and sandbox moves land; the
299 whole-file moves are exact, the config part is an estimate.

## 9. Order and acceptance

1. **L class first**: sandbox importer-free modules (`coded_facts`, `pyramid`,
   `memory`, `scan`, `local`, `vision`, `tape`, `scratchpad`, `token_merge`,
   `parallax`, `passsignals`, `mor`, `mod`, `mtp`, `slots`, `selfcost`, `memory_ffn`,
   `memory_rows`, `hybrid_ffn`, `patch`, `kda_fla`) and the tool packages
   (conveyor, posttrain, tools, selfmod, steering, eval extras, optimizer arms).
   Acceptance: `tools/compare_engines.py measure()` per directory; `make check`.
2. **M class**: kernel consolidation, serve consolidation, data and config trims.
3. **H class**: loops, keystore, quant/lowbit/fp4, trainer, checkpoint, graph.
   Acceptance for each: `production.toml` 20-step logits diff of 0 before the LOC
   claim, plus the regression band (baseline 2.714696 ± 0.10).
4. Final gate: package counters at or below the §5 table, full suite 0 skipped,
   and one recorded run per shipped config's smoke path.

No code was changed by this document; the plan is the deliverable.
