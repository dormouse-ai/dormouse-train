# MINIMAL-ENGINE: ≤10,000-line PyTorch engine (audit + spec)

Date: 2026-12-12. Scope: Python only (`train/`), CPU audit. No code edited for this report.
Tree state at measurement: branch `config-budget` @ `f9c22f5` **plus uncommitted
changes** (25 files failing the size ratchet below; new untracked modules
`model/step_jepa2.py`, `model/vision_encoder.py`, 5 `optim/*master|factored|galore`
files, ~40 `tools/*_proto.py`). Numbers are the **working tree**, not clean `main`.
Prior snapshot (`research/REPO-STRUCTURE.md`, 2026-12-10): src 21,054 code / 107 files.
Growth since: step_jepa2 +537, vision_encoder +109, optim clones +676, and growth in
keystore/loops/eightbit/decode/config_validate (see §1).

## 1. LOC measured (code = non-blank, non-comment-only lines; Python `ast` docstring = purpose)

Reproduce: for each `*.py`, count lines where `strip() and not lstrip().startswith("#")`.

| tree | files | physical | code |
|---|---:|---:|---:|
| `src/dormouse_train` | 115 | 29,361 | **24,385** |
| `tools/` (incl. untracked protos) | 183 | 55,561 | **48,637** |
| `tests/` | 131 | 24,710 | **20,070** |

src by package (code): `(top) 2,489` · `data 1,093` (9) · `eval 748` (5) · `model 12,269` (54) ·
`optim 2,640` (12) · `posttrain 220` (3) · `tools 304` (4) · `train 4,622` (22).

File-size ratchet now (`bash tools/file-size.sh`): **25 FAIL** (prior claim: 19 on clean
main). Over the 660 cap (physical): `config_validate 1179`, `trainer 1011`, `model 990`,
`eightbit 915`, `keystore 888`, `loops 860`, `decode 770`, `lowbit_mm 741`, `config 674`;
the other 16 fail the 120%-of-baseline growth rule.

Top-20 src files (code lines): `config_validate.py 1106` (all config refusals, one
`validate()`), `train/trainer.py 851` (loop → journal → eval/ckpt), `model/model.py 847`
(token table → blocks → tied head; also every loss dispatch), `optim/eightbit.py 771`
(block-wise 8-bit AdamW + eager fallback updates), `model/keystore.py 757` (KV store over
the window), `model/loops.py 711` (per-token write gates, multi-pass runner),
`model/decode.py 663` (incremental decode, serve only), `model/lowbit_mm.py 578`
(nvfp4/fp8/int8 GEMM), `config_load.py 568` (TOML → dataclasses), `model/step_jepa2.py 537`
(untracked StepJEPA-2), `model/coded_facts.py 502` (entity/relation fact indices),
`model/quant.py 470` (ternary STE), `train/selfmod.py 463` (structural self-modification),
`train/checkpoint.py 452` (one checkpoint file), `train/graph.py 419` (CUDA-graph step),
`model/kda.py 418` (KDA delta rule), `model/fp4_bwd.py 412` (fp4 backward GEMMs),
`eval/abstention.py 402` (abstention eval), `model/slots.py 392` (slot memory),
`model/model_loss.py 378` (objective separated from forward).

Production lineage used for classification: `configs/train138m.toml` (191M run),
`cont_v2` (continuation; no config on disk — `sft_*` configs `init_from` its ckpt,
vocab 32,773), `configs/sft_posttrain_fix3.toml`, plus `configs/production.toml`
(the 3-block recipe; differs: `delta_experts=32, ffn_tsct_rank=256, lowbit_mode="off"`).

## 2. Module classification (all 115; import graph by AST, reachability from `cli.py`)

Method: parse every `Import/ImportFrom` in src/tests/tools; resolve `dormouse_train.*`;
BFS from `src/dormouse_train/cli.py`. Result: **90/115 reachable, 19,953 code lines**;
25 unreachable, 4,432 lines. Reachable-but-off modules are decided by the construction
guard in `model.py`/`block.py`/`wiring.py` and whether any config enables them.

Totals: **KEEP 64 files / 15,199** · **FLAG-GATED 30 / 5,635** · **DELETE-CANDIDATE 21 / 3,551**.

- **DELETE-CANDIDATE** = unreachable from `cli.py`; importers are tests/tools only
  (or none). Exceptions kept despite unreachability from cli: `model/decode.py`,
  `model/generate.py`, `tools/serve_openai.py` (serve path; `tools/serve_openai.py`
  at repo root is the live server entry and imports them).
- **FLAG-GATED-KEEP** = imported on the train path but constructed only behind a flag
  that every production-lineage config leaves off. Sub-set with **no enabling value in
  any config on disk**: `mod`, `mor`, `tape_*`, `scratch_cells`, `vision/vision_encoder*`
  (configs only ever set `mod=False, mor=False, tape_cells=0, vision=False`;
  `vision_encoder` and its 5 sibling fields appear in **zero** configs).
- **KEEP** = constructed in train138m/fix3 (or production.toml) lineage. Notes where
  lineage branches diverge: `moe.py` is prod (`moe_experts=1, moe_topk=1, moe_shared=1`
  in train138m — contradicts REPO-STRUCTURE §2A "MoE arm not shipping"); `delta.py`
  (production.toml only); `tsct.py` (rank 256 in production, 0 in train138m);
  `model/lowbit.py` (prod: block-0 int4 via `block.py:222 native_int4ize`);
  `format_head.py` (fix3 `format_rank=64`); `data/replay.py` (fix3 replay 0.25);
  `train/freeze.py`/`gate.py` (fix3 lineage); `model/fp4_bwd.py` is FLAG
  (`lowbit_backward` default `off`; SPEED-100K gates fail, §5).

| module (under `dormouse_train/`) | code | class | evidence |
|---|---:|---|---|
| `__init__.py` | 1 | KEEP | src_imp=0 tests=5 tools=1 reach_cli=0 |
| `cli.py` | 169 | KEEP | src_imp=0 tests=3 tools=2 reach_cli=1 |
| `config.py` | 313 | KEEP | src_imp=20 tests=57 tools=30 reach_cli=1 |
| `config_load.py` | 568 | KEEP | src_imp=5 tests=26 tools=75 reach_cli=1 |
| `config_validate.py` | 1106 | KEEP | src_imp=2 tests=2 tools=6 reach_cli=1 |
| `data/__init__.py` | 1 | KEEP | src_imp=11 tests=16 tools=53 reach_cli=1 |
| `data/bin.py` | 113 | KEEP | src_imp=7 tests=4 tools=29 reach_cli=1 |
| `data/eos.py` | 110 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `data/grounding.py` | 82 | DELETE | src_imp=2 tests=4 tools=0 reach_cli=0 |
| `data/manifest.py` | 258 | KEEP | src_imp=3 tests=1 tools=4 reach_cli=1 |
| `data/minhash.py` | 87 | DELETE | src_imp=0 tests=1 tools=0 reach_cli=0 |
| `data/replay.py` | 75 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `data/sft.py` | 329 | KEEP | src_imp=5 tests=5 tools=24 reach_cli=1 |
| `data/tokenizer.py` | 38 | KEEP | src_imp=1 tests=1 tools=6 reach_cli=1 |
| `eval/__init__.py` | 1 | KEEP | src_imp=5 tests=6 tools=21 reach_cli=1 |
| `eval/abstention.py` | 402 | DELETE | src_imp=0 tests=1 tools=1 reach_cli=0 |
| `eval/bpb.py` | 142 | KEEP | src_imp=3 tests=3 tools=20 reach_cli=1 |
| `eval/sft.py` | 46 | KEEP | src_imp=1 tests=0 tools=0 reach_cli=1 |
| `eval/verifier.py` | 157 | DELETE | src_imp=1 tests=2 tools=0 reach_cli=0 |
| `model/__init__.py` | 23 | KEEP | src_imp=50 tests=78 tools=92 reach_cli=1 |
| `model/actstore.py` | 161 | KEEP | src_imp=1 tests=2 tools=0 reach_cli=1 |
| `model/bits.py` | 145 | KEEP | src_imp=1 tests=4 tools=5 reach_cli=1 |
| `model/block.py` | 249 | KEEP | src_imp=11 tests=3 tools=4 reach_cli=1 |
| `model/clamp.py` | 30 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `model/coded_facts.py` | 502 | DELETE | src_imp=0 tests=1 tools=2 reach_cli=0 |
| `model/decode.py` | 663 | KEEP serve-path | src_imp=0 tests=4 tools=7 reach_cli=0 |
| `model/delta.py` | 126 | KEEP | src_imp=1 tests=2 tools=0 reach_cli=1 |
| `model/embed.py` | 54 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `model/format_head.py` | 46 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `model/fp4_bwd.py` | 412 | FLAG | src_imp=1 tests=2 tools=0 reach_cli=1 |
| `model/fused.py` | 191 | KEEP | src_imp=6 tests=2 tools=4 reach_cli=1 |
| `model/generate.py` | 87 | KEEP serve-path | src_imp=1 tests=1 tools=1 reach_cli=0 |
| `model/gqa.py` | 248 | KEEP | src_imp=4 tests=2 tools=1 reach_cli=1 |
| `model/hbit.py` | 105 | FLAG | src_imp=5 tests=4 tools=1 reach_cli=1 |
| `model/hybrid_ffn.py` | 90 | FLAG | src_imp=3 tests=1 tools=1 reach_cli=1 |
| `model/ivf.py` | 153 | FLAG | src_imp=1 tests=1 tools=1 reach_cli=1 |
| `model/kda.py` | 418 | KEEP | src_imp=6 tests=1 tools=3 reach_cli=1 |
| `model/kda_fla.py` | 36 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `model/keystore.py` | 757 | FLAG | src_imp=1 tests=2 tools=2 reach_cli=1 |
| `model/local.py` | 84 | FLAG | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `model/loops.py` | 711 | KEEP | src_imp=6 tests=1 tools=4 reach_cli=1 |
| `model/loss.py` | 118 | KEEP | src_imp=5 tests=2 tools=1 reach_cli=1 |
| `model/lowbit.py` | 146 | KEEP | src_imp=3 tests=6 tools=2 reach_cli=1 |
| `model/lowbit_mm.py` | 578 | KEEP | src_imp=8 tests=7 tools=5 reach_cli=1 |
| `model/memory.py` | 70 | DELETE | src_imp=0 tests=1 tools=0 reach_cli=0 |
| `model/memory_ffn.py` | 203 | FLAG | src_imp=3 tests=1 tools=3 reach_cli=1 |
| `model/memory_rows.py` | 124 | FLAG | src_imp=1 tests=0 tools=0 reach_cli=1 |
| `model/mod.py` | 118 | FLAG | src_imp=2 tests=1 tools=0 reach_cli=1 |
| `model/model.py` | 847 | KEEP | src_imp=18 tests=51 tools=78 reach_cli=1 |
| `model/model_loss.py` | 378 | KEEP | src_imp=1 tests=0 tools=0 reach_cli=1 |
| `model/moe.py` | 194 | KEEP | src_imp=2 tests=3 tools=6 reach_cli=1 |
| `model/mor.py` | 174 | FLAG | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `model/mtp.py` | 154 | FLAG | src_imp=2 tests=1 tools=0 reach_cli=1 |
| `model/packed.py` | 341 | KEEP | src_imp=4 tests=2 tools=4 reach_cli=1 |
| `model/parallax.py` | 101 | FLAG | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `model/passes.py` | 184 | FLAG | src_imp=2 tests=0 tools=0 reach_cli=1 |
| `model/passsignals.py` | 138 | FLAG | src_imp=1 tests=0 tools=0 reach_cli=1 |
| `model/patch.py` | 199 | FLAG | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `model/projections.py` | 99 | KEEP | src_imp=2 tests=0 tools=0 reach_cli=1 |
| `model/pyramid.py` | 153 | DELETE | src_imp=0 tests=2 tools=1 reach_cli=0 |
| `model/quant.py` | 470 | KEEP | src_imp=12 tests=13 tools=12 reach_cli=1 |
| `model/scalars.py` | 18 | KEEP | src_imp=3 tests=0 tools=0 reach_cli=1 |
| `model/scan.py` | 85 | FLAG | src_imp=1 tests=0 tools=3 reach_cli=1 |
| `model/scratchpad.py` | 40 | FLAG | src_imp=1 tests=0 tools=0 reach_cli=1 |
| `model/selfcost.py` | 304 | FLAG | src_imp=1 tests=0 tools=0 reach_cli=1 |
| `model/slots.py` | 392 | FLAG | src_imp=1 tests=1 tools=1 reach_cli=1 |
| `model/step_jepa.py` | 171 | FLAG | src_imp=1 tests=1 tools=5 reach_cli=1 |
| `model/step_jepa2.py` | 537 | DELETE | src_imp=0 tests=1 tools=3 reach_cli=0 |
| `model/tape.py` | 216 | FLAG | src_imp=3 tests=1 tools=3 reach_cli=1 |
| `model/token_merge.py` | 110 | FLAG | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `model/tsct.py` | 175 | KEEP | src_imp=2 tests=5 tools=2 reach_cli=1 |
| `model/vision.py` | 32 | FLAG | src_imp=2 tests=0 tools=0 reach_cli=1 |
| `model/vision_encoder.py` | 109 | FLAG | src_imp=4 tests=1 tools=3 reach_cli=1 |
| `optim/__init__.py` | 18 | KEEP | src_imp=13 tests=12 tools=22 reach_cli=1 |
| `optim/adana.py` | 175 | FLAG | src_imp=6 tests=2 tools=3 reach_cli=1 |
| `optim/eightbit.py` | 771 | KEEP | src_imp=10 tests=8 tools=3 reach_cli=1 |
| `optim/eightbit_triton.py` | 321 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `optim/factored.py` | 221 | DELETE | src_imp=0 tests=1 tools=0 reach_cli=0 |
| `optim/flip.py` | 247 | FLAG | src_imp=2 tests=0 tools=0 reach_cli=1 |
| `optim/galore.py` | 231 | DELETE | src_imp=0 tests=1 tools=0 reach_cli=0 |
| `optim/gradquant.py` | 75 | DELETE | src_imp=0 tests=1 tools=0 reach_cli=0 |
| `optim/int8master.py` | 62 | DELETE | src_imp=0 tests=1 tools=0 reach_cli=0 |
| `optim/muon.py` | 325 | FLAG | src_imp=5 tests=2 tools=11 reach_cli=1 |
| `optim/rowlr.py` | 107 | FLAG | src_imp=2 tests=1 tools=0 reach_cli=1 |
| `optim/ternarymaster.py` | 87 | DELETE | src_imp=0 tests=1 tools=0 reach_cli=0 |
| `posttrain/__init__.py` | 1 | DELETE | src_imp=0 tests=2 tools=0 reach_cli=0 |
| `posttrain/es.py` | 160 | DELETE | src_imp=0 tests=1 tools=0 reach_cli=0 |
| `posttrain/reward.py` | 59 | DELETE | src_imp=0 tests=1 tools=0 reach_cli=0 |
| `preflight.py` | 332 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `tools/__init__.py` | 0 | DELETE | src_imp=0 tests=0 tools=1 reach_cli=0 |
| `tools/pass_sweep.py` | 55 | DELETE | src_imp=0 tests=0 tools=1 reach_cli=0 |
| `tools/serve_openai.py` | 130 | KEEP serve-path | src_imp=0 tests=0 tools=0 reach_cli=0 |
| `tools/turing.py` | 119 | DELETE | src_imp=0 tests=0 tools=0 reach_cli=0 |
| `train/__init__.py` | 1 | KEEP | src_imp=14 tests=34 tools=51 reach_cli=1 |
| `train/checkpoint.py` | 452 | KEEP | src_imp=6 tests=10 tools=25 reach_cli=1 |
| `train/code_identity.py` | 209 | KEEP | src_imp=2 tests=1 tools=0 reach_cli=1 |
| `train/ema.py` | 138 | KEEP | src_imp=2 tests=2 tools=0 reach_cli=1 |
| `train/freeze.py` | 63 | KEEP | src_imp=2 tests=1 tools=2 reach_cli=1 |
| `train/gate.py` | 144 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `train/gpulock.py` | 139 | KEEP | src_imp=2 tests=1 tools=3 reach_cli=1 |
| `train/gradclip.py` | 208 | KEEP | src_imp=5 tests=4 tools=3 reach_cli=1 |
| `train/graph.py` | 419 | KEEP | src_imp=1 tests=1 tools=8 reach_cli=1 |
| `train/health.py` | 63 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `train/paramtail.py` | 167 | KEEP | src_imp=2 tests=1 tools=0 reach_cli=1 |
| `train/paramtail_triton.py` | 196 | KEEP | src_imp=1 tests=0 tools=0 reach_cli=1 |
| `train/rate.py` | 28 | DELETE | src_imp=0 tests=1 tools=0 reach_cli=0 |
| `train/resume.py` | 221 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `train/schedule.py` | 145 | KEEP | src_imp=2 tests=2 tools=12 reach_cli=1 |
| `train/selfmod.py` | 463 | DELETE | src_imp=0 tests=1 tools=1 reach_cli=0 |
| `train/spectral.py` | 172 | FLAG | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `train/steering.py` | 154 | FLAG | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `train/step.py` | 148 | KEEP | src_imp=2 tests=9 tools=19 reach_cli=1 |
| `train/stopflag.py` | 48 | KEEP | src_imp=1 tests=1 tools=0 reach_cli=1 |
| `train/trainer.py` | 851 | KEEP | src_imp=1 tests=11 tools=8 reach_cli=1 |
| `train/wiring.py` | 193 | KEEP | src_imp=1 tests=3 tools=0 reach_cli=1 |

Duplicate logic (same mechanism, 2+ places; verified at file:line):
1. StepJEPA ×2: `model/step_jepa.py:1` (171, imported by `model.py:65`) vs
   `model/step_jepa2.py:1` (537, unreachable; second implementation).
2. Serve ×2: `src/dormouse_train/tools/serve_openai.py:1` (130) vs
   `train/tools/serve_openai.py:1` (791 code, the live entry) — both wrap
   `model/generate.py`/`model/decode.py`.
3. AdamW8Bit update ×3: eager `_update_chunk` `optim/eightbit.py:553`,
   `_update_chunk_offloaded:647`, Triton `_update` `optim/eightbit_triton.py:49`
   + `_update_batched:144` (selected at `eightbit.py:777`).
4. Product-key routing ×3: `model/slots.py:206 lookup`, `model/memory_rows.py:64 route`,
   `model/memory_ffn.py:1` (same two-table product address).
5. Retrieval search ×3: `model/ivf.py:139 search`, `model/pyramid.py:79 search`,
   keystore-internal IVF (`config.py:425-427` fields, `model.py:388`).
6. `_pow2` byte-identical: `model/fp4_bwd.py:496` = `model/lowbit_mm.py:333`.
7. `native_ternarize` ×2 parallel class-swaps: `model/quant.py:594`
   (`nn.Linear→NativeTernaryLinear`) vs `model/tsct.py:187` (`FactorLinear→NativeFactorLinear`).
8. AdamW forks: `optim/factored.py:126 _init_state` clones `eightbit.py:108`;
   `load_state_dict` forked in `adana.py:117, factored.py:117, galore.py:114`.
9. Master-weight clones: `optim/int8master.py:56 apply_delta` ≈ `ternarymaster.py:79`.
10. Quantise/pack paths: `model/lowbit_mm.py:337 quantise` vs
    `model/fp4_bwd.py:334 quantise_rows`, `:360 quantise_transposed`, `:387 quantise_pair`.
11. Incremental step ×2: `model/decode.py:368 _step` vs `model/loops.py:748 _step`.
12. Bits reporting ×3 in one file: `train/trainer.py:290, :358, :872`
    (same `from ..model.bits import …` + `file_size_mb` block repeated).

## 3. Config surface audit

Fields (`config.py` AST): **ModelConfig 133 + DataConfig 8 + TrainConfig 39 = 180**
(plus `AntiHallucConfig` 8 fields @ `config.py:612` — steering/abstention surface,
all default-off, zero configs set them; counted separately below).

Reads = `.field` occurrences in src **excluding** `config.py/config_load.py/config_validate.py`:

- **Strictly dead (0 reads): 3.** `model.loop_scan_incompatible` (validate-only:
  `config_validate.py:237`), `train.research` (validate-only gate
  `config_validate.py:664`), `model.loop_scan_halo` (0 `.field` reads; one
  `getattr` read at `model/scan.py:46` — scan itself is flag-off in prod).
- Read in exactly 1 src file: **76** (most are single-mechanism fields).
- **Not present in any production-lineage config** (train138m ∪ production ∪ fix3 ∪
  cont_v1 = 74 distinct keys): **106 of 180** (95 model, 11 train, 0 data).
- **In zero configs on disk: 18** — `weight_bits_schedule, moe_capacity, loop_pass_rank,
  loop_scan_incompatible, tape_read_mode, tape_read_alpha, tape_address_mode,
  scratch_cells, vision_encoder, vision_marker, vision_image_size, vision_patch,
  vision_encoder_dim, vision_encoder_layers, keystore_search, keystore_ivf_clusters,
  keystore_ivf_probes, train.research`. These are the inert-field class proven, not inferred.

Validator shrink (measured): `config_validate.py` has 309 physical lines mentioning the
106 prod-absent fields (43 for the 18 never-set). Deleting field+validator for the 106:
validate 1179 → ~700 physical by line-deletion alone; the 300-code-line budget (§4)
additionally requires collapsing inter-mechanism guard blocks (e.g. slots×patch,
keystore×mod/mor, mor×mod refusals in `model.py:113-381` / validate) that only exist
because both mechanisms exist. Deleting only the 18 never-set: validate −~43 lines,
`config.py` −~26 mentioning lines, `config_load.py` −~42. Estimate method: line-mention
counts; shared guard lines are counted once per file, so these are upper bounds on
per-field savings and lower bounds on block-collapse savings.

## 4. Minimal engine spec (budget reconciles: 24,385 − 3,551 − 5,635 − 5,470 = 9,729)

| component | files (budget, code lines) | current kept | lines |
|---|---|---:|---:|
| config+loaders+cli | config 200, config_load 260, config_validate 300, preflight 180, cli 150, init 1 | 2,489 | **1,091** |
| data | bin 110, eos 90, manifest 200, replay 75, sft 220, tokenizer 32, init 1 | 924 | **728** |
| model attn+stack | model 480, block 230, kda 320, gqa 220, projections 99, embed 54, fused 150, clamp 30, scalars 18, kda_fla 36, loss 118, loops 170, format_head 46, `__init__` 23 | 3,088 | **1,994** |
| model quant+FFN | quant 300, packed 180, lowbit_mm 300, lowbit 100, actstore 140, delta 100, moe 150, tsct 150, model_loss 240, bits 50 | 2,714 | **1,710** |
| optim | `__init__` 18, eightbit 520, eightbit_triton 280 | 1,110 | **818** |
| train loop | trainer 450, schedule 120, ema 110, wiring 140, gate 120, health 60, freeze 55, stopflag 45, gradclip 170, paramtail 150, paramtail_triton 150, checkpoint 320, resume 160, code_identity 160, gpulock 100, graph 310, step 135, init 1 | 3,805 | **2,756** |
| eval | bpb 120, sft 46, init 1 | 189 | **167** |
| serve | decode 270, generate 75, serve_openai (src) 120 | 880 | **465** |
| **total** | | **15,199 kept** | **9,729** (headroom 271) |

Cuts, in deletion order (safe first); savings are code lines in `src` only,
module files (`tools/` deletions are extra, not counted):

| # | cut | saves | breaks / gate |
|---|---|---:|---|
| 1 | DELETE-CANDIDATE 21 files (§2) + their tests | 3,551 | tests importing them (`test_abstention, test_step_jepa2, test_factored, …`); prod logits cannot move (no cli reachability) |
| 2 | Never-enabled flags: mod, mor, tape, scratchpad, vision(+encoder) (689 module lines) + their 18 never-set fields (in cut 4) | 689 | any config setting them (none on disk) must refuse by name |
| 3 | Remaining FLAG modules: slots/keystore/memory_ffn/memory_rows/hybrid_ffn/ivf/patch/local/mtp/token_merge/parallax/scan/passes/passsignals/selfcost/hbit/step_jepa/fp4_bwd; optim adana/flip/muon/rowlr; train spectral/steering | 4,946 | experimental configs refuse by name; gates per batch (§6) |
| 4 | Config prune: 106 prod-absent fields + AntiHallucConfig (8) + validators/guards | 1,227 in trio (1,987→760) | old exp configs fail LoudError naming the key |
| 5 | Kept-file trims excl. config trio (below) | 4,243 | 20-step logits diff 0 on `train138m.toml` |

Kept-file trim hotspots (current code → budget): `loops 711→170` (single residual
1-pass runner; delete `run_dual, PassAttention, StreamExchange, distill, vision/tape
helpers` `loops.py:414-860`, keep `run_loop` core `:188-413` trimmed),
`trainer 851→450` (`run()` monolith `:238-1011` phys: extract journal/cadence helpers
only where a branch dies — `weight_bits_schedule` path `:248-256,424,542` + bits-sites
`:290,358,872` collapse to one `file_mb` helper; eager/graph clip wiring duplicated at
`:417/:462/:617`), `model 847→480` (`__init__` construction `:76-422` loses every FLAG
branch; `_hidden` dispatch `:453-808` loses mor/cascade/scan/scratch/tape reads),
`lowbit_mm 578→300` (keep `off`+`nvfp4`; delete `fp8/int8` arms `:356-382,588-594` and
all `fp4_bwd` arming `:275,415,486,723`), `decode 663→270` (serve-only trim, last phase),
`eightbit 771→520` (one eager fallback; delete offloaded duplicate `:647` after parity),
`config_validate 1106→300`, `config_load 568→260`, `packed 341→180`, `quant 470→300`,
`checkpoint 452→320`, `graph 419→310`, `preflight 332→180`, `sft 329→220`, `model_loss 378→240`.

## 5. Deletions that also speed up (only SPEED-100K-labelled numbers)

Profile basis (`research/SPEED-100K.md`): step = fwd GEMM 3.1% + fwd non-GEMM 20.6% +
**bwd GEMM 31.5% + bwd non-GEMM 34.5%** + AdamW8Bit 3.6% + data 6.5% (shares from
`PACK-FIGURE-RETRACTED.md`, older 718 ms step); fresh eager profile: AdamW8Bit
28.1 ms/step self-CUDA of 802 ms profiled (≈3.5%, profiler-inflated), ChunkKDA 39 ms,
AdamW CPU 24 ms/step for 395 launches (pre-fusion).

- **MoE capacity dispatch** (`model/moe.py` prod is experts=1/topk=1): sort+gather+pad+
  scatter around an identity was the top non-GEMM cluster; single-expert identity path
  already banked **×1.046** graph control (SPEED-100K later section). Deleting the
  capacity branch for `experts>1` prevents regression; remaining gain unquantified.
- **fp4 backward duplicate pack**: fused `quantise_pair` already existed; packing was
  **0.28% of step** (retracted figure). Deleting `fp4_bwd` forfeits measured
  fp4-both **×1.03 @8192 / ×1.075 @16384** (G2 FAIL vs ≥1.2 gate) and stack Δeval
  **+0.61 @500** — speed-neutral-to-negative, quality-positive. Do not sell as speedup.
- **AdamW8Bit launches**: fusion (395→2 launches, `_update_batched`) already landed;
  deleting eager duplicates is fallback-only, **0% prod step** (labelled).
- **Per-step flag/counter reads** for off mechanisms (`train/step.py:139-144`
  `ternary_ste_bwd/hbit_act` counters; `_hidden` scratch/tape/mor checks): Python
  overhead in eager mode, mostly captured away under CUDA graph; **unquantified** —
  claim only as part of the 55% non-GEMM wall, never as a standalone %.
- **EMA off** would gain +1.7% median / +2.5% tail at −0.018 BPB (SPEED lever d):
  **not** a deletion candidate; listed so nobody "optimizes" it silently.

## 6. Migration plan (one PR per phase; tree green at each step)

| phase | change | gate (named suites) |
|---|---|---|
| 0 | Freeze baseline: this audit's script outputs committed under `research/`; `tools/file-size.sh --update` reviewed as its own diff | ratchet green by construction; no src change |
| 1 | Delete DELETE-CANDIDATE files + their tests (3,551) | `test_config, test_model, test_trainer, test_checkpoint` + grep-zero imports from cli path |
| 2 | Delete never-enabled flags (mod/mor/tape/scratch/vision) + constructions (model.py/loops.py) | `test_model, test_loops, test_config`; 20-step logits diff 0 on train138m |
| 3 | Delete remaining FLAG modules in batches: (a) memory bank slots/keystore/memory_ffn/memory_rows/hybrid/ivf, (b) patch/local/mtp/token_merge/parallax/scan/passes/passsignals/selfcost/hbit/step_jepa, (c) fp4_bwd + `lowbit_backward`, (d) optim adana/flip/muon/rowlr, (e) spectral/steering | per batch: affected suite removed/kept named in PR; `dorm plan` unchanged on prod configs; configs naming deleted keys refuse (`LoudError`) |
| 4 | Config prune 106 fields + AntiHallucConfig; validate guard-block collapse | `test_config` (updated refusals); prod configs load byte-identical values |
| 5 | Dedupe+trim kept files (trainer/model/loops/lowbit_mm/eightbit/packed/quant trims, §4) | `test_trainer, test_graph, test_quant, test_moe_dispatch, test_fp4_pair_pack`(removed if fp4_bwd gone), 20-step logits diff 0, BPB ±0.01 |
| 6 | Serve trim (decode 663→270; one serve entry) | `test_serve_openai`; greedy sha parity 3 prompts × 128 tok |

**Must NOT be deleted despite size** (safety guards with incident citations):
`train/step.py:141-175` NaN guard (one-host-read `isfinite` design; comment: otherwise
"training on NaN until the next checkpoint"); `train/gradclip.py:205-208`
(`inf*0=nan` row poisoning → `nan_to_num_`) + per-param ceilings
(`param_clip=4.0`, production.toml "measured at 0 BPB"); `model/clamp.py`
`alpha_clamped` journalled at `trainer.py:823` (KDA decay-floor saturation signal;
SPEED-100K dw-cliff diagnosis read these rows); `train/wiring.py` MissingReport
counters (`trainer.py:20-24`: enabled-but-unrun mechanisms must raise, not drift);
`train/resume.py` overwrite refusal + `train/code_identity.py` (SPEED-100K verdicts
depend on blob-verified journals); config-load refusals incl. the CUDA-graph+fp4dx
segfault refusal (SPEED-100K: bisected `cuGraphLaunch` crash, refused at load —
deleting `fp4_bwd` makes the field vanish; keep the refusal pattern for any
capture-unsafe arm).

Top risks: (1) cont_v2 checkpoint `state_dict` keys — deleted modules were all
off in its lineage (inferred; no cont_v2 config on disk), but phase-1 gate must include
a CPU load of the cont_v2 ckpt via `warm_start`; (2) lineage fork — `production.toml`
(delta+tsct+dense) vs `train138m` (moe+nvfp4) both kept above (+~350 lines over a
single-lineage engine); owner picks one to go lower; (3) coverage gate
(`fail_under=93`) — tests die with their modules in the same PR, counts reported;
(4) experiment configs on disk (162 fields used somewhere) break by design in phase 4.

Total deletion vs today: **14,656 code lines from `src`** (3,551 + 5,635 + 5,470),
plus `tools/` prototypes (48,637 code, out of src budget) untouched by this spec.
