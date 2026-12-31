# V3 M4 optimizer audit — model stack scaffolding (audit only, no code edits)

Date: 2026-12-13. Scope: `wt/v3-m4-stack` `model/model.py` + `model/block.py`
(+ `embed.py` baseline). Sequencing: M4 debuggers A/B running — read-only
audit; queue below is for the manager, nothing here was applied. CPU only,
no GPU, no commit.

## Baseline (recounted this audit)

| file | phys | code (MINIMAL counter) | MINIMAL budget | sync patterns |
|---|---:|---:|---:|---|
| `model/model.py` | 830 | 727 | 480 (+247 over) | .item 0, .cpu 0, .tolist 0, synchronize 0, float( 11, bool( 5, os.environ 2 |
| `model/block.py` | 272 | 228 | 230 (within) | all zero |
| `model/embed.py` | 73 | 54 | 54 (exact) | all zero |

- Sync recount identical to M4 report (old HEAD census == new). `float(`/`bool(`
  hits are Python-scalar config casts, not device syncs. The 2 `os.environ`
  reads (loss-chunk at build, `_store_mode` at forward entry) are pre-existing.
- Dtype headline: tiny A/B state dicts are 100% fp32 elems (122,132 incl. tied
  dup / 86,919); stack files add zero persistent tensors — bulk dtype is set by
  quant/attn submodules (other modules, out of scope).
- CPU microbench: **DEFERRED** — loadavg1 39.9 on 20 cores (~199%, debuggers
  running); a timing now would measure contention, not the stack. Planned
  probe when load <60%busy: TINY_B forward (2×64, d64, 3 blocks, threads=2,
  no_grad, warmup+median) labelled CPU proxy only.

## Which scaffolds production actually enables

Parsed `configs/train138m.toml` (191M) + `configs/production.toml` [model]
against `ModelConfig` defaults, plus SET-usage across all on-disk configs:

- **ON in prod**: embed_rank=128, weight_qat=ternary_native, hi_precision_blocks=1;
  train138m adds moe_experts=1(+shared); production adds delta_experts=32,
  ffn_tsct_rank=256, activation_store=fp4. loop_passes=1 both (loop machinery
  built minimal — gates/signals only exist at passes>1).
- **OFF (default) in both prod configs**: mod, mor, tape_cells, scratch_cells,
  vision(+tokens), slot_bits, keystore_bits, self_cost, memory_ffn_rows,
  token_merge_ratio, patch_size, hbit_bits, format_rank, mtp_tokens, sleep_chunks.
- **SET in zero on-disk configs** (21 flags): mod, mor, tape_cells, scratch_cells,
  vision, vision_tokens, slot_bits, self_cost, memory_ffn_rows, token_merge_ratio,
  patch_size, hbit_bits, mtp_tokens, loop_pass_signal, loop_pass_mix,
  loop_halt_head, loop_pass_film, pass_attention, attn_parallax, sleep_chunks,
  adaptive_loop. SET somewhere: keystore_bits (2 cfgs), format_rank (3),
  loop_scan (2), loop_passes (16), delta/moe/embed/hi_prec/qat/tsct/store.

## Ranked queue

### 1. Scaffold fork (design decision — NOT decided here)

Deletable = construction + forward branch + counter row + refusals in
model.py/block.py (structural estimate, code lines; keyword-mention counts
are upper bounds and overlap).

| scaffold | prod | on-disk cfgs | deletable (model+block) |
|---|---|---:|---:|
| mor (+`_run_mor`, router) | off | 0 | ~40 |
| keystore (write/read/refusals) | off | 2 | ~35 |
| vision (projector+branch) | off | 0 | ~26 |
| slots (ctor+`_finish` read) | off | 0 | ~20 |
| token_merge | off | 0 | ~26 |
| mod (MoDBlock branch+unpack) | off | 0 | ~25 |
| sleep-carry (`_run_carry` state threading) | off | 0 | ~25 |
| tape (+alpha) / scratch | off | 0 | ~18 / ~13 |
| selfcost gates | off | 0 | ~15 |
| memory_ffn/hybrid (block.py) | off | 0 | ~28 |
| patch/local, hbit, mtp-separate, pass_* extras | off | 0 | ~35 total |
| loops-core full-loop/dual/cascade helpers | 1-pass | 16 set loop_passes | ~110 if single-path |

- **Fork A (preserve, current M4)**: gain 0; model stays 727 code (+247 over
  MINIMAL 480). Every config keeps working; checkpoint keys unchanged.
- **Fork B (delete 0-config scaffolds, refuse by name in config validate)**:
  gain **~250–300 code lines** → model ≈460–490 (≈budget), block ≈200.
  State-dict safe for all prod/on-disk paths (deleted ctors only built when
  their flag was on, and no on-disk config turns them on) — except deliberate
  refusals for keystore/format/scan users if those go too (2/3/2 configs).
- **Fork C (staged)**: delete only 0-config flags, keep keystore/format/scan/
  loop-core. Gain ~180–200 now; ~50–110 more later if loop-core single-paths.
  Recommended sequencing if B is chosen: C first, loop-core decision separate.
- Loops-core is the big fork inside the fork: blueprint single-path wants no
  loop runner in engine (sandbox), MINIMAL keeps `loops 170`; deleting
  `_full_loop`/`_store_mode`/dual/cascade from model.py (~110) forces every
  loop_passes>1 config (16 on disk) onto plain `run_loop` or refusal.

### 2. Wiring simplifications (semantics-preserving, no fork needed)

1. **Balancer walk**: `_update_balances` does a getattr chain per block per
   forward. Precompute updater callables at build (plain list attr): −~6
   lines, removes per-forward Python dispatch. Measure when load allows.
2. **Hot-loop isinstance/type checks**: `_call_block` MoDBlock check,
   skip_free Block check, `_branch` KDA check run per block per forward.
   Precompute per-block flags at build. ~LOC-neutral, small CPU gain.
3. **Loop-end sentinel**: `index+1==loop_end and passes>1` tested per block;
   hoist to one precomputed index/None. Negligible LOC, clearer hot loop.
4. **Counter table**: formatter explodes rows (~52 lines now vs ~60 as
   if-blocks) — no meaningful gain either way; leave, or split why-strings
   to constants if Fork B thins the table anyway.

### 3. Norm/FFN call overhead (note, no M4 action available)

Per block: norm1 → attn → fused `residual_norm` (already one fused op
returning both stream and normed copy — no double norm) → mlp
(gate/up/glu/down). Remaining overhead is Python dispatch in the eager CPU
path (`fused.py` fallback chain), owned by the kernel module, not M4.
GPU launch count is structural per block; DEFERRED microbench would only
have sized the CPU proxy.

### 4. PassSignals 4-arg alignment (+0 LOC, correctness)

Base `PassSignals(d_model, passes, mode, rank=4)`; oracle f9c22f5 passes
`config.loop_pass_rank` (field absent at base). Relay to M8: when the parser
lands, M4 call gains one kwarg; no LOC/sync/perf effect. Already reported
as unveiled mismatch in the M4 report.

## Fork verdict (presented, not decided)

Production enables none of the queued scaffolds; 21 governing flags are set
by zero on-disk configs. Deleting them (Fork B/C) is checkpoint-safe for
every config on disk and recovers the MINIMAL budget; preserving them
(Fork A) costs +247 code lines forever. The blocker is policy, not
semantics: who owns refusing the experiment configs (keystore×2, format×3,
scan×2, loop>1×16) — that call belongs to the manager/blueprint owner.


## edit pass (2026-12-13, Queue#2 subset, uncommitted on v3-m4-stack @2b8b4ec base)

Applied (model.py only, +8/−5 = 13 changed lines, within the ≤15 guard):
per-block kind flags (`_is_mod_block`, `_is_plain_block`) and loop-end
sentinel (`_loop_end_at`, −1 when passes≤1) resolved once in `__init__`
after `self.blocks`; hot loop reads them instead of per-forward
`isinstance` (sleep-refusal, skip_free) and `index+1==loop_end and
passes>1` (dual-stream + loop-end dispatch). Plain list/int attrs: no
state-dict keys, no RNG draws, init order unchanged.

Deferred with measured diffs (each breaks the ≤15 guard combined):
balance-updater precompute (move = 15 lines in + 15 out ≈ 32 changed
alone); `_call_block` flag threading (~9 more, total would be 22);
`Block._branch` KDA flag (3 more, total 16, plus attn-stub/mypy narrowing
risk — flag does not narrow `GQA|KDA` without a cast).

Gates: pre-edit seeded snapshot (tiny B + loop_passes=2, seed 1234,
captured at HEAD) vs post-edit rebuild — params/keys equal, logits
maxerr 0.0. `test_v3_m4_stack` + `test_model` 49 passed (14+35), CPU
threads≤2. Ruff/mypy clean on model.py. CPU microbench DEFERRED again
(loadavg 38.5 on 20 cores, debuggers running). No scaffold deletions;
PassSignals call untouched. LOC: model code 727→729 (+3 flags/sentinel,
−1 merged skip_free line), phys 830→833.

### edit pass fix (2026-12-13, debugger-A MEDIUM: frozen sentinel)

`_loop_end_at` was frozen at build; `eval/bpb.py` pass_curve and
`tools/pass_sweep.py` mutate `model.loop_passes` across 1, so the frozen
sentinel dispatched (or skipped) the loop-end wrongly. Fix: class-level
@property computing `loop_end-1 if loop_passes>1 else -1` from current
`loop_passes` each access (exact 2b8b4ec semantics
`index+1==loop_end and loop_passes>1`); `__init__` assignment removed
(sole assignment site, grep-verified). Property is a data descriptor:
absent from state_dict, deepcopy/pickle-safe (copy re-resolves via class;
stale pickled dict values are shadowed). Flags `_is_mod_block`/
`_is_plain_block` stay frozen (block composition is build-fixed).
Diff vs 2b8b4ec (with optimizer subset): +13/−5, model.py only.
Probes (weight-aligned fresh builds, gates shared in 1→2 to isolate the
sentinel): 2→1 maxerr 0.0, 1→2 maxerr 0.0 (pre-fix 5.649/5.519);
deepcopy probe maxerr 0.0. Seeded spot vs 2b8b4ec snapshot: params
86,984, keys equal (93), logits maxerr 0.0. Tests 49 passed
(test_v3_m4_stack 14 + test_model 35), ruff/mypy clean.
