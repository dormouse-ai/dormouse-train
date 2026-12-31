# WAVE-2 design: sharded checkpoint, resume equivalence, fault drills (v3 engine)

Status: DESIGN ONLY. No engine code changed, no large checkpoint written.
Sources read: `wt/v3-m7-trainer`
(`src/dormouse_train/train/checkpoint.py`, `resume.py`, `trainer.py`,
`code_identity.py`, `ema.py`, `gradclip.py`,
`src/dormouse_train/optim/{eightbit,adana,muon,flip,rowlr}.py`,
`tools/migrate_checkpoint.py`, `tests/test_checkpoint.py`),
`train/research/MTS-H100-ENGINE.md` §0.2/§3/§5/§8,
`train/research/ENGINE-V3-BLUEPRINT.md` §1-3, `V3-M6-OPTIMIZER.md`,
`V3-M1-OPTIMIZER.md`, `V3-M7-OPTIMIZER.md`.
Line anchors below are into `wt/v3-m7-trainer` unless prefixed.

## 0. Verified environment (probes, CPU threads=2, files <10 MB in /tmp only)

- `train/.venv`: torch `2.15.0+cu132`, safetensors `0.8.0` (transitive via
  transformers/huggingface_hub, NOT declared in v3-m7 `pyproject.toml:14-19`,
  which lists only `torch>=2.9` at `:18`).
- `torch.load(..., mmap=True, weights_only=True)` exists (`inspect.signature`);
  tiny probe round-trip (`ckpt-probe.pt`, 4 tensors) passed.
- `safetensors.torch.save_file/load_file` + `safetensors.safe_open` lazy
  per-tensor probe passed (180 B file, `get_slice` shape without materializing
  other tensors). `torch.distributed.checkpoint` (DCP) exists with
  `FileSystemWriter` and `SerializationFormat::{TORCH_SAVE,SAFETENSORS}` in
  2.15; that is NOT guaranteed at the declared floor `torch>=2.9`, and DCP's
  `.metadata` is pickled, which breaks the `weights_only` guarantee.
- **Format choice (1 line): partitioned `torch.save` part files (≤512 MiB,
  per-tensor entries, name-keyed optimizer state) + `meta.pt` + sha256
  `manifest.json`, loaded per part with `torch.load(mmap=True,
  weights_only=True)` and copied in place tensor-by-tensor; no new
  dependency.** Safetensors-parts and DCP are rejected for v1 (undeclared
  dep / floor + pickle-metadata risk above; safetensors also refuses shared
  tensors, which EMA/tied weights produce, see §2.3); both stay reachable
  via `format_version` if a later change pays the dependency.

Checkpoint size arithmetic (formulas, not measurements): model bytes =
params × dtype width; torch AdamW moments = 8 B/param (2×fp32
`exp_avg/exp_avg_sq`, `adana.py:156-158` shape); AdamW8Bit =
int8 `m`/`v` padded to blocks + fp32 scales (`eightbit.py:101-115`), ≈2
B/param; Muon momentum 4·N_muon + 8·N_adamw-arm; ADana 8·N_all; Flip ternary
12·N_ternary + 8·N_other (`V3-M6-OPTIMIZER.md:9`). Hence, before EMA copy:
600M ≈ 2.4-3.6 GiB (8bit) or 6.0-7.2 GiB (AdamW); 3B ≈ 12-18 GiB (8bit) or
30-36 GiB (AdamW). EMA `model_average` adds one more model-sized copy
(`checkpoint.py:193`).

## 1. Current single-file flow, and where it breaks

### 1.1 Trace

Save (`checkpoint.py:162-270`, callers `trainer.py:532-543` stop-path and
`trainer.py:968-992` periodic/final, journal flushed first at `:971`):

1. Payload dict built at `checkpoint.py:186-211`: keys `version` (=2,
   `VERSION` at `:54`), `step` (completed optimizer steps, `:4-6`),
   `config` (`_plain(dataclasses.asdict(config))` `:189`; `_plain`
   `:321-333` turns `Path`s into strings so `weights_only=True` can read it),
   `model=model.state_dict()` (`:190`), optional `model_average` (`:193`),
   `optimizer=optimizer.state_dict()` (`:194`), `param_names`
   (`_optimizer_names` `:498-505`, name per optimizer slot), `corpus`
   (`:200`), optional `param_clip` (`:203`), `structure` (`:205`), `code`
   (`:208`), `rng` (`:210`; `rng_state()` `:143-152` = torch ByteTensor +
   CUDA states only if CUDA already initialized).
2. Publish under directory `LOCK_EX` (`:218-220`): write tmp beside target
   (`mkstemp` `:221`), `torch.save` (`:225`), fsync file (`:229-230`, helper
   `_fsync_directory` `:63-69`), hardlink-backup `ckpt.pt`+`ckpt.step`
   (`:236-237,273-282`), `os.replace` weights (`:239`) + fsync dir (`:240`),
   then `ckpt.step` tmp+fsync+replace+fsync dir (`:245-251`), rollback
   from backups on any exception (`:252-261`), optional `copy_to` via
   `copy_atomic` (`:265-267`; defined `:72-89`). Cost anatomy matches
   `V3-M7-OPTIMIZER.md:89-92`.

Load (`checkpoint.py:336-443`): shared dir lock (`LOCK_SH` `:362`),
`torch.load(source, map_location="cpu", weights_only=True)` (`:390`) —
**full materialization of the entire payload into a dict before anything is
checked**; v1 pickle refusal named (`:391-396`, converter
`tools/migrate_checkpoint.py:25-44`), corrupt/truncated refusal
(`:397-401`), `version != VERSION` refusal (`:402-408`), `ckpt.step`
mismatch >1 step refusal (`:414-429`). Code drift after read: saved flat
stamp `{tree_sha256, head, dirty}` written by `trainer.py:454-458` (from
`code_identity()` `code_identity.py:223-246`, digest `:195,199-203`) is
compared at `checkpoint.py:366-380`; `load()` defaults
`allow_code_drift=True` (`:336`), `resume.restore` defaults strict `False`
(`resume.py:207`).

Resume (`resume.py:195-289`, called `trainer.py:332-347` after `preflight`
`resume.py:169-192`): `load` (`:211`) → corpus stamp equality
(`corpus_stamp` `checkpoint.py:126-140`, checked `resume.py:214-219`) →
`_changed_config` over `_RESUME_KEYS` (`resume.py:37-138`, compare
`:141-159`, applied `:220-226`) → RNG refusal if absent and
`_draws_randomly` (`resume.py:162-166,227-238`; `restore_rng`
`checkpoint.py:155-159`) → `model.load_state_dict` (`:239`) →
EMA `load_state` (`:240-241`) → clip `load_state` or refusal (`:242-255`) →
`realign_optimizer` (`checkpoint.py:508-574`: slot-index state permuted by
name `:542-573`, name-set mismatch refusal `:522-529`) →
`optimizer.load_state_dict` (`resume.py:268`; AdamW8Bit extra `row{}`
round-trip `eightbit.py:275-294`, RowLR median drift check
`resume.py:276-282`) → cuda-graph lr rebuild (`:269-275`) →
`truncate_journal` append-marker (`checkpoint.py:285-312`, called
`resume.py:287`) → return `checkpoint.step`. Other full-dict consumers:
`warm_start` (`checkpoint.py:446-474`, caller `trainer.py:206`),
`stamp_structure` full load+resave (`checkpoint.py:477-495`),
CLI eval `cli.py:22,177`, preflight `preflight.py:288`. Defaults:
`FILENAME="ckpt.pt"` (`checkpoint.py:57`), `ckpt.step` stamp (`:231`).

### 1.2 Break points at shard scale (9)

- **B1 Load RAM ≥2× file.** `checkpoint.py:390` materializes model+optimizer
  (+average) as CPU tensors; `Checkpoint` retains them (`:430-443`) while
  `resume.py:239` and `:268` copy them into live model/optimizer.
  Peak anonymous RAM ≈ loaded copy + live state (≥ file tensor bytes ×2,
  before `load_state_dict` cast transients). 30-36 GiB 3B checkpoint ⇒
  ≥60-72 GiB demand: OOM/swap on typical hosts. This is the primary break.
- **B2 Save serialization + lock blocking.** One `torch.save` of the whole
  payload (`:225`) under `LOCK_EX` (`:220`) blocks `LOCK_SH` readers
  (`:362`) for the entire multi-GB write+fsync; `copy_to` re-copies the
  whole file (`:265-267` → `shutil.copy2` `:81`).
- **B3 No integrity granularity.** No sha anywhere; a single flipped bit in
  a float tensor loads silently (pickle/zip still parse), a truncated file
  is only detected mid-unpickle (`:397-401`) with no localization.
- **B4 Two-name commit (`ckpt.pt`+`ckpt.step`)** needs hardlink rollback
  (`:236-261`) and a >1-step tolerance hack (`:424`); does not generalize
  to N parts (2N names, pairwise windows).
- **B5 Slot-indexed optimizer dict** (`state:{int:{...}}`) must be fully
  resident to permute by name (`:543-573` mutates the loaded dict);
  partitioning by slot int is meaningless across restarts/reorderings.
- **B6 Heterogeneous state shapes**: int `step` scalars per param
  (`adana.py:156`, `eightbit.py:111`; torch fused-AdamW stores a *tensor*
  step, `V3-M6-OPTIMIZER.md:28` — a format hazard), AdamW8Bit `row{}` extra
  (`eightbit.py:279-283`), EMA views into per-dtype flat buffers
  (`ema.py:61-66`, in-place `load_state` `:160-164`), clip average as an
  *unnamed positional list* (`gradclip.py:223-233`). Any of these breaks a
  naive per-tensor file split (shared storage serialized per part,
  positional lists permuted).
- **B7 Whole-file auxiliary paths**: `stamp_structure` (`:485-491`) and
  `warm_start` (`:457`) both require the full dict; neither streams.
- **B8 No per-rank story.** Nothing rank-guards save today; MTS C6
  (`MTS-H100-ENGINE.md:184`) requires rank0-owned checkpoint; in DDP every
  rank saving the same `ckpt.pt` is the two-process interleave already
  documented at `checkpoint.py:215-217`.
- **B9 No partial/parallel IO.** Single file = single writer, single
  reader stream; no part-level resume of a failed load, no page-cache-only
  (mmap) reads, fsync cost is all-or-nothing per save.

## 2. Sharded format v3

### 2.1 Layout

```
runs/<id>/ckpt/                 # was: runs/<id>/ckpt.pt  (path type changes)
  CURRENT                       # text: "step-<8 digits>\n<artifact_sha256>\n" (canonical:
                                # line 1 is the committed dir name, line 2 the manifest
                                # artifact digest), advisory mirror: ../ckpt.step
  step-00012340/
    manifest.json               # commit marker; visible <=> CURRENT points here
    meta.pt                     # small weights_only payload (see 2.2)
    part-000.pt ... part-K.pt  # dict entry_id -> Tensor, torch.save each
  step-00012300/                # previous committed step (retention = 2, §2.4)
```

**M1 (hash naming).** Artifact hashes are named `artifact_sha256` everywhere:
per-part `parts[].artifact_sha256`, `meta.artifact_sha256`, and the manifest
top-level `artifact_sha256` (also `CURRENT` line 2). `tree_sha256` is reserved
strictly for code-stamp semantics (`manifest.code.tree_sha256`, §1.1) — the
same name previously denoted two different values, so any tool comparing them
would silently compare an artifact hash against a code hash.

**M3 (versioning).** `VERSION` is NOT changed for the sharded layout: it stays
`2` (`checkpoint.py:54`), so the legacy single-file reader and
`tools/migrate_checkpoint.py` (which imports `VERSION`) keep working unchanged.
Sharded vs legacy is detected by presence, not by version: a directory with
`CURRENT` + `manifest.json` ⇒ sharded reader; a regular file ⇒ legacy reader
(§2.5). The sharded layout carries its own constants, distinct from `VERSION`:
`FORMAT_VERSION=1` (manifest `format_version`) and `PAYLOAD_VERSION=3`
(manifest `payload_version`, `meta.pt` `version`); other values are refused
by name (§2.5). `FILENAME` becomes `"ckpt"` (directory) for new saves only;
`load()` dispatches on path type as above.

```json
{"format": "dormouse-sharded-ckpt", "format_version": 1, "payload_version": 3,
 "step": 12340, "world_size": 1, "writer_rank": 0,
 "code": {"tree_sha256": "...", "head": "...", "dirty": false},
 "config_sha256": "<sha256 of canonical plain config JSON>",
 "corpus": {"size": 0, "digest": "..."},
 "meta": {"file": "meta.pt", "artifact_sha256": "...", "bytes": 0},
 "parts": [{"file": "part-000.pt", "artifact_sha256": "...", "bytes": 0, "oversize": false,
   "entries": [{"id": "model:blocks.0.attn.q.weight", "dtype": "bfloat16",
                "shape": [..], "bytes": 0, "sha256": "<tensor bytes>",
                "storage_key": "s0", "storage_offset": 0, "clone": false,
                "targets": ["model:blocks.0.attn.q.weight"]}]}],
 "total_bytes": 0,
 "artifact_sha256": "<sha256 over 'file:artifact_sha256:bytes\\n' sorted, meta+parts>"}
```

Per-part `artifact_sha256` is the load gate; per-entry `sha256` (over the raw
bytes of the stored tensor, §2.3) localizes corruption inside a part and
serves tooling/probes (production load checks the part, §2.4). `config_sha256`
is sha256 of the canonical JSON of the stored plain config dict (`_plain(asdict)`;
same JSON parameters as `code_identity.py:220-222`, but canonicalized over the
stored plain dict, not `code_identity`'s private canonicalizer — prep M4).
Per-entry `storage_key`/`storage_offset`/`clone` are defined in §2.3 (M5).

### 2.2 meta.pt contents (mirrors today's payload keys, `checkpoint.py:186-211`)

`version` (= `PAYLOAD_VERSION`=3, §2.1 M3 — not the legacy `VERSION`=2), `step`,
`config` (plain, via `_plain` `:321-333`), `corpus`, `code`, `structure`,
`param_names` (slot→name order as today `:498-505`, including any `""` sentinel
verbatim), `optimizer_param_groups` (non-tensor hyperparams per group with
`params` replaced by name lists; tensor-valued hyperparams are NOT here —
they are sharded tensor entries, §2.3), `optimizer_scalars`
(`{name: {step, ...non-tensor state}}`, `""` preserved as a key, §2.3),
`optimizer_extra` (any `state_dict()` top-level keys beyond
`state/param_groups`, e.g. AdamW8Bit `row{}` `eightbit.py:279-283` — stored
verbatim plain, reattached on load), `rng` (`torch` ByteTensor, optional
`cuda` list, as `rng_state()` `:143-152`; stays in meta, never enumerated as
entries), `average_meta` (`{decay,start,updates}` split out of `ema.state()`
`ema.py:146-153`), `clip_meta` (the dict-only scalar keys of `clip.state()` —
`{multiple,decay,scaled,calls}` — plus `average_none` flags, §2.3),
`model_scalars` (non-tensor `state_dict` entries). Meta is loaded first and
fully validated before any tensor copy.

### 2.3 Entry enumeration and partitioning rule

Deterministic order (never sorted differently at save vs load): model
`state_dict()` order → average entries in model order → optimizer entries
grouped by `param_names` order, state keys sorted → clip entries in
`clip_names` order. Entry ids: `model:<name>`, `avg:<name>`,
`opt:<param_name>:<state_key>` (name-keyed, fixing B5; slot indices exist
only inside `optimizer_param_groups` names), `grp:<group_index>:<hyper_key>`
for tensor-valued group hyperparams, `clip:<clip_name>`.

- **Tensor step / int step.** A tensor-valued optimizer `step` (torch AdamW,
  `V3-M6-OPTIMIZER.md:28`) is sharded verbatim as tensor entry
  `opt:<name>:step` — no dtype/shape-altering int conversion. An int `step`
  (custom arms) stays an int in `optimizer_scalars` (ADana recovers its global
  `t` from these ints; they round-trip exactly, unwrapped). Any other
  non-tensor state value → `optimizer_scalars`; tensor → entry.
- **`""` sentinel preserved.** `_optimizer_names` emits `""` for unmapped
  params (`checkpoint.py:504`). The planner preserves `""` verbatim as the
  param-name component / dict key (entry id `opt::<state_key>`,
  `optimizer_scalars[""]`) — it is not refused and not remapped. Only a
  genuine entry-id collision (two slots both `""` with the same state key)
  refuses, by name, instead of silently overwriting.
- **Tensor group hyperparams sharded as tensors.** A tensor-valued group
  hyperparam (cuda-graph `lr` tensor, `resume.py:273-275`) becomes a
  `grp:<group_index>:<hyper_key>` tensor entry, sharded verbatim like any
  tensor entry — never demoted to a scalar in meta. Non-tensor hyperparams
  stay in `optimizer_param_groups`. On load the tensor is restored into
  `param_groups` before the cuda-graph lr rebuild (`resume.py:269-275`).
- **Entry sha256 is bf16-safe raw-byte hashing.** Per-entry `sha256` is over
  the raw bytes of the stored tensor:
  `sha256(t.detach().contiguous().untyped_storage())` — never via numpy
  (bf16 has no numpy dtype). Hashing is post-clone: a cloned tensor hashes
  its stored clone bytes, which equal the source view's logical bytes.
- **M2 clip enumeration (source = clip dict's own keys, not `param_names`).**
  `save()` receives only `clip.state()` (`gradclip.py:223-233`, verified via
  `git show wt/v3-m7-trainer:.../checkpoint.py` `save()` payload
  `param_clip=clip`): its own keys are `{multiple, decay, average, scaled,
  calls}` — the scalar keys are dict-only entries → `clip_meta`; `average` is
  a positional `list[Tensor|None]` carrying no names. Tensor items become
  `clip:<clip_name>` entries (`None` → no entry, `average_none` flag set).
  `clip_names` is supplied by the trainer from the live clip's parameters
  (requires-grad params in model order, `trainer.py:232-237`) — the live
  `PerParamClip` never reaches `save()` today, so the planner signature must
  take `clip_names` explicitly. Validation rule: refuse by name if
  `clip_names` is absent while `average` is present, if
  `len(clip_names) != len(average)`, on duplicate names, or if a clip name is
  not a model `state_dict` key. Count mismatch vs `param_names` is explicitly
  NOT a refusal and `param_names` is never the baseline: clip count covers
  requires-grad model params, optimizer slots are group-ordered and may
  cover a different set (e.g. frozen params are clipped but not optimized).
  Positional lists are not stored, fixing B6.

- **Next-fit bin packing, tensors never split**: accumulate entries in
  order into the current part (`dict` for one `torch.save`); close the
  part when the next entry would exceed `ckpt_shard_bytes` (default
  512 MiB), charging each entry its stored bytes plus a per-entry reserve
  (2048 B) and a per-part reserve (64 KiB) — the bound is computed
  post-clone-collapse (below), never from source-view `nbytes` alone. A
  single entry larger than budget gets its own part with `oversize: true`
  (e.g. a huge embedding). Deterministic: same state ⇒ same parts, which
  the equivalence probe (§3) relies on. Tensor slicing across parts is
  explicitly NOT-DONE (§5) — padded int8 layouts (`eightbit.py:108-115`)
  and block alignment make it unsafe to improvise.
- **M5 shared-storage rule (mandatory; fixing B6)**: the planner enumerates
  tensors by storage identity — group key `(device, untyped_storage().data_ptr())`
  in memory (skip `numel==0`), and records in the manifest per entry a logical
  `storage_key` (`s<i>`, assigned per distinct source storage in enumeration
  order; a raw pointer is not stable across runs) plus `storage_offset`
  (`tensor.storage_offset()`). Loader reconstruction uses this map: entries
  sharing a `storage_key` with `clone: false` in the same part are views of
  one stored storage (reconstruct one storage, slice by offset); `clone:
  true` entries are stored as independent clones and loaded by bytes only
  (the live EMA/model objects already hold the shared flat buffers —
  `ema.py:160-164` copies in place — so resume reconstruction is by copy,
  while standalone/tooling reconstruction follows `storage_key`+offset).
  Clone marking: every entry of a storage group spanning >1 part, and every
  entry whose storage is a lone view of a larger storage, is `clone: true`
  (`detach().clone()`, contiguous slice bytes); `clone: false` only when
  same-part entries exactly partition that storage. Size bound is computed
  post-clone-collapse: after exact-alias collapse, a `clone: true` entry is
  charged its full `nbytes`, a `clone: false` same-part storage group is
  charged once for the whole storage — probe: one 10-element view of a
  4 MiB flat buffer saved uncloned wrote a 4,195,881-byte file, cloned
  1,577 bytes, so `nbytes`-only packing would understate a part by ~4 MiB
  and breach the 512 MiB bound (EMA `model_average` is exactly this case:
  one storage per dtype, `ema.py:61-66`). Exact aliases (same storage +
  offset + shape + stride, e.g. tied embed/head) are stored once: manifest
  entry lists all `targets`, loader copies the canonical tensor into each
  target while the part is resident.
- **Writer rank**: v1 only rank0 writes parts (MTS C6,
  `MTS-H100-ENGINE.md:184`; `world_size`/`writer_rank` recorded,
  `writer_rank != 0` writer refuses loudly). This deliberately narrows
  MTS §5.1 "`each rank writes only its own shard`" (`:269-270`), which
  presumes FSDP-sharded state the engine does not have (DDP replica =
  rank0 canonical is the §3/C6 design). Partitioned multi-writer save is
  NOT-DONE until a distributed trainer exists (§5).

### 2.4 Atomic commit protocol and crash windows

Generalizes the proven single-file pattern (`checkpoint.py:212-251`,
MTS §5.1 `MTS-H100-ENGINE.md:260-273`):

1. Create `.ckpt.tmp-<pid>-<step>-<rand>/` in the same parent dir; write
   parts + `meta.pt`; fsync each file; compute per-part `artifact_sha256` by
   streaming read-back (1 MiB chunks, cf. `corpus_stamp`
   `checkpoint.py:134-139`); per-entry `sha256` computed source-side during
   enumeration (§2.3 raw-byte rule; deferring it to the writer is the T2
   option costed in §5).
2. Write `manifest.json` in tmp dir, fsync it + tmp dir; `os.rename` tmp
   dir → `step-<step>/` (target must not exist; a same-step orphan from a
   crashed attempt is removed first, under the publish lock); fsync parent.
3. Publish: write `CURRENT.tmp` (`step-<8 digits>\nartifact_sha256\n`), fsync, `os.replace`
   → `CURRENT`, fsync parent dir; then advisory `ckpt.step` mirror
   (same dance as `:245-251`) — loaders trust `CURRENT`+manifest, a stale
   mirror is logged, not refused (replaces `:424-429` pair-check, B4).
4. Retention: delete committed step dirs older than the previous one
   (keep 2), fsync parent. Deletion is garbage; `CURRENT` never points
   at a dir being deleted.
5. Locking: `LOCK_EX` on the run dir held only for steps 2-4 (publish);
   part writing to the unique tmp dir needs no lock, and committed step
   dirs are immutable, so loaders never block on an in-progress save
   (fixing B2). Loader takes `LOCK_SH` only to snapshot `CURRENT`
   (retaining today's `:339-341` race rationale), then streams unlocked
   — immutability makes the snapshot safe.

| Window | Crash point | Observable state | Loader behavior |
|---|---|---|---|
| W1 | during part/meta write | `.ckpt.tmp-*` orphan, `CURRENT` untouched | previous step loads; next save (under publish lock) deletes stale tmp dirs |
| W2 | after dir rename, before `CURRENT` swap | complete but unreferenced `step-<N>/` | ignored; overwritten by retry of same step |
| W3 | during `CURRENT` replace | atomic replace: old or new pointer, both fully fsynced dirs | loads old or new step, both consistent |
| W4 | after `CURRENT`, before `ckpt.step` | mirror one step stale | proceeds, manifest authoritative |
| W5 | during retention delete | partial old dir, `CURRENT` unaffected | loads `CURRENT`; rest garbage-collected next save |
| W6 | power loss | renames without following dir fsync may vanish | every rename is followed by dir fsync (files fsynced before publish), matching `:63-69,240,251`; remains the residual hardware risk (§4 D8) |

On any save failure before step 3 completes, nothing is published and the
previous `CURRENT` is byte-identical (the property tested today at
`test_checkpoint.py:111-141`, now structural — no hardlink rollback needed).

### 2.5 Load streaming, version strategy, single-card compatibility

Load protocol (all refusals are `LoudError` naming the artifact, in the
house style of `checkpoint.py:351-408`):

- L1 Snapshot `CURRENT`; parse manifest (bad JSON / missing field ⇒ refuse);
  recompute manifest `artifact_sha256` from part+meta `file:artifact_sha256:bytes`
  lines, compare with `CURRENT` line 2; refuse on
  `payload_version != PAYLOAD_VERSION (3)` / `format_version != FORMAT_VERSION (1)`
  naming the converter (§2.5) — before touching weights. (`VERSION`=2 is the
  legacy file constant and plays no part in sharded detection, §2.1 M3.)
- L2 Verify `meta.pt` `artifact_sha256`, load it (`weights_only=True`); run today's
  pre-mutation identity checks on meta: corpus (`resume.py:214-219`),
  `_changed_config` (`:220-226`), code drift with the caller's
  `allow_code_drift` policy (`resume.py:207` strict default;
  `checkpoint.py:366-380`), RNG presence (`resume.py:227-238`).
- L3 Per part, in manifest order: verify part `artifact_sha256` (streaming, bounded
  RAM), then `torch.load(part, map_location="cpu", weights_only=True,
  mmap=True)` and copy each entry in place —
  model: `target.copy_(src)` per target name (shape/dtype checked against
  manifest, mismatch ⇒ refuse naming entry); optimizer: populate
  `optimizer.state[param]` per param from its named entries + meta scalars,
  then apply `optimizer_param_groups` hyperparams and `optimizer_extra`
  via the per-optimizer load hook (AdamW8Bit `row{}`:
  `eightbit.py:286-294` semantics); EMA: `average[name].copy_(src)`
  in place, preserving flat-buffer kernel identity (`ema.py:160-164`);
  clip: assign device copies into `average[i]` by `clip_names` order +
  `clip_meta` scalars; tensor group hyperparams (`grp:` entries) restored
  into `param_groups` verbatim before the cuda-graph rebuild.
  `del` the part dict after each part. Live extra RAM ≤ largest part's
  page-cache/mmap footprint (evictable, not anonymous heap) + one staging
  tensor copy; the full payload is never resident (fixing B1, B7 —
  `warm_start` gets the same streaming iterator with today's
  missing/exception rules `checkpoint.py:458-474`).
- L4 Completeness: entry set seen == manifest entry set == expected set
  derived from live model/optimizer (missing/extra ⇒ refuse before
  returning; mirrors `warm_start` refusals). Then existing post-load steps
  unchanged: `realign_optimizer` becomes unnecessary on the name-keyed
  path (kept for legacy v2), cuda-graph lr rebuild (`resume.py:269-275`),
  RowLR restore (`:278-282`), `truncate_journal` (`:287`).

Optimizer adapters are the delicate part: bypassing
`optimizer.load_state_dict` (which would re-materialize) requires proving
per-optimizer equivalence to it — anchor tests per arm (torch AdamW,
AdamW8Bit loop/batched, Muon/Flip/ADana arms) comparing streamed restore
vs legacy full-dict restore bitwise, including `row{}` and tensor-step
cases (§5 T3 gate).

**Compatibility.** Single-card is the degenerate case, not a separate path:
`world_size=1`, rank0 writes all parts; a <512 MiB checkpoint is exactly
`meta.pt + part-000.pt + manifest.json` (still a directory — explicit:
a v3 dir path passed where a file is expected, or vice versa, refuses
naming the dispatch rule). Detection is by presence, not version (M3):
dir + `CURRENT`/`manifest.json` ⇒ sharded; regular file ⇒ legacy. Legacy
v2 `ckpt.pt` files remain **readable** by a retained legacy reader
(`load()` file dispatch, today's `_read_checkpoint`
`checkpoint.py:384-443` + resume path unchanged, still refusing
`version != VERSION` at `:402-408`); **new saves are always sharded**
(single writer — no runtime format switch, Blueprint R8
`ENGINE-V3-BLUEPRINT.md:163-167`), while `VERSION` itself stays `2`.
`tools/migrate_checkpoint.py` **migrate command unchanged**: same CLI,
flags and `VERSION`-based v1→v2 behavior (`:21,25-44`); the sharded
converter is invoked by that same command on a v2 file (no new tool, no
new command): operator-run, loads the old file fully (prints its byte
size / RAM warning first — B1 applies to the tool, not the trainer),
writes v3 via §2.4 into a tmp dir, verifies every entry streamed-back
with `torch.equal` against the source dict, keeps the v2 file as
`ckpt.v2.pt` sidecar, publishes. World-size change across
resume is refused in v1 (manifest `world_size` must equal live world,
per MTS §5.1 `:271-272`); draw-slice data equivalence for world-change
resume is MTS §6 (`:319-331`) work, NOT-DONE here. `copy_to`
(`trainer.py:987-991`) is refused for sharded save in v1 (whole-tree copy
doubles disk; retention-2 replaces its purpose) — NOT-DONE §5.

## 3. Resume equivalence: definition and acceptance probe

**Definition.** A sharded resume is equivalent iff, at the restore instant:
(1) every model/optimizer/EMA/clip tensor is bitwise equal to the
uninterrupted run's tensors at that step (`torch.equal` per tensor;
production integrity rests on part `artifact_sha256` + entry metadata, the probe
proves bitwise-ness in-process); (2) all scalars/counters continue exactly:
`step` (completed steps, `checkpoint.py:4-6`), per-param optimizer `step`
(meta), EMA `updates`, clip `scaled/calls` (`gradclip.py:231-232`), journal
boundary via `truncate_journal` (`checkpoint.py:285-312`); (3) RNG streams
continue: `rng` restored before the first resumed step
(`resume.py:238`, `checkpoint.py:155-159`), and data windows are a pure
function of `(seed, step)` (`MTS-H100-ENGINE.md:320-321`) so step-keyed
batch identity plus corpus stamp (`resume.py:214-219`) pins the data;
(4) code stamp semantics unchanged: drift policy is the caller's
(`checkpoint.py:366-380` vs `resume.py:207`), no new acceptance.

**Acceptance probe** (persistent test, CPU; tiny model `layers=1,d=16` as
`test_checkpoint.py:32-41`, tiny corpus as `:44-75`, `threads≤2`):

- Run A (uninterrupted): K+M = 9 steps, fixed seed, record per-step loss
  and batch-id hash; snapshot all tensors + optimizer state + EMA + clip.
- Run B (split): K=5 steps → sharded save → fresh model/optimizer/EMA/clip
  objects → `restore` → M=4 steps on the same `(seed, step)` windows.
- Gates: restored-at-5 tensors `torch.equal` to Run A at 5 (max abs diff
  exactly `0.0` — CPU eager with identical windows/RNG must be bitwise; any
  nonzero diff is a FAIL, no tolerance); per-step losses for steps 5-8
  exactly equal (`==`); journal contains steps 0-8 each once with one
  `resume` marker (§1.1). Arms required: torch AdamW, AdamW8Bit, and one
  run with EMA+clip enabled and one with `loop_depth_sampling` (the RNG
  refusal path `resume.py:227-238`) — these are exactly the states that
  silently reset today (`resume.py:242-255`).
- GPU/distributed tolerance (when that path exists): MTS §0.2
  (`MTS-H100-ENGINE.md:52`): bitwise at restore + ≤1e-6 relative loss
  divergence over first 10 steps post-resume + ≤0.02 absolute paired delta
  over 200 steps (the Blueprint paired gate). Long-horizon bitwise on GPU
  is unreachable by construction (atomics/stochastic rounding, `:52`) and
  is not claimed.

## 4. Fault drills (design; each is a named test, pass criteria exact)

| # | Drill | Injection | Expected (all must hold) |
|---|---|---|---|
| D1 | Kill-one-rank mid-step (distributed; single-card analogue: `SIGKILL` trainer mid-step) | kill rank r during step | heartbeat stale >3× ckpt interval (`MTS-H100-ENGINE.md:287-290`) ⇒ survivors **abort-all** with `LoudError`, never step on N−1 ranks (`:54,299-305` — continuing is FAIL by definition); journal ≤ last committed manifest; restart resumes and passes §3 |
| D2 | Kill mid-save at each window W1-W3 | test-helper subprocess patched to die in part write / after dir rename / during `CURRENT` replace (monkeypatch pattern as `test_checkpoint.py:130,641-646`, in `tests/` helpers only) | `CURRENT` still loads previous step bitwise; no `CURRENT` pointing at incomplete dir; tmp orphans cleaned by next save |
| D3 | Corrupt part (sign-flip / single bit) | flip one byte inside `part-001.pt` tensor payload, size unchanged | sha mismatch ⇒ `LoudError` naming part + expected/actual, before copying that part's entries and before any training step (§2.5 L3). Negative control: same flip in today's v2 file loads silently — the drill exists to make that regression impossible |
| D4 | Partial write | truncate a part to 60% (cf. `test_checkpoint.py:156-167`) | size/sha refusal naming the part; previous step still loadable via explicit rollback (operator edits `CURRENT` back one step, documented — never automatic fallback) |
| D5 | Manifest/meta corruption | flip manifest JSON byte; separately flip `meta.pt` byte | `artifact_sha256` / meta-sha refusal at L1/L2 with zero mutations to model/optimizer (identity checks precede copies) |
| D6 | Structural mismatch | delete a part; add an unlisted part; `CURRENT` step ≠ manifest step; world_size mismatch | each refused by name at L1/L4 (MTS §5.1 refusal list `:270-273`); no silent skip, no load of a listed-only subset |
| D7 | Kill mid-load | `SIGKILL` during streaming restore | `CURRENT` unchanged (load writes nothing); restart restores same step; freshly built model discarded with process |
| D8 | Power loss | — (hardware drill NOT-DONE) | argued from W6 fsync ordering + tested fsync/rename order in unit drills; a VM power-cut drill is future evidence, not claimed here |

Save-failure abort semantics (multi-rank future): any rank's part/hash
failure sets the boundary commit flag (allreduce-min device tensor, the
C3/C8 pattern `MTS-H100-ENGINE.md:181,186`) ⇒ all ranks raise `LoudError`,
rank0 does not publish. Single-card: exception propagates, tmp dir removed,
previous `CURRENT` intact.

## 5. Task breakdown (atomic, ordered; LOC = src estimate, tests extra)

| # | Task | Files | LOC | Gate (exact command/result) |
|---|---|---|---|---|
| T1 | Schema + planner: manifest dataclasses/JSON, entry enumeration (name-keyed optimizer incl. `""` sentinel + tensor-step-verbatim + tensor `grp:` hyperparams, clip from clip dict's own keys + supplied `clip_names`, scalars split), alias/shared-storage detection (`storage_key`/offset, clone marking, post-clone-collapse bound), next-fit partitioning. Pure, no IO publish. | `train/checkpoint.py` | ~210 (190-240) | `pytest tests/test_sharded_ckpt.py -k plan` — deterministic parts/entries for tiny model + fake shared-storage tensors; ruff+mypy clean |
| T2 | Writer: parts+meta write, entry+part sha256, tmp-dir→`step-<N>`→`CURRENT` publish (§2.4), retention-2, lock scoping, `writer_rank` guard, `copy_to` refusal | `train/checkpoint.py`; caller audit `cli.py:177`, `preflight.py:288` | ~220 | round-trip vs §3 constants; failed-save drill D2 unit form (patch `torch.save` to die on part 2 ⇒ previous `CURRENT` loads, cf. `test_checkpoint.py:111-141`); orphan-cleanup test |
| T3 | Streaming reader + adapters: L1-L4 (§2.5), model/EMA/clip copy-in-place, per-arm optimizer populate incl. AdamW8Bit `row{}`, tensor-step, completeness; legacy `realign` bypassed only on v3 | `train/checkpoint.py`, `optim/eightbit.py` (hook only if needed) | ~300 | per-arm anchor: streamed restore `torch.equal` vs legacy full-dict restore (AdamW, AdamW8Bit, Muon/Flip arm); structural RAM test — iterator proves ≤1 part resident; drills D3-D6 |
| T4 | Integration: `resume.restore` shared pre/post-checks for v2/v3 readers (no duplicated identity logic), `preflight` dir-aware, trainer call sites (`trainer.py:206,331,532,972`), `warm_start` streaming, `ckpt.step` advisory | `train/resume.py`, `train/trainer.py`, `train/checkpoint.py` | ~150 | existing `test_checkpoint.py` green unmodified except FILENAME expectations enumerated in-diff; resume identity tests (§3 arms) |
| T5 | Equivalence probe (§3) as persistent tests + tiny manual probe script output filed | `tests/test_sharded_resume_equivalence.py` | ~150 (tests) | CPU: max diff `0.0`, losses `==`, journal exactly-once; report command + counts |
| T6 | Fault drills D2-D7 as tests (CPU subprocess helpers in `tests/`) | `tests/test_sharded_faults.py` | ~200 (tests) | each drill's §4 criteria; D3 negative control vs v2 documented |
| T7 | Legacy path hardening: retained v2 reader dispatch, `migrate_checkpoint.py` v2→v3 mode with streamed verify + `.v2.pt` sidecar | `train/checkpoint.py`, `tools/migrate_checkpoint.py` | ~120 | v2 fixture (tiny, existing test helper) converts, loads bitwise-equal, original preserved; v1/v3-unknown refusals by name |
| T8 | Docs/OpenSpec `sharded-checkpoint-resume` (MTS phase 5d, `MTS-H100-ENGINE.md:417`) + blueprint pointer | `openspec/`, research note | — | `openspec validate --all --strict` (Blueprint gate) |

T1 LOC note (2026-12-13 revision): the earlier ~180 estimate is optimistic;
prep measures ~210 (190-240) src lines. Option: defer per-entry sha256 to the
T2 writer (~180-200 for T1) — trade-off: T1 tests then cannot pin entry
shas and the writer must hash while writing parts (still source-side, never
numpy), while this design keeps entry sha in the planner so §2.4/§3 pin it.

Order: T1→T2→T3→T4→T5→T6→T7→T8. T5/T6 may interleave with T3/T4 but tick
only on their own gates. Heartbeat (§4 D1 mechanics), partitioned
multi-writer save, and distributed abort-all (T9, future) are **blocked**
on a distributed trainer existing (none in v3-m7 `trainer.py` today);
the hooks are the `writer_rank`/`world_size` manifest fields and the
injectable boundary commit callable — design only, no speculative code.

**NOT-DONE list (explicit):** tensor slicing across parts (oversize
single-entry parts instead); multi-rank partitioned write + heartbeat
implementation; safetensors/DCP parts; per-entry production re-hash on
load (part sha is the gate, entry sha is for tooling); hash-while-write
single-pass save (read-back hashing accepted, ~2× save IO at 3B scale);
threaded/async part writing; retention >2 or GC tooling beyond
next-save cleanup; sharded `copy_to`; world-size-change resume; partial
subset loads (warm-start still loads all entries, streaming); power-loss
hardware drill D8; FSDP/DTensor state sharding.

**Top risks:** (1) per-optimizer adapter divergence from
`load_state_dict` semantics (mitigated by T3 anchors, incl. `row{}` and
tensor-step); (2) EMA shared-storage + clip positional-list misalignment
(mitigated by clone-if-cross-part rule + named clip entries + L4
completeness); (3) 2× IO from hash-then-load at 30+ GiB (accepted v1,
boundary-only op; upgrade path is safetensors parts under a new
`format_version`); (4) `mmap` availability/behavior at the `torch>=2.9`
floor — feature-detect `torch.load` signature at import and refuse
sharded load loudly if unsupported (never silently full-load).

## Revision note — 2026-12-13 (T1 prep mismatches)

- **CURRENT format** (§2.1 layout, §2.4 step 3, prep §4): canonical is
  `step-<8 digits>\n<artifact_sha256>\n`. Line 1 is exactly the committed directory
  name (zero-padded to 8), line 2 is the manifest's
  `artifact_sha256`, and the text ends with a newline. The bare `step` spelling and
  prep §4's `tree_sha256` are corrected; `current_text()` in `checkpoint.py` is the one
  implementation.

Docs-only revision per `train/research/WAVE2-SHARD-T1-PREP.md` (§7) plus the
tensor-step/sentinel/tensor-lr/bf16-sha items; schema/format sections only.

- **M1** (§2.1, §2.4, §2.5): artifact hash renamed to `artifact_sha256`
  (per-part, `meta`, manifest top-level, `CURRENT` line 2); `tree_sha256`
  retained only for code-stamp contexts (`code.tree_sha256`, §1.1).
- **M2** (§2.2, §2.3): clip enumeration source is the clip state dict's own
  keys (`clip.state()`: scalars → `clip_meta`; positional `average` → `clip:<clip_name>`
  entries, `None` → flag). `clip_names` supplied by trainer (requires-grad
  model order); validation vs `clip_names` stated, mismatch vs
  `param_names` explicitly not a refusal / never the baseline.
- **M3** (§2.1, §2.2, §2.5): `VERSION` stays 2 (not bumped); sharded detected
  by `CURRENT`/`manifest.json` presence; legacy single-file reader preserved;
  separate `PAYLOAD_VERSION=3` / `FORMAT_VERSION=1`. Migrate command unchanged
  (same CLI/flags; v2→v3 via that command).
- **M5** (§2.1 schema, §2.3): planner enumerates by storage identity; manifest
  records per-entry `storage_key` + `storage_offset` (+ `clone`); loader
  reconstructs same-part shared storages by that map, clones load by bytes;
  size bound computed post-clone-collapse. Probe: 4,195,881 B uncloned view
  file vs 1,577 B cloned.
- **Tensor-step / sentinel / tensor-lr / bf16-sha** (§2.2, §2.3, §2.5 L3):
  tensor `step` sharded verbatim (no int conversion); int `step` stays scalar;
  `""` param-name sentinel preserved as opt-part dict key; tensor `lr`
  hyperparams sharded as `grp:` tensor entries, not scalars; entry sha256 =
  sha over raw stored-tensor bytes (`contiguous().untyped_storage()`), bf16-safe.
- **LOC honesty** (§5 T1): estimate updated ~180 → ~210 (190-240); entry-sha
  deferred-to-T2 option recorded with trade-off.

## T1 verification (RE-DEBUGGER B, scope/legacy) 2026-12-13

PASS B-sharded-t1
- Scope: `checkpoint.py` (M) + `tests/test_sharded_checkpoint.py` (new) only; other dirty files are parallel agents: `dist.py`, `graph.py`, `tests/test_dist_t1.py`, `openspec/`, `research/DTYPE-LEDGER.md`, `tests/test_cli_lazy_dispatch.py`, `tests/test_fp4dx_split.py`, `v3/*`.
- LOC: Δ=205 added non-blank/non-comment lines (whole-file method 671-468=203), ≤212; 3420+205=3625 < 3633 (3420+203=3623).
- Legacy: AST of `save`/`load` identical HEAD vs new (no diff hunk inside either); `VERSION = 2` assignment unchanged.
- VERSION: read/write sites unchanged; `tools/migrate_checkpoint.py` still imports `VERSION`; new `PAYLOAD_VERSION=3`/`FORMAT_VERSION=1` only.
- Imports: stdlib additions only (`Mapping`, `Sequence`, `NoReturn`); no new third-party.
- ruff check + format --check clean; mypy `checkpoint.py` clean; full-src residual = `cli.py:173` (1 error).
- Host sync: none in added lines (`.item/.cpu/.tolist/.numpy/synchronize/float()` absent; metadata ops only).
- Tests: new file only; no existing test weakened.

## T1 verification note - 2026-12-13 (independent re-debug)

Scope: uncommitted T1 diff in `wt-v3`: `src/dormouse_train/train/checkpoint.py` (595→827; `git diff --numstat` = 234 added, 2 deleted, the 2 removed lines are imports only) and new `tests/test_sharded_checkpoint.py` (434 lines, 16 tests). Read-only on wt-v3; probes in `/tmp/opencode`, CPU threads 2.

Confirmed by probe:
- `VERSION=2` unchanged (`checkpoint.py:55`); no diff hunk touches `save()` (`:395`) or `load()` (`:588`); legacy save/load round-trip pinned by `test_legacy_v2_payload_is_unchanged`.
- Entry order: model `state_dict` order → average in model order → optimizer by `param_names` with sorted state keys → `grp:` tensor hyperparams → clip in `clip_names` order. Reversed optimizer `state` insertion order gives an equal plan and equal manifest JSON.
- Exact aliases collapse to one entry carrying all targets (tied embed/head and a shared buffer); `storage_key` is run-local `s<i>`. The prep byte probe reproduces exactly with a bare-tensor `torch.save`: 10-element view of a 4 MiB buffer = 4,195,881 B uncloned vs 1,577 B cloned; the planner marks that lone view `clone=True`. Same-part full cover stays `clone=False`; cross-part and partial cover clone.
- Next-fit: fixture packs `[3,1,1]`, single oversize entry gets its own `oversize` part, empty state has zero parts, exact-boundary case is oversize.
- Tensor `step` and tensor group `lr` sharded verbatim; int step and float/bool/str/int/None scalars split exactly into `optimizer_scalars`; nested values refused. `""` sentinel preserved as scalar key and entry-id component.
- Manifest JSON round-trips; `format_version=1`, `payload_version=3`, `meta={file, artifact_sha256: None, bytes: None}`; `code.tree_sha256` stays distinct from `artifact_sha256`.
- `pytest tests/test_sharded_checkpoint.py tests/test_checkpoint.py -q` → 46 passed (16 + 30) in 5.01 s.

Open findings (file:line into wt-v3, severity):
- MEDIUM `checkpoint.py:255-262`: two `""` slots with the same tensor state key emit two entries with the same id (`opt::exp_avg`, probed). §2.3 requires refusing a genuine entry-id collision; a loader keyed by id would keep only one.
- MEDIUM `checkpoint.py:255,271`: no slot-range or partition validation (prep §1, §8 test 7). Optimizer `state` slots ≥ `len(param_names)` are silently dropped (state loss); `names[int(slot)]` raises `IndexError` for a positive out-of-range group slot and silently maps a negative slot to the last name.
- LOW `checkpoint.py:365`: `optimizer_extra` is stored verbatim, not `_plain`; a `Path` (probed) or tensor there makes `meta.pt` unloadable under `weights_only=True`. eightbit `row{}` is int/float today, so latent.
- LOW: no `CURRENT` line helper; prep §4 assigns "manifest dict + CURRENT line helper" to T1 and §2.1 defines the text. Also §2.1 says `"step-<N>\n<artifact_sha256>\n"` while prep §4 says `step\n<manifest tree_sha256>`; settle the format before T2.
- INFO `checkpoint.py:324`: per-entry `sha256` is left `""` (the deferred-to-T2 option in §5), so T1 tests cannot pin entry hashes.
- INFO `checkpoint.py:332-350`: packing runs on source `nbytes` before clone marking, while §2.3 says the bound is computed post-clone-collapse. Still safe (a clone stores exactly `nbytes`; a same-part storage group is charged ≥ its storage bytes; full-cover probe: file 2,295 B vs 16 KiB of reserves), but align the wording or reorder the passes.

Verdict: ISSUES (two medium schema/validation gaps); no correctness failure in the verified paths.

## T1 LOC/scope re-verify (harness measure) 2026-12-13
- LOC (`compare_engines.measure`, non-blank/non-comment): HEAD b6d0b96 checkpoint.py 468 → worktree 677 code lines; Δ=+209 vs cap 212 → PASS, margin 3.
- Paired total: `compare-validate-dtype2.json` (18:31:45) already counts checkpoint at 677 (file mtime 18:31:31), so no extra Δ: 3923 vs old 3633 → FAIL, margin -290 lines (adding Δ again would double count: 4132, -499).
- Scope: T1 = `checkpoint.py` + `tests/test_sharded_checkpoint.py` (new); separate parallel-shard dirt: `dist.py`, `graph.py`, `tests/test_dist_t1.py` (plus unrelated untracked `v3/`, `openspec/`, `tests/test_cli_lazy_dispatch.py`, `tests/test_fp4dx_split.py`, `research/DTYPE-LEDGER.md`).
- Host sync: 0 matches of `float(`, `.item()`, `torch.cuda.synchronize`, `.to("cpu")` in the 239 added lines (whole file also 0).
- Verdict: T1 LOC PASS (209 ≤ 212); paired-total gate FAIL at -290, unchanged by T1 (its Δ is already inside 3923).

## T1 semantic re-verification (re-debug C, fixes) 2026-12-13

Scope: uncommitted T1 in `wt-v3` (`checkpoint.py`, `tests/test_sharded_checkpoint.py` 22 tests; CPU threads 2; own fixtures in `/tmp/opencode/probe_reverify_t1.py`). Read-only on wt-v3.

- PASS item 1 (duplicate ids / aliases): two `""` slots with the same tensor state key raise `LoudError` naming both slots (`checkpoint.py:262-263`); exact aliases still collapse to one entry carrying both targets (`model:a`+`model:b`, and a model/optimizer alias `model:a`+`opt:p:exp_avg`).
- PASS item 2 (slot validation): state slot `>= len(param_names)` and negative state slot refuse (`checkpoint.py:251-252`); over-range and negative group slots refuse (`:253-256`); no silent drop, no `IndexError`, no name remap. Residual (minor): a float group slot `0.5` is silently truncated by `int()` (`:253,278`) and maps to slot 0.
- PASS item 3 (`optimizer_extra`): `_plain` at `checkpoint.py:383` turns `Path` into `str` (`Path("run")` → `"run"`, absolute kept); `torch.save(meta)` + `torch.load(weights_only=True)` round-trips.
- PASS item 4 (`current_text`): `checkpoint.py:203-204` returns exactly `step-<8 digits>\n<artifact_sha256>\n` (`step-00000007\nabc\n`, `step-00012340\n<64 hex>\n`). Docs: design §2.1:150 and §2.4:332 agree; prep §4:112 agrees on the line shape, but prep §4:105-106,114 still name the artifact hash `sha256`/`tree_sha256` — the revision note above says prep §4 is corrected, and the file is not.
- Tests: `pytest tests/test_sharded_checkpoint.py tests/test_checkpoint.py -q` → 52 passed (22 + 30) in 5.41 s.

Verdict: PASS on all four required semantics; two residuals (float group slot coercion, prep §4 naming) are documentation/robustness only, not state loss.
