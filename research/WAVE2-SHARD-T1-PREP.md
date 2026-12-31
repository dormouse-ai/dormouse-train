# WAVE2 sharded checkpoint T1 prep: schema + planner implementation map (READ-ONLY)

Status: PREP ONLY. No engine code changed. Sources: `train/research/WAVE2-SHARDED-CKPT-DESIGN.md`
(T1 at §5:404, format §2) and current code at ref `v3-m7-trainer` (`def16da`) via
`git show v3-m7-trainer:...`: `src/dormouse_train/train/checkpoint.py` (574 lines),
`resume.py` (289), `ema.py`, `gradclip.py`, `trainer.py`, `optim/{eightbit,adana,muon,flip}.py`,
`code_identity.py`, `tests/test_checkpoint.py`. Line anchors below are into that ref.
Two CPU probes run in `train/.venv` (torch 2.15.0+cu132): tiny-model state shapes and
`torch.save` view serialization (results inline).

## 1. Enumeration source in current `save()` (name-keyed source of truth)

`save()` (`checkpoint.py:162-270`) builds one payload dict (`:186-211`) and `torch.save`s it
(`:225`). The planner enumerates exactly the tensor-bearing parts of that dict, in this order:

| Section | Source in `save()` | Shape today | Planner entry id |
|---|---|---|---|
| model | `model.state_dict()` `:190` | ordered dict name→Tensor (buffers included); tied `embed.weight`/`head.weight` both present, distinct objects, same storage+offset+shape+stride (probe, tiny model) | `model:<name>` |
| average | `average` arg `:170,:193`, caller passes `average.state()` (`trainer.py:540,980`, only when `updates>0`) | `{decay,start,updates,model:{name:Tensor}}` (`ema.py:146-153`); values are views into one flat buffer per dtype (`ema.py:59-66`) | `avg:<name>` |
| optimizer | `optimizer.state_dict()` `:194` | `{state:{slot:int→{key:val}}, param_groups:[{params:[slot],...hyper}], +"row":{...}}` (eightbit only, `eightbit.py:275-283`) | `opt:<param_name>:<state_key>` |
| clip | `clip` arg `:171,:203`, caller passes `clip.state()` (`trainer.py:541,981`) | `{multiple,decay,average:[Tensor-or-None...],scaled,calls}` (`gradclip.py:223-233`) — **positional**, no names in the dict | `clip:<name>` (names must be supplied, §7 M2) |

Name mapping: `param_names` (`:197`, `_optimizer_names` `:498-505`) walks
`optimizer.param_groups[i]["params"]` in group order and maps `id(param)→name` via
`model.named_parameters()`, with `""` for unmapped params (`:504`). Slot index is only
meaningful through this list; planner converts `state[slot]` → `param_names[slot]` and
refuses `""`, duplicates, out-of-range slots, and slots not partitioned by `param_groups`
(the invariants `realign_optimizer` re-checks at load, `:522-573`).

Deterministic enumeration order (design §2.3, confirmed against sources):
model `state_dict()` order → average entries in **model order** (look up by name in
`average["model"]`, refuse on set mismatch like `ema.load_state` `ema.py:158`) →
optimizer per `param_names` order, state keys sorted lexicographically → clip in supplied
`clip_names` order. Never iterate `optimizer.state` dict order (slot insertion order).

Scalar/tensor split for optimizer state (probe-confirmed hazard):
- torch AdamW: `state[k]["step"]` is a 0-dim **Tensor** → entry `opt:<name>:step`.
- custom arms (eightbit `eightbit.py:111`, ADana `adana.py:156`, Flip): `step` is int →
  `optimizer_scalars[name]["step"]` in meta. ADana recovers global `t` from these ints
  (`adana.py:117-124`), so they must round-trip exactly.
- any other non-tensor per-param state value → `optimizer_scalars`; tensor → entry.
  Refuse nested dict/list/object state values in T1 (none exist in current arms).

## 2. Planner: deterministic algorithm, inputs/outputs

Pure function, no IO, no `torch.save` (T1 gate is `-k plan` tests only). Inputs:

```
model_sd: Mapping[str, Tensor|scalar]          # model.state_dict()
average_sd: Mapping[str, Tensor] | None        # average["model"] when present
optimizer_sd: Mapping                          # optimizer.state_dict()
param_names: list[str]                         # from _optimizer_names
clip_average: list[Tensor|None] | None         # clip.state()["average"]
clip_names: list[str] | None                   # NEW: required iff clip_average is not None
budget_bytes: int = 512 MiB                    # ckpt_shard_bytes
step, world_size=1, writer_rank=0
config_plain, corpus, code, structure, rng     # plain meta inputs (rng kept out of entries)
average_meta {decay,start,updates} | None; clip_meta scalars | None
```

Outputs: `ShardPlan {meta: dict (meta.pt payload, §3), manifest: Manifest (§4, sha/bytes fields
left for T2 writer), parts: [PartSpec{index, entries:[EntrySpec]}]}` where
`EntrySpec {id, targets:[entry-or-target ids], dtype, shape, bytes, sha256, clone: bool}`.

Algorithm (next-fit, tensors never split):
1. Enumerate logical entries in §1 order with `bytes = tensor.nbytes`, `dtype=str(d.t.dtype)`,
   `shape=list(t.shape)`. Exact aliases (same storage key, `storage_offset`, shape, stride,
   dtype — tied embed/head) collapse to one entry with all `targets` (design §2.3).
2. Charge `bytes + ENTRY_OVERHEAD` (recommend 2048 B/entry reserve + 64 KiB/part reserve —
   see probe §7 M5) against budget. Accumulate into current part; close part when next entry
   would exceed budget. Single entry > budget → own part, `oversize=True`.
3. Shared-storage pass: group entries by `(device, untyped_storage().data_ptr())` (skip
   `numel==0`). Mark `clone=True` for every entry whose storage group spans >1 part, or whose
   storage is not exactly partitioned by the same-part entries of that group. Same-part exact
   partitions stay views (writer saves one storage per file).
4. Compute per-entry `sha256` over contiguous untyped-storage bytes (after `.contiguous()`
   clone of strided views; bf16-safe — never numpy). Refusals via `LoudError` naming the
   entry/param: bad names/slots (§1), clip count/name mismatch, unknown state value types,
   `budget_bytes<=0`, `writer_rank!=0` (manifest records it; writer refuses in T2).

Determinism: same inputs (same dict orders + same tensor bytes) ⇒ byte-identical manifest
JSON. Model-section order is the caller's `state_dict()` order by design (not sorted).

## 3. `meta.pt` fields (mirrors payload `:186-211`, split scalar/tensor)

`version=3` (payload), `step`, `config` (`_plain(asdict)` `:189,321-333`), `corpus`, `code`,
`structure`, `param_names`, `optimizer_param_groups` (hyperparams per group, `params`
slots→name lists), `optimizer_scalars {name:{k:plain}}`, `optimizer_extra` (top-level
optimizer `state_dict` keys beyond `state/param_groups`, e.g. eightbit `row{row_from,row_cap,
row_median}` verbatim plain; `{}` when absent), `rng` (verbatim `rng_state()` `:143-152` —
torch ByteTensor + optional cuda list; tensors stay in meta, never enumerated as entries),
`average_meta {decay,start,updates}|None`, `clip_meta {multiple,decay,scaled,calls,
average_names,average_none:[bool]}|None`, `model_scalars {name:plain}` (non-tensor
`state_dict` values; probe: none in tiny model today, field kept generic).

One open decision: tensor-valued group hyperparams (cuda-graph rebuilds `lr` as a tensor,
`resume.py:273-275`). Recommendation: store verbatim in meta (torch.save-safe, small);
planner test pins it. Design §2.2 does not specify (§7 M7).

## 4. Manifest schema, `CURRENT`, write order

Manifest (design §2.1, T1 emits with `sha256`/`bytes`/`tree_sha256` unset for T2 writer):
`{format:"dormouse-sharded-ckpt", format_version:1, payload_version:3, step, world_size,
writer_rank, code:{tree_sha256,head,dirty}, config_sha256, corpus:{size,digest},
meta:{file,sha256,bytes}, parts:[{file,sha256,bytes,oversize,entries:[{id,dtype,shape,
bytes,sha256,targets}]}], total_bytes, tree_sha256}` where `tree_sha256` =
sha256 over sorted `file:sha256:bytes\n` lines (meta+parts).

Write order (T2 implements; T1 provides the manifest dict + `CURRENT` line helper):
parts+meta into `.ckpt.tmp-<pid>-<step>-<rand>/`, fsync each file, streaming part sha256,
`manifest.json` in tmp dir fsynced, rename tmp dir → `step-<N>/`, fsync parent,
`CURRENT.tmp` (`step-<8 digits>\n<manifest artifact_sha256>\n`) fsync + `os.replace` → `CURRENT`, fsync parent,
advisory `ckpt.step` mirror, retention-keep-2 cleanup. Note `CURRENT` line 2 is the
*artifact* `tree_sha256`, not the code stamp — see M1.

## 5. Insertion points in current functions (line anchors, M7 ref)

| Where | Anchor | T1 action |
|---|---|---|
| constants after `VERSION=2` `:54`, `FILENAME` `:57`; `__all__` `:38-50` | add `PAYLOAD_VERSION=3`, `FORMAT_VERSION=1`, `DEFAULT_SHARD_BYTES=512MiB`, exports. **Do not touch `VERSION`/`FILENAME` in T1** (legacy reader + `tools/migrate_checkpoint.py:21` import it) |
| new planner section between `restore_rng` `:155-159` and `save` `:162` | dataclasses `EntrySpec/PartSpec/Manifest/ShardPlan`, `plan_shards()`, `entry_sha256()`, `config_sha256()`, `check_code_drift()` (~§8 sketch) |
| `save()` payload `:186-211`, write/publish `:218-270` | T2 only: replace single `torch.save` `:225` + hardlink rollback `:236-261` with planner call + tmp-dir writer. T1 leaves `save()` byte-identical |
| `load()` `:336-381`, `_read_checkpoint` `:384-443` | T3 only: dir-vs-file dispatch must precede `st_size==0` check `:355` (dir stat would pass, then `torch.load(dir)` fails). Legacy reader kept verbatim |
| `resume.py:restore` `:211` (`load` call), `preflight` `:171` (`out/FILENAME` exists) | T4 only: signature unchanged if `load()` dispatches internally; dir `exists()` already works |
| `warm_start` `:446`, `stamp_structure` `:477` | T4 streaming; T1 notes only |

## 6. Version bump / refusal interplay with code stamp

Current: `VERSION=2` (`:54`); `_read_checkpoint` refuses `version!=2` by name with migrate
hint (`:403-408`, test at `test_checkpoint.py:170-176`); code drift checked in `load()`
**after** full read (`:366-380`), comparing `checkpoint.code["tree_sha256"]` (flat stamp
written by `trainer.py:454-458` from nested `code_identity()` `code_identity.py:223-246`)
vs live `tree_sha256()`; default warn (`allow_code_drift=True` `:336`), strict from
`resume.restore` (`resume.py:207`).

T1 plan: separate constants — `VERSION` stays 2 (legacy v2 files keep loading via retained
reader, migrate tool keeps working); new `PAYLOAD_VERSION=3` (meta `version`) and
`FORMAT_VERSION=1` (manifest) are refused by name in the T3 loader before any tensor copy
(design L1). `check_code_drift(code, allow_code_drift)` in T1 extracts `load():366-380`
logic verbatim (strict ⇒ `LoudError` naming both trees; lenient ⇒ print) so T3-L2 runs it
on meta **before** copies — earlier than today, same semantics. `config_sha256`: sha256 of
`json.dumps(_plain(config_asdict), sort_keys=True, separators=(",",":"), allow_nan=False)`
— same JSON params as `code_identity.py:220-222`, but canonicalizer is checkpoint's own
`_plain` (tuple→list), not code_identity's private `_canonical` (§7 M4).

## 7. Mismatches vs design assumptions (must fix in T1, not T2)

- **M1 `tree_sha256` name overload.** §2.1 `CURRENT` line 2 and manifest `tree_sha256` are
  the *artifact* hash (L1 recomputes from part/meta lines, §2.5), while `manifest.code.
  tree_sha256` is the *code* stamp. Same field name, different values. T1 schema names them
  `manifest.tree_sha256` (artifact) vs `code.tree_sha256` distinctly everywhere incl. tests.
- **M2 Clip names don't exist in `save()`.** Design §2.3 says names are "supplied by the save
  caller"; today `save(clip=dict)` (`:171`) receives only `clip.state()` positional list and
  the live `PerParamClip` never reaches `save()`. T1 signature must add `clip_names`
  (trainer derives `[n for n,p in model.named_parameters() if p.requires_grad]` — clip is
  built from `model.parameters()` filtered `requires_grad`, `trainer.py:232-237`,
  `gradclip.py` init). Design's refusal baseline "count ≠ len(param_names)" is wrong:
  clip count = requires_grad params in model order; optimizer slots are group-ordered and
  may be a different set (frozen params). Validate clip count vs ` clip_names` and names ⊆
  model keys instead.
- **M3 Version bump trap.** Bumping `VERSION` to 3 (a literal reading of §2.1) breaks the
  retained legacy reader (`:403`) and `migrate_checkpoint.py` (imports `VERSION`, writes
  `version=VERSION`). Keep `VERSION=2`; add separate constants (§6).
- **M4 `config_sha256` canonicalization claim.** Design §2.1: "same canonicalization as
  `code_identity.py:220-222`". That code canonicalizes the passed `Config` object via private
  `_canonical`; checkpoint stores `_plain(asdict(config))` (tuples→lists, `Path`→str,
  `:321-333`). Not the same function. T1 defines canonical over the stored plain dict and
  pins it with a test; do not claim identity with `code_identity` output.
- **M5 `torch.save` view drag (probe).** Saving one 10-element view of a 4 MiB flat buffer
  wrote a 4,195,881-byte file; the same view cloned wrote 1,577 bytes (train venv probe).
  Per-entry `nbytes` packing alone violates ≤512 MiB actual part size whenever a view's
  storage spans parts — and EMA average is exactly that (one storage, 19 entries, probe).
  Clone rule (§2 step 3) + overhead reserve are mandatory, not optional refinements.
  Same-part views: actual bytes ≤ sum(nbytes) (storage deduped), so bound is safe there.
- **M6 Entry sha256 encoding.** Design says "sha256 over contiguous tensor bytes" — bf16 has
  no numpy dtype; strided views need a copy. Specify: sha over
  `t.detach().contiguous().untyped_storage()` bytes (post-clone tensors hash identically).
- **M7 Tensor hyperparams unspecified.** Cuda-graph `lr` is a Tensor at save time
  (`resume.py:273-275`); design §2.2 `optimizer_param_groups` silent. T1 decision: verbatim
  in meta (§3), pinned by test.
- **M8 `average_meta` source.** Design cites `ema.py:148-152`; actual `state()` (`:146-153`)
  also carries the `model` tensor dict. Planner splits it; `average=None` when `updates==0`
  (`trainer.py:540`) ⇒ whole avg section absent.
- **M9 `param_names` sentinel.** `_optimizer_names` emits `""` for unmapped params (`:504`);
  design enumeration assumes clean names. Planner refuses `""`/dupes loudly (today only
  `realign_optimizer` catches it at load, `:522`).
- **M10 `model_scalars` may be vacuous.** Probe: tiny-model `state_dict` has zero non-tensor
  entries. Keep field + refusal on exotic values; don't invent cases.
- **M11 `rng` tensors live in meta**, not entries (payload `:210`). Meta is therefore not
  part of the 512 MiB packing; cuda rng list is small. Planner must not enumerate it.
- **M12 Clip tensors are `.cpu()` copies** (`gradclip.py:228`) of ref rows — sharing unlikely;
  generic storage detection still applies. `worst/worst_bits` are not saved today (`:211-221`
  capture-only); planner must not add them.

## 8. Planner tests list (`tests/test_sharded_ckpt.py -k plan`, T1 gate)

Fixture: tiny model `layers=1,d=16` + `tiny_config` as `test_checkpoint.py:28-75`; fake
tensors for size/storage cases.

1. `test_plan_is_deterministic` — same statedict/optimizer twice ⇒ equal plan + equal
   manifest JSON bytes; reversed optimizer `state` insertion order ⇒ same plan (name-keyed).
2. `test_plan_covers_every_tensor_once` — entry-id set == expected
   (model ∪ avg ∪ opt ∪ clip); no id duplicated except alias `targets`; alias entry for
   `embed.weight`+`head.weight` has both targets, stored once.
3. `test_parts_respect_size_budget` — small budget (e.g. 1 KiB) with sized tensors ⇒
   Σ(entry bytes+overhead) ≤ budget per part; single oversize tensor ⇒ own part,
   `oversize=True`; zero entries ⇒ zero parts (not one empty part).
4. `test_shared_storage_views_clone_across_parts` — EMA-like flat buffer split by budget ⇒
   all its entries `clone=True`; same-part partition ⇒ `clone=False`; lone view of larger
   storage ⇒ `clone=True` (M5).
5. `test_scalar_tensor_step_split` — int step → `optimizer_scalars`; 0-dim tensor step →
   `opt:<name>:step` entry; eightbit-style `row{}` → `optimizer_extra`; non-tensor model
   entry → `model_scalars`.
6. `test_clip_named_entries_and_none_flags` — `None` averages produce no entry,
   `average_none` flags set; count mismatch / unknown name ⇒ `LoudError`.
7. `test_plan_refusals` — `""`/dup `param_names`, slot out of range, `param_groups` not
   partitioning slots, exotic state value, `budget<=0`, `writer_rank!=0` ⇒ `LoudError` by name.
8. `test_manifest_schema_and_config_sha` — JSON round-trip; `format_version==1`,
   `payload_version==3`; `config_sha256` stable under key-order shuffle, changes with value.
9. `test_code_drift_helper` — strict refuses mismatch naming both trees; lenient passes;
   matching tree passes both (extracted `load():366-380` semantics).
10. `test_group_hyperparams_become_name_lists` — `params` slots→names; tensor `lr`
    hyperparam preserved verbatim in meta (M7 pin).

## 9. LOC estimate vs design ~180 (T1, src only; tests extra)

| Piece | Est. lines |
|---|---|
| dataclasses + constants + exports | 35 |
| enumeration (model/avg/opt/clip/scalars) | 75 |
| alias + shared-storage + clone pass | 35 |
| next-fit packing + entry sha256 | 30 |
| manifest JSON + config_sha + code-drift helper + refusals | 35 |
| **Total** | **~210 (range 190-240)** |

Design's ~180 is optimistic by ~15-25% unless entry-sha256 moves to T2 writer (then ~180-200;
but design §2.4 assigns source-side entry sha to enumeration). Tests ~180-250 lines extra.
T1 is still pure/single-file in `checkpoint.py`; no other file touched.

## 10. Readiness

**Ready to implement T1 as sketched, after fixing M1/M2/M3 in the schema** (name the two
tree hashes distinctly; add `clip_names` input; keep `VERSION=2` + new constants). Everything
else is contained: enumeration sources, scalar/tensor split, alias and EMA sharing are all
probe-verified against current code. No T1 blocker in `resume.py`/`trainer.py` (their touch
points are T2/T4). Risk carried forward unchanged: per-optimizer adapter equivalence is T3,
not T1.

## Appendix: planner sketch (≤60 lines, T1 core only)

```python
@dataclass(frozen=True)
class EntrySpec:
    id: str; targets: tuple[str, ...]; dtype: str; shape: tuple[int, ...]
    bytes: int; sha256: str; clone: bool = False

def _entry_sha(t: Tensor) -> str:
    return hashlib.sha256(bytes(t.detach().contiguous().untyped_storage())).hexdigest()

def _storage_key(t: Tensor) -> tuple[str, int] | None:
    return None if t.numel() == 0 else (str(t.device), t.untyped_storage().data_ptr())

def plan_shards(*, model_sd, average_sd, optimizer_sd, param_names,
                clip_average, clip_names, budget_bytes=512 << 20,
                step, world_size=1, writer_rank=0, meta_plain) -> ShardPlan:
    if writer_rank != 0: raise LoudError(...)
    if budget_bytes <= 0 or len(set(param_names)) != len(param_names) or "" in param_names:
        raise LoudError(...)
    raw: list[tuple[str, Tensor]] = []
    raw += [(f"model:{n}", t) for n, t in model_sd.items() if isinstance(t, Tensor)]
    if average_sd is not None:
        if set(average_sd) != set(model_sd): raise LoudError(...)
        raw += [(f"avg:{n}", average_sd[n]) for n in model_sd]           # model order
    scalars: dict[str, dict[str, Any]] = {}
    for slot, name in enumerate(param_names):                            # name-keyed
        for k in sorted(optimizer_sd["state"].get(slot, {})):
            v = optimizer_sd["state"][slot][k]
            if isinstance(v, Tensor): raw.append((f"opt:{name}:{k}", v))
            elif isinstance(v, (int, float, bool, str)): scalars.setdefault(name, {})[k] = v
            else: raise LoudError(f"optimizer state {name}:{k} ...")
    if clip_average is not None:
        if clip_names is None or len(clip_names) != len(clip_average): raise LoudError(...)
        raw += [(f"clip:{n}", t) for n, t in zip(clip_names, clip_average) if t is not None]
    # exact-alias collapse: same (storage, offset, shape, stride, dtype) -> one entry
    entries, seen = [], {}
    for eid, t in raw:
        key = (_storage_key(t), t.storage_offset(), tuple(t.shape), t.stride(), str(t.dtype))
        if key in seen: entries[seen[key]].targets += (eid,)
        else: seen[key] = len(entries); entries.append(EntrySpec(eid, (eid,), str(t.dtype),
                                        tuple(t.shape), t.nbytes, _entry_sha(t)))
    parts, cur, cur_bytes = [], [], 0                                     # next-fit
    for e in entries:
        if cur and cur_bytes + e.bytes + 2048 > budget_bytes: parts.append(cur); cur, cur_bytes = [], 0
        cur.append(e); cur_bytes += e.bytes + 2048
    if cur: parts.append(cur)
    # shared-storage clone pass (M5): storage spanning parts or not exactly partitioned
    # ... sets EntrySpec.clone per part membership; oversize = part has single entry > budget
    return ShardPlan(meta={**meta_plain, "version": 3, "step": step, "param_names": param_names,
                           "optimizer_scalars": scalars, ...},
                     parts=[PartSpec(entries=p, oversize=...) for p in parts])
```
