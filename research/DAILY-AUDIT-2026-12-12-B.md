# Daily engine audit 2026-12-12, angle B: fresh uncommitted changes

Scope: PR1 worktree `/home/sehaxe/dormouse2/wt/infra-pr1` (branch
`infra/freeze-drift-allowances`) and main tree `/home/sehaxe/dormouse2/train`
(HEAD `f9c22f5`, 2026-12-10). Read-only audit, CPU tests only, threads <= 4,
no GPU tests (both cards held by other agents; one GPU-touching test file
OOMed on allocation, see Tests). Prior PR1 reports read first:
`research/PR1-DEBUGGER1.md`, `PR1-DEBUGGER2.md`, and the fix-pass report
`PR1-DEBUGGER1-FIX.md` that appeared in the worktree during this audit.
This report covers NEW regressions and anything the two debuggers missed
in the current (post-fix) state.

## Verdict: ISSUES

No critical finding. No silent acceptance of wrong weights on a shipped
path was proven. The issues below are: one proven false-refusal class in
the new code-identity digest (WT), one proven cross-step stash
contamination at unit level with narrow reachability (train), one proven
prefix-cache false hit after same-object weight reload (train, no current
caller does this), a producer/consumer stamp inconsistency (WT), one red
new test whose golden was already wrong at HEAD (train), and the known
PR1 entanglement (WT, pre-existing).

## Snapshot (final, this audit)

| Tree | State |
|---|---|
| WT `wt/infra-pr1` @ `946c54f` | 15 files changed, 677 insertions, 19 deletions (`uv.lock` 439 lines of it). Untracked: `train/code_identity.py` (336 lines), `tests/test_code_identity.py`, 3 research reports. Nothing staged. |
| Train @ `f9c22f5` | Audit start: 49 files, 4865 insertions, 857 deletions vs HEAD. Audit end: 53 files, 4877 insertions, 862 deletions. The tree moved under the audit (concurrent agents; `optim/eightbit.py` mtime 22:27). Cited line numbers re-verified after the move where a file changed. Untracked new src includes `model/step_jepa.py`, `step_jepa2.py`, `vision_encoder.py`, 5 optim modules and 14 test files. |

All runs: `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `CUDA_VISIBLE_DEVICES=`
except the first batch (see Tests), `uv run --no-sync` in each tree.

## Findings, WT (PR1)

### W-A (MEDIUM, proven): tree digest depends on the importing process, via venv extensions

`code_identity._scan` folds every imported `.so` under the checkout root
into the compared digest (`train/code_identity.py:158-177` `_extensions`,
`:242-257` `ext_lines` joined into `tree_sha256`). The root contains
`.venv`, so third-party binaries count as project identity, and the set
depends on what the process imported:

```
minimal imports (code_identity only):  bb628b9892a3983cb3350870e41ca5c4d7cd279f5b88cf67c191ad8f02742e8f
plus numpy:                            bb628b9892a3983cb3350870e41ca5c4d7cd279f5b88cf67c191ad8f02742e8f
plus dormouse_train.model.model:       23d9a98dbc363e29bc4e64a84a67c104f29ce2e16062f2fe0996c43a3e7ee90d
```

Cause isolated: importing `model.model` pulls in triton, adding
`.venv/.../triton/_C/libtriton.so` to the extension list; the minimal
process lists only numpy/torch `.so` files. Same tree, two digests.
Direction is safe (false refusal on strict load from a lean process),
and the shipped strict paths (Trainer build/resume, CLI eval) import the
model in both processes, which masks it. But `load(allow_code_drift=False)`
from any lean loader refuses an identical tree, and a triton/torch
rebuild in `.venv` also moves the digest. This is the extension arm of
debugger1 MEDIUM-1 surviving the fix pass (the `.py` import arm is fixed;
`PR1-DEBUGGER1-FIX.md` remaining-risks lists the converse case, unimported
rebuilt extensions being invisible, but not this one). Fix direction:
exclude `.venv` (and site-packages generally) from extension roots, or
fold only extensions under `src/` into the digest.

### W-B (LOW-MEDIUM, proven): any stray untracked file moves the digest; stamp taken at first save

The digest file set is tracked paths unioned with every untracked
unignored file on disk (`code_identity.py:105-113`, `:212-257`). Probe in
a temp repo: adding one stray `stray.md` changed `tree_sha256`
(`16e923f7...` to `4af3f73d...`). A scratch file, an editor backup not
covered by `.gitignore`, or a generated artifact under the checkout
makes strict resume refuse a checkpoint from the identical code.
Compounding: the trainer computes the stamp lazily at the first save
(`train/trainer.py` `_code_stamp`, both save sites), not at run start,
so files the run itself creates before the first save (if unignored and
under the root) are baked into the stamp, and source edits after the
first save never restamp. Acknowledged in the fix report's remaining
risks; recorded here because it is the main false-refusal surface now
that W-A exists. Safe direction throughout.

### W-C (LOW, proven): save() writes stamps that load() refuses on every arm

`checkpoint.save(code={"tree_sha256": None, ...})` stores the stamp
as-is; `load()` then raises `LoudError` ("code stamp has no tree_sha256",
`train/checkpoint.py:428`) for both `allow_code_drift=True` and `False`.
Probe (WT test helpers, real save/load round trip): both arms refuse,
stored payload `{'tree_sha256': None, 'head': 'x', 'dirty': False}`.
The `--allow-code-drift` escape therefore does not cover a malformed
stamp, and the producer accepts what the consumer always refuses. The
fix report calls both-arms refusal deliberate; the inconsistency at
`save()` is the cheap half to close (refuse a dict stamp with no usable
digest at save time, after the nested flatten).

### W-D (INFO, verified): shim state, and the entanglement blocker stands

Shim presence, as instructed to verify: YES at audit start. At ~22:20
the worktree contained debugger1's temporary restoration: `config.py`
carried `base_heldout` and `gate_every` fields marked
`TEMP SHIM (port-report deviation 1)` (+4 lines vs HEAD), plus untracked
`data/replay.py` (96 lines) and `train/gate.py` (166 lines), both
byte-identical to the train-tree copies (`cmp` clean). That state was
the fix pass's test window. At 22:24 the shims were removed again
(`config.py` back to HEAD, both files deleted, `PR1-DEBUGGER1-FIX.md`
added). Final state: shim-free, which is the correct state to commit
from. If anything had committed the 22:20 state, PR1 would have shipped
temp fields and two mechanism files under an infra title.

Final shim-free state consequence (same as debugger2): PR1 is not
independently green on clean `946c54f`. My run:
`tests/test_checkpoint.py tests/test_freeze.py tests/test_code_identity.py`
fails at collection with 2 errors (`ModuleNotFoundError:
dormouse_train.data.replay` from `train/trainer.py:30`, imported via
`cli.py:22`). `test_checkpoint.py` alone passes (17 passed). The fix
report's shimmed run (32 passed) is theirs; I did not re-observe the
shimmed state passing, only the shimmed files' presence. Land the
prerequisite (`4962a6a` + 4 config fields + loader) first, per debugger2.

### W-E (PASS, independently verified): uv.lock and freeze slices

- `uv.lock`: parsed HEAD vs worktree package sets: 18 added
  (`flash-linear-attention`, `fla-core` 0.6.1 and transitives), 0
  removed, 0 version changes. `uv lock --check` exit 0. Matches
  debugger2; sanity confirmed.
- Freeze (`train/freeze.py`): `format` gains
  `^keystore\.|^loop_gates\.|^step_jepa\.|^tape\.`; `format_frozen` is
  the same minus the tied-table `embed` head. On WT main, `tape.`,
  `keystore.`, `loop_gates.` are real top-level modules
  (`model/model.py` in WT) so those arms match; `^step_jepa\.` is inert
  on WT (no such module exists there yet). `warm_start` allows missing
  `head.`/`keystore.`/`step_jepa.` only; `tape.` (and, once ported,
  `vision_encoder.`) missing is refused. Conservative, noted by
  debugger1; no new hole found.
- Residual known item, not new: 18 bare `load()` tool sites in 14 files
  keep the warn-only default (inventoried in the fix report). Train,
  resume and eval arms are strict by default with a journalled escape.

## Findings, train tree

### T-A (MEDIUM, proven at unit level; shipped reachability SUSPECTED-UNPROVEN): deferred dscale stash survives a step that never consumes it

`quant.scale_grads` skips any slot whose `shadow.grad is None`
(`model/quant.py:509-510`) before looking at the dscale stash
(`:525-535`). The stash is only zeroed inside the consumption branch.
Probe (direct API): stash 5.0 into a slot, call `scale_grads` with
`shadow.grad=None` (returns 0, stash intact), then set
`shadow.grad=ones` and call again: `scale.grad` becomes the stale 5.0
instead of the dense sum 4.0. Cross-step contamination, silent.

Reachability: the stash is written in `_LowBitLinear.backward` under
fp4-dw + `deferred_scale()` (`model/lowbit_mm.py:563-573`), and
`scale_grads` runs once per step (`train/step.py:146`,
`train/graph.py:325`). The skip fires when the shadow has no gradient
while its scale was stashed: a frozen shadow (`requires_grad=False`)
with a trainable scale under the fp4 dw arm, or a step aborted between
backward and `scale_grads` and retried (`optimizer.zero_grad` at
`step.py:119` clears grads but not the stash). I found no shipped
config proving either shape today, hence the label. Fix is small:
consume/zero the stash (and drop its entry) on the `grad is None` path,
and/or clear all stashes where grads are zeroed.

Related, same mechanism: if one scale is used through both dw-fp4 and
dense backward in a single step, the stash (fp4 uses only) replaces the
whole scale gradient, dropping the dense uses. The code comment claims
every use of a scale takes the same path per step (`quant.py:518-524`);
that claim is asserted, not enforced. SUSPECTED-UNPROVEN.

### T-B (MEDIUM-LOW, proven at API level; current caller reachability SUSPECTED-UNPROVEN): prefix cache key carries no model or checkpoint identity

`PrefixCache` keys are raw token bytes only (`model/decode.py:103` ff).
The model binding is `cache._owner = id(self.model)`
(`model/decode.py:703-708`), cleared only when a different live object
id arrives. Probe with the shipped test fixture shape: store a prefix
under model A, `load_state_dict` model B's weights into the same object
A, prefill the same prompt: hit = 128 with wrong logits (maxdiff 0.086
vs cold prefill under B). The docstring promise ("states from other
weights are never served") fails for same-object reload, and there is
no invalidation API to call. The different-live-object case works (the
shipped test pins it, and it passes).

Caller check: `tools/serve_openai.py` loads the model once and takes
its engine lock around every forward including `prefill_cached`
(`tools/serve_openai.py:313,356-401`), so thread safety holds there;
`tools/agentic/evaluate.py` loads once (no `load_state_dict` in the
file) and is sequential. Neither reloads into a cached session's model
today. Residual risks: (1) any future reload-into-same-object caller
gets silently wrong logits; (2) owner by `id()` is ABA-prone after the
model is freed (a new model reusing the id inherits entries). I tried
to reproduce (2) with 50 fresh models and did not get an id reuse, so
SUSPECTED-UNPROVEN; holding a weakref or a per-cache epoch counter
would close both.

### T-C (LOW, proven latent): step code cache stamp misses `param.data =` swaps

`cached_read` validates `(deps[0] identity, tuple of _version)`
(`model/quant.py:318-330`). Probe: `p.data = new_tensor` leaves
`p._version` at 0, and `cached_read` returns the stale build;
`copy_` bumps the version and rebuilds correctly. This is the
pre-existing invalidation design, inherited unchanged by the step
cache, and no `.data =` assignment exists in `src/` (grep, 0 hits;
optimizer and `load_state_dict` paths use in-place ops that bump).
Latent only. SUSPECTED-UNPROVEN as a shipped-path bug.

### T-D (LOW, code-read): step generation advances only on the lowbit prepare path; default-off verified identical

`DORMOUSE_STEP_CODE_CACHE` defaults off (`model/quant.py:74`, only
literal `"1"` enables). With it off and the code cache off, `cached_read`
rebuilds per call exactly as before (shipped test
`test_step_cache_off_rebuilds_per_call` passes; the only behavioural
delta is creating the empty `_reads` dict on the module). With it on,
the generation (`begin_step_code_cache`, `quant.py:300-303`) advances
only from `lowbit_mm.prepare` (`model/lowbit_mm.py:418-422`), and only
after the `enabled()` early return: with lowbit off, or in any caller
that runs `quant.prepare` without `lowbit_mm.prepare`, the generation
never moves and invalidation rests entirely on the `_version` stamps
(correct for in-place updates, see T-C). The global generation and
per-module dicts are unsynchronized; training is single-threaded and
the serve path locks, so thread safety is SUSPECTED-UNPROVEN only.

### T-E (PASS with one GPU-only suspected): fused 8-bit bucket pointers

The prompt's concern checks out safe on the host side. The bucket
cache signature (`optim/eightbit.py:795-815`: group key plus per-entry
`(id(param), salt, numel)`) does not contain pointers, but on a
signature match `refresh_bucket` recomputes all six data pointers per
parameter and recopies the device table when any moved
(`optim/eightbit_triton.py:331-344`). Grad reallocations between steps
and state rebinding on optimizer `load_state_dict` therefore re-aim the
table; the block/salt/ns tables are rebuilt whenever membership,
order, or numel changes, because those are in the signature.
`grad=None` parameters (frozen, gradless) are skipped before any state
is allocated (`eightbit_triton.py:244`), and salts remain the group
enumeration including skipped params, identical to HEAD's per-parameter
launch (verified against `HEAD:optim/eightbit.py:552`), so the
rounding stream is unchanged by bucketing.

SUSPECTED-UNPROVEN (GPU only, could not run): under a captured CUDA
graph, `refresh_bucket`'s host-to-device `copy_` is outside the
captured unit; if a grad allocation moves after capture, a replay
would read the table contents recorded at capture time. The triton
bucket tests could not be run here (CUDA OOM, cards held by other
agents), so the fused kernel itself is unverified in this audit.

### T-F (PASS): MoE single-expert fastpath and router gradient

`model/moe.py:131-151`: for one expert at top-1 the router output
cannot affect the result (softmax over one logit is 1, renorm is 1),
and the no-drop gate is correct (eager never drops; capacity dispatch
with `capacity >= rows` or `capacity == 0`, whose computed slots are
always >= rows, cannot overflow). Probe: output is bitwise equal to
`shared(x) + expert(x)`, `router.weight.grad is None` after backward,
expert grads present, `pending_hits`/`expert_hits` both count all rows,
`moe_route` is counted on the same terms as the general path
(`moe.py:150` vs `:183`). No reader of `router.grad` exists in `src/`
(grep, 0 hits); every optimizer in `optim/` skips `grad is None`
params. One counters-only subtlety (SUSPECTED, LOW): on the capacity
arm the general path runs each expert over `slots` padded rows while
the fastpath runs over the real rows, so any per-expert token/flop
counters inside `SwiGLU` can differ when `capacity > rows`. Output
values are unaffected.

### T-G (PASS with a red test): vision encoder insertion; golden was already wrong at HEAD

`loops.insert_vision_encoder` (`model/loops.py:672-724`) enforces
exactly one marker per row, bounds-checks the patch span against the
window (`:704-709`), checks the encoded batch after the encoder's own
shape validation, and scatter-writes patches only (marker keeps its
embedding). The loss mask (`model/model_loss.py:436-444`) covers
marker..marker+patches via the same first-marker arithmetic, matching
the inserted span plus the marker. Counters enable on `vision_tokens`
when either vision path is built (`model/model.py:607-612`), and the
insert counts patch positions only, before the scatter.

Red test: `tests/test_vision_encoder.py::test_vision_off_logits_match_the_pre_change_golden`
fails on CPU today. Proven not a today-any regression: from a
`git archive` of HEAD `f9c22f5` in a temp dir, seeded init hash is
identical to today's (`c6ca0476...` both), and HEAD logits hash equals
today's failing hash (`d798625b...`), not the pinned golden
(`bd950075...`). The golden in the new untracked test never matched
HEAD. Vision-off bit-identity against HEAD itself holds (proven by the
archive comparison); the pin needs re-deriving or dropping. LOW.

### T-H (PASS): config round-trip for today's new keys, 3 end-to-end

Probe TOML files built from a shipped config shape, loaded through
`load_config`, model constructed (details in Tests):

- A: `tape_address_mode = "content"` (+ `loop_passes=2`,
  `tape_cells=64` per validator) reaches `model.tape_address_mode`.
- B: `keystore_search = "ivf"`, `keystore_ivf_clusters = 7`,
  `keystore_ivf_probes = 3` reach both the dataclass and the built
  store (`keystore.search`, `.ivf_clusters`, `.ivf_probes`).
- C: `vision_encoder`, `vision_marker`, `vision_image_size`,
  `vision_patch`, `vision_encoder_dim`, `vision_encoder_layers` reach
  a built encoder (`num_patches=16`, `encoder_dim=32` at probe sizes).
- D (extra): `step_jepa_weight = 0.1` is read by the loader and then
  loudly refused by the validator (`data.kind != 'sft'`), i.e. read,
  not silently dropped; construction was not probed.

All 14 new keys (tape_address_mode; 6 vision_*; 4 step_jepa_*; 3
keystore_*) have loader lines whose defaults match the dataclass
defaults (diff read). No silent-drop found in this set.

## Tests run (exact)

Train tree (`CUDA_VISIBLE_DEVICES=` unless noted, threads 4):

| Command | Result |
|---|---|
| `pytest tests/test_step_code_cache.py tests/test_eightbit_bucket.py tests/test_quant.py -q` | 44 passed, 5 failed. All 5 failures are `test_eightbit_bucket.py` CUDA cases dying at allocation (`AcceleratorError: CUDA error: out of memory`); GPU was prohibited and both cards were held by other agents. Environment failure, not a code verdict. |
| `pytest tests/test_prefix_cache.py tests/test_vision_encoder.py tests/test_moe_dispatch.py -q` | 23 passed, 1 failed (`test_vision_off_logits_match_the_pre_change_golden`, T-G). |
| `pytest tests/test_config.py tests/test_tape.py tests/test_eightbit_offload.py -q` | 295 passed, 1 skipped (opt-in pinned-placement proof in `test_eightbit_offload.py:203`). |

WT (`uv.lock` check and parse included):

| Command | Result |
|---|---|
| `pytest tests/test_checkpoint.py -q` | 17 passed. |
| `pytest tests/test_checkpoint.py tests/test_freeze.py tests/test_code_identity.py -q` (final shim-free state) | 2 collection errors (`data.replay` missing), run interrupted. Pre-existing entanglement (W-D). |
| `uv lock --check` | exit 0. Package-set diff: 18 added, 0 removed, 0 version changes. |

Probes (scripts in `/tmp/opencode/`, not shipped): `config_probe.py`
(A to C pass, D loud-refused), `auditB_probe_train.py` (S1 stash stale
5.0 vs 4.0; S2 `.data=` stale hit; S3 weight-swap hit=128 wrong
logits, id-reuse not reproduced in 50 tries; S4 MoE bitwise equal,
router grad None), `auditB_probe_wt.py` (malformed stamp refused on
both arms), WT digest probes (import-set dependence, W-A; stray-file
dependence, W-B), HEAD-archive init/logits comparison (T-G).

## Bottom line

Angle B verdict: ISSUES. Nothing here silently trains on wrong weights
along a shipped path as far as proven. The two items to fix first are
W-A (digest must not hash `.venv` or depend on the import set; it will
false-refuse strict loads from lean processes) and T-A (consume or
clear the dscale stash on every path that drops a step's grads). T-B
needs an owner epoch or a clear-on-reload hook before any caller reuses
a `DecodeSession` across checkpoints. PR1 merge still waits on the
prerequisite port (W-D), independent of all of the above.
