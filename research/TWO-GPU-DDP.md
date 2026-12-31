# Two-GPU data parallelism for the 191M trainer: audit + prototype bench

Date: 2026-12-12. Scope: `src/dormouse_train/train/` (Trainer, step, checkpoint,
EMA, clip, graph, lock), `data/bin.py`, `model/moe.py`, `model/kda.py`,
`model/quant.py`, core counters/journal. Prototype: `tools/ddp_bench.py`
(bench-only torchrun/DDP wrap, no src edits). The earlier untracked
`research/ddp_bench.py` is the same script minus the timing/EMA/replica fixes
listed in section 3; `tools/ddp_bench.py` is canonical.

Hardware: GPU0 RTX 5070 Ti 16GB, GPU1 RTX 5060 Ti 16GB. No NVLink, PCIe P2P.

## 1. Audit: what breaks under a naive DDP wrap

Severity: C = silently wrong training (replicas diverge / no sync), H = hangs,
refuses, or corrupts artifacts, M = wrong numbers or wasted work, L = cosmetic.

| # | Sev | Finding | Evidence |
|---|-----|---------|----------|
| 1 | C | `model.loss(x, y)` bypasses `nn.Module.__call__`, so DDP reducer hooks never fire and grads are never all-reduced: replicas train on local data while looking synced. | `train/step.py:122` calls `model.loss(...)` directly. Fix in bench: `LossWrapper.forward` calls `inner.loss` (`tools/ddp_bench.py` LossWrapper). |
| 2 | C | Ternary scale grads are assigned after backward by `quant.scale_grads`, outside autograd, so DDP never averages them. Scales drift per rank; because scales multiply every ternary weight, the loss of a rank silently diverges. | `model/quant.py:458-509` (`scale.grad = ...` at :503/:507); called after backward at `train/step.py:135`. Bench all-reduces the flattened scale grads by hand (`tools/ddp_bench.py`, `scale_params`). |
| 3 | C | The finite guard is rank-local in `train_step`: if one rank's batch is non-finite it skips `optimizer.step()` while the other steps. Replicas diverge from that step on; no hang, no error, and AdamW8bit step counts (stochastic rounding draws) desync permanently. | `train/step.py:165-177`. Fix: all-reduce MIN on the finite flag before branching (bench does). |
| 4 | H | CUDA graph cannot carry DDP collectives. `GraphStep` captures forward+backward+clip into one replay (`train/graph.py:444-458`); replay runs kernels only, no host reducer hooks, so no all-reduce ever happens at replay. The body-only 8-bit arm is no exception: the optimizer is eager, but fwd/bwd are still captured. Production config has `cuda_graph=true` (`configs/train138m.toml:74`), so DDP v1 must run eager and loses the graph speedup on the baseline side of any scaling claim. | `train/graph.py:125-174` refusals list already bans device-value branches; collectives are the same class. |
| 5 | H | The GPU claim is one global lock file, not per-device: a second rank (or a second single-GPU lane on the other card) is refused while any trainer lives. Under torchrun rank 1 dies at `Trainer.__init__`. Bench bypasses with `DORMOUSE_ALLOW_SHARED=1` (`train/gpulock.py:122`). A src integration needs per-device claims or rank0-claims-for-the-world. | `train/gpulock.py:30,114-136`; claim site `train/trainer.py:103-109`. |
| 6 | H | Journal: every rank would open the same `run.jsonl` and append its own step/eval lines (duplicate steps, interleaved `records` loads). Rank0-only journaling is required; per-rank counters in the journal then read as rank0-local (see #9). | `train/trainer.py:263`; append path core `journal.py:78`. |
| 7 | H | Checkpoint save is not rank-guarded. The directory flock (`train/checkpoint.py:218-220`) serialises ranks, so no corruption, but every rank writes a full checkpoint per cadence (2x IO, 2x fsync), and each rank's payload carries its own RNG state. Worse, if the DDP wrapper is passed to `save`, keys gain a `module.`/`inner.` prefix and `_optimizer_names` records prefixed names, so the checkpoint no longer loads into a raw model. Fix: rank0 saves the raw model. | `train/checkpoint.py:186-211` payload; call sites `train/trainer.py:517,935`. |
| 8 | H (arms) | Stateful buffers make replicas non-identical by design, and DDP's default `broadcast_buffers=True` would overwrite them from rank0 each forward: MoE `balance_bias`/`expert_hits`/`pending_hits` (`model/moe.py:78-83`), keystore cells (`model/keystore.py:135-143`), slots, tape, hybrid/memory FFN usage. With broadcast off, `balance_bias` still diverges per rank for experts>1 (it is updated from local `pending_hits`, `model/moe.py:99-116`, and added to routing logits at :153), so routed-MoE configs are not true replicas under DDP. Production 191M sets `moe_experts=1` (`configs/train138m.toml:35`): the shortcut at `model/moe.py:131-151` never reads router or bias, so production is unaffected; the semantic hole is for experts>1, keystore, slots, and tape arms. | `model/moe.py:78-83,99-116,131-151`. |
| 9 | M | Counters are per-process plain counters (core `counters.py:52-94`). Under DDP: (a) `counters.check()` / `MissingReport` is evaluated per rank (`train/trainer.py:656`) - a mechanism whose proof counter is data-dependent and zero on one rank's shard raises on that rank only, hanging the others at the next collective; (b) journaled snapshots are rank0-local: `fwd`/`bwd` count per-rank tokens (`train/step.py:182-183`), `tok_s` divides per-rank tokens by step time (`train/trainer.py:696`), so aggregate throughput in the journal under-reads by ~world unless multiplied. Production mechanisms are counted unconditionally per step (param_clip, ternary_ste_bwd, nan_check via `train/wiring.py:73-102`), so (a) is a fragility, not a production blocker; (b) needs a stated convention. | core counters; `train/step.py:136-186`. |
| 10 | M | AdamW8bit stochastic rounding draws from the global CUDA RNG (`optim/eightbit.py:83,476`). DDP syncs grads, not params, so any difference in RNG consumption between ranks (different forward draws, a skipped step per #3) becomes permanent parameter drift that no collective repairs. Both ranks seed identically (`train/trainer.py:167`) and production forward draws no RNG, so drift is not expected; the bench checks it (`replica_maxdiff`). A proper impl should seed rounding per (step, parameter) or broadcast params at eval boundaries. | `optim/eightbit.py:66-83,467-476`. |
| 11 | M | `find_unused_parameters=True` is required because the experts==1 shortcut leaves `router.weight` without a gradient (`model/moe.py:127-151`). That mode traverses the graph every iteration; measured cost is inside the bench numbers. Alternative src fix: freeze the router when experts==1 (it cannot affect the output), which also removes it from the optimizer. | `model/moe.py:131-151`. |
| 12 | M | Global-norm clip is correct only after the scale-grad sync of #2: `clip_grad_norm_` (`train/step.py:176`) norms whatever `.grad` holds, and `PerParamClip` runs before it (`train/step.py:150-156`) reading local scale grads until #2 is fixed inside `train_step`, between `scale_grads` (:135) and the cap (:150). With synced grads both clips are rank-identical (PerParamClip references update deterministically from the same averaged grads, `train/gradclip.py:127-209`) and need no change. | `train/step.py:134-176`. |
| 13 | M | EMA (`WeightAverage`) is safe conditional on replica sync: it folds post-step weights (`train/trainer.py:638-647`, `train/ema.py:98-144`), identical on both ranks. Its fused tables key on `data_ptr()` captured at build (`train/ema.py:69-78`); wrapping after build does not move tensors, so this holds. EMA state in checkpoints is rank0's copy of an identical object. | `train/ema.py:28-85`. |
| 14 | M | Data sharding is trivially supported and exactly reproducible: `TokenBin.batch(step)` draws starts from `default_rng([seed, step])` (`data/bin.py:103-104`), so rank r of world W reads window `step*W + r` - disjoint windows, same stream. Caveat for loss parity: this is NOT the single-GPU global batch with batch=W (which draws W starts from one `[seed, step]` RNG); windows are iid draws from the same corpus either way, so losses are comparable statistically, not bitwise. SFT (`SFTBin` masked path, `train/trainer.py:588-591`) additionally needs token-weighted loss across ranks (existing `share` logic at `train/step.py:128-133` is per-micro-batch, not per-rank); pretrain-only v1. | `data/bin.py:84-107`; `train/step.py:105-133`. |
| 15 | M | Loop-depth sampling draws `torch.randint` per step (`train/trainer.py:531-538`): identical sequences on both ranks only while every other CPU/CUDA RNG consumer stays in lockstep (see #10). `loop_spectral` bound steps from weights (`train/trainer.py:648-650`) are deterministic given synced weights. BaseGate eval/gate-check runs on every rank (`train/trainer.py:333-342,768-776`): duplicate compute, and a trip raises on all ranks alike given synced weights - safe but wasteful; journaling must be rank0-only per #6. | `train/trainer.py:531-538,648-650,768-776`. |
| 16 | L | KDA recurrent state is per-window (fresh `state0=None`, returned state discarded in training; `model/kda.py:242-260`), so nothing cross-step needs sync. The sticky `_alpha_floor_*` buffers (`model/kda.py:214-223`) diverge per rank under broadcast-off; diagnostic only. | `model/kda.py:214-260`. |
| 17 | L | Device plumbing: `Trainer` accepts a device string and `.to(device)`s the whole model (`train/trainer.py:107-118,168-171`). torchrun does not set per-rank devices by itself; the launcher must pass `cuda:{LOCAL_RANK}` (bench does) or CUDA_VISIBLE_DEVICES per rank, and the CLI (`--device` default `"cuda"`, `cli.py:55`) needs an env-aware resolution for a src integration. Full-model replica fits trivially: 191M bf16 shadow + 8-bit moments is a few GiB of the 16 GiB card; activations dominate. | `train/trainer.py:107-171`; `cli.py:27,55`. |
| 18 | L | LR schedule is step-counted (`train/trainer.py:557-572`): at fixed per-rank batch, DDP sees 2x tokens per step, so a tokens budget must halve the step count or the run silently trains 2x tokens at the wrong schedule point. Bench is step-matched (200 steps both arms) - see section 3 caveats. | `train/trainer.py:135-145,557-572`. |

Not blockers: grad-checkpointed segments use
`use_reentrant=False` (`model/loss.py:123`), the DDP-compatible form. Model
init is seeded identically per rank (`train/trainer.py:167`) and DDP broadcasts
initial params from rank0 at wrap time regardless. `TokenBin.prefetch`
(`data/bin.py:49-82`) is read-only memmap advice, safe from both ranks.

## 2. Minimal safe path (what the bench does)

Bench-only, zero src edits, eager (cuda_graph off):

1. `LossWrapper` module whose `forward(x, y)` calls `model.loss(x, y)` so the
   reducer hooks fire (fixes #1). DDP wraps the wrapper.
2. Hand all-reduce of ternary scale grads after `quant.scale_grads`, before
   `PerParamClip` and the global clip (fixes #2, #12 ordering).
3. Hand all-reduce (MIN) of the finite flag; both ranks skip or step together
   (fixes #3).
4. `broadcast_buffers=False`, `find_unused_parameters=True` (fixes #8 default,
   #11).
5. Window sharding `step*world + rank` (fixes #14).
6. `DORMOUSE_ALLOW_SHARED=1` bypasses the single global gpulock (works around #5).
7. Replica checksum exchange at the end: relative spread must stay at ulp
   noise level (#10 check; bitwise equality is unreachable, see section 3).

Unequal per-rank batch is supported by construction: `--rank-docs 5,3` varies
documents (2048-token units) per rank and pre-scales each rank's loss by
`world * tokens_rank / tokens_total`, which makes DDP's `/world` average equal
the token-weighted mean gradient. DDP itself does not require equal shapes.
What is NOT supported: per-rank graph capture (static shapes differ, and graph
is off anyway per #4) and SFT masked weighting (#14).

## 3. Benchmarks

Protocol (QUEUED, see status): `tools/ddp_bench.py`, production
`configs/train138m.toml` (191M, ternary, nvfp4, adamw8bit, param_clip 4.0,
weight_average 0.995, grad_checkpoint), eager, 200 timed steps + 10 warmup,
8192 tokens/step/rank (batch=1 row of 4x2048 packed docs, matching the
trainer's self.batch=1, pack_docs=4). PerParamClip and EMA update run in the
loop, so timing is production-shaped except graph-off and no journal/checkpoint
cadence. Loss comparison: held-out `eval_loss` (same heldout bin, seed, and
eval_batches on both arms) after 200 steps; train loss last-10 mean also
reported. Tolerance: |delta eval_loss| <= 0.05 counts as parity, because the
dual arm sees 2x tokens in 200 steps (see confound below) and different but
iid windows (#14) - exact equality is impossible by construction and a loss
gap smaller than seed noise means nothing.

Confounds stated plainly:
- Step-matched, not token-matched: dual sees 3.44M tokens (210 steps incl.
  warmup x 16384) vs single 1.72M. Dual loss should be lower; the number
  measures "no divergence pathology", not bitwise parity. A token-matched arm
  (single 400 steps vs dual 200) is the parity test proper.
- Eager vs production graph single-GPU: the bench baseline is eager. The
  production single-GPU number includes CUDA graph (#4), so scaling vs the
  eager baseline overstates scaling vs what one card already does. Measured
  graph gain on the 1.9B config was 1.44x over eager
  (`research/GRAPH-1.44.md`); the 191M shape factor is unmeasured, so the
  correction is directional.
- Heterogeneous cards: with equal per-rank tokens the step time is the slower
  card's (5060 Ti) time; aggregate = 2x the slow card minus overhead.
  Efficiency vs GPU0-only is therefore capped near speedup = 1 + s1/s0 where
  s1/s0 is the 5060 Ti / 5070 Ti speed ratio, before PCIe all-reduce cost.
  PCIe (no NVLink): ~0.4-0.8 GB of grads per step at 191M params is tens of
  ms against a ~180 ms step at these token rates; DDP overlaps most of it
  with backward. The unequal-docs arm removes the sync-to-slowest waste when
  the docs ratio matches the speed ratio.

Status: **NOT MEASURED** - see queue note in section 5. Table to be filled
from BENCHJSON lines when a free-window run completes:

| Arm | tok/s aggregate | tok/s per rank | peak GiB (GPU0/GPU1) | eval_loss | train last10 |
|-----|-----------------|----------------|----------------------|-----------|--------------|
| 1-GPU GPU0 (eager) | NOT MEASURED | | | | |
| 1-GPU GPU1 (eager, ratio probe) | NOT MEASURED | | | | |
| 2-GPU equal 4,4 docs | NOT MEASURED | | | | |
| 2-GPU unequal docs | NOT MEASURED | | | | |

Scaling efficiency = agg(2-GPU) / tok_s(GPU0 single). Replica equality:
`replica_reldiff` (relative checksum spread) must stay at bf16 ulp noise
level; bitwise 0.0 is unreachable here because capacity-dispatch atomics and
stochastic rounding already make two identical eager runs diverge
(`research/GRAPH-1.44.md`).

## 4. Verdict

NOT MEASURED (window rule, section 5). The audit verdict stands independent
of the numbers:

- The minimal path is bench-sized: one wrapper, two hand collectives, two DDP
  flags. Nothing in the trainer core needs redesign for pretrain DDP.
- But DDP v1 must switch cuda_graph off (#4). Two experiment lanes keep the
  graph speedup on both cards; one DDP job gives it up on both. Graph gain
  measured at 1.44x over eager on the 1.9B config (`research/GRAPH-1.44.md`):
  an eager DDP job needs ~1.44x eager scaling just to match ONE graph card,
  and ~2.9x to match two graph lanes -- the second is arithmetically
  impossible under DDP (speedup < 2). Against the task's rule (>=1.5x
  implement, 1.2-1.5x marginal, <1.2x two lanes): even a healthy eager
  scaling of 1.6-1.7x vs the eager baseline lands at ~1.1-1.2x vs the graph
  baseline the lanes actually run. Plain verdict: **keep the two cards as
  two experiment lanes** unless the queued bench surprises on the high
  side AND a graph-compatible DDP path (collectives outside capture, e.g.
  compile-based) is built. The bench remains worth running in a free
  window to price the eager path, but the burden of proof is now on DDP.
- A proper src implementation is not the bench script copied over. Required
  changes and rough effort (half-day to a day including tests):
  1. `train/step.py`: route loss through an `nn.Module` wrapper when dist is
     on; all-reduce scale grads after `scale_grads` and before `param_clip`;
     all-reduce the finite flag. (~40 lines + tests)
  2. `train/trainer.py`: rank0-only journal writes and checkpoint saves;
     window = step*world + rank in data loading; refuse `cuda_graph` (and
     stateful-buffer arms: keystore/slots/tape/experts>1) under DDP loudly,
     same style as existing refusals; journal `tok_s` multiplied by world
     or labeled per-rank. (~60 lines + tests)
  3. `train/gpulock.py`: per-device claim files or a rank0 claim naming the
     world; the bench env bypass is not shippable. (~30 lines + test)
  4. `cli.py`: resolve `cuda` to `cuda:{LOCAL_RANK}` when torchrun env is
     present. (~5 lines)
  5. `optim/eightbit.py`: seed stochastic rounding per (step, parameter
     index) instead of the global RNG, or broadcast params at eval cadence
     (#10). (~15 lines + parity test)
  6. Checkpoint: save raw model from rank0 (already the trainer's objects);
     keep `param_names` unprefixed by construction. Test: 2-rank 5-step
     run resumes single-GPU and matches an uninterrupted run's next-step
     loss within tolerance.
  7. Gate test in CI style of this repo: replica checksum equality after
     N steps (the bench's `replica_maxdiff`), plus a scale-grad sync unit
     check distinguishing gradients per rank.

## 5. Queue instructions (free-window rule)

Never kill a running training. Run only when both GPUs show <2 GiB used by
others; poll at most 15 minutes per attempt, then deliver NOT MEASURED.

    # poll (bounded; exit non-zero after 15 min without a window)
    deadline=$((SECONDS+900))
    while :; do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -1)
      [ "$used" -lt 2048 ] && break
      [ $SECONDS -ge $deadline ] && { echo NO-WINDOW; exit 1; }
      sleep 60
    done
    cd /home/sehaxe/dormouse2/train
    DORMOUSE_ALLOW_SHARED=1 .venv/bin/python tools/ddp_bench.py --steps 200
    CUDA_VISIBLE_DEVICES=1 DORMOUSE_ALLOW_SHARED=1 .venv/bin/python tools/ddp_bench.py --steps 200
    DORMOUSE_ALLOW_SHARED=1 .venv/bin/torchrun --nproc_per_node=2 --master_port=29517 tools/ddp_bench.py --steps 200
    DORMOUSE_ALLOW_SHARED=1 .venv/bin/torchrun --nproc_per_node=2 --master_port=29517 tools/ddp_bench.py --steps 200 --rank-docs 5,3

Each run writes one `BENCHJSON {...}` line per rank to stdout. Disk: bench
output dir is forced to `/tmp/opencode/ddp_bench_out`; no runs/ pollution,
no checkpoints written.

Attempt log 2026-12-12: window open at first check (GPU0 1164 MiB = hex
service only, GPU1 27 MiB), closed within minutes by the loops training
agent (6000-step run on GPU0, pid 8577 at first sighting) and tape/dw
agents (GPU1). Polled for the full 15-minute attempt budget; both GPUs
stayed >2 GiB used at 84-100% util throughout (final polls: GPU0 6420 MiB,
GPU1 6404 MiB). No benchmark was started against running trainings and
nothing was killed. Queue in a genuinely idle window (nights/weekends or
between agent runs) with the commands above.
