# Changelog

All notable changes to `dormouse-train`. Format follows Keep a Changelog; versions are
tagged on `main`.

## [Unreleased] - v3 research line (2026-12)

### Added

- MSA2-lite sparse block attention (`model/msa2.py`): shared-KV MQA, learned softmax
  pool indexer, block top-k, KL alignment, 2-layer lookahead; shipped in
  `configs/650m_moe_latent_msa2.toml` and `configs/train600m_msa2.toml` (10 KDA + 5
  MSA2-lite; GQA removed from this recipe, `650m_moe_latent_gqa.toml` keeps the GQA
  control).
- K3 Stable LatentMoE and SG-Top1 router: E64 latent width 192, full-width shared
  expert, raw sigmoid top-1 gate, fp32 Quantile-Balancing/sign selection bias,
  compact dropless dispatch (`model/moe.py`, `configs/650m_moe_latent_*.toml`).
- AttnRes P1 (`attnres=true`, `loop_passes=1`) in the shipped 650M recipe.
- Chunked state-passing training (`model.sleep_chunks`): KDA `(S, conv)` and MSA2
  shared-KV + pooled index-key carry, GQA sliding window; 128k config and tests.
- IsoQuant 3-bit KV codec (`model/kvquant.py`): SO(4) rotation, Lloyd-Max 3-bit
  packing, `iso3`/`iso3k` decode modes, fused Triton store/attention.
- Fused fp32 Muon Triton optimizer kernels (`optim/muon_triton.py`); Muon failed its
  BPB gate and stays off (`research/MUON-RESULT.md`).
- Per-layer n-gram embeddings module (`model/ngram_ple.py`, config flags).
- FP4 activation checkpointing fix: `_FP4Checkpoint` stores packed codes and scales
  and replays upcast in backward; wired into AttnRes checkpoints.
- 2B E216 recipe documented (1,999,638,321 total, 97,455,921 active, 516.3 MB packed).

### Changed

- `make check` also runs `tools/repro.py`; file-size cap is 5200 lines (raised from 660
  with a HISTORY note for the fused-kernel monoliths) and the coverage floor is 60
  (CPU-only CI skips every Triton/CUDA path; measured 60.8% at 1697 passed).
- `load_config`/`validate` validate the schema only; data-file existence moved to
  `check_data_paths`, called by `preflight` and the `smoke`/`train`/`eval` CLI commands,
  so shipped configs can be loaded on a machine without the data mount.
- `tests/test_config_budget.py` skips the data-path checks when the external directory
  does not exist (reason names the path).
- `tools/anti_slop.py` allows the 26 legitimate `.item()`/`data_ptr` sites by
  `file:line` with per-line reasons.
- `650m_moe_latent_msa2.toml` / `650m_moe_latent_gqa.toml` are the reference 650M
  configs: AdamW8Bit + bf16 shadow, ternary weights with block 0 nvfp4, nvfp4
  activations, gradient checkpointing, CUDA graph.
- Documentation refreshed: `README.md`, `docs/ARCHITECTURE.md`,
  `docs/CURRENT-STATE.md`; old architecture diagram assets removed.

### Research results recorded (not shipped defaults)

- MSA2-lite 191M: quality at noise, speed gate FAIL; KDA-mix NO-GO
  (`research/EXP-MSA2-RESULT.md`, `research/EXP-KDA-MIX-RESULT.md`).
- AttnRes P1 PASS; MSAR/mHC NO-GO (`research/EXP-ATTNRES-ALT-RESULT.md`).
- PLE PASS on byte-LM screen (`research/EXP-NGRAM-PLE-RESULT.md`).
- 128k state-passing works; quality parity vs 32k not shown
  (`research/longctx/RESULT.md`).
- Muon FAIL, TetraBack FAIL, UpLoop NO-GO, 191M loops NO-GO, RotQuant NO-GO,
  4-bit optimizer FAIL (`research/MUON-RESULT.md`,
  `research/EXP-TETRABACK-RESULT.md`, `research/EXP-UPLOOP-RESULT.md`,
  `research/EXP-LOOPS-SCREEN-RESULT.md`, `research/rotquant/RESULT.md`).

## [0.2.1] - 2026-12-06

### Fixed

- `make install` syncs from the lock (`uv sync --frozen`), so a clone without the private
  `dormouse-kernels` checkout installs the public engine, the `dorm-train` console script,
  and the dev tools. The kernels extra still installs from the path when it is present.

## [0.2.0] - 2026-12-06

### Added

- Skip-free loop form: `loop_no_skip` runs the looped window as a pure map without the
  residual identity, and `loop_form = "pure"` replaces the state on every pass. The
  released model runs 3 shared blocks for 12 passes.
- Loop supervision and inference controls: per-pass loss (`loop_loss_weight`), last-k pass
  supervision (`loop_loss_passes`), random depth from two passes, pass attention, pass
  mixing, bounded per-pass scale and bias, a learned halt head, self-distillation,
  residual stop, Lipschitz calibration, and a per-matrix spectral cap.
- `loop_stagger` asks pass `p` for the token `p` steps ahead, so later passes stop solving
  the same next-token problem as the first.
- Delta experts: 32 rank-32 low-rank corrections on the shared weights, top-1 routing, and
  a load-balancing term.
- An external tape between loop passes, with content addressing, plus copy, reverse, and
  sort probes. Reverse is a recorded negative result.
- Quantisation arms: native ternary, INT4, FP4 (E2M1), TSCT-M with 4-bit factors and a
  factored token table, BitNet v2 rotated INT4 activations, and leading blocks kept at
  higher precision. Straight-through estimators are functorch-compatible.
- Adaptive byte patching: coding-rate boundaries, a hierarchical patcher, a local encoder
  and decoder around the patch positions, a patch scratchpad, and one byte alphabet for
  text, image, and audio.
- Optimizer state realignment by parameter name on resume, `--reset-optimizer`, and a
  version-1 checkpoint migration tool.
- A model file budget (`train.max_file_mb`) and `python -m dormouse_train.model.bits`,
  which reports parameter buckets and file size for a config before training.
- Study tools: pass sweep, Jacobian norm with power iteration, quantisation error,
  sensitivity map, and the deploy quality chain.

### Changed

- The config parser now reads `delta_experts` and `pass_attention`, which the model had
  been reading while the loader silently left them at their defaults. It also reads
  `loop_loss_weight`, `loop_self_distill`, `loop_spectral`, and `loop_loss_passes`, which
  had been declared on the model but never read from the TOML.
- A loop may run up to 64 passes; the limit is validated at config load.
- The source file cap is 600 lines (from 550), with the same 120% growth ratchet.
- The flagship config moved to 3 shared blocks x 12 passes with 32 delta experts. The
  100M hybrid configs remain for comparison.
- 8-bit AdamW builds the same betas and decay partition as AdamW, so an A/B measures
  quantisation rather than a different recipe.
- Per-parameter byte accounting is exact only for block-aligned sizes; the reported figure
  says so.
- A new run resets the step counter instead of inheriting a stale journal value.

### Fixed

- The captured CUDA graph decides finiteness before scrubbing gradients, so a NaN batch is
  skipped rather than turned into a zero update.
- The tape keeps its written bank between passes instead of reading and dropping it, so a
  pass no longer addresses an empty tape. `tape_cells` with a single pass is refused.
- The pure block scale stays out of the state dict, so older checkpoints load unchanged.
- Patch mode carries delta-expert and MoD auxiliary losses, feeds the encoded patch into the
  global stack rather than adding it to the output, and refuses losses or masks it cannot
  apply.
- Boundary scoring uses the cost of the next byte instead of a self-prediction.

## [0.1.2] - 2026-12-04

### Added

- Checkpoint schema version 2: the config travels as plain data so `weights_only=True` can
  read the file. `tools/migrate_checkpoint.py` converts a version-1 checkpoint.

### Fixed

- The NaN guard test used a disconnected loss and passed with the guard removed. It now
  uses a model-connected NaN, and a mutation check fails without the guard.
- The captured step masks gradients on both loss finiteness and gradient finiteness.
- `health` tolerates malformed journal lines instead of crashing in the tool that reports
  problems.

## [0.1.1] - 2026-12-04

### Added

- `cuda_graph` for ternary weights: the straight-through count is measured once during
  capture and reported per replay, which is exact by construction. Measured on a 74M
  ternary model: 0.566 -> 0.356 s/step, 14.5k -> 23.0k tokens/s.
- `tools/repro.py` and `make repro`: a synthetic 32k-BPE corpus, five real optimizer steps
  and one eval on CPU, so a stranger can run the engine without our data.
- `dorm-train health --dir RUN`: newest step, its age, tokens per step, checkpoint step;
  exit 1 when the journal stops moving. Shipped with a systemd timer in `deploy/`.
- `python -m dormouse_train.data.minhash`: MinHash near-duplicate dedup, 4.5 ms per
  10k-character document, wired into the pretrain builder behind `--dedup-minhash`.
- `tools/bench.py`: one benchmark suite (MMLU, ARC-Easy, HellaSwag, OpenBookQA by option
  log-probability; GSM8K by generated answer) with one prompt renderer for every model.
- `tools/evolve.py`: verifier-driven self-evolution round (sample, check, keep passes,
  fine-tune on them).
- Packaging metadata: license, authors, classifiers, URLs, `dorm-train` console script.

### Changed

- A checkpoint now loads with `weights_only=True`: the config travels as plain data, so a
  shared `.pt` cannot execute code.
- Checkpoints are written every 2k steps instead of 5k, and the completed step is stamped
  beside the file through a temporary and a rename.
- `optim/__init__.py` re-exports only the names the trainer and tools import.

### Fixed

- A non-finite loss no longer enters the optimizer moments: the eager path zeroes the
  gradients, skips the update and reports `nan_guard`; the graph path scrubs gradients and
  scales them by a device-side finite mask, because a replay cannot branch.
- A fresh run refuses to start over a live run directory, and refuses a journal that holds
  steps but no checkpoint.
- `--init-from` together with `--resume` is refused instead of silently overwriting the
  warm start.
- A resume from an eager checkpoint into the graph path rebuilds the device learning-rate
  tensor instead of failing.

## [0.1.0] - 2026-12-03

First tagged engine: config, token bins, GQA/KDA/CSA/HCA blocks, loops, Muon, 8-bit
AdamW, ADana, SFT bins, BPB evaluation, CUDA graphs, file-size and anti-slop gates.
