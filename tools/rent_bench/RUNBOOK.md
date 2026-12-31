# Rental GPU verification runbook — MTS Cloud "GPU H100" 1-day test

Goal: decide whether a cheap VRAM tier (e.g. 4 vRam ≈ 30 BYN/day, linear)
is a **full H100 time-sliced** (arbitrage) or a **MIG slice** (proportional
SMs, no better than the local 5070 Ti). One rental day, ~45 min of work.

Kit (this directory): `probe_gpu.py` (SM count → verdict), `bench_throughput.py`
(bandwidth + bf16/fp8 GEMM, torch only). Trainer leg uses the real repo.

## 0. Before the rental day (at home, 5 min)

The three checkout SHAs below are **not on origin yet** (verified 2026-12-12:
`git branch -r --contains HEAD` is empty in train, core, dormouse-kernels).
Push them, or the rental clone cannot check them out:

```bash
git -C ~/dormouse2/train push origin config-budget   # f9c22f5, 5 ahead of origin/night/dec10
git -C ~/dormouse2/core  push origin HEAD            # 8237d4d
git -C ~/dormouse2/dormouse-kernels push origin HEAD # 5cf2737
```

No-push alternative: `git -C <repo> bundle create <repo>.bundle --all` per repo,
scp the three bundles, `git clone <repo>.bundle <dir>` on the VM. Same SHAs.

Bundles prepared locally 2026-12-12 at `/home/sehaxe/night-2026-12-12/rental-bundles/`:

- `train-head.bundle` / `core-head.bundle` / `kernels-head.bundle`: clean HEAD at the
  pinned SHAs above (reproducible, no working-tree changes).
- `train-wip.bundle` / `core-wip.bundle`: throwaway-clone snapshot of the dirty
  working tree on top of the pinned SHA (modified tracked files + untracked
  `src/ tests/ tools/ research/ configs/`; excludes `runs/ data-*/ .venv/
  __pycache__ research/disk-cleanup-archive research/speed100k_data`).
  This is the variant that carries the uncommitted fixes; never push it.
- `kernels-wip.bundle`: NOT created — kernels dirt lives only inside nested
  `wt-*` gitlink worktrees, not capturable as parent-repo files. Use
  `kernels-head.bundle` (rental needs only `../dormouse-kernels/src`).

Clone from bundle on the VM (head variant shown; for `-wip` bundles skip the
`checkout <pinned>` line - clone lands on the `wip-snapshot` HEAD):

```bash
scp ~/night-2026-12-12/rental-bundles/{train,core,kernels}-head.bundle <vm>:~/rent/
cd ~/rent
git clone train-head.bundle train && git -C train checkout f9c22f567d15b569dae51d6777a52297c13ffbb0
git clone core-head.bundle core && git -C core checkout 8237d4d8d2429a7b3295cb0bcff6f71bbed049be
git clone kernels-head.bundle dormouse-kernels && git -C dormouse-kernels checkout 5cf27372d759922a48c1924e8298a48b51cd15a8
```

Data scp manifest (§2, measured 2026-12-12; VM has no `/mnt` data): mandatory
`data-posttrain/` 1.5 MB, `data-agentic-special/` 7.7 MB (its `heldout.bin`
450 KB is the one `configs/rent_probe.toml` must point at, §5),
`tokenizer32k_special.json` 1.5 MB, `runs/cont_v1_init.pt` 766 MB = ~777 MB
total. Optional `data-pretrain-bound/` 640 MB (skip + `replay_fraction = 0.0`).

## 1. Clone at pinned refs (5 min)

`uv.lock` records the siblings as editable paths only (`../core`,
`../dormouse-kernels`), no git revisions — so pin by SHA, and keep the
sibling layout or `uv sync` fails. HTTPS clone: a fresh VM has no GitHub SSH key.

```bash
mkdir -p ~/rent && cd ~/rent
git clone https://github.com/dormouse-ai/dormouse-core.git core
git clone https://github.com/dormouse-ai/dormouse-kernels.git dormouse-kernels
git clone https://github.com/dormouse-ai/dormouse-train.git train
git -C core checkout 8237d4d8d2429a7b3295cb0bcff6f71bbed049be
git -C dormouse-kernels checkout 5cf27372d759922a48c1924e8298a48b51cd15a8
git -C train checkout f9c22f567d15b569dae51d6777a52297c13ffbb0
```

## 2. Copy the untracked assets (5-10 min)

Data and the init checkpoint are **not in git** (verified: 0 tracked files in
`data-posttrain/`, `data-pretrain-bound/`). From home:

```bash
cd ~/dormouse2/train
scp -r data-posttrain data-agentic-special tokenizer32k_special.json <vm>:~/rent/train/
scp runs/cont_v1_init.pt <vm>:~/rent/train/runs/   # 731 MB, create runs/ first
scp -r data-pretrain-bound <vm>:~/rent/train/     # 610 MB replay corpus, optional
```

Optional shortcut: skip `data-pretrain-bound/` and set `replay_fraction = 0.0`
in the rental config (§5). Step compute is identical (same batch×seq); only
the data mix changes. Everything else is mandatory: config, tokenizer,
heldout, init.

## 3. Install via uv (10-20 min; the slow leg)

Requires Python ≥3.13; rental images usually ship older. uv fetches its own:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.13
cd ~/rent/train
uv sync --frozen        # runtime only: torch, numpy, tokenizers, fla, core (editable ../core)
```

Notes for the 4 GB RAM tier:

- **No `--extra dev`**: that pulls mypy/pytest/datasets and requires the
  kernels sibling in the lock. Runtime sync needs only `../core` present.
- uv sync is download+unzip (streaming), low RAM; the torch CUDA wheel is
  ~2.5 GB download but the SSD is 100 GB. If the linker stage OOMs, add swap
  (root): `fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile`.
- If `uv sync --frozen` refuses (stale lock), that is a home-machine problem:
  do not re-resolve silently on the rental; fall back to the bundle path.

## 4. Probe + bench (≤10 min)

```bash
cd ~/rent/train
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
.venv/bin/python tools/rent_bench/probe_gpu.py --out probe_results.json
.venv/bin/python tools/rent_bench/bench_throughput.py --out bench_results.json
nvidia-smi > nvidia_smi.txt
```

Read the probe verdict first:

| SM count | meaning | expected bf16 GEMM / triad BW |
|---|---|---|
| ≥100 | full chip, time-sliced (H100 SXM=144, PCIe=114) | 500-800 TFLOP/s / 2.8-3.2 TB/s when idle |
| ≤30 | MIG slice (SMs ∝ VRAM slice) | ~1/7 of full at 4 vRam tier |
| 30-100 | partial; recheck vendor docs | interpolate |

fp8 GEMM should roughly double bf16 on H100 (peak 2×). If a full-SM chip
benches low, suspect a busy co-tenant: rerun the bench once at another hour
before concluding (§7).

## 5. Trainer 200 steps (≤15 min)

`train` takes `--steps` directly (absolute step budget); no `--yes` needed —
that flag belongs to the separate `preflight` command only. But the shipped
config cannot run as-is on a fresh VM: `data.base_heldout` points at a local
`/mnt/...` path and `init_from` is the scp'd checkpoint. Make a rental copy:

```bash
cp configs/sft_posttrain_full.toml configs/rent_probe.toml
sed -i 's|^base_heldout = .*|base_heldout = "data-agentic-special/heldout.bin"|' configs/rent_probe.toml
sed -i 's|^gate_every = .*|gate_every = 0|' configs/rent_probe.toml
sed -i 's|^out = .*|out = "runs/rent_probe"|' configs/rent_probe.toml
```

(`gate_every = 0` removes the 50-step gate evals; pure-training tok/s is
what thresholds below are calibrated against. Without the scp'd init, delete
the `init_from` line instead — throughput identical, loss meaningless.)

```bash
.venv/bin/python -m dormouse_train.cli doctor --config configs/rent_probe.toml
.venv/bin/python -m dormouse_train.cli train --config configs/rent_probe.toml --steps 200
```

200 steps × 4×1024 tok = 819,200 tokens. Extract steady-state tok/s from the
journal (skip the first 20 steps — compile/warmup):

```bash
.venv/bin/python -c "
import json, statistics
rows = [json.loads(l) for l in open('runs/rent_probe/run.jsonl')]
tok = [r['tok_s'] for r in rows if r.get('kind') == 'step' and r['step'] >= 20]
print(f'steps={len(tok)} median_tok_s={statistics.median(tok):,.0f}') "
```

4 GB-card OOM fallback: in `rent_probe.toml` set `batch = 2`, `accum = 2`
(same 4096 tok/step). Record which setting produced the number.

## 6. Copy results home (2 min)

```bash
tar czf rent_results.tgz probe_results.json bench_results.json nvidia_smi.txt \
  runs/rent_probe/run.jsonl
scp rent_results.tgz <home>:  # or paste the three numbers in chat
```

## 7. Decision thresholds (trainer tok/s, median steps 20-200)

| tok/s | verdict |
|---|---|
| ≥35,000 | **Arbitrage real.** Full-chip time-slicing at 4 vRam price. Consider stocking up on rental days; re-verify monthly (co-tenancy varies). |
| 15,000-25,000 | MIG-like slice, comparable to local 5070 Ti. No arbitrage; rent only for convenience/CPU-RAM reasons. |
| <10,000 | **Reject** this tier/vendor for training. |

Cross-check with the probe: SM≥100 + tok/s <10k means heavy co-tenancy, not
MIG — retest once at a different hour. SM≤30 + 15-25k confirms MIG.
Local reference: 5070 Ti (70 SMs) runs this config at ~8,900 tok/s.

## Time budget

| leg | budget |
|---|---|
| clone + asset copy | ≤10 min |
| uv install (torch download dominates) | ≤20 min |
| probe + bench | ≤10 min |
| doctor + 200-step train | ≤15 min |
| copy results | ≤2 min |
| **total** | **≈45 min of the 24 h rental** |
