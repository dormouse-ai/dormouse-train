# dormouse-train

Training engine for dormouse models: PyTorch, Python 3.13+, uv. One TOML config, one
run journal (`runs/<id>/run.jsonl`), one rolling checkpoint, and a counter for every
mechanism that claims to be on.

Status: **research / preproduction** (v3 branch, December 2026). The active research
recipe is a 650M-class latent-MoE hybrid; there is no distributed trainer or serving
release. Every number below comes from a run recorded in `research/` or `runs/`.

## Current recipe (650M-class)

Reference configs: `configs/650m_moe_latent_msa2.toml` and
`configs/650m_moe_latent_gqa.toml` (the GQA control). 15 layers, `d_model=1280`,
20 heads, `head_dim=64`, `d_ffn=128` shared expert, `attn_pattern=["kda","kda","msa2"]`
x5 = 10 KDA + 5 MSA2-lite layers (GQA removed from the MSA2 recipe; the GQA control
keeps 10 KDA + 5 GQA). Routed path: K3 Stable LatentMoE, E64, latent width 192,
top-1, routed expert width 1024, SG-Top1 router with a Quantile-Balancing/sign
selection bias, compact dropless dispatch (`moe_dispatch="stacked"`). AttnRes P1
(`attnres=true`, `loop_passes=1`). Weights are ternary 2-bit (`ternary_native`) with
block 0 at nvfp4; activations are nvfp4 per-16 E4M3; optimizer is AdamW8Bit with a
bf16 shadow; CUDA graph and gradient checkpointing are on. See
`docs/ARCHITECTURE.md` for the details and `docs/CURRENT-STATE.md` for mechanism
verdicts.

The 2B recipe (E216, same v6 family) is 1,999,638,321 total parameters, 97,455,921
active, packed file 516.3 MB at a 600 MB budget; see
`research/ACTSTORE-2B-2026-12-26.md`.

## Measured numbers

| what | number | source |
|---|---|---|
| Parameters, 650M latent MoE GQA / MSA2 | 651.9M / 653.6M total; ~94.5M active (GQA) | `research/MSA2-CSA-DESIGN.md`, `research/EXP-MSA2-650M-650m_moe_latent_msa2_msa2_200.json` |
| Train step, 650M GQA, CUDA graph, 50-step profile | 192.95 ms/step, 42.5k tok/s, peak 6.634 GiB | `research/KERNEL-PRIORITY.md` |
| Train step, 650M MSA2 kl0, 200 steps | 184.8 ms/step (~44.3k tok/s), peak 7.53 GiB | `research/EXP-MSA2-RESULT.md` |
| Decode, batch 1, CUDA graph, max_seq 2048 | 2.152 ms/token (~465 tok/s); eager 40.7 ms | `research/KERNEL-PRIORITY.md` |
| 650M 200-step BPB, GQA vs MSA2 kl0 | 2.655631 vs 2.661224 (Delta +0.0056) | `research/EXP-MSA2-RESULT.md` |
| 128k state-passing, MSA2, 200 steps | 15.75 s/step, 8.3k tok/s, peak 8.52 GiB, BPB 2.7393 | `research/longctx/RESULT.md` |
| 128k vs 32k GQA BPB, same 200-step budget | 2.7393 vs 2.7035 (+0.0357) | `research/longctx/RESULT.md` |
| MSA2-lite 191M screen, 4000 steps, 2 seeds | mean Delta BPB +0.0029 (2048) / -0.0028 (8192), within noise | `research/EXP-MSA2-RESULT.md` |
| AttnRes P1 control, 191M, 4000 steps | BPB 2.0042 vs dense 12L ~2.07 (-0.07) | `research/EXP-ATTNRES-ALT-RESULT.md` |
| IsoQuant 3-bit KV, K+V per (token, kv-head) | 52 B vs 256 B bf16 = 4.92x smaller | `tests/test_kvquant.py` |
| 2B E216 20-step run (fp4 actstore, pack_docs=2) | 13.12 GiB peak, 291.6 ms/step, 14,049 tok/s, BPB 4.194 | `research/ACTSTORE-2B-2026-12-26.md` |

## Quick start

`dormouse-core` is a sibling checkout. Clone it beside this repository, then install,
reproduce, and run the gate:

```bash
git clone --depth 1 --branch v0.1.0 https://github.com/dormouse-ai/dormouse-core ../core
make install        # uv sync --frozen --extra dev
make repro          # synthetic 32k-BPE corpus, 5 optimizer steps + eval on CPU
make check          # full CPU gate
```

The fused Triton path lives in the separate `dormouse-kernels` repository and is
optional. It is installed from a release wheel by the `kernels` extra; with the
sibling checkout present `make install-kernels` syncs `--extra kernels`.

The console script is `dorm-train` (module `dormouse_train.cli`):

```bash
dorm-train plan   --config configs/train600m_msa2.toml
dorm-train doctor --config configs/train600m_msa2.toml
dorm-train train  --config configs/train600m_msa2.toml [--steps N] [--resume]
dorm-train health --dir runs/train600m_msa2
dorm-train eval   --config configs/train600m_msa2.toml --checkpoint runs/train600m_msa2/ckpt.pt
```

Shipped configs point `[data]` at local token bins; replace those paths before a run.
`train --resume` continues from `ckpt.pt`; `health` exits 1 when the journal stops
moving.

## Tests and gates

`make check` runs, in order:

- `bash tools/file-size.sh`: 660-line cap and 120% growth ratchet against
  `tools/file-size.baseline`.
- `python tools/anti_slop.py`: no `.item()` or `data_ptr` in the training path.
- `python -m ruff check .`
- `python -m ruff format --check .`
- `python -m mypy src` (strict, Python 3.13)
- `python -m pytest -q --cov=dormouse_train --cov-report=term-missing` (coverage
  floor 80, `pyproject.toml`)
- `python tools/repro.py --out /tmp/dormouse-repro`

GPU tests are marked `gpu` and need CUDA: `make test` runs the full suite; in CI they
run on a self-hosted runner only when `vars.GPU_RUNNER_ONLINE == 'true'`.

## Layout

```
src/dormouse_train/model    KDA, MSA2, GQA, AttnRes, MoE/latent, lowbit/quant,
                            actstore, decode, KV codec, loops, bits
src/dormouse_train/data     token bins, manifests, EOS, MinHash, SFT
src/dormouse_train/train    step, CUDA graph, checkpoint, health, resume, identity
src/dormouse_train/eval     BPB, verifier, SFT eval
src/dormouse_train/optim    AdamW, AdamW8Bit, Muon (fused Triton), ADana
src/dormouse_train/posttrain SFT/reward/evolution helpers (partial)
src/dormouse_train/conveyor  data conveyor tooling
configs/                     shipped TOML configs; configs/archive/ holds old sweeps
tools/                       reproduction, benchmarks, research screens, analysis
research/                    experiment reports, JSON artifacts, per-topic notes
docs/                        ARCHITECTURE.md, CURRENT-STATE.md
tests/                       pytest suite (gpu marker for CUDA-only tests)
```

Boundaries: `data` never imports `model`, `model` never imports `train`, `train` never
imports `posttrain`. `dormouse-core` and `dormouse-kernels` are dependencies only. One
public class per module; a second one requires `__concepts__`.

## What this does not do

- No distributed training, FSDP, or multi-node path. One process, one GPU (or CPU).
- No production inference server or export format; `decode`/`generate` and
  `tools/serve_openai.py` are research tools. `ckpt.pt` is a training checkpoint.
- Post-training is partial: SFT has a masked loss; DPO/RLVR/retrieval are not
  validated end to end.
- Research gates that did not pass stay documented: Muon FAIL, TetraBack FAIL,
  UpLoop NO-GO, 191M loops NO-GO, RotQuant NO-GO. See `docs/CURRENT-STATE.md`.

## License

Apache-2.0. See `LICENSE`, `NOTICE`, `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`.
