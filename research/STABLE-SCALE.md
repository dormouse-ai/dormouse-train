# STABLE-SCALE: architecture stability from 191M to 600M / 3B / 35B-3B-active

Audit of every width/depth/parameter-dependent rule in the current stack, with the
failure mode at larger scale, the required scaling rule, and the check that proves it.
Method: code citations (`file:line`, paths relative to repo root unless noted) plus
CPU/meta measurements from `tools/stable_scale_check.py` (no GPU, no training,
180 s full run; anchor meta-build reproduces the measured 191,351,292 params of
`configs/train138m.toml:9-14` exactly, which validates the accounting method).

Headline: the depth rule is already correct and measured; the width rules (init fan-in,
LR, router/KDA decay travel, global clip norm) are absent. Width is the scaling axis
that breaks first, at the current 768 already, not only at 2048.

## 1. Measured init variance (script: `init-variance`)

Real CPU builds, `seq=64`, seed 0. Dense unless noted. `delta` = RMS of one block's
write (`block(h)-h`); the GPT-2-style rule in code is
`write_std = 0.02/sqrt(2L)` (`src/dormouse_train/model/block.py:127`), applied to
`attn.o_proj` (`src/dormouse_train/model/gqa.py:110`), `mlp.down`
(`src/dormouse_train/model/block.py:100`), KDA `proj`
(`src/dormouse_train/model/kda.py:235`) and every MoE expert
(`src/dormouse_train/model/block.py:170`). Token rows draw `N(0, 1/d_model)`
(`src/dormouse_train/model/model.py:314`); all other projections draw fixed `0.02`
regardless of fan-in (`src/dormouse_train/model/block.py:49,98-99`,
`src/dormouse_train/model/gqa.py:41,108-109`).

Depth at fixed width d=256 (the `1/sqrt(2L)` rule works):

| L | emb RMS | final RMS | final/emb | delta mean | delta predicted (L12·√(12/L)) |
|---:|---:|---:|---:|---:|---:|
| 12 | 0.0620 | 0.0712 | 1.149 | 0.0101 | 0.0101 |
| 24 | 0.0621 | 0.0722 | 1.163 | 0.0073 | 0.0071 |
| 48 | 0.0627 | 0.0719 | 1.147 | 0.0051 | 0.0051 |

Width at fixed depth L=12 (no fan-in rule; breaks at the current width):

| d_model | emb RMS | final RMS | final/emb | emb share of final var | delta mean |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.0620 | 0.0712 | 1.149 | 76% | 0.0101 |
| 512 | 0.0442 | 0.1136 | 2.570 | 15% | 0.0304 |
| 768 | 0.0364 | 0.2062 | 5.672 | 3.1% | 0.0578 |

Branch-output variance grows ∝ fan_in (write) × fan_in (hidden preactivation) because
both stds are width-fixed; delta RMS grows ~linearly-plus in width. At d=768 the token
signal is already only ~3% of the final stream variance. Two controls at d=256, L=12:
ternary arm final/emb = 1.161 (vs dense 1.149), so `scale_for_rms`
(`src/dormouse_train/model/quant.py:120-136`) preserves init variance as designed;
the KDA-pattern arm (`kda,kda,gqa`, `c_lat=d`) gives final/emb = 1.951,
delta mean 0.0280 — KDA blocks write ~2.8× the RMS of GQA blocks at init at this width
(measured only at d=256 with no latent compression; unverified at production `c_lat=64`).

## 2. Scale-ladder accounting (script: `accounting`, meta builds)

| shape | total params | active/token (est.) | fwd GFLOP/tok (~2N_act) |
|---|---:|---:|---:|
| anchor 191M (`configs/train138m.toml`, L12 d768) | 191,351,292 | 191M | 0.38 |
| 600M-candidate: L18 d1536, d_ffn 6144, kv2, `embed_rank=128`, pattern kda,kda,gqa (proposal) | 608,014,042 | 608M | 1.22 |
| 3B-candidate: L48 d2048, d_ffn 8192, kv2, `embed_rank=128`, pattern kda,kda,gqa (proposal) | 2,855,646,704 | 2.86B | 5.71 |
| 35B: L33 d1536, E=36 top-2 + shared, vocab 65536 (`research/SPARSE-35B.md:54-59`) | 34,751,178,482 | ~3.0B (script uniform-fraction 2.83B + attn-always-on correction; component sum: 33×3×28.31M FFN + 33×5.72M attn `research/SPARSE-35B.md:55-56`) | ~5.65 |

Width-sweep accounting (script): L12 dense-FFN, head_dim 64, kv2, d_ffn=4d, vocab 32768:
d768 → 106,407,388 params; d1024 → 184,504,060; d1536 → 406,806,844; d2048 → 717,255,548.

## 3. Per-axis audit

| axis | current code rule (file:line) | breaks at | required scaling rule | check / test |
|---|---|---|---|---|
| 1 Init, depth | write_std `0.02/√(2L)` `model/block.py:127`; emb `1/√d` `model/model.py:314` | nothing to 48 measured (ratio flat 1.15) | keep; extend to loop passes: extra passes reuse same blocks, contraction is gate-side (`model/loops.py:347-348`) | script `init-variance` depth grid (done) |
| 1 Init, width | non-write std fixed 0.02, write std has no fan-in term `model/block.py:49,98-100`, `model/gqa.py:41,108-110`, `model/projections.py:38,92-95` | already at d768: final/emb 5.67, delta ∝ width (§1). At d2048/3072 branch writes dominate the stream; kernel-regime, no feature learning | std_nonwrite = `0.02·√(768/fan_in)`; write_std = `0.02·√(768/fan_in)/√(2L)`; emb stays `1/√d`. Acceptance: absolute delta RMS flat across widths (final/emb will still grow ∝√d by construction of emb init — do not use it as the width criterion). Calibrate KDA `proj` separately (2.8× anomaly §1) | script width grid flatness; rerun after fix, assert delta_mean(d2048)/delta_mean(d768) ∈ [0.8, 1.25] |
| 2 Norm placement | pre-norm RMSNorm ε=1e-6 everywhere: `model/block.py:46,132,159,247-253`; final norm `model/model.py:306` | post-LN survives only in loop `pure` form: `model.norm(inner)` per extra pass `model/loops.py:345` (default `loop_pure_norm=true` `config.py:234`) and dual-stream pure `model/loops.py:474`. Measured harmful: post-LN .115/.040 vs residual+injection .773/.377 (`research/NEXT-MODEL-ARCH-v3.md:180-182`); production loop form has no post-LN (`research/LOOP-REALTEXT.md:42-46`) | ship only `residual` form for pretrain; pure+norm only as labelled research arm. Note current prod configs are inert here (`loop_passes=1`, `configs/train138m.toml:39`, `configs/production.toml:34`) | grep gate: `loop_form != residual` with `loop_passes>1` requires explicit research marker; pass-curve probe (state RMS by pass, `research/LOOP-REALTEXT.md:137-149` shows 4.4→120.7 inflation on the rejected arm) |
| 3 LR transfer (muP) | one width-free scalar: `train.lr` (`config.py:517`), schedule multiplies the fraction only (`train/schedule.py:125-169`, applied `train/trainer.py:566-572`); builder peaks are constants (`lr_muon=2.5e-4`, `lr_adamw=2e-4` `config.py:559-560`; 8-bit uses `train.lr` `optim/eightbit.py:705`). The only width rule today is a comment: “square-root rule … predicts about 1e-5” (`configs/train138m.toml:57-59`) | d2048/3072: fixed Adam lr ⇒ per-element step constant but preactivation/kernel regime from axis 1; optimal Adam lr falls ~1/width (muP) — constant lr either diverges or undertrains features; embed/head (Adam arm) most sensitive | per-group table below (§4), fitted by the width-sweep gate (§5), not assumed. a_bias/scales/vectors width-free | width sweep (§5): optimal-lr log-log slope per width; adopt fitted slope |
| 4 KDA decay | `alpha=exp(-softplus(Wx+b))`, `b=-4` all channels `model/kda.py:74,211,386`; floor `alpha≥max(repr(chunk), backward(γ))` `model/kda.py:89-113,194,394`; chunk 64, γ window 32 `model/kda.py:86,191`, `config.py:329-332`; q/k L2-normalised `model/kda.py:373-374` | single timescale for every channel: half-life 38 tokens at init (script). A 4M-half-life channel needs bias ≈ −15.6 (softplus⁻¹(ln2/4e6)); from −4 at Adam lr 1e-5–6e-5 that is ≥2×10⁵ steps of sign-constant gradient, and dα/dwork →0 as α→1. Fast side capped: floor(64)=0.258 (script) ⇒ min half-life 0.51 tok in chunk form. Decay net is rank-`head_dim` (64) for all heads `model/kda.py:209-210` — timescale diversity per head is fixed at any width | init `a_bias` per channel on a log half-life grid, H ∈ [16, max(4096, target)] tokens: bias = ln(ln2/H) (small-softplus branch); keep chunk=64, carry state across chunks for long streams | script `kda-state`: state RMS flat 0.0165 over 32 carried chunks at init (done). Trained-weight/long-stream state is unverified (§7) |
| 5 Attention / RoPE | scale `head_dim^-0.5` `model/gqa.py:102,160-161`; no softcap anywhere in `model/gqa.py`; RoPE base 10⁴ fixed `model/gqa.py:44,116`, table is a non-persistent buffer `(max_seq × head_dim/2)` `model/gqa.py:121-122`; seq > max_seq refused loudly `model/gqa.py:146-151` | exact GQA past the trained window: lowest RoPE period ≈47k tokens, so at seq 4096 the slowest pair rotates only 0.55 rad in training. Materialising a 4M table costs 1.024 GB/layer fp32 (script) ×11 GQA layers at 35B = 11.3 GB (`research/SPARSE-35B.md:116-117`). No NTK/YaRN/θ-scaling exists in tree | keep the scoped claim verbatim (“no exact attention beyond the trained 4,096-token RoPE range”, `research/NEXT-MODEL-ARCH-v3.md:229-234`); long context rides KDA state + compressed representatives. Any exact-attention extension needs base scaling (NTK-aware θ′ = θ·s^(d/(d−2)) for extension s) + retrain at the new window, never table-building at 4M | script `accounting` rope bytes; gate: `seq_len` ≤ trained window is already loud (`model/gqa.py:147-151`) |
| 6 MoE / router | softmax over all experts → top-k renormalised `model/moe.py:153-156`; aux-free `balance_bias`, step 0.001, clamp ±1 `model/moe.py:24-26,99-116`, updated once per forward before blocks `model/model.py:502-517`; router init fixed 0.02 `model/moe.py:77`; capacity slots = mean+6σ, overflow dropped+counted, weights not renormalised `model/moe.py:186-192,222-235`. No router z-loss. DeltaExperts instead: Switch load-balance loss ×0.01 `model/delta.py:145-149`, `config.py:180`, wired `model/model.py:964` | experts=1 is inert by design: bypass returns shared+expert, router grad is None (script measured; code `model/moe.py:131-151`) — this is the shipped 191M shape (`configs/train138m.toml:35-38`). Router logit std grows ∝√d at fixed init std ⇒ balance clamp ±1 relatively weaker at width. Capacity overflow silently shrinks routed output (script: 96/128 assignments dropped at capacity=4) | router init ∝1/√d; for 35B use E=36, top-2, shared=1 with staged training (cluster shards → router distillation + load-balance aux → joint) per `research/SPARSE-35B.md:58,210-214`, gated on router grad >0 and non-degenerate assignment (`research/SPARSE-35B.md:319-322`). For 600M/3B dense shapes, MoE is not the default: widened dense beat MoE by 0.4975 BPB @800 steps (`research/MOE-VS-DELTA.md` via `research/NEXT-MODEL-ARCH-v3.md:285`) | script `moe-router`: E1 grad None vs E8/k2 grad-norm 25.3 (done); per-run: `dropped` counter = 0 proof, expert-hits entropy journalled |
| 7 Quant scales | ternary scale per matrix, RMS-matched init `model/quant.py:120-136,541`; STE grad Σg·code `model/quant.py:177-186`, deferred batched `model/quant.py:458-509` called `train/step.py:134-135`; fp4-dw scale grad uses dense-identity stash `model/quant.py:438-467,494-504`; 3/4-bit step is detached per-row absmean `model/quant.py:235-254`; block-0 int4: `hi_precision_blocks` swaps first blocks to `int4_native` + factor bits=4 `model/model.py:290-295`, `model/block.py:215-223` | learnable `.scale` has no positivity/monotonicity guard in the dense path (no clamp found in `optim/`/`train/`; only the fp4 GEMM floors it at fill time `model/lowbit_mm.py:237`). Scale init ≈ shadow RMS (0.012–0.024 measured, script `scale-init`); write-matrix scales shrink ∝1/√(2L) while Adam step stays ~lr ⇒ relative step/lr-per-step grows with depth; a sign crossing flips a whole matrix. Spike history is real: 1.36e33 grad on `beta.scale` (`train/gradclip.py:5-7`) | clamp `.scale ≥ 0.25×scale_RMS(shadow)` (or log-parameterise) after each step; journal min/max scale. Existing guards keep: fp4 activation store refused without param_clip (`config_validate.py:143-151`), per-param cap before NaN guard (`train/step.py:150-154`), activation floors `model/lowbit_mm.py:163-165,209,223` | script `scale-init` (done, all positive at init); per-run assert min `.scale` > 0 in journal; canary: scale crossing 0.25×init aborts |
| 8 Optimizer routing | Muon `route()`: embed/head→AdamW, 2D→Muon, ≤1D→AdamW, else LoudError `optim/muon.py:152-168`; Muon step RMS = lr via ColRow + √fan_in `optim/muon.py:365-372`; betas: Muon arm (0.9,0.95) `optim/muon.py:62,282`, plain AdamW and 8-bit (0.9,0.999) `optim/muon.py:65,229`, `optim/eightbit.py:705`; 8-bit groups are exactly decay/no-decay from `decay_groups` `optim/eightbit.py:680-684` over `optim/adana.py:175-192` (2D non-table decay; scales/biases/tables no-decay); fused buckets key on the param group itself `optim/eightbit.py:563-593` — no separate fused-arm group exists (the audit-found fused bug class is absent from the builder) | measured: KDA `conv.weight` (3D) is REFUSED by `route()` (script `muon-route`) ⇒ Muon cannot build any KDA-pattern stack today; `a_bias` [heads×64] and `beta.weight` route to Muon, so the decay bias gets a polar/ColRow step. DeltaExperts factors are 3D `[E,d,rank]` (`model/delta.py:90-91`) — same refusal by code reading (not run). No shipped config uses `optimizer="muon"` (all `configs/*.toml` are adamw8bit/adamw), so this arm is unproven at any scale | route by name class, not ndim alone: `*.conv.weight`, `a_bias`, delta factors → AdamW groups; keep embed/head exclusion; then re-run route table. 8-bit arm is the scale default (beta2=0.999 documented `optim/muon.py:64-65`) — but flag: beta2 0.999 second-moment horizon ≈1000 steps on sparsely-hit experts is unverified | script `muon-route` refusal list (done); builder test: every named param of a KDA+MoE+Delta stack has a route, zero refusals |
| 9 Spikes / clip / EMA / resume | NaN guard after per-param clip, skips step with zeroed grads `train/step.py:140-175`; PerParamClip caps at 4×EMA of clipped peak, decay 0.99 `train/gradclip.py:186-208`, `config.py:589-592`; global clip fixed norm 1.0 in configs (`configs/train138m.toml:68`), applied `train/step.py:176`; EMA decay 0.995 from 50% (`config.py:600-603`, update `train/ema.py:98-144` after optimizer `train/trainer.py:638-647`); resume identity keys incl. layers/d_model/heads/d_ffn/vocab/seq_len/MoE counts `train/resume.py:37-138`, loud refusal `train/resume.py:220-226` | global-norm clip at fixed 1.0: at constant per-element grad RMS the norm grows ∝√N_active (191M→3B ≈ ×4) ⇒ the same ceiling clips ~4× harder at 3B, silently shrinking effective LR. EMA window is 200 steps fixed (half-life 138 steps) regardless of run length/tokens-per-step; benefit retracted as a standing rule — sign flips between checkpoints (`research/ABLATION-MATRIX.md:34`, `research/NEXT-MODEL-GATES.md:161-163`). EMA shadow costs +2 B/param (`research/SCALING-LADDER.md:73-82`) ⇒ +70 GB at 35B. Resume `_RESUME_KEYS` misses same-shape function changers: `rope`, `attn_parallax`, `kda_chunk`, `kda_gamma`, `factor_bits`, `hi_precision_blocks`, `delta_*`, `moe_dispatch`, `moe_capacity`, `loop_gqa_every` (shape changers are still caught loudly by `load_state_dict` `train/resume.py:239`) | grad_clip as RMS ceiling: clip = rms_ref·√N_grad, journal grad RMS. EMA decay from a token window (`decay=exp(-tok/step / window_tok)`) or off ≥3B unless per-run W1 live-vs-average gate passes; resume keys += the missing list above | unit: resume with `kda_chunk` 64→128 must refuse by name; journal: grad RMS trend vs clip fraction per rung |

## 4. muP-style LR table (to be fitted by §5, d_ref = 768)

| group | today | required multiplier at width d |
|---|---|---|
| embed / tied head (AdamW8Bit) | `train.lr` const | ×(768/d) |
| hidden matrices, AdamW8Bit (qkv, gate/up/down, KDA proj/beta/gate, a_down/a_up, router) | `train.lr` const | ×(768/d) |
| hidden matrices, Muon | `lr_muon` const, per-element RMS step = lr (`optim/muon.py:366-372`) | ×1 in RMS terms; verify in sweep (relative step grows once init gets fan-in scaling) |
| write matrices (`o_proj`, `down`, KDA `proj`) | same as hidden | same as hidden per arm; init per axis 1 |
| vectors: norms, biases, `.scale`, `a_bias`, loop gates | AdamW subgroup `train.lr` | ×1 (width-free); move `a_bias` off Muon (axis 8) |
| MoE/Delta router | hidden group | ×(768/d) and init ∝1/√d (axis 6) |

Caveat: muP transfer is a hypothesis for this stack until the sweep gate fits the
slope. Width also changes the ternary body (code-boundary statistics are
scale-free — `model/quant.py:90-104` — but shadow-vs-scale relative steps are not),
so the sweep must run the shipping ternary arm, not a dense proxy.

## 5. Width-sweep gate (muP validation; training NOT run here)

Accounting is scripted above (§2). Training design: widths 768/1024/1536/2048 at
L=12, head_dim 64, kv=2, d_ffn=4d, vocab 32768, `embed_rank=128`, pattern
kda,kda,gqa, `c_lat=64`, ternary native, `hi_precision_blocks=1`, seq 2048,
batch 1 × pack 4 (8192 tok/step), seed 7, 1500 steps = 12.3M tokens per cell.
LR cells per width: muP prediction `1e-5·(768/d)` × {0.3, 1, 3} plus the constant
anchor `1e-5` (16 runs). Gate: per width, optimal lr = argmin held-out BPB at step
1500 (identical eval batches); fit log(opt-lr) vs log(d). Adopt the fitted slope
(expected ≈ −1 for Adam groups); slope ≈ 0 falsifies muP transfer for this stack
and the constant-lr rule stands with the axis-1 init fix still required.
Wall estimate (ESTIMATE): worst cell d2048 ≈ 4.30 train-GFLOP/tok × 12.3M tok
≈ 5.3e16 FLOP ≈ 0.5 h at 29.1 TFLOP/s (`research/SCALING-LADDER.md` via
`research/NEXT-MODEL-ARCH-v3.md:158`); total ≈ 4–6 GPU-h.

```bash
cd /home/sehaxe/dormouse2/train
mkdir -p configs/mup_sweep
python3 - <<'PY'
import pathlib, re
src = pathlib.Path("configs/train138m.toml").read_text()
for d in (768, 1024, 1536, 2048):
    for tag, lr in [("const", 1e-5), ("mup03", 1e-5 * (768/d) * 0.3),
                    ("mup1", 1e-5 * (768/d)), ("mup3", 1e-5 * (768/d) * 3)]:
        t = src
        t = re.sub(r"d_model = \d+", f"d_model = {d}", t)
        t = re.sub(r"n_heads = \d+", f"n_heads = {d//64}", t)
        t = re.sub(r"d_ffn = \d+", f"d_ffn = {4*d}", t)
        t = re.sub(r"lr = [\d.e+-]+", f"lr = {lr:.3e}", t, count=1)
        t = re.sub(r'out = "[^"]+"', f'out = "runs/mup_sweep/d{d}_{tag}"', t)
        t = re.sub(r"max_file_mb = [\d.]+", "max_file_mb = 0.0", t)  # anchor cap 90MB refuses wider models
        pathlib.Path(f"configs/mup_sweep/d{d}_{tag}.toml").write_text(t)
PY
for f in configs/mup_sweep/*.toml; do
  .venv/bin/python -m dormouse_train.cli train --config "$f" --steps 1500
done
```

## 6. Scale-ladder checklist (re-verify before launch at each rung)

600M (L18 d1536 candidate, 608M):
- [ ] init: script width grid flat after fan-in fix (delta RMS d1536 within ±25% of d768); KDA-pattern delta anomaly re-measured at d1536/`c_lat=64`
- [ ] LR: sweep-fitted slope applied per group (§4 table); warmup ≥2% held (anchor `configs/train138m.toml:60`)
- [ ] router: none (dense FFN) unless MoE arm passes the §3 axis-6 gates; `dropped=0` journal proof if capacity dispatch (`configs/train138m.toml:38` shape)
- [ ] scales: `.scale` positivity clamp in place + min-scale journalled; block-0 int4 (`hi_precision_blocks=1`) re-verified after any `factor_bits` change
- [ ] context: seq 2048 (or 4096 per `research/NEXT-MODEL-ARCH-v3.md:241` decision) only; KDA state RMS probe over ≥32 carried chunks on the trained checkpoint

3B (L48 d2048 candidate, 2.86B):
- [ ] all 600M items, plus: depth grid at d2048 (final/emb will grow ∝√d by emb construction — judge absolute delta RMS, §3 axis 1)
- [ ] grad-clip converted to RMS ceiling (√N_active ×~3.9 vs anchor); PerParamClip ceilings re-seeded (first-step seeding clips nothing, `train/gradclip.py:187-191`)
- [ ] EMA: token-window decay or off; never promote average without W1 live-vs-average comparison (`research/NEXT-MODEL-GATES.md:161-163`)
- [ ] resume: extended `_RESUME_KEYS`; shape-change resume must refuse by name in a unit test before the run, not at step N
- [ ] AdamW8Bit beta2=0.999 vs Muon-arm 0.95 chosen deliberately and journalled; Muon only if route refusals fixed (axis 8)

35B / 3B-active (SPARSE-35B geometry, §2):
- [ ] all 3B items, plus: staged protocol only (dense skeleton → per-expert shards → router distillation + joint) `research/SPARSE-35B.md:158-226`; monolithic joint training is infeasible on the measured host (`research/SPARSE-35B.md:154`)
- [ ] router: E=36 top-2 shared=1, router grad >0 gate and assignment-entropy gate before Stage-B spend (`research/SPARSE-35B.md:319-322`); identical-copy upcycling forbidden before cluster training (`research/SPARSE-35B.md:311-317`)
- [ ] context: 4M claim stays scoped (KDA state + HCA/CSA representatives, no exact GQA past 4096); RoPE table built only at train window (1.05 MB/layer at 4096, script)
- [ ] scales/experts: per-expert ternary tax measured at shard gate — experts see 0.4–0.6 tok/param vs the ≥1.3B-param/100B-token parity regime cited at `research/SPARSE-35B.md:302-307`
- [ ] memory: EMA dropped in shard phases (decision `research/SPARSE-35B.md:174,196`); optimizer+EMA bytes re-counted at the rung's exact shape before launch

## 7. Unverified items (explicit)

1. All trained-weight behaviour at widths >768: no training was run (by design);
   init/KDA-state/MoE numbers above are at-init or tiny-input measurements.
2. KDA state bound over >2048-token streams and at trained weights: measured flat
   only over 32 chunks × 64 tokens of random input at init (script `kda-state`).
3. KDA-pattern init anomaly (2.8× delta) at production width and `c_lat=64`.
4. Muon arm end-to-end at any scale (no shipped config; KDA conv refusal measured
   on a tiny module). DeltaExperts-factors refusal is by code reading, not run.
5. Beta2 0.999 (8-bit/plain AdamW) vs 0.95 (Muon sub-arm) effect on sparse experts.
6. `.scale` sign drift over training: no clamp exists (static finding); drift rate
   unmeasured.
7. Any exact-attention quality past 4096 tokens: unclaimed by design (§3 axis 5).
8. Loop `pure` form beyond the cited proto/real-text measurements: rejected for
   pretrain there (`research/LOOP-REALTEXT.md:151-160`); not re-measured here.

Reproduce: `.venv/bin/python tools/stable_scale_check.py` (180 s CPU) or
`.venv/bin/python tools/stable_scale_check.py --quick` (33 s: depth grid + KDA state).
