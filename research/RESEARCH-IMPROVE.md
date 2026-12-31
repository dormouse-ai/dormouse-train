# RESEARCH-IMPROVE: ranked improvement backlog by technology line

Date: 2026-12-12 (~03:15 +03 snapshot). Docs only; no code, training, or downloads
were run for this backlog. No commit.

Owner rule applied throughout: technologies are FIXED, never discarded. Every
refuted form appears below with its remaining named suspect and next fix. A form
is buried (STOP list) only where ≥2 independent forms measured it futile, or where
the defect is proven by construction in code.

## Evidence verification (all 29 mandated files read)

Verified present on disk 2026-12-12 in `train/research/` (size bytes):
`LOOP-INJECT.md` 22085, `LOOP-DEQ.md` 16642, `LOOPS-EQ-DEPTH.md` 12013,
`LOOPS-BEAT-DEPTH.md` 10594, `SEMANTIC-LOOP.md` 12873, `JEPA-FAITHFUL.md` 20378,
`JEPA-INTEGRATION.md` 22911, `JEPA-SEG-FIX.md` 6616, `JEPA-PARA-DIAG.md` 8113,
`JEPA-ARG-DIAG.md` 5732, `TAPE-REVERSE.md` 26460, `TAPE-INMODEL.md` 10206,
`RTI.md` 11000, `PYRAMID-IVF.md` 5764, `INFINITE-CONTEXT.md` 22387,
`GQA-SHARP.md` 15107, `CONTEXT-CSA-HCA.md` 26455, `NATIVE-MULTIMODAL.md` 39438,
`MTP-PROTO.md` 9265, `SPEED-100K.md` 14787, `RANK-CHOICE.md` 7969,
`MOE-VS-DELTA.md` 11683, `THREE-BLOCK.md` 7103, `ADAPTIVE-LOOP.md` 8917,
`ELASTIC-LOOP.md` 6864, `LATENT-COMPRESS.md` 13377,
`TOKENIZER-64K-DECISION.md` 14650, `BEST-DATA.md` 40459,
`NEXT-MODEL-GATES.md` 26415.
**Absent: none.** Extra file used for the super-adaptive line (not in the mandated
list, present): `SUPERADAPTIVE.md`. Night supervisor report present:
`/home/sehaxe/night-2026-12-12/REPORT.md` (updated 2026-12-12T03:14+03, deadline
09:00+03). No mandated file contains a PENDING section naming a running agent;
the only RUNNING claims come from the night supervisor (below).

## Ranking method

Score = expected gain ÷ cost, gain = measured headroom × scope.
Scope weights: pretrain-wide (every token of the 3.83B-token next run, or every
future run) = 1.0; decode/serving-only = 0.5; long-context/agent niches = 0.25–0.3;
synthetic-probe-only value = 0.2. Headroom is discounted (×0.3) where the only
measurement is a single-seed 800-step screen (`NEXT-MODEL-GATES.md` §4 gate-4
rule: 3 seeds, 95% CI over seed deltas excludes 0, BPB claims ≥0.005).
Costs are estimated from measured rates in the repo (basis table at the end),
labelled arithmetic where extrapolated. RUNNING items are not ranked as proposals.

## Top 5 next iterations (ranked)

| # | Iteration | Gate (numeric, decisive) | Cost | Why this rank |
|---|---|---|---|---|
| 1 | MoE→widened-dense 3-seed confirm + production-scale ternarised delta-on-B arm (T15) | B beats A by >0.01 BPB@800 on 3 seeds (screen: −0.4975 BPB measured once); delta arm beats B by >0.01 and fits 90 MB export budget | ~0.15 GPU-h (measured 268–282 s/arm) | Largest measured quality headroom in the whole backlog at the lowest cost |
| 2 | 64k tokenizer final-mix retrain + 32k-vs-64k BPB A/B (T18) | ≥10.0% fewer tokens vs shipped 32k on final-mix heldout AND BPB@800 Δ ≤ +0.01 (non-inferiority) | ~1.5 CPU-h + 0.15 GPU-h | −11.01% tokens measured; pretrain-wide; unblocks data build |
| 3 | Launch-gate debt: C1 reload-probe in trainer + `tape_read` counter + P10 wrapper (T20) | P1–P10 smoke green on exact launch config; every ON mechanism counter >0; reload-vs-journal Δ journalled | dev-only, CPU-minutes | Prevents silent-dead-mechanism runs (4 measured incidents); cheapest insurance in repo |
| 4 | Thread `ffn_tsct_rank` into MoE path + 3-seed r128-vs-r512 (T15) | Rank-live proof (factor grads >0 in MoE branch); tie <0.01 BPB → pick faster; else CI excludes 0 | 0.12 GPU-h (measured 68–83 s/arm) + small code change | +12% tok/s at tied BPB, pretrain-wide, near-free |
| 5 | fp4 non-GEMM profiling → epilogue fusion + dense-fallback fix (T16) | ≥1.2× tok/s same-window bracketed AND Δloss ≤0.02@300 steps; interim ≥32k clean tok/s | dev 1–2 d + ~0.1 GPU-h bench | ×1.54 free-GEMM ceiling (~38k vs 25,340 clean measured); multiplies every future 44 h run |

Critical-path note (not a rank change): item 6 (data probes, T19) must freeze the
mix before item 2's retrain can run; items 1/4/5 are independent of both.

## Already RUNNING (do not duplicate)

Source: `/home/sehaxe/night-2026-12-12/REPORT.md` + `supervisor.log`, snapshot
2026-12-12T03:15+03 (supervisor pid 3504929, alive, waiting on GPU claim).

| Stage | State | Owner file | Gate it is running against |
|---|---|---|---|
| 01-moe-a (MoE control, 800 steps) | DONE rc=0, 282 s | night log `01-moe-a.log` | BPB@800 measured **3.6053** |
| 02-moe-b (widened dense, 800 steps) | DONE rc=0, 268 s | night log `02-moe-b.log` | BPB@800 measured **3.1078** (Δ −0.4975 vs A) |
| 03-moe-c (dense+Delta E=256 r=216) | FAILED rc=1 in 7 s: quantised file 203.6 MB > 90.0 MB budget (`trainer.py:367`) | night log `03-moe-c.log` | Never trained; fix is backlog item 1 / T15 |
| 04-threeblock-a (12-layer, 800 steps) | STARTED 03:17:01 (REPORT.md still shows pending; supervisor.log is current) | `configs/three_block_a.toml` | B within 0.02 BPB of A viable; A by >0.05 → 12L stands (T4) |
| 05-threeblock-b (3-block looped) | PENDING behind 04 | `configs/three_block_b.toml` | same as above |
| 06-multimodal-smoke (500 steps, arms B/A) | PENDING behind 05 | `tools/night_stages/30-multimodal-smoke.sh` → `tools/vision_smoke.py` | B ≥80% exact line, A ≤2%, counters >0 (T11) |

Adjacent running work (not a night stage): SPEED-100K bracket processes held
the GPU claim at 03:15–03:16 (`runs/speed100k/control8192` pid 3511948, then
`runs/speed100k/fp4both8192` pid 3512946, per `supervisor.log`). Those are
control/fp4-both reruns; the fusion iteration (item 5) is not started.

No other technology line has an agent running its next iteration: no PENDING
sections exist in the 29 evidence files (scanned), and no other supervisor report
was present.

## STOP list (do-not-retry; ≥2 independent forms measured, or proven in code)

| Form | Evidence (≥2 forms) |
|---|---|
| Scalar gate-blend β damping as loop fix | `LOOP-INJECT.md` iter3: Bg d2 .285 vs B-none .773 (3 seeds, harmful) + pure A3g .043 vs A3-none .038 (null). Two block forms. |
| Per-pass ω over-relaxation table | iter3 B-none-omega d2 .432 vs .773 and test-pass blowup (diff-dist 29.5→93.6, passes 6→8) + iter4 A3-omega-clamp .040 vs .038 (null). Shared-scalar ω was never tested; table form only is stopped. |
| Clamp-at-init per-token gate `clamp(W h,0.05,1)`, zero-init | Zero gradient below floor by construction (`LOOP-INJECT.md` iter4, `tools/step_jepa_proto.py:126-129` form); measured null as A3-ptgate d2 .043. Sigmoid form with live gradient is a different form (see T2). |
| Per-position tape bank as sequence memory | Code proof: each position's bank holds only its own hidden state, write=read same weights (`src/dormouse_train/model/loops.py:682-685,696-698`, via `TAPE-REVERSE.md`). Measured: identical exact-match wall to shared content tape (0/200 @64/128, both forms, train 4–32). |
| Mean-pool segmentation for JEPA bolt-on | 8 segmentations all < 0.04 gate: turn 0.0131, tool-call 0.0029, arg-only 0.0115, turn-minus-template 0.0145, paragraph 0.0277, D5-merged 0.0151, sentence3 0.0076, fixed256 0.0118 (`JEPA-SEG-FIX.md`, `JEPA-PARA-DIAG.md`, `JEPA-ARG-DIAG.md`). End-of-span pooling remains open (T5). |
| Pyramid pooled-bound best-first descent | Constructive counterexample: pooled (5,0)+(0,5)→(5,5) score 10 beats true winner (4,4)=8, so keep-1 drops the winner (`PYRAMID-IVF.md`); prior measurement scanned 221,414/262,144 keys (84.5%) for top-1 guarantee on same checkpoint. |
| Zero-shot plug-in mean-pool HCA on a dense-trained checkpoint | Pure HCA128 relerr 0.69–0.92 (tiled), HCA32 also fails, best hybrid (L11 global win8192) 0.230 vs gate ≤0.05, every layer (`CONTEXT-CSA-HCA.md` §5). Trained-from-scratch CSA/HCA is a different form (T9). |
| Mean-pool latent verbatim reconstruction at K=2×64 | Latent top-1 10.6% and pooled-768 upper bound 10.7%, both < 30% gate; toy latent LM +0.44 BPB at equal wall (`LATENT-COMPRESS.md`). Larger-K / AR-decoder forms remain (T17). |
| "Ideal block-sparse retrieval at ≤10% scan" claim on the current checkpoint | KDA keys: best mass 0.359 (`INFINITE-CONTEXT.md` arm B). GQA keys: oracle selector itself fails layers 2/5/8 at every m≤512 (`GQA-SHARP.md`). Re-enable only via the T9 gate on a new checkpoint. |

---
## Per-technology backlog

### T1. Loops, residual form (B-none) — depth curriculum. Rank 11
- Verdict: seen-depth learning is real, depth generalisation is not: B-none
  d2 .773 / d3 .377 but d6 .047 / d8 .033 (chance .0156) (`LOOP-INJECT.md` iter3);
  LOOP-B ties DEEP-8 at equal applications on seen depths (d2 +0.6 pt) but loses
  at equal params to DEEP-WIDE (d2 .234 vs .334) (`LOOPS-EQ-DEPTH.md`); tape arm
  L2 beats DEEP8 on seen depths only (+9.2/+5.2 pts d2), d6 mean +0.7 pt with
  sign flip across seeds (`LOOPS-BEAT-DEPTH.md`).
- Defect: training depths 1..3 only, so passes 4–8 are supervised only toward
  "final answer" on every row; no increment operation is ever installed
  (`SEMANTIC-LOOP.md`: pass-aligned read at depth 6 ≤ .052 at every pass;
  first wrong partial is k=1 in 95–98%).
- Next: the conditional follow-up that was NOT RUN in `LOOPS-BEAT-DEPTH.md` —
  train depths 1..6, test depth 8 (and depth-6 interpolation), B-none form
  unchanged (residual + injection + no post-LN, fixed-6). This is the one lever
  that directly targets the shared failure (DEEP also fails d6/d8, so the gate
  was measuring a shared generalisation failure, not loop-vs-deep capacity).
- Gate: d8 ≥ DEEP8(d8) + 3 pts, seed-consistent (both seeds), AND d6 ≥ 0.20
  (vs current .047). Failing that, depth generalisation is a data-support
  problem, not a loop-form problem, and loops ship seen-depth-only.
- Cost: ~0.3 CPU-h per arm-seed (measured 10–17 min/arm-seed uncontended,
  `ELASTIC-LOOP.md`); 2 seeds ≈ 0.6 CPU-h.
- Score: scope 1.0 but headroom discounted — DEEP fails the same gate, so the
  prior that curriculum fixes it is <0.5. Semantic-supervision variant is T3.

### T2. Loops, skip-free (pure) form — sigmoid live-gradient gate. Rank 13
- Verdict: unfixed in every combination tried: LN / no-LN / scalar gate /
  per-token clamp gate / ω / ω-clamp / W_in / cap / no-cap / h0=x / h0=0 /
  injection on/off all at chance on seen depths (best pure d2 .052 single seed)
  (`LOOP-INJECT.md` iters 1–4; `LOOPS-EQ-DEPTH.md` LOOP-PURE/PURE-GATE chance).
- Defect: the tested per-token gate uses `clamp(W h, 0.05, 1)` at zero init,
  i.e. g=0.05 with zero gradient (`tools/step_jepa_proto.py:126-129` form,
  `LOOP-INJECT.md` iter4). Gradient flow is healthy for ptgate (grad_h1 .10)
  yet accuracy is chance, so flow is not the binding constraint either.
- Remaining named suspects (`LOOP-INJECT.md` iter3/iter4, in order): (i)
  per-token sigmoid gate with live gradient on the pure form — the DEQ proto
  implements exactly this (`LOOP-DEQ.md` beta_t sigmoid, init 0.3) but only on
  the residual form; (ii) middle-half looping (needs a real-model test, the
  single-block harness cannot express it).
- Next: pure + injection + no post-LN + shared sigmoid per-token gate
  (β=σ(W_g h + b_g), b init logit(0.3)), fixed-6 training, 4000 steps, 3 seeds.
  One change vs A3-fixed6-none; everything else frozen.
- Gate: d2 ≥ 0.30 (the iter2/iter4 seen-depth trigger no pure arm has reached)
  AND d6 ≥ 0.131 (A0-fixed6 baseline .031 + 10 pts, the owner gate).
- Cost: ~17 min/arm-seed × 3 ≈ 0.85 CPU-h (`ELASTIC-LOOP.md` rates).
- Score: cheapest possible kill test for the last named pure-form suspect;
  probability low after 10+ null forms, hence rank 13 despite tiny cost.

### T3. Loops, semantic (per-pass partial targets) — pass-indexed variant. Rank 19
- Verdict: FAIL gate 1: best depth-6 semantic read is the control S0 itself
  (.060); S1 .028 at 4000 steps seed 0 (`SEMANTIC-LOOP.md`). Partials are not
  learned anywhere (depth-6 alignment ≤ .052, chance .0156; linear probe
  ≤ .048 vs majority .028–.046).
- Defect: S1 carries no pass-index signal (no pass embedding, no per-pass
  parameters), so stage must be inferred from state; simultaneously train
  depths ≤3 means passes 4–8 targets are all "final" and dominate the gradient
  (pass-1 CE stuck at 2.19 vs 0.62 at passes 5–8).
- Next: pass-indexed SEM only (add pass embedding to block input; keep train
  depths 1..3 so the index signal is the single change). Curriculum is T1.
- Gate: d3 semantic read ≥ 0.50 (vs S1 .300, S0 .290) AND pass-1 CE ≤ 1.0
  (vs 2.19 stuck), seed 0 then seed 1 confirm (S1's seen-depth pass-8 edge
  .862 vs .784 is single-seed, ~3 SE, mechanism cannot be alignment).
- Cost: ~0.3 CPU-h (4000-step proto scale). S2/S3 evidence is 1000-step
  undertrained and is not used for any verdict here.
- Score: scope 1.0 if it worked, but two confounds (no index, no depth support)
  both point the same way; expected gain low.

### T3b. Loops, DEQ damped fixed-point form — branch-norm / loss ablation. Rank 8
- Verdict: stable but useless (`LOOP-DEQ.md`): state RMS ratio 1.12 @128 passes
  (<2× gate PASS), tail decay ρ=0.983/pass, input-dependent fixed point
  (relative two-input distance .806 @128 vs 8e-8 pure-form collapse) — the only
  form measured stable to 128 passes. Accuracy fails outright: chance at every
  P on depths 3/6/8 (d3 .032–.040 across P=1..128), near-chance on seen depth 2
  (≤.060). Spectral cap is the active ingredient for stability, not accuracy
  (D2 uncapped: σ_max 23.5, RMS 18.9, gate collapses to β=0; accuracy still ≤.032).
- Defect (file's evidence-bound attribution): (i) effective compute per step is
  small — P log-uniform median 4, β-weighted updates (learned β≈.23 D1 / .05 D2),
  per-pass CE supervises early mostly-h0 states; B-none fixed-6 applies the block
  full-size 6×/step. (ii) CONFOUND not isolated: branch RMSNorm on (h+x) is in
  D1/D2 and absent in B-none/DEEP; no arm removes it under this regime.
- Next (named ablation in file, not run): D1 minus branch RMSNorm, fixed P=6
  (match B-none effective applications), variants: (a) per-pass CE as-is,
  (b) final-pass-only loss. Two arms, one shared change-set vs D1 regime.
- Gate: d2 ≥ 0.50 AND d3 ≥ 0.25 at P=8 (B-none reference .773/.377) while
  keeping stability (RMS ratio @128 < 2×, relative two-input distance >0.5).
  Accuracy without stability or stability without accuracy both fail.
- Cost: main DEQ run 97 min for 5 arms seed 0 under load ~25–35 (measured);
  2 arms uncontended ≈0.4 CPU-h (labelled from measured rates).
- Score: scope 1.0 (test-time pass scaling is the unique DEQ axis DEEP cannot
  have) and stability is already proven, so only the accuracy defect remains.
  Rank 8: cheap, but β-weighted effective-compute arithmetic may be the real
  cause, in which case fixed-P removes the form's reason to exist.

### T4. Three-block looped backbone (191M) — RUNNING (night stages 04/05)
- Verdict: NOT MEASURED in `THREE-BLOCK.md` (GPU busy past queue deadline);
  measured so far: param equality from real builds (B = 3 blocks, d=1536,
  d_ffn=6208, +0.19% vs A 191,351,292), config validation, CPU loop plumbing.
- Defect: none known; the open question is purely empirical (does a 3-block
  wide looped controller match 12 distinct layers at equal params on BPB?).
- Running iteration: night stages 04 (A, started 03:17:01) then 05 (B), 800 steps each, owner
  `configs/three_block_a.toml` / `configs/three_block_b.toml`, queued in
  `/home/sehaxe/night-2026-12-12/REPORT.md`. Follow-on probe already written:
  `threeblock_extrap.py` (execution-depth extrapolation past 8 passes repeats
  last gate+anchor — note: script lives in `/tmp/opencode/`, fragile path).
- Gate (pre-registered in `THREE-BLOCK.md`): B within 0.02 BPB of A @800 →
  viable backbone; A wins by >0.05 → 12L stands. Extrapolation probe must
  additionally show no collapse at passes >8 trained max.
- Cost: A ~268 s GPU (measured same-skeleton wall, night stage 02); B ~5× A
  per step arithmetic (per-token 1.9 vs 0.38 GFLOP) ≈ 22 min GPU (labelled
  arithmetic). Already paid for by the night queue; no new proposal.

### T5. JEPA bolt-on (production StepJepaHead, turn segments) — end-of-span pooling. Rank 20
- Verdict: closed on real-model evidence: arm C held-out 1.2910 vs control
  1.2898 (never beats A, `JEPA-INTEGRATION.md` §11.5); trained predictor is
  identity in function (predictor-vs-identity MSE 0.0003, §11.4); consecutive
  latents cosdist 0.0131 fresh → 0.0044 after JEPA training (training tightens
  the collapse); InfoNCE stays near chance (1.76→1.78, chance ln7≈1.95, §11.2).
- Defect: mean-pooling over template-dominated segments
  (`src/dormouse_train/model/step_jepa.py:19-26` turn segmentation;
  mean-pool at `:74-77`). Every mean-pool segmentation measured fails the
  separation gate (see STOP list).
- Remaining named suspect (only one left, stated in both
  `JEPA-SEG-FIX.md` §5 and `JEPA-ARG-DIAG.md` "Deliberately not done"):
  last-token / end-of-span pooling — the causal end hidden may encode the
  JSON arguments better than the template-dominated mean.
- Next: rerun the arg-diagnostic protocol with end-of-span pooling replacing
  mean-pool on arm (b) argument spans only. CPU, no production change.
- Gate: consecutive cosdist ≥ 0.04 AND ≥ 3× turn baseline (≥0.0393) — the
  pre-declared gate every mean-pool form failed (best 0.0277 paragraph).
  Passing reopens JEPA bolt-on; failing closes it at ≥9 segmentations.
- Cost: ~260 s CPU wall (measured `JEPA-ARG-DIAG.md`); SEG-FIX ran in 103 s.
- Score: cheapest test in the backlog, but numerator ≈ 0 unless separation
  appears (JEPA showed no held-out benefit even where latents moved). Rank 20.

### T6. JEPA faithful (StepJEPA2, roles + SIGReg + self-rollout) — predictor-fix alone. Rank 12
- Verdict: gate fails both clauses: JEPA MSE plateaus 0.11–0.26/dim (per-slot
  distance 2.6–4.1 vs norm-8 vector); gold-latent readout depth-6 0.042/0.127
  vs ≥0.70 gate; B2 predicted depth-6 0.030–0.042 vs A+20 pts (`JEPA-FAITHFUL.md`).
  Roles/decoder/SIGReg work (L_rec→0.001, latents non-collapsed, causal under
  shuffle).
- Defects (two, in sequence): (1) predictor precision — rollout error compounds;
  readout trained only on predicted chains (`alpha_g=0`), so gold and predicted
  latents live on different manifolds; (2) readout depth generalisation —
  chain lengths >3 blocks are OOD for the readout despite shared RoPE base.
  The chunked-readout iteration (B2) is confounded: joint training of three
  readouts on one backbone degraded every shared component.
- Next (named lever (a) in `JEPA-FAITHFUL.md`, run alone this time):
  faithful single-readout recipe + `alpha_g>0` gold-mixing while the predictor
  converges + longer schedule, seeds 0/1. No chunked readouts (removes confound).
- Gate: JEPA MSE ≤ 0.02/dim (an order below the 0.11–0.26 plateau, per file)
  AND gold readout depth-6 ≥ 0.70; only then predicted depth-6 ≥ 0.50 is tested.
- Cost: 3077 s + 3087 s GPU per seed measured for B2 at 2000 steps → ~1.7 GPU-h
  for 2 seeds at same schedule (longer schedule scales linearly, labelled).
- Score: scope = agent-SFT auxiliary only (0.25); payoff requires both gates
  in sequence. Rank 12.

### T7. Tape, stock per-position bank — shared-bank restructure with shift-read control. Rank 15
- Verdict: gate not met in-model: production content tape copy exact 0/200 at
  lengths 8/16/32 after 1250 steps, TF32 0.126 flat (`TAPE-INMODEL.md`);
  full-scale proto stock tape reaches exact 200/200 @16 but 0/200 @32/64 when
  trained 4–16, and 198/193 @32 with 0 @64/128 when trained 4–32
  (`TAPE-REVERSE.md`).
- Defect (implementation-level, proven): `apply_tape` gives each token position
  its own independent bank (`src/dormouse_train/model/loops.py:682-685`) and
  writes/reads at identical weights in the same step (`loops.py:696-698`), so
  no tape operation can move information between tokens — all cross-token
  retrieval is attention. `move()` shift/content blend is at `tape.py:124-128`.
- Next: restructure `apply_tape` to one shared bank per sequence (sequential
  write cell t ← position t) keeping the stock shift+content `move()` read —
  the shared-tape control with sequential writes and shift reads named in
  `TAPE-REVERSE.md` follow-ups. This isolates sharing from addressing (the
  content-addressed variant is T8 and already measured).
- Gate: full-scale 3L/768, train 4–32, exact@64 ≥ 50/200 on copy or reverse
  (vs 0/200 for every arm measured; file's fix gate was ≥100/200 copy64 with
  ≥10/200 over stock — keep the file gate if exact@64 > 0 at all).
- Cost: ~0.22 GPU-h (train 338–390 s/arm measured + eval; 4-arm script 1934 s).
- Score: architecture proof is already conclusive for the per-position form;
  this control only matters if a shared shift-read bank behaves differently
  from shared content reads. Rank 15.

### T8. Tape content-addressed + RTI — forced-walk execution. Rank 16
- Verdict: content tape is causally used in-distribution (copy exact32
  194→57 when read zeroed; TF@64 0.709 vs stock 0.569) but exact match stays
  0/200 @64/128 in every arm — "length generalisation lives in
  attention/positions, not in the tape" (`TAPE-REVERSE.md` verdict). RTI:
  reverse/copy exact 0.000 at all lengths 16–96; endpoints perfect (first/last
  token 1.000 to length 64 via START/END marker locate) while middles fail;
  sort16 exact 0.778 vs LOOP-B 0.010 is the one place tape is the active
  ingredient (`RTI.md` G1/G2 FAIL).
- Defect (RTI diagnosis, one line in file): content addressing learns
  marker-locate + value retrieval, but the relative-shift walk never wins
  against the content shortcut — learned shift is +0.98 for reverse (wrong
  direction), λ (walk-vs-locate gate) collapses to 0.01–0.14, head position
  error grows ∝ n/4 (3.6@16 → 11.7@48 → 23.4@96). In-model scale defect is
  separate: TF32 flat ~0.11–0.14 at d128/1250 steps vs 0.999 needed at 3L/768
  (`TAPE-INMODEL.md`) — run at full scale, not tiny scale.
- Next: forced-walk RTI — clamp λ=1 after the load phase (content locate only
  for initial START/END placement), add head-position supervision (per-pass
  CE on head argmax = ideal cell), train reverse/copy lengths 16–48 at
  3L/768 on GPU (not d128 CPU). One mechanism change: walk cannot be bypassed.
- Gate: reverse48 exact ≥ 0.50 AND copy48 ≥ 0.80 (RTI G1 unchanged) AND
  head_pos_err@48 ≤ 2 cells (vs 11.7 measured). Zero-read ablation must
  collapse token accuracy at 48 (mechanism-use proof at token level, since
  exact@48 base is currently 0).
- Cost: RTI matrix 1884 s CPU for 1500 steps × 2 seeds × 3 tasks × 2 arms
  (measured); forced-walk reverse+copy subset ≈ 0.3 CPU-h at proto scale, or
  ~0.25 GPU-h at 3L/768 (tape_reverse walls). Labelled split of measured rates.
- Score: endpoints-exact evidence says locate works; walk is the named missing
  algorithm. Scope pretrain-wide only via trace data (`RTI.md` integration
  note: meaningful only with execution traces, not next-token LM loss).

### T9. Sparse attention (infinite context / GQA-sharp / CSA-HCA) — trained L11 indexer. Rank 9
- Verdict: ideal-retrieval gate fails 0/4 GQA layers under both RoPE
  continuations (best non-oracle mass @≤10% scan 0.325 L2-tiled … 0.940
  L11-global; oracle itself fails L2/5/8 at every m≤512, mass ≤0.911–0.959
  @35.95% scan) (`GQA-SHARP.md`). Plug-in mean-pool HCA fails wider: relerr
  0.69–0.92 @128 vs gate ≤0.05 (`CONTEXT-CSA-HCA.md` §5). Needle gate narrow
  miss: IVF recall@5 0.859 @2.75% scan, 0.902 @6.07% (`INFINITE-CONTEXT.md`).
- Defects are layer-split, not one defect: layers 2/5/8 are diffuse over a
  131k past (effective participation 255–1,200 tokens — dilution, oracle-proven,
  no selector at ≤10% scan can capture 99%); layer 11 is extreme-sharp
  (logit std 25–30, participation ~1.6 tokens, oracle 0.997 @m=8/7.66% scan)
  but mean-pooled block scoring misses single-token spikes (0.473 @m=32 tiled).
- Next (first decisive measurement named in `CONTEXT-CSA-HCA.md` §7, in order):
  train the layer-11 lightning indexer only (max-based block scores, KL warm-up
  on captured tensors), then re-run the GQA-SHARP protocol with the trained
  selector. Layers 2/5/8 → HCA-from-scratch is step (2) in the file, gated on
  (1). Do not spend on learned-compression training until the indexer gate reads.
- Gate: layer 11 mass ≥ 0.99 AND relerr ≤ 0.01 at scanned ≤10% (non-oracle,
  trained selector) — oracle ceiling 0.997 proves headroom exists on this layer
  only. If the trained indexer fails, scale indexer size before abandoning CSA
  for L11 (file's stated fallback); L2/5/8 stay window+KDA-gist.
- Cost: indexer-only training on captured 131k-stream tensors; CPU protocol runs
  in the files are minute-scale, training run estimated ~1 GPU-h (labelled
  estimate, no measured rate for indexer training in repo). HCA short run is
  a second stage, not costed here.
- Score: scope 0.3 (long-context claim only), but it is the single layer where
  measured oracle headroom proves a selector can win.

### T10. Pyramid → IVF index — torch batched-gather wall fix. Rank 10
- Verdict: pyramid pooled bound refuted (counterexample + 84.5% scan, STOP
  list). IVF replacement PASSES on real KDA keys: recall@1 1.000 (256/256)
  at k=1024, p=64, mean scanned 3.79%; FAILS on isotropic Gaussian (0.766
  overall, 0.531 non-planted) as expected for non-clustering keys
  (`PYRAMID-IVF.md`).
- Defect: wall time — IVF p=64 took 1.518 s vs 0.240 s exact GEMM scan (6.3×
  slower) despite scanning 3.79%, due to 256 gathers + small GEMVs in NumPy;
  no sorted-key layout / batched gathers; production torch index
  (`src/dormouse_train/model/ivf.py`) was not used or measured (file §Limits).
  Build cost 37.0 s @k=1024 not amortised in search times.
- Next: implement the same protocol (k=1024, p∈{1,4,16,64}, real KDA keys,
  262,144 keys) on the production torch IVF path with batched gathers +
  sorted-key layout. No new index idea; engineering only.
- Gate: recall@1 ≥ 0.99 at scanned ≤5% AND wall ≤ exact GEMM scan (0.240 s at
  this scale) — recall alone already passes, wall is the decisive clause.
  (SUPERADAPTIVE §6 S4 gate identical: IVF wall beats exact at production p.)
- Cost: proto runs 42.3 s / 39.1 s / 15.6 s CPU measured; torch port + bench
  ~0.5–1 dev-day, ~0 GPU-h (CPU-benchable at this scale).
- Score: scope 0.3 (L3 tier of infinite-context / store reads); clears the
  only measured blocker between a proven-recall index and deployment.

### T11. Native multimodal — RUNNING (night stage 06)
- Verdict: buildable design at ~197.5M params (197,534,972 measured count,
  +1,989,376 patch encoder; 1024 tokens per 512×512 image) with no frozen
  external encoder (`NATIVE-MULTIMODAL.md` §0/§6). Gap at design time: seam
  exists (`model/vision.py:1-43` projector, `model/model.py:576-577`) but no
  encoder, no image data path, no image token id; insertion is fixed at row
  start (`model/loops.py:643-668`, replaces first `vision_tokens` positions),
  not at the `<|image|>` marker.
- Running iteration: night stage 06 runs
  `tools/night_stages/30-multimodal-smoke.sh` → `tools/vision_smoke.py
  --steps 500 --batch 16 --arms B,A` (data via `tools/gen_ocr_smoke.py`,
  system PIL), i.e. the §7 decisive smoke (rendered code image → transcribe
  highlighted line) at reduced steps. Owner: night supervisor REPORT stage 06.
- Gate (design §7, pre-registered): B ≥ 80% exact line match on 2,000 held-out
  lines (greedy, answer span only); A (blank image) ≤ 2%; B-shuffled ≤ 5%;
  counters `vision_tokens` > 0 every step and encoder grad-norm > 0 (silent
  dead encoder is the known failure class). The 500-step night smoke is a
  plumbing gate; the 80% claim needs the §7 scale (33.9M tokens/arm).
- Cost: design estimate 14–26 min/arm pure compute at measured 24–45k tok/s,
  abort-and-replan rule if >3 h/arm extrapolated from step-50 tok/s; night
  smoke itself <0.5 GPU-h at 500 steps (labelled estimate).

### T12. MTP (sequential DeepSeek form) — run Track B on real text. Rank 7
- Verdict: PASS on synthetic gates, narrowly: main-head CE 1.7063 ≤ control
  1.7231 (−0.98%), acceptance@2 58.5% ≥ 50%, tokens/forward 1.97
  (`MTP-PROTO.md` §3). Caveats in file: acceptance is draft↔verifier agreement,
  draft-vs-truth only 18.7%; one seed, 700 steps, underfit (rollout@8 ≈0.06).
  Production linear-head MTP is separately measured dead on text @5000 steps
  (cited in file) — different form, not overturned.
- Defect: Track B (real text) was NOT RUN — GPU never free (≤5-min windows at
  47–100% util), CPU envelope exhausted, plus config obstacles (loader refuses
  `shadow_dtype="fp32"` / dense QAT without `train.research`); 5-step pilot hit
  a CPU-mask device bug in `speculative_eval` (fixed `tools/mtp_proto.py:248`,
  not rerun). Form: `SeqMTPModule` at `tools/mtp_proto.py:112`, wrapper `:419`.
- Next: run Track B exactly as written in the file (§4 command): 800 steps × 2
  arms (b0/b1), GPU, wrapper outside `DormouseModel` sharing embed/head,
  λ=0.3. No form change — the missing piece is the measurement.
- Gate: main-head held-out CE ≤ control AND acceptance@2 ≥ 50% (file §3 gates,
  same thresholds Track A passed); export tensors unchanged by construction
  (measured identical key set in file). Promotion beyond 800 steps then needs
  the NEXT-MODEL-GATES L6 rule (≥200 steps/arm bpb_gate, wrapper-invoked).
- Cost: Track A decisive 2113 s CPU for both arms (measured); Track B pilot
  22 s / 5 steps shared-GPU → 800-step arms estimated ~0.3–0.6 GPU-h total
  (labelled estimate from pilot rate). Cheapest never-run decisive test here.
- Score: scope 0.5 (decode throughput: tokens/forward 1.97 synthetic);
  headroom real but acceptance≠accuracy discount applies until Track B reads.

### T13. Adaptive loops / MoR — decoupled-router full-horizon rerun. Rank 14
- Verdict: salvage only (300 steps, seed 0, heavy contention): router collapsed
  (exit@1 = 100%, mean passes 1.0 at every depth, r = 0.0 vs depth);
  ADAPT@depth6 .034@mean-passes 1.0 vs FIXED .026 (+0.8 pt, gate ≥5 pts);
  oracle shows no headroom at this horizon (`ADAPTIVE-LOOP.md`).
- Defect: router trained jointly learns to stop immediately — the ponder price
  is satisfiable by collapse (exit=oracle 0%, MAE 3.75). λ is correctly a fixed
  external constant (learned-λ collapse is the measured prior failure), so the
  defect is training coupling, not λ learning.
- Next (file's stated sequence, compressed to one iteration): 4000 steps,
  seeds 0,1, λ∈{0.01,0.02,0.03}; if exit@1 collapse persists at full horizon,
  decouple — uniform per-pass CE for the backbone (as FIXED) with router
  trained only by ponder term + exited-pass CE (or λ=0.005). Do not retry the
  300-step joint form.
- Gate: ADAPT dominates FIXED at matched mean passes on depth 6 by ≥5 pts
  (pre-registered) AND exit@1 ≤90% with accuracy holding AND mean passes
  increases with task depth (r > 0.3; measured r = 0.0).
- Cost: ~0.25 CPU-h per arm-seed (10–17 min measured rates) × 3 λ × 2 seeds
  ≈ 1.5 CPU-h; decoupled variant same order.
- Score: scope 1.0 if allocation is real (compute follows difficulty), but
  evidence today is a collapsed router at 1/13 of protocol horizon.

### T14a. Elastic loop (tape-coupled anytime loops) — warmup rerun. Rank 18
- Verdict: both gates FAIL at seed 0 / 500 steps / n=250: E1−E0 @d6 P16 =
  −1.2 pts (bar +10), E1(P16) .016 vs DEEP8 .036; elastic scaling E1(P32)−E1(P8)
  = −3.2 pts @d6 (bar +5) (`ELASTIC-LOOP.md`).
- Defect: regime, stated in file — sampled-pass anytime loss dilutes per-pass
  supervision (DEEP8 with fixed-8 supervision every step still only reached
  d6 .036); verdict is undertrained-regime, not a form refutation. Gate table
  in the proto also carries the clamp-gate bug history (sigmoid form used here).
- Next: full 4000 steps uncontended with fixed-pass warmup or higher
  sampled-pass floor (the `LOOP-INJECT` iter2 lesson), E0/E1/DEEP8, 2 seeds.
- Gate: unchanged pre-registered gates — E1 > E0 by ≥10 pts @d6 P16 AND
  E1(P16) ≥ DEEP8(P8); E1(P32) > E1(P8) by ≥5 pts @d6.
- Cost: 10–17 min/arm-seed measured → ~1 CPU-h for E0+E1 × 2 seeds.
- Score: combines the two weakest-measured lines (loops + tape coupling);
  only the regime suspect justifies one rerun.

### T14b. Super-adaptive budget allocation — proto dominance test. Rank 21 (last)
- Verdict: design only, no measurement exists (`SUPERADAPTIVE.md` header:
  "no claim below says adaptivity works"). Design is sound on constraints:
  λ external fixed per batch (learned λ collapse measured +0.028 BPB,
  `SELFHPARAMS-REFUTED.md` via file §0), hard cap B_cap ≈ 898 MFLOP/token
  ≈2.26×B0 with priority order (§5), routers +103,052 params (0.052%).
- Defect: nothing to fix yet — every subsystem gate it would allocate to is
  currently failing or pending (S1 loops T13, S2 sparse OFF per GQA-SHARP,
  S3 tape T7/T8, S4 IVF wall T10, S5 JEPA T5/T6). Build order in file §6 is
  dependency-first for exactly this reason.
- Next: step 1 only — proto-scale dominance protocol (§3): FIXED grid
  (passes∈{1,2,3}, tape on/off, probes∈{0,16}, drafts∈{1,2}) vs ADAPTIVE
  λ-conditioned, quality vs measured counter-derived cost, 3 seeds.
- Gate: ADAPTIVE ≥ FIXED within noise at every matched-cost point (CI excludes
  −0.005 BPB) AND ≥0.010 BPB better at ≥1 point ≤1.0·B0. If proto FAILs, S1
  does not enter the design (file §6.1 rule). IsoFLOP BPB at 40M/0.5B tokens is
  a gated second stage only after proto PASS.
- Cost: proto stage ~3–5 CPU-h (T13 rerun + FIXED grid, labelled arithmetic);
  second stage 0.5B tokens @25,340 tok/s ≈ 5.5 GPU-h per arm-point (measured
  clean rate) — not authorised until proto reads.
- Score: scope 1.0 in principle, readiness 0 in fact. Ranked last by design.

### T15. TSCT rank / MoE / DeltaExperts (191M FFN subsystem) — items 1+4. Rank 1 / 4
- Verdicts: (a) TSCT rank sweep 1-seed: r512 2.2103, r128 2.2169, r256 2.2184
  BPB@800 — tie within 0.0081 (<0.01 band); r64 ruled out (+0.029–0.036, slowest);
  r512 +12% tok/s over r128 at matched params (`RANK-CHOICE.md` §3).
  (b) MoE vs widened dense vs delta at 191M: router proven inert
  (`moe.py:115-118` softmax over 1 element ≡1.0, grad exactly 0 in 12/12
  blocks, `MOE-VS-DELTA.md` §1/§3). Night stages 01/02 then measured it:
  widened dense B BPB@800 **3.1078** vs MoE control A **3.6053** (Δ −0.4975,
  single seed, 800 steps). Delta arm C never trained: export refused
  203.6 MB > 90.0 MB budget (`trainer.py:367`, night stage 03).
- Defects (three, all implementation-level):
  1. `ffn_tsct_rank` is silently dead in the MoE branch: `block.py:162-173`
     builds `MoEFFN` with no rank argument; `moe.py:65-68` builds both SwiGLUs
     bare (rank defaults 0). Dense branch threads it correctly
     (`block.py:175-181`, `tsct.py:180-184`).
  2. Delta params are plain `nn.Parameter`, never ternarised
     (`native_ternarize` runs only inside `Block`, `block.py:211-213`), so the
     param-matched 85.1M-param delta module (`delta.py:47-52`, E=256 r=216)
     exports at ~203.6 MB and is refused before training. Delta is also a
     single post-stack correction (`model.py:902-913`), raw-probability gating
     without renormalisation (`delta.py:54-69`), grads ~1e-3–1e-2 vs FFN ~5.
  3. Arm A carries a router with grad ≡ 0 plus capacity-dispatch overhead for
     a possible two-nonlinearities edge that must clear +0.01 BPB to survive.
- Next iteration (one change-set at the 191M skeleton, two arms):
  (i) confirm B-vs-A on seeds 0,1 (B already measured seed 7) and adopt B (or
  routerless `ffn2` if A ever clears +0.01, per `ROUTER-INERT.md` §3);
  (ii) production-scale delta as add-on on B — E=32, r=32 (~1.6M params, the
  shipped `production.toml` scale) with delta params ternarised/export-counted
  like the body so the 90 MB budget holds by construction;
  (iii) thread `rank=` into `MoEFFN` (P2 change, `NEXT-MODEL-ARCH` §1.2 via
  `RANK-CHOICE.md` §1) and run the 3-seed r128-vs-r512 confirmation.
  Arms (i)(ii) are the rank-1 item; (iii) is rank 4. They share the skeleton
  but not the code path, so they can run in either order.
- Gates: (i/ii) BPB@800 3-seed: B < A −0.01 and delta-on-B < B −0.01 (pre-stated
  rule in `MOE-VS-DELTA.md` §5), export ≤90 MB at build (preflight, not after
  7 s of training); (iii) factor grads >0 in MoE branch (rank-live proof) and
  3-seed ΔBPB: CI excludes 0, or tie <0.01 → adopt faster rank (r512, +12%).
- Cost: 268–282 s GPU per 800-step arm measured (night 01/02) → (i) 2 extra
  seeds ≈0.15 GPU-h, (ii) 1 arm ≈0.08 GPU-h, (iii) rank arms 68–83 s each
  measured (`RANK-CHOICE.md`) → 6 arms ≈0.12 GPU-h. Total ≈0.35 GPU-h.
- Score: rank 1 because −0.4975 BPB@800 (discounted ×0.3 for single-seed
  screen ≈ −0.15 BPB effective) at 0.15 GPU-h is the best gain/cost ratio in
  the backlog; delta sub-arm is explicitly the long shot (audit calls the
  param-matched form "strained", production-scale add-on is untested).

### T16. fp4 speed (100k tok/s path) — non-GEMM fusion. Rank 5
- Verdict: 100k tok/s as configured is unreachable: needs 114.8 TFLOP/s useful
  > bf16 peak ~90.5; forward already fp4 (483 TFLOP/s measured); measured best
  combined stack projects ~29,300 tok/s clean (×1.03 for fp4-both @8192,
  ×1.075 @16384; G3 Δloss train +0.100 FAIL vs ≤0.02) (`SPEED-100K.md`).
  Clean production reference: median 25,340 tok/s, step_s 0.3233, peak 3.045 GiB
  over 146,487 steps (`runs/train138m/run.jsonl`).
- Defect: GEMMs are not the wall — non-GEMM fwd+bwd is 396 ms of a 718 ms step
  (55%; even free GEMMs cap at ×1.54 ≈ 38k tok/s). Remaining dense fallbacks:
  14 dx + 14 dw projections/step, shape-condition refusals at
  `lowbit_mm.py:697` and `:506-516` (counters `lowbit_bwd_dx/dw_dense` 20,600
  per 200 steps each).
- Next (file's single named engineering fix, in its order): profile non-GEMM
  kernels (319 ms of the old step) on the current CUDA-graph step first, then
  fuse backward pack+unscale into producer epilogues and eliminate the 28
  dense-fallback projections. Kernel work, not config.
- Gate: G2 ≥1.2× tok/s vs same-window bracketed control (clean, not shared) AND
  G3 Δloss ≤0.02 @300 steps vs control; interim decisive bar ≥32k clean tok/s
  (stack projects 29.3k today). No `fp4fast.toml` promotion until both pass
  (file's own rule; G2/G3 failed in the measured run).
- Cost: profiling/bench arms are 200-step runs (minutes, measured table in
  file); fusion dev ≈1–2 days (labelled estimate); bench ~0.1 GPU-h.
  Adjacent SPEED-100K bracket reruns were live at 03:15–03:16 —
  do not duplicate the bracket, start from profiling.
- Score: scope 1.0 (every future run; next pretrain is 42–44 h at current
  rate, ×1.2 saves ~8 h/run, ×1.54 ceiling ~15 h/run). Rank 5 only because
  the gain is dev-risky kernel work vs config-only items 1–4.

### T17. Latent-step compression — larger K + AR decoder sweep. Rank 17
- Verdict: split verdict in file: next-paragraph content ranking PASSES
  (latent-linear AP 1.81× ctx256-hidden, AUC 0.688 vs 0.606 at 29.6 tok/slot)
  but verbatim reconstruction FAILS (token top-1 10.6% < 30% gate; pooled-768
  upper bound also 10.7%) and equal-wall toy latent LM is +0.44 BPB worse;
  end-to-end compression ≤3.1× at 1 epoch even granting a lossless decoder
  (`LATENT-COMPRESS.md` §7).
- Defect: mean-pooling bottleneck — the pooled-768 diagnostic caps at the same
  10.7%, so the loss is in the pooled representation, not the 128-dim slot
  projection. Frozen mean-pool + K=2×64 + cheap decoder is the refuted form
  (STOP list); the AUC advantage says the latent carries next-step content.
- Next (file's named next step): K sweep {2,4,8} slots/paragraph with
  within-paragraph autoregressive decoding from the latent, measured against
  the same two gates. Accept explicitly that both moves spend the compression
  they were meant to bank — the question is whether ≥30% reconstruction is
  reachable before the speed advantage (≤3.1× ceiling) is spent.
- Gate: reconstruction top-1 ≥30% AND next-paragraph AUC ≥0.688 (no regression)
  AND toy ΔBPB ≤ +0.05 at equal wall (vs +0.44 measured). All three, or the
  line stays auxiliary-objective-only (StepJEPA use, T5/T6).
- Cost: probe collect measured 1106 s of 1801 s total CPU under load ~50 →
  ~0.3 CPU-h per K arm uncontended (labelled). 3 arms ≈1 CPU-h.
- Score: scope 1.0 if reconstruction lands (pretrain sequence replacement),
  but the pooled-bound evidence argues the ceiling is representational.

### T18. Tokenizer 64k — final-mix retrain + BPB A/B. Rank 2
- Verdict: ADOPT conditional: fertility −11.01% tokens (≥5% gate PASS) at
  +2.19% params (≤3% gate PASS), export +1.14 MB (`TOKENIZER-64K-DECISION.md`).
  Load-bearing caveats in file: part of the 11% is corpus-match (shipped 32k
  was not trained on this corpus; pure-vocab slice is −4.52% EN/math,
  −13.33% RU), and fertility is not BPB.
- Defect: candidate base (65,527 BPE + 9 markers = 65,536, fits uint16) was
  trained on a 210.1 MB sample of `data-token-hard15`, not the final mix; the
  file's §5 makes the final-mix retrain a binding gate before any corpus is
  encoded, including a same-sample 32k control. No BPB comparison exists.
- Next: retrain candidate on the FINAL chosen mix (T19 output) at full scale,
  re-run the fertility protocol on final-mix heldout with same-sample 32k
  control; then 800-step BPB A/B 32k vs 64k at the 191M skeleton (arm walls
  measured 268 s). Update `EXPECTED_SHA256` pin in the same change (file §5).
- Gate: token reduction vs shipped 32k ≥10.0% (within 1 pt of measured
  −11.01%) AND BPB@800 Δ(64k−32k) ≤ +0.01 (NEXT-MODEL-GATES §4 non-inferiority).
  Failing fertility reopens the vocab decision; failing BPB keeps 32k.
- Cost: BPE training measured 75 s @210 MB → full-mix (~14.5 GB text, T19)
  ≈1–1.5 CPU-h labelled linear extrapolation; A/B ≈0.15 GPU-h.
- Score: −11% tokens pretrain-wide at ~0.6 GPU-h-equivalent. Rank 2; blocked
  on T19 mix freeze (dependency, not a reason to demote).

### T19. Data for next pretrain (3.83B tokens) — decisive build probes. Rank 6
- Verdict: mix decided on paper (`BEST-DATA.md` §4: web+math 72% / code 18% /
  chat 6% / agent 4% of 3,827,025,840 seen tokens, 1 epoch each except agent
  conditional ≤4 epochs; owned rows 43.9%, new streams 46.1%); build pipeline
  §5 and fallbacks §6 pre-registered. Measured probes: encode 152k tok/s
  single-thread (~21 min sharded est.), MinHash signature 2.8 ms/3000-char doc
  (~3.1 h single-thread for ~4M web docs), HF bandwidth 1.18 MB/s measured
  (~41 min for 2.9 GB downloads).
- Defects/unknowns (file §9, all named): (1) agent family expansion is unbuilt
  code — 6 of 8 families' MinHash keep-rates are U (measured: sort ~19%,
  edit ~3% of submitted tokens); (2) DCLM access unproven (401 + SSL timeouts
  measured); (3) cross-source MinHash merge cost at ~4M docs unmeasured (U);
  (4) base-heldout gate not yet re-run on the base checkpoint (current probe
  reads an SFT checkpoint at 5.4–6.0 nats on web slices — wrong checkpoint).
- Next: three cheap decisive probes before the build, in dependency order:
  (a) one-shard DCLM fetch proof (fires §6 FineWeb-Edu fallback if it fails);
  (b) seeded generators + MinHash keep-rate measurement for the 6 unbuilt agent
  families → effective-unique pool vs ≥38.3M-token gate (§4/§6: below gate,
  agent seen = 4×pool, remainder to web, manifest adjusted pre-launch);
  (c) base-checkpoint heldout re-score with slice-correct denominator.
  Then §5 pipeline (stream-delete, exact+near dedup, re-encode from raw).
- Gate: DCLM shard fetched OR fallback fired in manifest; agent effective-unique
  ≥38.3M tokens OR reduced agent share written into the manifest (no silent
  backfill with repetition — file §6 hard rule); manifest gates G1–G9 green
  (tokenizer sha, recomputed bytes/token, marker counts ≥1,000 from the bin).
- Cost: (a) minutes at measured 1.18 MB/s; (b) signature cost measured
  (3.1 h single-thread → ~10 min at 20-way shard, labelled estimate) + generator
  dev days (labelled, the schedule risk); (c) one eval pass, minutes.
  Encode of full mix ≈7.0 h single-stream / ~21 min sharded (measured rate).
- Score: scope 1.0 (data quality is the pretrain lever; probe failure in §9.4
  means the current before/after baseline is untrustworthy). Rank 6 on
  gain/cost (dev-heavy), first on critical path — blocks T18.

### T20. Launch gates protocol (NEXT-MODEL-GATES) — implement stated debt. Rank 3
- Verdict: protocol complete on paper (P1–P10 pre-launch, W1–W6 watchdogs,
  C1 reload cadence, §4 five-gate ablation, §5 launch rule L1–L9 with
  reload-score promotion, W1 >0.05 BPB divergence quarantines live weights).
  Each gate maps to a measured incident (file §0: `bpb_gate` never imported by
  `src/`; `loop_loss_weight=0.0` default invalidating depth claims; cont_v2
  live weights 47.70 BPB quoted as 0.9722 journal BPB; JEPA loader silently
  dropping `step_jepa_weight`; 1-expert router grad ≡0).
- Defect: implementation debt (§178, three items, none done): (1) `tape_read`
  counter not armed in `wiring.py` (P4/W5 cannot run on tape until then);
  (2) C1 reload-probe is a manual tool, not a standing post-save trainer step;
  W3/W4/W5 probe rows not journalled at eval cadence; (3) P10 reference-band
  smoke is hand-invoked (how a gate ends up never imported).
- Next: implement exactly those three items (trainer wiring only, no mechanism
  changes), then prove the protocol on a dummy ON-mechanism config.
- Gate: P1–P10 all green on the exact launch config (clean tree, parser
  round-trip per-field, built-object echo, every ON counter >0 in smoke,
  C1 reload-vs-journal Δ journalled on init checkpoint, wrapper exit code
  saved). A gate that cannot fail the launch is a failed implementation.
- Cost: dev-only; verification is CPU-minutes (smoke gates). No GPU-h.
- Score: expected loss avoided is the largest risk-adjusted number available:
  four mechanisms have already produced a silent-dead or misquoted run.
  Rank 3 behind the two measured-headroom items it protects.

## Cost basis (measured rates used above)

| Rate | Measured value | Source |
|---|---|---|
| 800-step arm, 191M skeleton, GPU | 268 s (dense) – 282 s (MoE) | night stages 01/02 walls |
| Rank-sweep arm, 800 steps, GPU | 68–83 s | `RANK-CHOICE.md` table |
| Tape full-scale arm 3L/768, GPU | train 338–390 s; 1934 s / 4 arms incl eval | `TAPE-REVERSE.md` |
| RTI matrix CPU (1500 steps ×2 seeds ×3 tasks ×2 arms, threads=4) | 1884 s | `RTI.md` |
| JEPA faithful B2, GPU per seed (2000 steps) | 3077 s / 3087 s | `JEPA-FAITHFUL.md` |
| JEPA segmentation diagnostics, CPU | 103 s (seg) – 264 s (arg) | `JEPA-SEG-FIX.md`, `JEPA-ARG-DIAG.md` |
| Loop protos CPU, uncontended | 10–17 min/arm-seed | `ELASTIC-LOOP.md` |
| MTP Track A CPU both arms (700 steps) | 2113 s | `MTP-PROTO.md` |
| Production clean train rate | median 25,340 tok/s (146,487 steps) | `SPEED-100K.md` / `runs/train138m` |
| Tokenizer BPE train @210 MB | 75 s (script 271 s) | `TOKENIZER-64K-DECISION.md` |
| Corpus encode, single-thread | 152k tok/s | `BEST-DATA.md` §5 |
| MinHash signature | 2.8 ms / 3000-char doc | `BEST-DATA.md` §5 |
| HF download, single connection | 1.18 MB/s | `BEST-DATA.md` §7 |
| IVF proto (262k keys, k=1024) | 42.3 s wall; search 1.518 s @p=64 vs exact 0.240 s | `PYRAMID-IVF.md` |
| Latent probe collect (load ~50) | 1106 s of 1801 s total | `LATENT-COMPRESS.md` |

Estimates labelled "labelled arithmetic/estimate" in the entries are linear
extrapolations from these rates; everything else is a measured wall.

## Ordering summary (for the next launch sequence)

1. Items 1+4 (T15) and 3 (T20) now — config/code only, GPU-minutes.
2. T19 probes (a)(c) now; (b) generators are the long pole — start today.
3. T18 retrain the moment the mix freezes; T6/T12/T16 benches fill GPU gaps.
4. Night queue finishes T4/T11 readings first (already running — do not touch).
5. Proto kill-tests T2/T5/T7/T8/T13/T14/T17 are CPU-cheap; run them under load
   in any order, one seed first, promote only on gate pass.
