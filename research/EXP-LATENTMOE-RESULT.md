# EXP-LATENTMOE-RESULT (2026-12-23)

Screen run on frozen tree `research/sgtop1/code_identity_final2.json` (sha256 unchanged during runs; controller env sign η0.05 β0.2). Short = 1000 steps = 8,192,000 tokens, seed0, no checkpoints. Dense_small control matched to arm active params (≤0.033%) and same 1000 steps. Δ = arm BPB − dense_small BPB; gate PASS = Δ ≤ −0.02.

| arm | steps | BPB | dense_small BPB | Δ | active params | total params | dead_zero | dead_frac | ratio | dropped_before | bias sat | train ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e128_l192 | 1000 | 4.219219 | 4.600497 | **−0.381278 PASS** | 35,926,418 | 373,015,025 | 1 | .125 | 6.3125 | 111,310 | .3516 | 1.7293 |
| e128_l256 | 1000 | 4.085675 | 4.408890 | **−0.323215 PASS** | 39,171,218 | 638,436,593 | 3 | .1094 | 5.5 | 81,450 | .3281 | 2.2429 |
| e64_l192 | 1000 | 4.033418 | 4.105997 | **−0.072579 PASS** | 35,336,594 | 202,553,777 | **0** | .0625 | 4.3125 | 301,396 | .3594 | 2.3276 |
| e64_l256 | 1000 | 4.183414 | 4.012129 | +0.171285 FAIL | 38,581,394 | 335,854,769 | **0** | .0469 | 4.0312 | 187,336 | .3594 | 1.7857 |
| e64_l384 | 1000 | 4.202768 | 4.005355 | +0.197413 FAIL | 46,840,466 | 715,702,961 | **0** | .0469 | 4.25 | 154,212 | .3594 | 1.1863 |
| e128_l384 | — | — | 4.049870 | — | 47,430,290 | 1,395,772,145 | — | — | — | — | — | — |

e128_l384: EXIT 1, `torch.AcceleratorError: CUDA error: out of memory` during CUDA graph instantiate (1.4B total params, 16 GB card); skipped. Its dense control `dense_e128_l384` ran to BPB 4.049870.

Full liveness details: controller_fp32 true, bias_step_err 1.1e-8, gate_std_min 0.040–0.046, router_row_cov_min 0.945–1.0, router_grad 12/12, train_dead_zero 0, train_entropy_norm_min ≥0.9948, hits_sum_ok true. Dropped % of routed assignments (98.3M at 1000 steps): e128_l192 0.113%, e128_l256 0.083%, e64_l192 0.307%, e64_l256 0.191%, e64_l384 0.157%. All arms fail strict plan L5 (ratio>3; entropy≥.85 passes, dead_frac≤.20 passes) and L7 (dropped >0.1% except e128_l256 0.083% passes L7). dead_zero=0 reached on all e64 arms.

Comparison vs SG-Top1 short (E128 F46 top-1 capacity512, seed0, same final tree): BPB 4.171801, active params 31,002,748 (lower active FLOPs than latent arms at same steps; direct BPB only, not equal-FLOPs): e64_l192 4.033418 (−0.1384, best overall; dead0), e128_l256 4.085675 (−0.0861), e64_l256 4.183414 (+0.0116), e64_l384 4.202768 (+0.0310), e128_l192 4.219219 (+0.0474).

**Verdict:** 3 LatentMoE arms PASS the quality gate vs matched dense_small: e128_l192, e128_l256, e64_l192. Best absolute is e64_l192 (BPB 4.033418, dead_zero 0, ratio 4.31, dropped .307%, sat .359) — beats dense_small by −0.073 and SG-Top1 short by −0.138 direct; ratio>3 and dropped>0.1% remain the strict-liveness failure. e64_l256/e64_l384 fail BPB; e128_l384 OOM. Next: full equal-FLOPs only for a pick (e64_l192 needs 4332 steps; its dense control too) after liveness control decision.


## Seed-1 replication / dense noise check (2026-12-23)

Dense_small controls at seed0 scatter 4.005–4.600 across widths 501–939. Seed1 replication of the two suspicious controls (1000 steps, same frozen `code_identity_final2`):

| dense control | width | seed0 BPB | seed1 BPB | seed spread | width gap |
|---|---:|---:|---:|---:|---:|
| dense_e64_l192 | 501 | 4.105997 | 4.155350 | +0.0494 | — |
| dense_e128_l192 | 523 | 4.600497 | 4.343086 | −0.2574 | seed0 +0.4945, seed1 +0.1877 |

Same-width seed spread reaches 0.257 BPB; width gap 501→523 shrinks from +0.494 to +0.188 (same direction, but far from stable). Different `d_ffn` changes RNG consumption and thus the whole init realization, so single-seed dense controls at 1000 steps carry ~0.2–0.3 BPB noise. Single-seed PASSes need replication.

Seed-1 latent arms vs seed-1 dense_small (same active params, 1000 steps):

| arm | seed0 lat / dense / Δ | seed1 lat / dense / Δ | mean Δ | verdict |
|---|---:|---:|---:|---|
| e64_l192 | 4.033418 / 4.105997 / −0.072579 | 3.954066 / 4.155350 / −0.201284 | −0.136931 | PASS both seeds |
| e128_l192 | 4.219219 / 4.600497 / −0.381278 | 4.157285 / 4.343086 / −0.185801 | −0.283540 | PASS both seeds |

Seed1 liveness: e64_l192 dead_zero 0, dead_frac .0469, ratio 4.25, dropped_before 361,010 (.37% assignments), sat .25, train_ratio 1.4674, gate_std_min .0452, row_cov_min .9844, entropy_min .9587; e128_l192 dead_zero 4, dead_frac .125, ratio 4.6875, dropped 134,162 (.136%), sat .2969, train_ratio 1.5148, gate_std_min .0424, row_cov_min .9453, entropy_min .9482.

**Вывод:** dense seed/init шум большой (σ ~0.15–0.25 BPB), но Δ обоих лучших армов воспроизводятся на seed1 с запасом (−0.201 и −0.186 против гейта −0.02); e64_l192 остаётся лучшим (BPB 3.954–4.033, dead0 оба сида). SG-Top2 seed1 не запускался (бюджет: seed1 блок занял ~0.7 GPU-ч при лимите ~1.5; SG-Top2 seed0 = ~1.0 GPU-ч, не поместился) — его FAIL 4.310 vs 4.172 на одном сиде не защищён от того же шума. Дальше: paired-seed проверка e128_l256/e64_l256/e64_l384 (односидовые FAIL/ PASS могут перевернуться), затем full equal-FLOPs для e64_l192.


## Full equal-FLOPs e64_l192 and seed1 e64_l256 (2026-12-23)

Full budget e64_l192 (4332 steps = 35,487,744 tokens, WSD over full budget, seed0, sign η0.05 β0.2, forward-only no training-probe; final audit only; code identity final2 unchanged):

| run | steps | BPB@999 | BPB@1999 | BPB@2999 | BPB@3999 | final BPB |
|---|---:|---:|---:|---:|---:|---:|
| e64_l192 full | 4332 | 4.141802 | 3.849553 | 3.682139 | 3.574724 | **3.512790** |
| dense_e64_l192 full | 4332 | 4.269540 | 3.917293 | 3.825361 | 3.615367 | **3.592142** |

Δ(vs dense control) = **−0.079352** → PASS (−0.02 gate). Equal-FLOPs checks: e64_l192 4332×35,336,594 = 153.08e9 param-steps; SG-Top1 full 4938×31,002,748 = 153.09e9; dense800 800×191,351,932 = 153.08e9. vs dense 800 **4.292765**: **−0.779975**; vs SG-Top1 full PASS 3.550531: **−0.037741**; vs SG-Top1 final-code 3.627948: **−0.115158**.

Full e64_l192 liveness: dead_zero **1/128** (0.78%), dead_frac 0.0625, load_max_ratio 3.9688, dropped_before 3,563,542 (0.84% of 425.85M assignments), bias_sat 0.2812, gate_std_min 0.0579, row_cov_min 1.0, entropy_min 0.9409; train dead0, ratio 1.7649, entropy_min .994? (not shown; rungrad 12/12). Strict L5 (ratio>3) and L7 (dropped>0.1%) still fail; dead_zero ~0.

Seed1 check e64_l256 (short 1000 steps): latent **4.157285** vs dense_seed1 **4.144705**, Δ **+0.012580** (seed0 Δ +0.171285) → both FAIL; mean Δ +0.0919. Seed1 liveness: dead_zero 0, dead_frac .0312, ratio 3.4375, dropped 334,702 (.34%), sat .3125, train ratio 1.339, entropy_min .9656, gate_std_min .0444, row_cov_min .9844. e64_l256 not a PASS; single-seed FAIL confirmed on seed1 (slightly positive Δ both seeds). Initial seed1 attempt failed due another agent's moe_prof holding the card lock; rerun clean after it exited. **Identity caveat:** full e64_l192 + dense finished 18:08:51, before other processes edited source at 18:09:00 (`config.py`, `config_validate.py`, `block.py`, `model.py`, `trainer.py`) and 18:26:19 (`moe.py`, `config_validate.py`); full runs match `code_identity_final2`. Seed1 e64_l256 ran 18:10–18:26 on the modified tree, so its numbers are indicative only (seed0 FAIL on clean tree remains).

**Вердикт:** e64_l192 full equal-FLOPs PASS (3.512790 vs dense 3.592142; better than both SG-Top1 full snapshots and dense 800 by −0.780), dead_zero 1/128; strict ratio/dropped gates remain open (ratio 3.97, dropped 0.84%). e64_l256 FAIL confirmed seed1. Next: decide whether to run e64_l192 seed1 full or accept seed0+short seed1; liveness control (ratio≤3/dropped≤0.1%) still unresolved.


## post-fix re-validation (2026-12-23)

Frozen post-fix source identity: `research/sgtop1/code_identity_postfix.json` (sha256 84 files, unchanged through runs). Tests requested (`test_sg_top1, test_latent_moe, test_moe_dispatch, test_decode, test_quant, test_paired_init, test_model`): **146 passed**. One snapshot test was updated minimally: deterministic MATH SDPA changed the last-bit logits hash only (`HEAD_LOGITS_SHA` updated; `HEAD_LOSS` and `HEAD_KEYS_SHA` unchanged). `latentmoe_run_audit.py` was patched (research script only) to count inactive experts from state_dict so stacked experts audit cleanly.

Configs (new, paired noise protocol where applicable): `dense_small_full_q64.toml` (F=512, %64==0, active 35,629,136; equal-FLOPs steps=4296, tokens=35,192,832; seed0, paired_init=true, eval_batches=112), `e64_l192_stacked_fixed.toml` (E64 ell192 Fe384, `moe_dispatch="stacked"`, steps=4332, tokens=35,487,744, seed0, paired_init=true, eval_batches=112), `dense800_fixed.toml` (exact old dense.toml legacy E1/k1, d_ffn=3072, 800 steps, seed7, weight_average=.995, eval_batches16; new out).

| run | steps | final BPB | curve (500-step / eval points) |
|---|---:|---:|---|
| e64_l192 stacked fixed | 4332 | **3.532144** | 4.089269@999, 3.846789@1999, 3.710480@2999, 3.581498@3999, 3.532144@4331 |
| dense_small q64 fixed (F512) | 4296 | **3.545554** | 4.153691@999, 3.852318@1999, 4.100052@2999, 3.645228@3999, 3.545554@4295 |
| dense800 fixed (legacy) | 800 | **4.281152** | 4.629528@199, 4.401149@399, 4.281152@599, 4.281152@799 |

e64_l192 stacked step median 0.268 s (vs 0.718 s capacity pre-fix; wall 21 min). Second rerun of e64 stacked reproduced 3.532144 bit-identically (determinism fix works).

Deltas: **e64 − dense_q64 = −0.013410** (gate is ≤ −0.02 → **strict gate FAIL narrowly**, margin +0.00659); e64 − dense800_fixed = **−0.749008**; dense800_fixed − old dense800 (4.292765) = −0.011612 (within old eval noise); e64_fixed − old e64_pre-fix (3.512790) = +0.019354; dense_q64_fixed − old dense F501 (3.592142) = −0.046588. Old F=501 dense control was non-%64 (lowbit width fallback), so the earlier Δ −0.079 was partly inflated by the control bug; on the q64 control the advantage shrinks to −0.0134. vs SG-Top1 full 3.550531 (same equal FLOPs 153.09e9) e64 is −0.018387 direct (not post-fix re-run), vs SG-Top1 final-code 3.627948 −0.095804.

Liveness full e64 stacked fixed: dead_zero **1/128** (0.78%), dead_frac .0781, load_max_ratio **4.1875**, dropped_before 3,845,472 (.903% of 425.85M assignments), bias_sat .2969/abs1.0, gate_std_min .0506, row_cov_min .9844/mean .9974, entropy_min .9485, router_grad 12/12, controller_fp32 true; train dead0, ratio 1.5962, entropy .996. Strict L5 (ratio>3) and L7 (dropped>0.1%) still fail.

**Verdict post-fix:** PASS by old F501 control is **not confirmed** (it was a %64-invalid control + single-seed noise); on fixed q64 dense e64 is better by −0.0134, short of the −0.02 gate. e64 still clearly beats dense800 (−0.749) and is ~−0.018 vs SG-Top1 full. Speed/stacking works (0.27 s/step). Old short/full results were on different arithmetic (non-deterministic SDPA, width-fallback, unpaired init/small eval); all should be treated as pre-fix unless re-run.


## Matched factorial post-fix (2026-12-23)

Frozen source identity for all runs below: `research/sgtop1/code_identity_postfix.json` (84 files, sha256 unchanged after the last run). Env for SG arms: `DORMOUSE_SG_CTRL=sign DORMOUSE_SIGN_ETA=0.05 DORMOUSE_ROUTER_MEAN_BETA=0.2`; paired_init=true, seed0, eval_batches=112, weight_average=0.0, no checkpoints (in-memory audit via `latentmoe_run_audit.py`). Configs: `sgtop1_e128_f46_stacked_fixed.toml`, `dense_small_q64_f320.toml`, `e64_l192_stacked_fixed_2x.toml`, `dense_small_full_q64_2x.toml`, `dense191_q64_4332.toml`.

| Q | run | steps | tokens | active params | total params | BPB | control BPB | Δ (run − control) | note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Q1 | SG-Top1 E128 Fe46 stacked | 4938 | 40,452,096 | 31,002,748 | 192,526,555 | 3.908584 | 3.611911 | **+0.296673** | FAIL vs dense; experts bmm ternary (no fp4) |
| Q1 | dense_small q64 F320 | 5049 | 41,361,408 | 30,320,720 | 30,320,720 | 3.611911 | — | — | F%64==0, equal param-steps 153.09e9 |
| Q2 | e64_l192 stacked 2x | 8664 | 70,975,488 | 35,336,594 | 202,553,777 | 3.510163 | 3.478920 | **+0.031243** | 1x Δ was −0.013410; Δ shifted +0.044653 |
| Q2 | dense_small q64 2x | 8592 | 70,385,664 | 35,629,136 | 35,629,136 | 3.478920 | — | — | equal param-steps 306.14e9 |
| Q3 | dense191 legacy E1/k1 q64 | 4332 | 35,487,744 | 191,351,932 | 191,351,932 | 3.453621 | 3.532144 (e64 fixed) | **+0.078523** (e64 − dense191) | same tokens, 5.415x FLOPs/tok |
| ref | e64_l192 stacked fixed 1x | 4332 | 35,487,744 | 35,336,594 | 202,553,777 | 3.532144 | 3.545554 | −0.013410 | earlier section |
| ref | dense_small q64 fixed 1x | 4296 | 35,192,832 | 35,629,136 | 35,629,136 | 3.545554 | — | — | earlier section |
| ref | dense800 legacy fixed | 800 | 6,553,600 | 191,351,932 | 191,351,932 | 4.281152 | — | — | equal FLOPs to e64 4332, seed7, wa .995 |

Curves (BPB at eval steps):
- Q1 SG-Top1: 4.288894@999, 4.149544@1999, 3.992360@2999, 3.947154@3999, 3.908584@4937; median step 0.3322 s (sum 1678 s).
- Q1 dense F320: 4.487690@999, 4.285714@1999, 3.910243@2999, 3.817066@3999, 3.612464@4999, 3.611911@5048; median 0.1717 s.
- Q2 e64 2x: 4.281705@999, 4.068947@1999, 3.856880@2999, 4.012682@3999, 3.750294@4999, 3.709927@5999, 3.675780@6999, 3.539748@7999, 3.510163@8663; median 0.2655 s.
- Q2 dense 2x: 4.233458@999, 4.004111@1999, 3.802274@2999, 3.744902@3999, 3.702323@4999, 3.688913@5999, 3.612464@6999, 3.553849@7999, 3.478920@8591; median 0.1679 s.
- Q3 dense191: 4.353316@999, 3.775869@1999, 3.692093@2999, 3.503666@3999, 3.453621@4331; median 0.3366 s.

**Q1 answer / lowbit fallback check.** Actual `lowbit_mm.ternary_linear` on CUDA returns `None` (refusal) for 768→46 and 768→48, and returns a tensor for 768→64: gate/up needs `out >= 128` or `out % 64 == 0` (46 fails `%16`, 48 fails `<128 and %64`), down needs `k % 64 == 0`, so **only F_e=64 escapes fallback; F_e=48 does not**. In capacity dispatch F_e=46 (and 48) would silently run the dense bf16 ternary fallback. In stacked dispatch routed experts never call `lowbit_mm`: `_StackedExperts.effective_weights` runs `torch.bmm` on ternary-dequantised weights, same path as e64_l192_stacked_fixed. `lowbit_flops` of the new SG run equals the old capacity full run exactly (3,573,640,423,538,688), confirming experts were outside fp4 in both. So F_e=46 is valid for stacked and no active/steps recount was needed. If capacity fp4 experts are wanted: F_e=64 gives active 31,500,412, total 256,227,547; matched dense F=384 active 32,090,192 needs 4847 steps (tokens 39,706,624). **Verdict Q1:** +0.296673, SG-Top1 E128 F46 stacked is far below matched dense on fixed code (3.9086 vs 3.6119). Old pre-fix SG full 3.550531/3.627948 is not reproduced (+0.28..+0.36); routing liveness is similar (dead_zero 7, dead_frac .25, load ratio 8.94, sat .63, train dead0), so paired_init/init realization or another post-fix difference is the first thing to isolate before treating SG-Top1 as dead.

**Q2 answer.** Δ goes from −0.013410 at 1x to +0.031243 at 2x (+0.044653 shift): capacity does **not** start working with tokens here, the sign flips and dense wins. Over 2x budget dense_small improved 3.545554→3.478920 (−0.066634), e64_l192 only 3.532144→3.510163 (−0.021981). e64 2x liveness: dead_zero 0, dead_frac .0781, load_max_ratio 4.656, dropped_before 9,112,556, sat .3125, gate_std_min .065, row_cov_min .9844, train dead0 ratio 1.6633; strict L5/L7 still fail.

**Q3 answer.** At equal tokens (35,487,744, 4332 steps) dense191 reaches 3.453621 vs e64_l192 3.532144: dense is better by **0.078523 BPB** while spending 5.415x FLOPs/token. At equal FLOPs (dense191 only 800 steps) e64 is better by 0.749 (3.532 vs 4.281 fixed legacy), so the price of sparsity at equal tokens is real but modest (~0.08 BPB), while the equal-FLOPs MoE win comes largely from giving dense 5.4x fewer steps.

**What this means for MoE/latent and the 650M plan.** LatentMoE e64_l192 has a FLOP-efficiency advantage at short horizons, but no token-efficiency advantage: it fails the −0.02 gate at 1x (−0.0134), loses at 2x (+0.0312), and loses to dense191 at equal tokens (+0.0785). Capacity is not the missing lever at 35–71M tokens. Non-latent SG-Top1 F46 stacked is much worse (+0.2967), so the latent compression is what makes the routed path competitive, though the SG drop needs the paired_init/capacity isolation first. Blocks: controller quality (load ratio 4.66, dropped 9.1M at 2x) and long-horizon scaling remain unresolved; the 650M run stays on hold.

**Next for "ideal":** (1) 1000-step 2x2 SG-Top1 diagnostic paired_init false/true × capacity/stacked, plus F_e=64 vs dense F384, to isolate the +0.28..0.36 post-fix SG gap; (2) seed1 at 1x and 2x for e64_l192 + dense and a schedule/lr or width check (e64_l192 may saturate; test wider latent/total capacity) to confirm the 2x sign flip is architecture and not schedule/seed; (3) close L5/L7 controller gates (load_max_ratio ≤3, dropped ≤0.1%) before any 650M launch, then run 650M only with matched dense/equal-FLOPs and equal-token controls.


## SG-Top1 post-fix diagnosis (1000 steps, 2026-12-24)

Protocol: 1000 steps / 8,192,000 tokens, seed0, eval_batches=112, eval_every=1000, weight_average=0, no checkpoints, `latentmoe_run_audit.py`, controller env sign η0.05 β0.2, frozen `code_identity_postfix.json` unchanged. Configs `diag_*.toml`.

| arm | paired_init | dispatch | BPB | active | median s/step | note |
|---|---|---:|---:|---:|---:|---|
| SG-Top1 E128 F46 | false | stacked | 4.295530 | 31,002,748 | 0.341 | bad init realization |
| SG-Top1 E128 F46 | true | stacked | 4.074062 | 31,002,748 | 0.343 | paired true −0.221 vs false |
| SG-Top1 E128 F46 | false | capacity | 4.164612 | 31,002,748 | 1.891 | reproduces old short 4.171801 (−0.007) |
| SG-Top1 E128 F46 | true | capacity | — | — | — | aborted after 1 min; capacity ~32 min/run, budget cap |
| e64_l192 | false | stacked | 4.388430 | 35,336,594 | 0.272 | bad init realization |
| e64_l192 | true | stacked | 4.016691 | 35,336,594 | 0.273 | paired true −0.372 vs false |
| SG-Top1 E128 F64 | true | stacked | 4.079454 | 31,500,412 | 0.345 | total 256,227,547 |
| dense_small q64 F384 | true | dense | 4.088993 | 32,090,192 | 0.166 | matched to F64 (+1.9% active) |

Findings:
- paired_init is not the cause and is not broken: init scales match between false/true (q 0.0200/0.0200, shared gate 0.0199/0.0200, expert down 0.0100/0.0101, router ±0.0200 both), 1536 expert seeds unique, expert correlation ~0. paired true is *better* at 1000 steps on both SG (−0.221) and e64 (−0.372); paired false is just an unlucky/random realization (known init noise ~0.2–0.4).
- Stacked math is correct: 2-layer E=4 F_e=46 direct dispatch check with identical weights gives output max diff 1.83e-4 (bf16 rounding), MoEFFN forward diff 4.88e-4, dx grad 9.3e-10, gate-weight grad 2.2e-8, gate-scale grad 3.8e-6; lowbit off and nvfp4 identical because F46 refuses fp4 in capacity.
- Dispatch A/B under paired_init false is confounded by init draws: `tsct.project` creates nn.Linear (discarded kaiming draw) then normal_, while `_StackedExperts` draws normal_ directly; so capacity vs stacked initial weights differ even at paired_init true. That explains capacity false 4.1646 vs stacked false 4.2955 without any forward bug. Candidate cleanup (not applied): align expert draw streams across dispatch modes.
- Config check: `e128_full_pref005.toml` raw file unchanged on disk since 01:56 (lr 1e-5, warmup .02, d_ffn 256, F_e 46, capacity 512, seed0, tokens 40,452,096, eval_batches 16, wa0); canonical sha changed only because the dataclass gained new default fields. Current capacity paired false 1000 (4.1646) reproduces old short 4.1718 (−0.007), so old short is real capacity+unpaired init. Old full 3.550531/3.627948 (+0.28..+0.36 vs new stacked paired true 3.908584) is not reproduced; old full used eval_batches=16 with large eval spikes (4.759 at 2499; 3.688→3.762 at 3999→4499), while new uses 112; current short stacked paired true (4.074) is actually better than old short. No functional bug found in paired_init or stacked; residual full-horizon gap is init/tree/eval16 or capacity-vs-stacked trajectory (capacity paired true full not run, ~5.5x slower per step).
- SG vs matched dense at 1000 steps: F64 paired true 4.079454 vs dense F384 4.088993 = −0.009539 (below −0.02 gate, within single-seed noise); F46 stacked paired true 4.074062 vs dense F384 = −0.014931 but SG is 3.5% lower active (not equal-FLOPs). e64 paired true 4.016691 vs dense F384 = −0.072302 but e64 has 10% more active (not matched; matched full 1x earlier was only −0.0134 and 2x was +0.0312). Honest plus: SG-Top1 is at best parity/a hair better at short 1000-step horizon, not the old −0.6; latent has a short-horizon FLOP edge but no durable equal-token edge over matched dense.
