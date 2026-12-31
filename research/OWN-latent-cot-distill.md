# OWN: Verifier-Gated Latent CoT Distillation (VGLD)

Date: 2026-12-18. Scope: read-only research brief, no GPU run, no code/git changes. Tags: **MEASURED** = local file/brief; **ESTIMATE** = arithmetic from measured inputs; **PAPER** = external claim not reproduced; **DESIGN** = untested proposal.

## 1. Thesis

**Claim [DESIGN].** On tasks with an exact state transition verifier, per-pass supervision of a weight-shared latent loop state by the verifier's state can match or beat explicit token-CoT at equal inference FLOPs, without self-distillation. Each latent pass after the initial state must decode to the k-th verification state; every accepted answer must pass the exact gate; the intermediate latent must survive a counterfactual state-swap intervention.

Concretely: run a shared 8-layer loop over the prompt/latent state, one pass per CoT step; a small readout maps pass k's state `z_k` to exact state `s_k` (e.g. Z_64 register value, SAT propagation frontier, ENT state). The deterministic verifier V computes `s_k = T(s_{k-1}, op_k)` from the problem, labels every pass, and gates inference by checking each decoded transition.

**Why this is open.** Phase 0: plain P1 3.8689, P1+AttnRes 3.4683, P2/P3 AttnRes 3.7286/3.9937 BPB [MEASURED, `train/research/PHASE0-VERDICT.md:12-16`]; loops are closed for language BPB. CODI Z_64 closed on Kill1: checker failed (state probe, gradient, KD counter 0.043->0.675), accuracy unread [MEASURED, `RESEARCH50-latent-reasoning.md:284-354`]. Local latent depth extrapolation stays at chance (d6 best 0.084) [MEASURED, same:54-85]. VGLD changes the supervision source and the evidence standard, not the CODI objective, and is tested only on exact-verifier reasoning, not BPB.

**Falsifiable prediction.** With a green external checker, VGLD clears the gate in section 5 against same-FLOP no-thought, token-CoT and AttnRes P1. If not, the latent-CoT line stays closed at 650M.

## 2. Difference from prior work and closed lines

| Work | Supervision / mechanism | What it establishes | VGLD delta |
|---|---|---|---|
| CODI, Shen et al. 2025, arXiv:2502.21074 [PAPER] | Self-distillation: L1 hidden-state alignment at one answer prompt token between teacher explicit CoT and student latent thoughts | First implicit CoT near explicit CoT on GPT-2 GSM8K, 3.1x compression, 99% of CoT-SFT; LLaMA-1b 90% | No teacher hidden/KL target; one exact verifier state per pass, hard inference gate, causal swap test |
| Coconut, Hao et al. 2024, arXiv:2412.06769 [PAPER] | Next hidden fed as input; multi-stage curriculum; CE on remaining tokens; no per-thought labels | GSM8K 34.1 vs CoT 42.9; ProsQA 97.0 vs 77.5; ProntoQA 99.8 vs 98.8; no-curriculum 14.4 GSM8K | External per-pass exact labels on loop axis, not curriculum-only next-token CE; no BFS claim |
| Quiet-STaR, Zelikman et al. 2024, arXiv:2403.09629 [PAPER] | Generate token-level rationales at each position; mix by future-token likelihood; continued pretraining at 7B | Mistral-7B zero-shot GSM8K 5.9->10.9, CommonsenseQA 36.3->47.2 | Latent loop states, exact state verifier, no token rationale generator |
| Process supervision in latent CoT, Chen et al. 2026, arXiv:2606.20075 [PAPER] | Trajectory supervision (predict rationale suffix) plus generative reconstruction or geometric MSE | Process supervision fixes gradient attenuation; PS-GR 42.4 vs explicit CoT 43.1; geometric MSE 23.2; outcome-only 18.3 (GPT-2 GSM8K) | Targets exact task state code, not teacher rationale/tokens; frozen-base loop axis; gate and swap intervention |
| KaVa, arXiv:2510.02312, ICLR 2026 [PAPER] | Distil teacher compressed KV cache into latent student via stepwise KV matching | Latent student from compressed teacher cache | Still teacher-cache self-distillation; no external exact state, no gate |
| ATLAS, arXiv:2601.03093 [PAPER] | Learned latent verifier/PRM selects test-time activation steering actions | Verifier-guided steering improves accuracy at lower token use | Exact deterministic verifier supplies per-pass labels; no learned PRM, no test-time steering |
| Latent taxonomy, arXiv:2610.21182 [PAPER] | Deletion, content replacement, probes over 21 configs | Readable latents can be placeholders; per-step supervision can order a chain without making content causal; arithmetic depends on chain content | Makes counterfactual content swap and deletion mandatory, not optional interpretability |
| ReLAT, arXiv:2606.06252 [PAPER] | Test-time query reconstruction through latent thought | Query reconstruction closes loop on self-supervised fidelity | Query reconstruction is not a task-state verifier; no per-step transition soundness |

**Closed lines stay closed.** CODI latent reasoning (Kill1) is not reopened by renaming its objective: VGLD uses no self-KL and must pass a fresh causal checker first. Loops P2/P3 for BPB stay rejected; VGLD makes no language-BPB gain claim and must keep P1+AttnRes heldout BPB unchanged when latent mode is off. Tape exact 0, punctured reasoning lines, RLVR gap=0 and MTP speculation are untouched. Local LATENT-COMPRESS top-1 10.6% vs 30% gate [MEASURED, `LATENT-COMPRESS.md:104-112`] is a warning that a single compressed vector loses token identity; VGLD therefore demands discrete state readout and interventions, not plausibility.

## 3. Arithmetic: slots, FLOPs, expected accuracy, task class

Measured v3 constants [MEASURED, `SPEED-FLOPS-LEDGER-2026-12-18.md:14-53`]: 649,638,543 params, 15L d1280, KDA:GQA 2:1, d_ffn 5120, vocab 32773, ternary+nvfp4; forward matmul 1.37266 GFLOP/token; actual train matmul 5.49032 GFLOP/token; Phase 0 P1+AttnRes 4000 steps = 32.77M tokens, 5291 s = 1.470 GPU-h, 1.323 s/step [MEASURED, `PHASE0-VERDICT.md:12-16`].

| quantity | value | tag |
|---|---|---|
| latent slot per thought step | 1 vector `z_k` in R^1280 (c=1); optional c=2 slots/step | DESIGN |
| 8-layer middle-loop pass, forward | 8/15 x 1.37266 = **0.727 GFLOP** per slot/pass | ESTIMATE from measured layer sum |
| same pass, training matmul | 8/15 x 5.49032 = **2.93 GFLOP** per example/pass | ESTIMATE (fwd+recompute+bwd) |
| state readout R (64 states) | 1280x64 = 81,920 params; 0.000164 GFLOP/pass | ESTIMATE |
| token-CoT step, local Z_64 layout | 3 tokens (op,arg,val) x 1.37266 = **4.12 GFLOP** forward | MEASURED layout + ledger |
| verbose token-CoT step | 10-30 tokens = 13.7-41.2 GFLOP forward | ESTIMATE |
| ratio per step | 1 latent pass is **5.7x** cheaper than 3-token step; 19-57x vs 10-30 tokens; c=2 still 2.8x cheaper than 3 tokens | ESTIMATE |
| training budget conversion | 15 GPU-h = 15.7k P1+AttnRes-equivalent steps at 2.6x cost (39 vs 15 layer-apps for K=4 passes); 4 GPU-h screen = 4.2k steps | ESTIMATE |

**Task class.** Primary: exact-transition serial state machines, starting with Z_64 chained arithmetic (add/sub 1..15, mul 2..5, mod 64; train depths 1..4, test 2/4/6; n=1000/depth). Z_64 is chosen because operations are total: any swapped counterfactual state has a unique exact continuation, so causal state swap is scored without invalid states. Secondary guard: SAT unit-propagation or ENT/entropy accumulator tasks with the same deterministic per-step state check. Natural-language GSM8K is out of primary scope because exact per-step verifiers do not exist there.

**Expected accuracy at equal FLOPs [ESTIMATE].**
- Seen-depth Z_64 (650M fine-tune): token-CoT 60-85%; VGLD parity to +10 pp if per-pass readout >=90% and gate coverage >=70%. Because one latent pass is 5.7x cheaper, equal-FLOP VGLD gets ~5.7x more passes/samples than token-CoT at the same tokens/step.
- Unseen depth d6: no depth-generalization claim; local record is chance (small-model token loop 3.3% d6; CODI checker fail) [MEASURED, `LOOP-INJECT.md:64-77`]; VGLD expected <=+5 pp over token-CoT unless verifier labels induce algorithmic extrapolation. Gate is on seen-depth, OOD is diagnostic only.
- Natural GSM8K-style: CODI matches CoT-SFT at 3.1x token compression [PAPER]; VGLD expectation is at best parity at 2-5x lower FLOPs, not a free accuracy jump.
- If a single 1280-d latent behaves like pooled768 (10.6% top-1 [MEASURED]), the screen fails early; no scale-up.

## 4. New mechanism, formal invariants, external verifier

**Base and loop [DESIGN].** Start from the Phase 0 P1+AttnRes a2 checkpoint (654.9M with AttnRes [MEASURED, `FUND-looped-adaptive-compute.md:18`]); partition 4 prelude / shared 8-layer middle core (layers 4-11) / 3 coda once. Keep the base frozen in the screen; add AttnRes loop gates (~5.2M, zero-init message so pass 1 is base-identical) and a shared linear state readout R (0.082M). For an example with K steps, prelude runs once on prompt x; passes k=1..K update the depth-mixed state via the shared 8L core and AttnRes gate; R reads `z_k`; a final head reads the answer from `z_K` (coda once).

**Exact verifier V.** On CPU, simulate the task from prompt to produce exact states `s_0, s_1, ..., s_K` and accepted labels. V is deterministic and never learned. The model never receives `s_k` or future tokens in its forward pass; per-pass loss is applied only at readout `R(z_k)`:
`L = CE(A(z_K), y) + lambda * sum_{k=1..K} CE(R(z_k), s_k)`.
Default lambda=1, optional reconstruction term lambda_rec=0; no KL teacher, no hidden-state target, no PRM. Sum loss gives every pass direct gradient (CODI only supervises the final answer-position hidden state).

**Verifier gate and soundness.** At inference, decode `hat s_k = argmax R(z_k)` and check `hat s_k = T(hat s_{k-1}, op_k)` using only prompt initial state and the accepted previous decoded state. By induction, `hat s_0 = s*_0`; if all passes 1..k-1 accepted, `hat s_{k-1}=s*_{k-1}`, so `T(hat s_{k-1}, op_k)=s*_k`; accepting step k implies `hat s_k=s*_k`. Therefore **no false accept is possible without seeing gold intermediates**, and final answer also passes exact check. On reject, either fall back to explicit token-CoT from the accepted prefix (fallback tokens and FLOPs are charged) or abstain; report certified coverage, fallback rate, and total FLOPs.

**Formal invariants (all must be green before accuracy is read).**
- **I1 Per-pass alignment.** `R(z_k)` top-1 = `s_k` >=85% on in-distribution depths (chance 1/64=1.56%); every pass k has a finite loss and nonzero accuracy above chance.
- **I2 Causality / no future leakage.** Forward for `z_k` depends only on x and `z_{<k}`; `s_k` and y never enter forward. Permuting future labels must change no forward tensor bitwise; prompt-only/pass-0 probes are at chance for later states; gradient to `z_1` median Frobenius norm >=1e-3.
- **I3 Decodeability and intervention.** Counterfactual swap: replace `z_k` with `z'_k` from a donor with `s'_k != s_k` (same k); continuation under the original remaining ops must track the unique donor-state continuation (`T_j(s'_k)`), and final answer must change in the predicted direction. Donor with same `s_k` is a no-op control. Batch-shuffle all latents and zero-out latents must drop accuracy to within 5 pp of no-thought and by >=20 pp vs intact, respectively; pass-k deletion must hurt at k>=2.
- **I4 Gate soundness.** Deterministic V checks every transition from prompt state; accepted-without-fallback final accuracy is exact by induction; false-accept count = 0 on sealed test; no gold state or future op is read by the gate; fallback cost and coverage are logged.
- **I5 Per-pass utility and accounting.** Per-pass state loss decreases; each extra pass adds heldout accuracy over truncating at k-1; counters (`loop_passes`, `state_loss_calls`, `gate_checks`, `fallbacks`, `layer_apps`) equal analytic counts; any missing counter voids the run.
- **I6 Base guard.** With latent mode off, checkpoint output is bit-identical to P1+AttnRes a2 on fixed batches; heldout BPB 3.4683 baseline [MEASURED] drifts <=+0.02 after any training.

**External checker.** `verify/vgld_check.py` (pure numpy/torch over checkpoint, fixed sealed ids, and standalone task simulator V; no model imports), JSON verdict, exit 1 on any red. Negative controls that must fail: untrained head, shuffled latents, zeroed latents, mean-pooled latents, future-label-shuffled training, prompt-only probe. Accuracy fields are null unless checker passes, mirroring `latent_verify.py` practice.

## 5. Decisive cheap experiment

**Stage 0, CPU-only, 0 GPU-h.** Build Z_64 exact simulator and split (train depths 1..4, heldout d2/d4/d6, n=1000/depth, hashed and sealed); implement `verify/vgld_check.py` and negative controls; freeze all thresholds below before any GPU run. Check that state labels are not present in prompt and that pass-1 base identity holds by construction.

**Stage 1, screen <=4 GPU-h (stop unless PASS).**
1. Small-model Z_64 screen (<=2.5 GPU-h): reuse `tools/latent_z64_proto.py` block/task; d=160, 332k params, 4000 steps, batch 64, 3 seeds 0/1/2, same data stream. Arms: no-thought; token-CoT; VGLD (c=1 pass/step, I1-I6); VGLD with shuffled latents; CODI self-KL control. Prior 3-arm CODI run took 92.2 min on RTX 5060 Ti [MEASURED, `RESEARCH50-latent-reasoning.md:286-291`], so this fits budget.
2. 650M integration preflight (<=1.5 GPU-h): frozen P1+AttnRes a2 checkpoint + AttnRes loop gate/readout; verify pass-1 identity when latent off; run 1-2k steps on Z_64 text format to measure wall, memory, counters, readout learnability. No accuracy claim at this stage.
3. Screen PASS requires small-model VGLD >= token-CoT +3 pp on seen-depth d2/d4 (3-seed mean, every seed > token-CoT), >= no-thought by +15 pp, green checker on all seeds, and 650M preflight loss/counters decreasing. Screen KILL closes the line; no threshold moves.

**Stage 2, full 650M confirmation <=15 GPU-h (only after screen PASS).**
- Arms on identical init/data/optimizer/step budget: (a) same-FLOP no-thought = P1+AttnRes direct answer, with both single pass and best-of-N/repeated sampling at equal total FLOPs; (b) token-CoT explicit trace; (c) AttnRes P1 reference (a2 recipe, no latent loop; BPB guard 3.4683); (d) VGLD K=4 passes, per-pass state loss + gate; (e) pause/filler-token control with equal compute; (f) future-label-shuffle leakage control.
- Primary metric: sealed-test exact final accuracy at matched per-problem inference FLOPs B (B = measured token-CoT mean FLOPs; report full accuracy-vs-FLOPs curve, certified coverage, fallback FLOPs, latent-only accuracy, wall-clock).
- **Pre-registered gate, all conditions required:** checker I1-I6 green on all 3 seeds; heldout BPB drift <=+0.02 vs a2; latent-only (no fallback) accuracy >= token-CoT -5 pp and gate coverage >=70%; VGLD >= same-FLOP no-thought +15 pp and >= AttnRes P1 +15 pp; AND at least one of:
  - **Route A (accuracy):** VGLD >= token-CoT +5 pp at matched FLOPs B (3-seed mean; every seed > token-CoT; n=1000/depth).
  - **Route B (efficiency):** VGLD >= token-CoT -2 pp at <=1/3 of token-CoT FLOPs.
- **Kill criterion:** any required condition or route fails, any seed checker red, any leakage control (future-label permutation, shuffled latents retaining accuracy within 5 pp, state swap not changing continuation) fails, or gain exists only with >50% token fallback. Kill permanently at 650M; no retune of thresholds, data, seeds, or lambda.

## 6. Publishable claim and ablations

**Claim if and only if gate passes [DESIGN]:** "On exact-transition reasoning tasks, a 650M frozen pretrained transformer with a shared 8-layer loop can be trained by external exact-verifier state supervision, without teacher hidden states or self-KL, to match or beat explicit token-CoT at equal or <=1/3 inference FLOPs; every accepted answer is exact-certified, and intermediate latents pass counterfactual state-swap interventions." Scope is narrow: exact-verifier serial tasks, one 650M model, one card; no general reasoning or BPB claim.

**Why publishable.** First per-pass exact-verifier state supervision on the loop axis (versus CODI/Coconut/KaVa self-distillation and versus rationale-token process supervision); sound verifier gate with coverage/fallback accounting; causal state-carrier test stronger than decodeability alone, forced by the 2026 taxonomy finding that readable latent chains can be placeholders [PAPER, arXiv:2610.21182].

**Ablations (leakage and causality first).**
- Supervision target: exact state code vs CODI self-KL vs outcome CE only vs generative token reconstruction only vs learned PRM/self-labels. If self-KL or outcome matches exact-state, the novel signal is not load-bearing.
- Steering/gate: per-pass state loss only; hard gate on/off; fallback on/off. Gate should improve certified precision/coverage, not manufacture accuracy.
- Causality: counterfactual state swap (different state donor), same-state donor no-op control, batch-shuffle latents, zero latents, delete pass k, truncate at k=1..K-1; prompt-only and pass-0 probes. All must behave as I2/I3 predicts.
- Leakage: future-label permutation, future-op masking, label-code permutation, train-template holdout (unseen op/arg combinations and unseen depth), wrong/random verifier labels. Any accuracy retained under these kills the claim.
- Architecture/compute: 8L shared loop vs full 15L pass vs MLP head on prompt state at matched FLOPs; c=1 vs c=2 slots; KV/attention access to latent vs prompt-only; frozen vs unfrozen backbone; AttnRes on/off; pause/filler tokens matched to K*pass compute (isolates continuous state from extra compute).

## 7. Honest verdict

**Verdict: speculative, cheaply falsifiable, worth one <=4 GPU-h screen [DESIGN/ESTIMATE].** [ESTIMATE] screen pass probability ~25-40%; 650M full gate ~10-20%. Local evidence is negative on every neighboring line (P2/P3 loops worse at 650M [MEASURED], CODI Z_64 checker failed [MEASURED], depth generalization at chance [MEASURED], latent compression 10.6% top-1 [MEASURED]). Published evidence gives two narrow openings: dense process supervision nearly closes the latent-vs-explicit gap (42.4 vs 43.1 GPT-2 GSM8K [PAPER, arXiv:2606.20075]), and latent vectors can be causally steered (interventions, arXiv:2606.01243 [PAPER]). Neither has been tested with an exact external per-pass verifier, hard gate, and total-transition counterfactual swap on a frozen 650M looped model.

**Main failure modes.** (1) 1280-d slot still cannot carry exact discrete state per pass, reproducing latent identity loss; (2) frozen core weights cannot implement Z_64 transitions across passes; (3) gate rejects enough steps that fallback erases the 5.7x FLOP advantage; (4) model ignores latents and solves from prompt; swap/deletion catches this; (5) loop gates add no capacity, consistent with Phase 0 P2/P3; (6) verifier labels are real supervision but model only memorizes seen templates. Any of these triggers the pre-registered kill.

**What survives if it fails.** A clean negative result: exact per-pass verifier supervision on a loop axis at 650M does not make latent CoT causal or efficient on exact-transition tasks. Do not retry with threshold moves; close latent-CoT-at-650M and keep latent prediction only in auxiliary roles. If it passes, claim only the exact-verifier mechanism above, not general latent reasoning.

**Before any GPU spend:** CPU-only stage 0 checker and negative controls must be written and self-tested; GPU0 is running the LR ladder and is not to be interrupted.
