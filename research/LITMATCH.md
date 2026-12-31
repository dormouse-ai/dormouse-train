# Literature-matched reruns: loops / StepJEPA / tape

Question: the published mechanisms work in the literature and fail in our
prototypes (loops: best d6/d8 0.047/0.033 vs gate +10pts over baseline;
StepJEPA faithful: d6 0.057 vs plain LM 0.169; tape: reverse32 exact 0/200
at trained lengths <=16). Is the gap protocol (training regime / addressing
form) or mechanism?

Sources read directly: Huginn arXiv:2502.05171v2 (HTML/PDF),
Ouro arXiv:2510.25741v5/v6 (HTML v5 + abstract v6), StepJEPA
arXiv:2611.40377v3 (HTML), NTM arXiv:1410.5401v2 (HTML). All fetched this
session. No numbers below are from memory.

Proto files only: `tools/loop_inject_proto.py` (extended), `tools/litmatch_proto.py`
(new). No production src edits, no commit. CPU/GPU stated per run below.

## 1. Loops: recurrent depth

### Mismatch table

| Dimension | Literature | Ours (best arm B-fixed6-none) | Source |
|---|---|---|---|
| Init / scale | From scratch, 3.5B params, (2,4,2) layers h=5280, 795B tokens (Huginn SS4.1); Ouro 1.4B/2.6B, 7.7T tokens (Table 1) | From scratch, 332,544 params, 1 block d=160, 4000 steps x batch 64 | Huginn SS4.1 p.5; Ouro Table 1; LOOP-INJECT.md:8-10, loop_inject_proto.py:226 |
| Input injection form | Huginn: prelude P(x) (2 layers) injected every pass via learned concat adapter A:[s;e]->h, "concat works best at scale; addition works equally well for smaller models" (SS3.2). Ouro: full stack re-run incl. embedding each loop (SS3.1/Fig.3) | Raw token embedding x added directly every pass (h+x), no prelude, no adapter | Huginn SS3.2 p.4; Ouro SS3.1; loop_inject_proto.py:583 run_passes |
| Exit / loss per iteration | Huginn: loss ONLY at the sampled final recurrence r, L(m(x,r),x') (SS3.3 eq.). Ouro: per-loop LM head + exit gate, loss weighted by learned exit distribution with KL-to-prior entropy term (SS3.2-3.3, beta=0.1 Table 1) | Mean CE over ALL passes at one shared head (per-pass CE forcing pass 1 to answer) | Huginn SS3.3 p.4; Ouro SS3.2-3.3; loop_inject_proto.py train_arm (mean per-pass CE) |
| Random iteration sampling | Huginn: r per sequence from log-normal Poisson, mean 33 median 29 mode 24, TBPTT through last k=8 (SS3.3 Fig.3); locked-step per micro-batch (SS4.1) | Fixed 6 passes every step (iter2/3 best arms); iter1 uniform 1..6 was equal within noise | Huginn SS3.3 p.4, SS4.1 p.5; LOOP-INJECT.md:193-195 |
| Architecture placement / norm | Huginn: prelude-recur-coda, sandwich RMSNorm in every layer, RMSNorm rescale at core exit, tied-head coda (SS3.1-3.2). Ouro: whole stack looped, sandwich RMSNorm (SS4.1) | Single pre-norm (LayerNorm) block looped; winning arm has NO post-norm at all (post-LN cost -66pts at d2) | Huginn SS3.2 p.3-4; Ouro SS4.1; LOOP-INJECT.md:248-276 |
| Initial state | Huginn: s0 random truncated normal, var 2/5, path independence (SS3.1, SS4.1) | h0=0 (residual+inj arms; pass-1 input is x anyway) | Huginn SS4.1 p.5; loop_inject_proto.py initial_state |
| LR / schedule | Huginn: AdamW b1=0.9 b2=0.95, constant LR after 4096-step warmup, grad clip 1; final-run peak dropped to 4e-5 after two collapsed runs (SS4.1, SS4.3 Fig.5). Ouro: AdamW lr 3e-4 constant, wd 0.1, clip 1, batch 4M->8M tokens (Table 1) | AdamW lr 3e-3 cosine to 10%, wd 0, clip 1, batch 64 | Huginn SS4.1 p.5/SS4.3 p.6; Ouro Table 1; loop_inject_proto.py train_arm |
| Published effect size | Huginn Table 4: recurrent 180B-token ckpt GSM8K-CoT 9.02/10.24 vs fixed-depth twin 1.82/2.20 (~5x); r=32 vs r=1 at 800B: 34.80/42.08 vs 0.00/0.00. Ouro App.D (20B tokens, 53M-1.36B, steps 1/2/4/8): standard model beats LoopLM at same size+steps; LoopLM wins are vs larger dense at equal params, not same-FLOP | d6 0.047 / d8 0.033 (chance 0.016), d2 0.773 | Huginn Table 4 p.9; Ouro App.D; LOOP-INJECT.md:250 |

### Implemented mismatches (2)

L1. **Huginn SS3.3 training protocol** (arm `B-lit` in loop_inject_proto.py):
r sampled per step (locked-step whole batch) from log-normal Poisson
(tau~N(log6-0.125, 0.5), r~Poisson(e^tau)+1, cap 16), loss CE at the final
sampled r only (not per-pass mean), TBPTT detach before the last k=4 passes
(loop_inject_proto.py:594-596, train_arm final_loss branch). Paper-fixed k=8
scaled to our pass range (test P=8).
L2. **Steps x3** (12000 vs 4000) on BOTH arms (B-lit and the unchanged-protocol
control B-fixed6-none), so protocol and amount are separable: B-long isolates
L2, B-lit adds L1.

Deliberately not implemented: concat adapter / prelude-coda / sandwich norm.
Huginn SS3.2 states addition injection "works equally well for smaller
models" and sandwich norm is "required to train the recurrence at scale";
our post-LN ablation already showed the local norm optimum is inverted
(no post-LN wins by 66pts at d2, LOOP-INJECT.md:273-276). Random s0 not
implemented: with injection, pass-1 input is x regardless (h0=0 arm).

### Rerun (TBD)

Final (12000 steps, GPU, eval n=500/depth, test P=8, 2 seeds here vs
3-seed old mean; per-seed in parenthesis):

| arm | d2 | d3 | d6 | d8 |
|---|---|---|---|---|
| B-fixed6-none @4000 (old, 3-seed mean) | .773 | .377 | .047 | .033 |
| B-fixed6-none @12000 (steps x3 only, 2-seed mean) | .985 (s0 .996, s1 .974) | .709 (.742/.676) | .053 (.062/.044) | .034 (.034/.034) |
| B-lit @12000 (steps x3 + Huginn protocol, 2-seed mean) | .937 (.954/.920) | .681 (.730/.632) | .071 (.074/.068) | .035 (.032/.038) |

Gate (d6/d8 >= old best +10pts = .147/.133): **fails for both arms**.
Decomposition at equal steps (paired seeds): Huginn protocol adds
+0.018 mean at d6 (s0 +.012, s1 +.024; n=500/depth, paired-seed SE ~0.01)
and +0.001 at d8, while costing -0.048/-0.028 at seen depths d2/d3.
Steps x3 alone saturates seen depths (d2 .773->.985, d3 .377->.709)
but moves d6 only .047->.053. B-lit pass curve at d6 rises
monotonically with test passes (s0: .022/.016/.030/.046/.050/.050/.068/.074
for P=1..8; s1 similar): sampled-r training does produce pass-scaling,
but it scales the wrong axis for this gate - chain-depth extrapolation
(1..3 train -> 6/8 test) stays near chance. TBPTT note: grad_probe
zeros for passes 1-4 in B-lit runs are by construction (detach before
the last k=4 passes at probe P=8), not vanishing-gradient evidence.

## 2. StepJEPA

### Mismatch table

| Dimension | Literature (StepJEPA v3) | Ours (faithful proto) | Source |
|---|---|---|---|
| Backbone init | Mixed by regime: 19M ProntoQA and iGSM-small from scratch (full-param); GSM8k on pretrained GPT-2/Llama with LoRA r=128 alpha=32 (Table 15/16) | From scratch 3L/d384 DormouseModel (4.74M), loop_passes=1 | StepJEPA Tables 15-16; JEPA-FAITHFUL.md:20-24 |
| Epochs / examples in decisive runs | ProntoQA scratch: 60 epochs, grokking 5/5 seeds at 98.62% only with wd=0.05 AND p_drop=0.50 jointly (SS-A.2/Table 6); iGSM depth-extrap: 10 epochs lr1e-3 wd0.01 (Table 16); GSM8k 124M: 40 epochs 65.1h on 4xA100 (Table 17) | 2000 steps x batch64 = 128k chains, lr1e-3 cosine, wd=0 | StepJEPA SS-A.2, Tables 16-17; JEPA-FAITHFUL.md:74-75 |
| Predictor capacity / draft passes | K=2 slots, M=2 draft passes for GSM8k/iGSM-ladder rows; M=1 on ProntoQA scratch row (Table 16) | K=2, M=2 (matched) | StepJEPA Table 16; step_jepa2_action_test.py run_arm_b |
| SIGReg details | Epps-Pulley 17-pt grid on [-4,4], D_u=256 random unit directions (App A). Some rows drop SIGReg(zhat) | Same quadrature, D_u=128 (half) | StepJEPA App A; step_jepa2.py:87-109,123 |
| Latent width | z in R^{K x d}, W_in/W_out in R^{d x d} (2d^2 params, <1%) (SS2.1, App E Table 15) | Slot width d_z=64 vs backbone d=384 (6x narrower; W_in 64->384) | StepJEPA SS2.1; step_jepa2.py:119,170-171; JEPA-FAITHFUL.md:51 |
| Readout form | R sees full prompt + predicted chain; readout trained with gold-mix alpha_g: 0.5 on iGSM depth-extrapolation row, 0 on GSM8k row (Table 16); prompt-key dropout p_drop on symbolic rows | Readout prompt = init-only [BOS,INIT,v0] (no prompt shortcut by construction), alpha_g=0 (never trained on gold chains) | StepJEPA Table 16; JEPA-FAITHFUL.md:44 |
| Task-aligned step segmentation | Steps are logical trace steps of each benchmark (BFS deduction hops, arithmetic lines); canvas L_s per row (Table 16) | Fixed 6-token synthetic steps [CALL,op,arg,result,aux,EOS] (matched by construction) | StepJEPA Table 16; step_jepa2_action_test.py:8-14 |
| lambda_J ramp | 3000-step linear ramp (iGSM ladder row); forcing full JEPA by step 1173 drops first-epoch step reconstruction 99.3%->31.9% (SS-A.2) | Ramp over 50% of steps (1000 steps at 2000) | StepJEPA Table 16, SS-A.2; JEPA-FAITHFUL.md:45,88-90 |
| Depth generalization numbers | iGSM: trained 3-6 steps, test unseen 8/10 steps; 124M StepJEPA beats 1B Explicit CoT, +25.0pts at matched 1B (SS4/Fig.2) | Train depths 1..3, test d6 0.057 vs LM 0.169 | StepJEPA SS1/Fig.2; JEPA-FAITHFUL.md:66-67,99-107 |

### Implemented mismatches (2 groups)

J1. **Latent/readout protocol** (litmatch_proto.py `jepa` arm): full-width
latents d_z=384 (=d, paper SS2.1/App A), SIGReg D_u=256 (App A), gold-mixed
readout alpha_g=0.5 (Table 16 iGSM row; targets failure (2) in
JEPA-FAITHFUL.md:163-168 where readout was never trained on gold chains).
J2. **Training amount/regime**: steps 8000 (x4 = 512k chains, grokking-epoch
proxy vs 60-epoch ProntoQA / 10-epoch iGSM rows) with wd=0.01 (Table 16 iGSM
row; proto wd=0). LR, batch, M=2, S_ro=2, ramp fraction, data stream
unchanged. Single seed (1) for wall budget; periodic d3/d6 probes every
1000 steps (n=250) recorded to locate any grokking onset.

Deliberately not implemented: pretrained LoRA backbone (GSM8k row). Our
decisive task is from-scratch synthetic, whose paper row is the scratch
ProntoQA/iGSM row; LoRA init is a different regime, not a protocol fix.
p_drop not implemented: our readout prompt carries no answer shortcut
(init-only), so prompt masking has nothing to mask (JEPA-FAITHFUL.md:44).

### Rerun (TBD)

Final (seed 1, 8000 steps, GPU, eval n=500/depth; probes n=250):

| arm | d2 | d3 | d6 | d8 | gold-readout d6 |
|---|---|---|---|---|---|
| Faithful @2000 seed1 (old) | .612 | .500 | .051 | .036 | .127 |
| Faithful @2000 mean (old) | 1.000 | 1.000 | .057 | .036 | - |
| Plain LM @2000 mean (old) | 1.000 | 1.000 | .169 | .021 | - |
| B-lit @8000 seed1 (new) | .998 | .954 | .076 | .026 | .542 |

Gate (d6 >= 0.50): **fails** (.076). What the protocol fixes, seed1 vs
seed1: predictor final-rollout MSE 0.113 -> 0.015; gold-chain readout
accuracy at d3 0.224 -> 1.000 and at d6 0.127 -> 0.542 (alpha_g + full
latent width work as diagnosed); seen-depth predicted-rollout accuracy
at d3 .500 -> .954. What remains binding: predicted-rollout d6 (.076)
vs gold-chain readout d6 (.542) - sequential closed-loop rollout drift
over 6 steps, where training only ever unrolls S_ro=2 Jacobi passes on
chains of <=3 steps. Probe trajectory (n=250): d6 .036/.068/.068/.128/
.224/.124/.100/.056 at steps 1000..8000 - peaks at 5000, then decays as
seen-depth fit saturates (d3 .988 at 6000); no grokking transition at d6
within 8000 steps. Shuffle controls: chain-shuffle d6 0.036 (latents
causal), z0-shuffle d3 0.944 (prompt+actions alone nearly determine
seen-depth answers; the latent chain is load-bearing mainly via the
shuffled-chain contrast).

## 3. Tape / NTM

### Mismatch table

| Dimension | Literature (Graves et al. 2014) | Ours (content tape proto) | Source |
|---|---|---|---|
| Addressing | Content softmax with learned strength beta_t (cosine, eqs.5-6), THEN interpolation gate g_t blending previous weighting w_{t-1} (eq.7), THEN shift convolution over learned s_t (eq.8, circular, mod N), THEN sharpening w^gamma_t (eq.9) (SS3.3.1-3.3.2). Paper: "iteration would not generalise ... without relative shifts from the previous read and write weightings (Equation 7)" and sharpening keeps precision (SS4.1 discussion) | Cosine softmax at fixed temperature 16 over all cells, recomputed independently per position. No interpolation, no shift convolution, no sharpening, no carried head state | NTM SS3.3 eqs.5-9; tape.py:159-179 (read_all), tools/tape_reverse_proto.py:96-107 |
| Write erase/add gating | Erase vector e_t in (0,1)^M then add a_t: M~(i)=M(i)[1-w(i)e_t], M(i)+=w(i)a_t (eqs.3-4, SS3.2) | Erase term is dead: bank starts at zero, each cell written once, cell = tanh(add(h)) exactly | NTM SS3.2 eqs.3-4; tape.py:134-157 (comment 138-140) |
| Read/write coupling | Separate read and write heads, each with own addressing over time; controller is recurrent, head weighting evolves step by step (SS3.1-3.4) | One parallel write-all then read-all per forward; write and read weights from the same h in the same step | NTM SS3.2-3.4; tape_reverse_proto.py:110-125 |
| Curriculum / lengths | Copy: train lengths randomised 1..20, test 10/20/30/50/120 (Fig.4, "only trained on sequences of up to length 20"); no inputs during recall (SS4.1) | Train lengths 4..16, test 16/32/64 (similar ratio) | NTM SS4.1/Fig.4; depth_reason.py TRAIN_LOW/HIGH, TAPE-REVERSE.md:180-184 |
| Supervision density | Binary target at every recall timestep, CE in bits/sequence; delimiter-separated phases (SS4.1) | Token CE on target span only (prompt masked in loss? full-doc loss with target metric separate) | NTM SS4.1; depth_reason.py train_batch |
| Attempts / steps | RMSProp momentum 0.9, grad clip (-10,10) elementwise; copy: 1 head, controller 100, memory 128x20, lr 1e-4 (Table 1 FF controller) | 5000 steps x batch 8 = 40k docs, lr 3e-4 WSD, 3L/768 transformer (passes=2) | NTM SS4.6/Table 1; TAPE-REVERSE.md:180-186 |
| Result at extrapolation | Copy exact-ish to length 50 with few errors, length 120 mostly correct with local errors (Fig.4) | reverse32 exact 0/200 (content and stock), TF target 0.164 vs stock 0.303 | NTM SS4.1/Fig.4; TAPE-REVERSE.md:194-223 |

### Implemented mismatches (2)

T1. **NTM location addressing on reads** (`NTMLocationTape`, litmatch_proto.py:232):
sequential read loop carrying w_{t-1}; per position learned beta_t (content
softmax), gate g_t interpolation with w_{t-1}, shift convolution over learned
s_t in {-1,0,+1}, sharpening gamma_t>=1 (eqs.5-9). Writes unchanged
(sequential position->cell, which is the behaviour NTM learns for copy,
SS4.1 pseudocode/discussion).
T2. **Learned addressing strengths**: beta/gate/shift/gamma heads are learned
per position (zero-init weights, biases set so training starts near the
content tape: beta~12.8, g=0.5, gamma~1.13) instead of the fixed temperature
16. Counted separately from T1 because the content tape's fixed temperature
and independent-per-position reads are two distinct simplifications.

Deliberately not implemented: erase/add on writes (sequential writes to empty
cells make erase inert by construction, same as NTM copy behaviour) and
RMSProp/long training (5000 steps kept identical to tape_visible T2 so T1/T2
are isolated; steps mismatch is reported in the table, not rerun).

### Rerun: NTM location addressing, full scale (GPU)

Protocol identical to tape_visible T2 / content arms: 3L/768, passes=2, unit
read, lr 3e-4 (config), batch 8, seed 7, 5000 steps, train lengths 4-16,
cells=160, eval n=200. Train 1708.4s on cuda (RTX 5070 Ti), shared GPU.
Final train loss 1.1455 (content arm: 1.1457, identical regime).

| arm | exact 16/32/64 | TF target 16/32/64 |
|---|---|---|
| stock tape (old) | 200/0/0 | 1.000/0.303/0.082 |
| content tape (old) | 200/0/0 | 1.000/0.164/0.055 |
| NTM-location (new) | 200/0/0 | 1.000/0.156/0.040 |

Gate was reverse32 exact >=100/200: **0/200, fails**. Zero-read ablation:
exact 200/0/0 (unchanged), TF 1.000/0.149/0.039 (read contributes +44
target tokens at 32 of 6400). Unlike the content arm, whose ablation
collapsed exact-16 (200->4), the NTM-location read is barely load-bearing
even in-distribution: attention alone reproduces exact-16 with the read
zeroed. Counters: write/read per forward = seq len (44/76/140), as content.

## Verdict: does protocol-matching close the gap?

No, for none of the three mechanisms at proto scale. Per mechanism:

- **Loops: no.** Steps x3 saturates seen depths; the Huginn SS3.3
  protocol (sampled-r log-normal Poisson, final-only loss, TBPTT k=4)
  adds +1.8pts at d6 paired-seed and a monotone pass curve, but d6
  0.071 vs gate 0.147. The remaining literature mismatches are scale
  (795B tokens vs 12000x64 examples here; 3.5B vs 0.33M params) and the
  prelude/coda/sandwich stack - and Ouro Appendix D itself reports
  LoopLM *below* a standard transformer at matched size and steps, so
  the literature does not claim chain-depth extrapolation at this
  scale either. Pass-axis scaling (Huginn's actual claim) is present
  in B-lit; chain-depth scaling is a different axis and stays closed.
- **StepJEPA: no, but the failure moves.** Full-width latents +
  D_u=256 + alpha_g=0.5 + steps x4 fix predictor precision (MSE 0.015)
  and gold readout (d6 0.542). Predicted rollout at d6 remains 0.076
  vs gate 0.50 and vs plain LM 0.169 (@2000): sequential rollout drift
  over unseen chain lengths is the binding constraint, now isolated
  by the gold-vs-predicted gap (0.542 vs 0.076). d6 probes peak
  mid-training (.224 @5000) and decay - no grokking transition.
  Next candidate in paper terms: S_ro/train-depth coverage (iGSM row
  trains 3-6 steps for 8-10 test; ours trains 1-3 for 6/8) - that is a
  data-coverage change, not a JEPA-mechanism fix.
- **Tape: no.** NTM eqs.5-9 location addressing (interpolation +
  shift convolution + sharpening, learned beta/gamma) leaves
  reverse32 exact at 0/200 and TF32 at 0.156, below both the content
  tape (0.164) and stock tape (0.303); zeroing the read barely changes
  anything (exact-16 survives), so the carried head state is not even
  load-bearing inside the transformer. Consistent with the prior
  control (training on 4-32 fixes 32 for both tape forms): length
  coverage and attention positions bind, not the read addressing
  primitive. Stop the tape-addressing line.

Common pattern: in all three, the mismatches that *were* binding
locally (steps, predictor precision, gold readout) fix cleanly, and
the residual gap sits exactly where the papers' own controls put it
(scale/coverage axes the papers also vary: tokens, train depth,
train lengths). Protocol-matching at fixed proto budget does not
manufacture those axes.

## Commands / wall / device

Queue check at launch (~00:34): RTX 5070 Ti, 2133 MiB used / 16303 MiB,
9% util, one ~1 GiB non-compute process; no kill, no wait needed. All
three decisive arms then ran concurrently on `cuda` (shared, 98-99%
util, 12 GiB), which stretched walls vs solo runs. No CPU reruns:
CPU load was 35 on 20 cores from other agents' jobs.

```
cd /home/sehaxe/dormouse2/train
# loops (12000 steps = x3, seeds 0,1; B-fixed6-none is the steps-only control)
.venv/bin/python tools/loop_inject_proto.py --steps 12000 --seeds 0,1 \
  --arms B-lit,B-fixed6-none --eval-n 500 --threads 2 --device cuda \
  --out runs/litmatch/loops_results.json
# JEPA-lit (seed 1 only, 8000 steps = x4)
.venv/bin/python tools/litmatch_proto.py jepa --seed 1 --steps 8000 --eval-n 500 \
  --out research/litmatch_jepa_results.json
# tape NTM-location (5000 steps, seed 7, cells 160)
.venv/bin/python tools/litmatch_proto.py tape --task reverse --steps 5000 \
  --cells 160 --seed 7 --eval-n 200 --eval-batch 4 --out runs/litmatch_tape/ntm_reverse
```

Wall (shared GPU): loops process 5358s total sequential (per-run
968.1/1408.0/1424.5/1557.0s incl. eval+probes); JEPA 5182.1s incl.
final eval; tape train 1708.4s (+ ~250s eval/ablation/counters).
Logs: `runs/litmatch/{loops,jepa,tape}.log`; raw: `runs/litmatch/loops_results.json`,
`research/litmatch_jepa_results.json`, `runs/litmatch_tape/ntm_reverse/metrics.json`.

Files changed by this agent: `tools/loop_inject_proto.py` (B-lit arm,
final-loss/TBPTT/lognorm sampling, --device support; CPU default
unchanged), `tools/litmatch_proto.py` (new: JEPA-lit + NTM tape),
`research/LITMATCH.md` (this file), `research/litmatch_jepa_results.json`.
No production src edits, no commit. Smoke checks before the decisive
runs: loops 150 steps GPU (B-lit/B-fixed6-none both ran), JEPA-lit
60 steps GPU, tape 30 steps GPU - all passed.
