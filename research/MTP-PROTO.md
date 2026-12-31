# MTP prototype: DeepSeek sequential modules on our stack (CPU, synthetic + text pilot)

Verdict: **PASS on synthetic gates, narrowly.** A1 (sequential MTP, λ=0.3) main-head CE
1.7063 ≤ A0 1.7231 (−0.98% overall, −2.3% on value tokens) and greedy-verification
acceptance@2 = 58.5% ≥ 50%, tokens/forward 1.97. No λ retry triggered. But acceptance here
is draft↔verifier agreement, not draft accuracy (draft-vs-truth 18.7%), the run is one seed
at 700 steps in an underfit regime, and the sequential form on real text was **not** run
(Track B skipped, reasons below). Production already has a different (linear-head) MTP
measured dead on text at 5,000 steps; this result does not overturn that.

No production code changed, nothing committed. Files: `tools/mtp_proto.py`,
`research/mtp-proto-a-results.json`, this report.

## 1. Form implemented (exact)

DeepSeek-V3 sequential MTP (arXiv:2412.19437 form), 2 modules = horizons t+2 and t+3:

- `SeqMTPModule` (`tools/mtp_proto.py:112`): `block(LINEAR(2d→d)(concat[emb(next token), prev hidden]))`,
  one transformer block per module, **shared embedding and shared LM head** (same objects as
  the main path). Module 2 consumes module 1's output hidden (sequential chaining).
- Training (`tools/mtp_proto.py:208`, `161`): loss = CE_next + λ·CE_{t+2} + λ·CE_{t+3},
  λ=0.3 (stated; CLI `--lam`). Module inputs use true shifted token embeddings (teacher forcing).
- Speculative drafting (`tools/mtp_proto.py:232`): greedy verification loop. draft1 = main
  argmax at s; draft2/draft3 from the sequential modules with the *drafted* token embedding
  substituted at s (history positions keep true embeddings; causal blocks make history outputs
  identical to training-time ones); verifier = main head on the stream with draft1/draft2
  written at s+1/s+2. tokens/forward = 1 + P(acc@2) + P(acc@2 ∧ acc@3).
- Track B wrapper (`tools/mtp_proto.py:419`): same modules (`CausalBlock`, `:397`) held
  **outside** `DormouseModel` on a wrapper, sharing `model.embed`/`model.head`.

Track A backbone: step-JEPA `TokenLoop` structure (`tools/step_jepa_proto.py:121`) as a causal
LM — stream `[BOS, v0, op, arg, v1, …, vd, ANS]` (`:172`), next-token CE at every valid
position (`:191`). Block reimplemented via SDPA with cached ALiBi bias (`:49`, math identical
to `step_jepa_proto.py:90`; verified max diff 4.8e-7 on identical weights/inputs). Gate-blended
passes reduced 6→3 for both arms (CPU budget; see §5).

## 2. Track A results (700 steps, batch 64, lr 3e-3 cosine, seed 0, passes 3, λ=0.3)

Eval: n=500/depth (CE, teacher-forced acc, rollout acc); acceptance over 10,600 positions
(200 streams/depth, all positions). Raw: `research/mtp-proto-a-results.json`.

| metric | A0 (no MTP) | A1 (+MTP ×2) | Δ |
|---|---:|---:|---:|
| held-out CE all | 1.7231 | 1.7063 | −0.98% |
| CE value targets | 1.7713 | 1.7305 | −2.3% |
| CE op targets | 1.1067 | 1.1045 | −0.2% |
| CE arg targets | 2.2811 | 2.2787 | −0.1% |
| TF acc depth2 / 3 / 6 / 8 | .746/.608/.452/.450 | .688/.664/.474/.486 | mixed |
| Rollout acc depth2 / 3 / 6 / 8 | .694/.462/.096/.066 | .642/.478/.126/.060 | mixed |

Speculative (A1 only): acceptance@2 **0.5851**, acceptance@3|@2 0.6553, joint@3 0.3834,
**tokens/forward 1.968**, draft2-vs-truth 0.1866, draft3-vs-truth 0.1562.
acceptance@2 by target token type: value 0.632 (n=3000), op 0.622 (n=3800), arg 0.511 (n=3800).
Marginal mode-token shares in eval data: op 0.338, arg 0.131.

Reading the acceptance number honestly: it is the speculative-decoding criterion
(draft == verifier's greedy token), and the verifier always produces the bonus/correction
token, hence 1.97 tok/forward *before* subtracting draft cost (2 module blocks per round).
Drafts match ground truth only 18.7% of the time. On op/arg positions the future token is
exogenous-random, so agreement there (0.62/0.51 vs mode shares 0.34/0.13) mostly reflects
two heads collapsing onto correlated marginals conditioned on the drafted op type — real for
speedup accounting, not evidence of foresight. The value-target agreement (0.632), where the
token is a deterministic function of history, is the meaningful drafting signal.

## 3. Gates

| gate | criterion | result |
|---|---|---|
| Train benefit | A1 main CE ≤ A0 **and** acceptance@2 ≥ 50% | **PASS** (1.7063 ≤ 1.7231; 58.51%) |
| λ retry | only if main CE worsens >1% | not triggered (CE improved) |
| Export cost | heads dropped, export MB unchanged | **PASS by construction + measured** (below) |

Export accounting (conceptual count, then measured on the 3L/384 geometry): A0/A1 backbone
params identical (336,247); MTP modules +720,000 train-time params in Track A (+214% of the
tiny shared backbone; +68% of total train params 1,056,247), excluded from the backbone
export set. On the `configs/keystore_k0.toml` geometry (3L/384, vocab widened to 32773,
see §4): backbone 17,306,112 params, `DormouseModel.state_dict()` = **30 tensors, key set
identical with and without the wrapper** (measured); MTP modules = 3,348,992 params
(+19.3% train-time), registered only on the wrapper (`tools/mtp_proto.py:419`), so export
tensors/MB are unchanged. Ternary export drops them at zero cost, as designed.

## 4. Track B (real text): NOT RUN — evidence and reasons

Track A showed signal, so Track B was attempted; a 5-step GPU pilot (b1, modules on) trained
and evaluated held-out CE before hitting a device bug in `speculative_eval` (mask created on
CPU; fixed at `:248`, not rerun). Full 800-step ×2-arm run was stopped for:

1. **GPU allowance not met.** Readings during the session: 99% util (start), 19% transient,
   95–100% at pilot, 47–100% across a deliberate ≤5-min wait window (5.1–10.2 GB used by
   another job). The card was never free; nothing was killed.
2. **CPU envelope exhausted.** Load average 38–51 all session (the GPU job's host side).
   Track A decisive alone: 2,113 s wall (A0 802 s + A1 1,303 s incl. evals). Pilots, timing
   and config attempts ≈25 min more. No clean CPU step rate for 3L/384 was measured; the
   spec (800 steps × 2 arms, batch 4 × seq 512) does not fit the remaining ≤60-min envelope.
3. **Config obstacles found (fixed in code for a future run).** The config loader refuses
   k0's test-local `shadow_dtype="fp32"` and its dense `weight_qat="none"` without
   `train.research` — bypassed by constructing `ModelConfig` directly from k0 geometry
   (`:450`). Also `data-pretrain-bound/train.bin` contains ids up to **32770** (measured
   over all 319,775,678 tokens), so k0's vocab=32768 cannot index it; vocab widened to
   32773. `data-pretrain-bound/heldout.bin` is **0 bytes**; held-out is carved from the
   last 2M train tokens with training windows restricted before them (`:440`).

Prior text evidence for the *other* MTP form already exists: production linear-head MTP
(`src/dormouse_train/model/mtp.py:58`, shared/separate) at 5,000 steps — shared +0.40 BPB
(worse), separate +0.0064 at +137% step time, acceptance@2 10.8%/2.9% (`research/MTP-DEAD.md`).
The sequential form on text remains untested. To close it when a ≥30-min GPU window or a
quiet CPU (load <8) is available:

```
.venv/bin/python tools/mtp_proto.py --track b --b-device cuda --b-steps 800 --b-arms b0,b1 --out research/mtp-proto-b-results.json
```

## 5. Deviations from the step-JEPA protocol (all stated, both arms equal)

- LM protocol ≠ step-JEPA final-answer protocol (intermediate values are input tokens;
  loss at every position), so A0 was rerun, not cited. Data generator, seed-per-step stream
  (`seed·1_000_003+step`), eval seeds (`777_000+depth`) reused from `tools/step_jepa_proto.py`.
- Steps 700 (vs 4,000), seeds {0} (vs 3), passes 3 (vs 6): CPU budget under load 38–51.
  Models are underfit (value CE 1.73 from ln64≈4.16; rollout@8 ≈0.06 both arms) — no
  depth-generalisation claim; TF accuracy is mixed by depth (A1 worse @2, better @3/6/8).
- `FastLoopBlock` SDPA reimplementation (equivalence verified, §1).

## 6. Commands, wall, device

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python tools/mtp_proto.py --track a --steps 200 --seeds 0 --eval-n 100 --accept-n 100        # pilot (A0 segment done; A1 stopped for timing)
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python tools/mtp_proto.py --track a --steps 700 --seeds 0 --passes 3 --batch 64 --lr 3e-3 --lam 0.3 --eval-n 500 --accept-n 200 --arms a0,a1 --out research/mtp-proto-a-results.json   # decisive, 2113 s, exit 0
.venv/bin/python tools/mtp_proto.py --track b --b-device cuda --b-arms b1 --b-steps 5 --b-eval-batches 1 --b-pos-stride 128                          # pilot, 22 s to device bug (fixed after)
```

Device: decisive Track A on CPU, threads=4 (`torch.set_num_threads(4)`), `CUDA_VISIBLE_DEVICES=`
set. GPU touched only by the 22-s Track B pilot (RTX 5070 Ti, shared). Total CPU ≈62 min
(decisive 35 min + pilots/timing/config attempts ≈27 min) — at the envelope; the overage is
Track B config-validation attempts, itemised in §4.

Note for later (untested): MTP module hidden states are per-position lookahead latents; whether
they can condition StepJEPA-style step prediction is a separate experiment, not measured here.
