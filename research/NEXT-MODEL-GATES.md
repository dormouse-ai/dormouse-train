# Next-model gates: launch and in-run protocol for the next pretrain (P4)

Date: 2026-12-11. Scope: measurement/launch gates only. No model change is
approved by this document; a mechanism is approved only by section 4.
All commands run from `train/`. `dorm-train` is the console entry
(`pyproject.toml:22-23`, `dormouse_train.cli:main`).

Sources read: `STYLE.md`, `research/JEPA-INTEGRATION.md`,
`research/ROUTER-INERT.md`, `research/ARCHITECTURE-OF-NO-SURPRISES.md`,
`research/VERIFICATION-FRAMEWORK.md`, `research/DEPTH-EXPERIMENT-INVALID.md`,
`configs/sft_posttrain.toml`, `src/dormouse_train/train/{wiring,gate,ema,trainer}.py`,
`src/dormouse_train/data/manifest.py`, `tools/{bpb_gate,pass_curve,step_jepa_proto}.py`,
and the tests cited below. `research/NEGATIVES-AUDIT.md` is **absent** from
`research/` at writing; the incidents below are taken from the files above
plus the incidents handed to this task, each marked with its file where one
exists.

## 0. Incident map: what rotted, which gate below catches it

| Incident | Evidence | Gate |
|---|---|---|
| `bpb_gate` exists but is never imported by `src/` (grep `bpb_gate` in `src/`: 0 hits); a gate file that nothing calls is decoration | `tools/bpb_gate.py` standalone; STYLE rule 4 (`STYLE.md:22-24`) | P10, L8: gate must be invoked by the launch wrapper, exit code journalled |
| `loop_loss_weight=0.0` default: only the last pass trained, depth claims measured untrained passes | `research/DEPTH-EXPERIMENT-INVALID.md:9-18`; test split `pass_loss` vs `pass_loss_recorded` in `tests/test_pass_loss_counters.py:1-6` | P4/P5, W4 |
| `cont_v2` final live weights degenerate: 120.2 nats = 47.70 BPB, average 1.1745 BPB, while quoted journal BPB looked fine (0.9722, explicitly wrong to quote) | `configs/sft_posttrain.toml:39-43` | W1 (live-vs-average divergence), C1, L9 |
| Structural marker as many tokens: `<\|end\|>` in five tokens historically; `<tool_call>` still 6 BPE tokens in the live tokenizer | `research/ARCHITECTURE-OF-NO-SURPRISES.md:89-90`; `research/JEPA-INTEGRATION.md:17-20`; `tests/test_structural_tokens.py:3-7` | P6 |
| Replay rows drawn and counter firing, but supervision mask zero: replay text never reached loss/gradient | `tests/test_replay.py:1-6` docstring (the fixed defect and its pinning tests) | P4 (mass, not rows), section 4 replay row |
| `config_load` silently dropped `step_jepa_weight`: first JEPA arm-B trained 107 steps as a second control, journal `null` gave it away | `research/JEPA-INTEGRATION.md:54-65` | P2, P3 |
| Loop checkpoint reload anomaly: `pass_curve` on the reloaded checkpoint disagreed with the journal curve | handed incident; probe tool is `tools/pass_curve.py` (loads ckpt, scores 1/2/4/8 passes) | C1 (reload-and-rescore every save) |
| One-expert router inert: softmax over 1 element is constant 1.0, `router.weight.grad` exactly 0 in 12/12 blocks | `research/ROUTER-INERT.md:12-32,101-119` | section 4 router row; P3 naming rule |
| JEPA anti-collapse dominated the loss (94.6% weighted share at init) and latents collapsed toward identical consecutive turns (MSE 0.050 -> 0.002) | `research/JEPA-INTEGRATION.md:120-135,210-235` | W3 |

Rule behind the table (`STYLE.md:38-40,103-105`): a lesson in prose does not
exist; every row above must be a test, a counter, or an exit code.

## 1. Pre-launch smoke gates (all must pass before any long run)

Cadence for every row in this section: once per launch, after the final
config commit, on the exact config and checkpoint that will launch.
Any failure is a stop, not a warning to note in the run report.

| # | Check | Command / test | Threshold | Catches |
|---|---|---|---|---|
| P1 | Clean tree + code identity + preflight block | `git status --porcelain`; `dorm-train preflight --config configs/<P4>.toml --yes`; `tests/test_preflight.py`, `tests/test_code_identity.py` | exit 0; porcelain empty (no `--allow-dirty`, or dirty list journalled and launch explicitly accepted); journal `preflight` record present with `git_head`/`config_sha` matching HEAD and config | Run from uncommitted code (STYLE 2, 6); mechanism claimed in a comment but off (`tests/test_preflight.py:118`) |
| P2 | Parser round-trip: every TOML field reaches the built object with its type | `.venv/bin/python -m pytest tests/test_config_keys.py tests/test_step_jepa.py::test_toml_weight_reaches_the_model_config tests/test_keystore_ivf.py::test_config_round_trips_the_ivf_keys -q` | all pass; per-field sentinel test `test_every_model_config_field_round_trips_through_a_toml` green for **all** `dataclasses.fields(ModelConfig)` | JEPA loader drop; the 13 loop fields once declared and never read (`tests/test_config_keys.py:1-8`) |
| P3 | Build-from-config echo: journal start record is read from the **built** objects, mechanisms named honestly | `dorm-train plan --config configs/<P4>.toml`, then the P4 smoke journal `start` record | every ON mechanism shows its real built value (e.g. `step_jepa_weight = 1.0`, `loop_loss_weight`, `keystore_bits`); `null`/absent for an ON mechanism = fail; a 1-expert MoE must be named `ffn2`, not `moe` (`research/ROUTER-INERT.md:77-84`) | Loader-default-masked-as-off; dead names (router, `weight_qat="none"` class, STYLE 15) |
| P4 | Counters fire from step 0, per mechanism (table below) | 3-step smoke: `dorm-train train --config configs/<P4>.toml --steps 3` into `runs/smoke_p4_prelaunch`, then `.venv/bin/python -m pytest tests/test_pass_loss_counters.py tests/test_tape.py tests/test_keystore_ivf.py::test_ivf_counters_fire_on_read_and_read_all tests/test_replay.py::test_the_counters_see_the_replay_mass -q` | `MissingReport` must **not** raise (launch aborts if it does); each applicable counter delta > 0 in the smoke window; replay `replay_loss_mass == replay_rows * seq_len` (mass, not row count) | Mechanism built but never joined the stream; replay zero-mask where rows fired but mass was 0 |
| P5 | Per-pass loss is applied, not merely recorded | smoke journal pass losses + `tests/test_pass_loss_counters.py` | if `loop_passes > 1` and a depth claim is made: `loop_loss_weight > 0`, counter `pass_loss > 0`, every pass loss finite and `> 0`; `pass_loss_recorded > 0` alone = **fail for the claim** (allowed only for an explicitly labelled no-supervision control arm, `research/DEPTH-EXPERIMENT-INVALID.md:53-64`) | `loop_loss_weight=0` depth invalidity, both times it happened |
| P6 | Every structural marker is exactly 1 token in the P4 tokenizer | `.venv/bin/python -m pytest tests/test_structural_tokens.py -q` | for every marker in `tools/agentic/protocol.py:STRUCTURAL_MARKERS`: `len(encode(marker).ids) == 1`, `token_to_id(marker) == ids[0]`, decode round-trips; vocab size and reserved ids match the test's table. If the live `tokenizer32k_special.json` is chosen instead, list each multi-token marker in the launch record and mark every mechanism that needs it 1-token (tool-call parse, per-call JEPA segmentation) as OFF | 5-token EOS, 6-token `<tool_call>`: one call = twelve exact scaffolding decisions |
| P7 | Tokenizer sha == manifest, denominator provenance | `dorm-train doctor --config configs/<P4>.toml` (calls `check_manifest`, `src/dormouse_train/cli.py:87`); `.venv/bin/python -m pytest tests/test_manifest.py tests/test_bpb.py::test_the_heldout_denominator_comes_from_its_own_manifest -q` | violations list empty; `manifest.tokenizer_sha == sha256(tokenizer file)`; `bytes_per_token` decodes from **that** tokenizer on **that** split (`src/dormouse_train/data/manifest.py:140-146,207-226`) | BPB computed with another split's bytes/token; stale corpus/tokenizer pairing |
| P8 | Vocab gate | `.venv/bin/python -m pytest tests/test_config_keys.py::test_a_model_smaller_than_its_tokenizer_is_refused tests/test_config.py::test_wrong_vocab_is_refused -q`; parameter count summed from the built model (`tests/test_declared_params.py`, `tests/test_preflight.py::test_the_parameter_diff_catches_a_wrong_declared_count`) | `model.vocab > max(token ids)` and `>= tokenizer.get_vocab_size(with_added_tokens=True)`; declared params == built params exactly | First-batch index error; hand-counted `138M` that was really 191,351,292 (`research/ROUTER-INERT.md:121-134`) |
| P9 | Init / warm-start acceptance | launch smoke with the real `--init-from <ckpt>`; `.venv/bin/python -m pytest tests/test_checkpoint.py -k warm_start -q` (`test_warm_start_accepts_a_missing_format_head`, `test_warm_start_accepts_a_missing_keystore`, `test_warm_start_refuses_an_unexpected_key`, `test_warm_start_refuses_a_missing_table_factor`, `test_a_vocabulary_mismatch_is_refused`) | smoke step 0 loss finite and within P10 band; only allowlisted missing keys accepted; any unexpected key, missing table factor, or vocab mismatch refuses before step 1 | Silent partial warm start training from a different model than intended |
| P10 | 200-step loss sanity vs the previous run's curve band; gate actually wired | reference-band smoke (200 steps, pre-registered seed/data slice, same held-out batches as the reference run); `tests/test_base_gate.py`; launch wrapper runs `tools/bpb_gate.py` where a comparison claim is made | held-out loss at steps 50/100/200 inside the pre-registered band: within `max(5% relative, 0.05 nats)` of the reference curve at the same step, and step-200 < step-0; band written into the launch record **before** the smoke runs. `bpb_gate`: steps `< 200` is perf-only (`tools/bpb_gate.py:215-217`), so a comparative claim needs `>= 200` steps/arm and `delta_bpb <= 0.01` (`MAX_DELTA`, `:32-33`); its stdout and exit code are saved under the run dir | Config/data/seed regression caught at step 200 instead of step 20,000; gate file existing but never executed |

### P4 counter table (required counter per ON mechanism)

Wiring today: `src/dormouse_train/train/wiring.py:wire` enables a counter per
mechanism and the first step raises `MissingReport` if it never fires.
Threshold column is a smoke-window delta (`steps 0..2`), plus the named test.

| Mechanism (ON condition) | Required counter(s) | Threshold |
|---|---|---|
| Loops, `loop_passes > 1` | `loop_fwd == passes_used - 1` per window (`tests/test_loop_full_checkpoint.py:95-105`); `pass_loss` iff `loop_loss_weight > 0` | `loop_fwd > 0`; `pass_loss > 0` when weight > 0 (P5) |
| Loops + scan, `loop_scan` | `loop_scan`, `scan_carry` (`wiring.py:142-152`) | both > 0 (carry crossing a seam, or it is a short-window model) |
| StepJEPA, `step_jepa_weight > 0` | `step_jepa_loss`, scored pairs (`wiring.py:135-141`; `research/JEPA-INTEGRATION.md:81-92`) | pairs > 0 from step 0; fire rate >= 90% of steps over a 200-step window (measured reference: 779/800 = 97.4%); `last_latent_std > 0.05` and predictor grad norm > 0 on the probe batch |
| Tape, `tape_cells > 0` | `tape_write` **and** `tape_read` (`tests/test_tape.py:26` pins write today; read must be added to `wiring.py` arming before tape may be ON in P4) | both > 0; read share > 0 (W5) |
| KeyStore, `keystore_bits > 0` | `keystore_write`, `keystore_read` (`wiring.py:34-45`) | both > 0 every smoke step |
| IVF search, `keystore_search = "ivf"` | `keystore_ivf_scanned`, `keystore_ivf_probes` (`tests/test_keystore_ivf.py:83-98`) | both > 0 on read and read_all; probes == queries x `ivf_probes` |
| Replay, `replay_fraction > 0` | `replay_rows`, `replay_loss_mass` (`tests/test_replay.py:133-141`) | mass == rows x seq_len, > 0 |
| Slots, sleep chunks, MTP, self-cost, steering, quant paths | the `wiring.py` arm for that flag (`slot_read`/`slot_written`, `sleep_fwd`, `mtp_steps`, `selfcost_gate`, `nan_check` always, etc.) | delta > 0 in smoke window; a mechanism ON in preflight with no `counters.enable` arm fails P3/P4 by construction |

## 2. In-run watchdogs

Cadence anchors already in the trainer: base gate every `gate_every`
(50 in the SFT recipes), eval every `eval_every` (100), save every
`ckpt_every`. Watchdog events are journal rows with the numbers, not log
lines. "Alarm" = journalled, run continues, claim frozen. "Abort" =
`LoudError`, run stops, last-good checkpoint retained (section 3).

| # | Check | Where / cadence | Threshold | Catches |
|---|---|---|---|---|
| W1 | Newest (live) vs weight-average held-out BPB, **both scored every eval on identical batches/seed** | trainer already scores live then swaps in the average (`src/dormouse_train/train/trainer.py:786-814`); journal both BPBs + divergence every eval | Alarm: `\|BPB_live - BPB_avg\| > 0.05`. Abort + quarantine newest: divergence `> 0.20` BPB, or live worse than average by `> 0.05` at 2 consecutive evals. If `average.updates == 0`: mark NOT COMPARABLE, live-only score may not be promoted | `cont_v2` shape: live 47.70 vs average 1.1745 BPB divergence 46.5, invisible if only the average/journal number is read |
| W2 | Base-forgetting band, **unchanged** | `BaseGate` (`src/dormouse_train/train/gate.py:28-35`), every `gate_every` | Abort: held-out loss `> base x 1.02` (2%), or `> 1.5x` previous measurement, or tied-table norm move `> 1%`. Never widen the band to keep a run alive; remedies are freeze table / lower lr / raise replay share (`gate.py:149-151`), then a new run | Fine-tuning forgetting the base (measured 2.385 -> 22.547) while the optimised loss improves |
| W3 | JEPA collapse probe (only if `step_jepa_weight > 0`) | fixed probe batches every eval; journal `last_latent_std`, per-vector std, mean consecutive-segment cosine, `(mse, var, cov)` decomposition, predictor grad norm (fields exist: `step_jepa.py:99,143-151`; decomposition journalled per `research/JEPA-INTEGRATION.md:193-197`) | Alarm: batch `last_latent_std <= 0.05`, or mean `cos(z_t, z_{t+1}) > 0.99`, or weighted anti-collapse share `(var_w*var + cov_w*cov)/total > 0.50` — at 2 consecutive probes. Benefit claim aborted: share `> 0.90` sustained, or predictor grad norm == 0. Note batch std and per-vector std are different quantities; report both | Variance-hinge-dominated JEPA (94.6% share at init, arm B) and late MSE collapse with near-identical consecutive latents (B2: MSE 0.050 -> 0.002, share back to 80-90%) |
| W4 | Loop pass-curve flatness + pass distance | every eval: per-pass losses from the journal plus `tools/pass_curve.py --pass-losses` shape; distance `\|\|h_p - h_{p-1}\|\|` per pass on a fixed window | Alarm (depth claim frozen, numbers printed): `\|loss_p - loss_{p-1}\| < 1e-4` nats for all `p >= 2`, or total pass1->passP held-out gain `< 0.001` BPB while depth is claimed; Abort: distance exactly 0 for any `p >= 2` (pass not executing) or any pass loss non-finite | Pass identity / decorative depth; the flat-at-2 curves of the `loop_loss_weight=0` era read as depth results |
| W5 | Tape read share | every eval window, from counters | Alarm: tape ON and `tape_read` delta == 0 over the window, or read share `tape_reads / (positions x passes) == 0`. A write-only tape is a projection, not memory | Tape decorative class: zero read gave identical cosines to 4 signs (`research/VERIFICATION-FRAMEWORK.md:21`) |
| W6 | Counter-delta watchdog for every ON mechanism | every `gate_every` steps, journal a counter-summary row | Abort: any P4-table counter with delta 0 over a window in which its mechanism had inputs to consume (JEPA exception: steps with no 2-segment row, counted and reported as pairless, `research/JEPA-INTEGRATION.md:88-92`; pairless share `> 10%` over 200 steps = alarm) | Mechanism dies silently mid-run (path disabled by a later flag combination) |
| W7 | Held-out vs train divergence | every eval | Alarm: held-out loss rises at 2 consecutive evals while train loss falls (overfitting signature, `configs/sft_posttrain.toml:28-30`); abort only via W2 | Post-training overfit that a train-loss-only journal cannot see |

## 3. Checkpoint integrity cadence

| # | Check | Command / cadence | Threshold | Catches |
|---|---|---|---|---|
| C1 | **Every save: reload-and-rescore the newest checkpoint** on a fixed 2-batch probe. Fresh model built from the checkpoint's own spec (`config_sha`, `code_identity` in the checkpoint, `research/ARCHITECTURE-OF-NO-SURPRISES.md:124-132`), loaded, scored on the pre-registered probe batches (fixed seed/offsets, `batches=2`), plus a 1/2/4/8-pass `heldout_pass_curve` if `loop_passes > 1` | after every `ckpt_every` save; tool shape: `tools/pass_curve.py --config <cfg> --ckpt <ckpt> --passes 1,2,4,8 --batches 2` extended to also emit the probe loss for live and average weights | Reload probe loss vs journal probe loss at save step: relative diff `<= 1e-3` on GPU, exact (`==`) in the CPU unit test. Pass curve: all finite, no pass worse than 10x the journal live loss. Fail = checkpoint quarantined (`ckpt.<step>.bad`), promotion refused, alarm row with both numbers | Loop-ckpt reload anomaly (reloaded pass curve garbage vs journal); save/load asymmetry generally — a checkpoint is what reloads, not what was in memory |
| C2 | Same probe on the checkpoint's average weights (`model_avg`) at every save | with C1 | average probe finite and journalled beside live; feeds W1/L9 | Average saved beside newest that does not reload to the journalled average |
| C3 | Resume bit-exactness spot check at the **first** resume of each run | pre-launch: `.venv/bin/python -m pytest tests/test_reproducibility.py::test_a_resume_is_bit_identical_to_an_uninterrupted_run tests/test_reproducibility.py::test_a_resume_restores_the_generator_that_loop_depth_sampling_draws tests/test_trainer.py::test_resume_continues_the_same_trajectory -q`. Live: first resume runs 3 steps twice from the same checkpoint (twin resume) before continuing | CPU: bit-identical losses. GPU twin-resume: relative loss diff `<= 1e-6` over the 3 steps, else abort the resume branch and investigate before continuing | Resume that silently restarts the trajectory (optimizer/clip/RNG state not restored), making "steps" incomparable across the seam |

## 4. Ablation protocol per mechanism (the five gates)

`research/VERIFICATION-FRAMEWORK.md:5-15`: (1) parser, (2) counter,
(3) ablation changes output, (4) effect with 3 seeds + interval,
(5) independent reference. Gates 1-3 pre-launch (CPU, minutes); gate 4
before the mechanism may be ON in a long run or claimed; gate 5 when the
kernel/mechanism is added. Gate 4 pass rule, pre-registered per mechanism:
paired-seed delta on held-out BPB (or the synthetic metric), 3 seeds,
95% interval over seed deltas excludes 0, and mean delta meets the
pre-registered minimum effect (default for BPB claims: `>= 0.005`; a
non-inferiority claim uses the `bpb_gate` rule, `delta <= +0.01` BPB).
Equal zeros on a resolve-style metric = inconclusive, never a benefit
(`research/JEPA-INTEGRATION.md:137-144`).

| Mechanism | G1 parser | G2 counter | G3 ablation changes output | G4 effect (synthetic + real) | G5 reference |
|---|---|---|---|---|---|
| Loops / per-pass loss | `tests/test_config_keys.py` loop fields | `pass_loss` (applied), `loop_fwd` | `loop_loss_weight` 0.5 vs 0 same seed must move the loss value (`tests/test_pass_loss_counters.py:60-74`); passes 1 vs P | 3 seeds x 200+ steps, held-out BPB + `pass_curve`; depth synthetic: reverse/copy accuracy P1 vs P2/P4/P8 with weight 0.5 **and** the weight-0 control arm (`research/DEPTH-EXPERIMENT-INVALID.md:44-56`) | Contraction distance `\|\|h_p-h_{p-1}\|\|` monotone-decreasing against a numpy fixed-point recurrence on the same weights |
| Tape | config round-trip (P2) | `tape_write`, `tape_read` > 0 | zero the tape read: output must change (`tests/test_tape.py::test_tape_cells_change_the_output_of_the_same_weights`) | copy smoke `python -m dormouse_train.model.tape` (per-token error < chance, `tape.py:14,176`); `tools/tape_reverse_proto.py --task copy\|reverse` tape vs no-tape, 3 seeds | Exact copy/reverse algorithm accuracy at matched length (the tape must approach it, not merely move loss) |
| KeyStore + IVF | `test_config_round_trips_the_ivf_keys` | `keystore_write/read`, `keystore_ivf_scanned/probes` | `search=exact` vs `ivf` and store on/off must change read output and BPB | IVF recall@1 vs exact scan at production cluster/probe counts, 3 seeds (`tests/test_keystore_ivf.py::test_ivf_read_recall_at_1_against_exact`) | Exhaustive signed scan (exact argmax); IVF agreement reported against it, never against its own transformed scan (`research/ABLATION-MATRIX.md:44` pyramid lesson) |
| StepJEPA | `test_toml_weight_reaches_the_model_config` (+ B2 var/cov weights) | `step_jepa_loss`, pairs, `last_latent_std` | weight 0: logits bit-identical and counter 0 (`test_step_jepa.py::test_weight_zero_builds_no_head_and_leaves_logits_and_counters_untouched`); weight > 0 must move held-out loss | `tools/step_jepa_proto.py --steps 4000 --seeds 0,1,2`: train depths 1..3, exact accuracy at depths 6 and 8, JEPA arm vs token-loop arm; then real-data A/B per `research/JEPA-INTEGRATION.md` section 5 protocol (only the weight differs) | The proto's independent implementation (decoder-grounded, rollout-trained) as reference for the production simplified head; decomposition share (W3) reported for both |
| Replay / SFT mask | mask construction tests | `replay_rows`, `replay_loss_mass == rows x seq_len` | swap replay text: loss **and** gradients must change (`tests/test_replay.py::test_replay_text_reaches_the_loss_and_the_gradient`); zero-mask ablation must be detectable by mass counter | replay_fraction arms scored by the W2 base gate, 3 seeds | Pure replay batch == plain pretraining CE (`test_a_pure_replay_batch_is_the_plain_language_loss`) |
| Router / MoE (only if experts > 1) | `moe_*` round-trip | router grad norm > 0 is the evidence, counters are not (`research/ROUTER-INERT.md:119`) | randomise router weights 500x wider: output must change (inert case: bit-identical, `max\|diff\| = 0.000e+00`); `tests/test_router_inert.py` pattern inverted | chosen-expert distribution non-degenerate; BPB delta vs dense at 3 seeds | experts=2, top_k=2 contrast run on the same module (weights not 1.0, router receives gradient) |
| Base gate itself | n/a | `gate`/`gate_base` journal rows | gate off vs on: scripted losses 2.385 -> 3.569 and 3.569 -> 22.547 must trip (`tests/test_base_gate.py:56-65`) | n/a (safety device, not a quality mechanism) | Hand-computed limit `base x 1.02`, 1.5x jump, 1% table norm |

## 5. Launch decision rule (P4 pretrain)

Start P4 only when **every** item is green, in this order, recorded in one
launch record file (config sha, git head, command outputs):

- [ ] L1. `make check`-equivalent gates for touched code green on a clean
  tree (STYLE rules 1-2: the command and its output in the same message;
  cite the exact pytest commands from sections 1/4, not "tests pass").
- [ ] L2. P1-P3: preflight exit 0, clean tree, parser round-trip green,
  built-object echo matches TOML for every ON mechanism.
- [ ] L3. P4+P5: smoke counters per mechanism (section 1 table) all firing;
  per-pass loss applied (`pass_loss > 0`) if depth is claimed.
- [ ] L4. P6+P7+P8: markers 1-token in the P4 tokenizer (or multi-token
  list + dependent mechanisms OFF), `tokenizer_sha == manifest`,
  vocab and built parameter count exact.
- [ ] L5. P9: warm-start from the named init checkpoint accepted with only
  allowlisted missing keys; smoke step-0 loss in band.
- [ ] L6. P10: 200-step smoke inside the pre-registered band vs the
  reference curve; `bpb_gate` (if a comparative claim) invoked by the
  wrapper with exit code saved, `>= 200` steps/arm.
- [ ] L7. Section 4 gates 1-3 green for every ON mechanism; gate 4 record
  exists (3 seeds + interval) for every mechanism claimed to help, or the
  mechanism is launched explicitly as an experiment arm, not as the recipe.
- [ ] L8. Watchdogs armed: W1 live-vs-average journalled from eval 1,
  W2 band at 2%/1.5x/1% untouched, W3/W4/W5 probes enabled for their
  mechanisms, C1 reload-probe tool run once manually on the init checkpoint.
- [ ] L9. Rollback target named before launch: the init checkpoint's
  reload-probe score (C1) is recorded; it is the fallback if step-0 scores
  disagree.

**Rollback / promotion rule.** The promotable checkpoint is chosen by
**reload score, never by the journal**: at promotion time, reload the
candidate checkpoint and score **both** its newest weights and its average
weights on the full held-out (same batches/seed for both); promote the
lower-BPB one. If W1 divergence `> 0.05` BPB at promotion, the newest
weights are quarantined regardless of journal numbers and only the average
may be promoted, labelled as such. On any C1 failure mid-run: revert to
the last checkpoint that passed C1 (not the last saved), journal a
`rollback` row with step, both probe numbers, and the quarantined path;
a degenerate-live run (cont_v2 shape) is never resumed from live weights.
The prior recipe "average is 0.0183 BPB better" (`src/dormouse_train/train/ema.py:3-4`)
is a prior measurement, not a standing rule: it must be re-measured per run
by the both-weights reload score above.

## 6. Reporting standard

Every number in any report (chat, research note, deck, journal summary)
carries: the **command** that produced it, the **journal/checkpoint path**,
and **denominator provenance** — numerator and denominator, the manifest
that supplied `bytes_per_token`, batch count x seq_len x batch tokens, and
for seed means `n_finite/n_seeds` (STYLE rules 1 and 9, `STYLE.md:8-10,42-44`;
rate typing rule 13, `:69-71`: a rate over an empty set does not exist,
renders as `—`, never `0.0`). BPB numbers additionally state live vs
average weights, in-run journal vs checkpoint reload, and the held-out
manifest path + tokenizer sha. Worked shape:
`BPB_live=1.1745 (avg=47.70 excluded, quarantined) — dorm-train eval --weights live --checkpoint runs/X/ckpt.pt; runs/X/run.jsonl eval@step; heldout=data/heldout.bin bytes/token=2.52 from data/heldout.bin.json sha256:<…>; 8 batches x 4 x 1024`. A number without that line is treated as unmeasured and lands in `KNOWN_STALE` (STYLE rule 9).

## Implementation debt this protocol assumes (not done here)

1. `tape_read` counter armed in `wiring.py` (P4/W5 cannot run on tape until then).
2. C1 reload-probe as a standing post-save step in the trainer (today it is
   the manual `tools/pass_curve.py` shape); W3/W4/W5 probe rows journalled
   by the trainer at eval cadence.
3. The P10 reference-band smoke as a wrapper script that saves stdout +
   exit code (today `tools/bpb_gate.py` is invoked by hand, which is how a
   gate ends up never imported).
