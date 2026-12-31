# Vision smoke 2 — checkpoint-init + curriculum (named levers)

Question: the from-scratch 2000-step smoke (night run2 stage 2) gave B exact@128 = 0/128
at every eval (1 hit @1000) while token loss fell 10.82→1.66 in both arms. That does not
test the design claim (research/NATIVE-MULTIMODAL.md §7 init DECISION): a pretrained text
backbone + fresh encoder learns the highlighted-line transcription. This run applies the
two named levers, in order.

## Levers

1. **Checkpoint-init** (`--init-from runs/cont_v1_init.pt`, step 146000): backbone geometry
   is taken from the checkpoint's own `config.model`, so shapes match exactly (the old
   smoke config was d512/9L and could not have loaded it). Checkpoint: 12 layers, d768,
   12 heads / 2 KV, head_dim 64, d_ffn 3072, embed_rank 128, vocab 32773, ternary_native,
   hi_precision_blocks=1, MoE 1 routed + 1 shared, attn kda/kda/gqa. Smoke overrides only
   vocab 32774 (marker row 32773), seq_len 1152, and the vision fields (512px, patch 16,
   encoder_dim 256, 2 layers → 1024 patch tokens). Partial load: all 395 checkpoint
   tensors land at identical shapes; `embed.a` rows 0..32772 copy and the new marker row
   is redrawn at the checkpoint table std (1.053) — the construction draw is ~11x smaller
   in row norm. 29 `vision_encoder.*` tensors are fresh. **Params: 193,341,436 total,
   encoder 1,989,376.**
   Note: checkpoint `embed.a` rows 32768..32772 (the five special tokens) are exactly
   zero — the pretrain stream never contained them. `<|user|>`, `<|assistant|>`, `<|end|>`
   start as zero embeddings / zero logits and are learned in-smoke.
2. **Curriculum** (`--curriculum`): batches drawn from target-char-length pools for the
   first half of steps (first third ≤15 chars: 570 rows; second ≤30: 2,288; third: all
   6,000), uniform afterwards. Val probe `val[:128]` and full val stay fixed full-range
   (mean target 35.6 chars).

Optimizer: separate groups, on probe evidence (below): backbone lr 1e-4, encoder lr 1e-3,
AdamW wd 0.01, grad clip 1.0, batch 16. `--grad-checkpoint` is required at d768: without
it step 1 OOMs (13.8 GiB allocated on the 16 GiB card); with it the train peak is 7.4 GiB
at ~1.6 s/step.

Pre-run probes (GPU0):
- Single lr 5e-4 (from-scratch recipe) on the pretrained backbone explodes: teacher loss
  7.82 → 15.10 → 15.14 → 25.29 → 19.98 in 5 steps. The abort-rule encoder-LR lever was
  therefore applied from step 0 (backbone 1e-4 / encoder 1e-3) instead of after a wasted
  2000 steps. At backbone 2e-5 and 1e-4 (encoder 1e-3, 30 steps) val teacher loss falls
  7.6→5.15; frozen backbone reaches only 6.57, so the backbone must move.
- Overfit probe: 400 steps on the 256 shortest train rows (8–12 chars) → train-subset
  exact 63/128 (49.2%), val128 1/128. The pixels→encoder→backbone→answer path can carry
  a memorized short mapping; probe model discarded.
- Abort rule at step 2000: exact@128 = 0 but loss_tail50 fell 3.14→1.86 (−41%, no
  plateau) and encoder grad = 0.61 > 0, so training continued to 8000 per the rule.

## Runs (GPU0 = RTX 5070 Ti, `CUDA_VISIBLE_DEVICES=0` pinned throughout)

B (8000 steps, wall 15,802 s arm / 16,013 s shell):

```
.venv/bin/python tools/vision_smoke.py --init-from runs/cont_v1_init.pt \
  --grad-checkpoint --curriculum --lr 1e-4 --encoder-lr 1e-3 \
  --steps 8000 --batch 16 --eval-every 500 --arms B --device cuda \
  --save-at 2000 --save-dir runs/vision-smoke2 \
  --out runs/vision-smoke2/results-B.json
```

A control (blank image, matched init/LRs, 2000 steps, wall 3,996 s). First launch crashed
at step 1: another session edited `src/dormouse_train/model/fused.py` mid-run (22:06) so
`fused.norm` now returns a bf16 quantise-epilogue tensor that the fp32 encoder out-projection
rejects (`BFloat16 != float`). B had imported the pre-edit code. A was relaunched with
`DORMOUSE_TRAIN_FUSED=off` (eager norm, same math):

```
DORMOUSE_TRAIN_FUSED=off CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/vision_smoke.py \
  --init-from runs/cont_v1_init.pt --grad-checkpoint --curriculum \
  --lr 1e-4 --encoder-lr 1e-3 --steps 2000 --batch 16 --eval-every 500 \
  --arms A --device cuda --out runs/vision-smoke2/results-A.json
```

### Curve (exact@128 on val[:128]; loss = tail50 train mean)

| step | B exact@128 | B loss | B enc_grad | A exact@128 | A loss |
|---:|---:|---:|---:|---:|---:|
| 500 | 0.0000 | 1.306 | 0.043 | 0.000 | 2.948 |
| 1000 | 0.0078 | 1.214 | 0.648 | 0.000 | 3.493 |
| 1500 | 0.0000 | 3.137 | 0.252 | 0.000 | 2.530 |
| 2000 | 0.0000 | 1.855 | 0.607 | 0.000 | 2.229 |
| 2500 | 0.0000 | 1.455 | 0.356 | — | — |
| 3000 | 0.0000 | 3.392 | 0.153 | — | — |
| 3500 | 0.0000 | 2.207 | 0.150 | — | — |
| 4000 | 0.0000 | 1.984 | 0.237 | — | — |
| 4500 | 0.0000 | 1.536 | 0.218 | — | — |
| 5000 | 0.0000 | 1.392 | 0.263 | — | — |
| 5500 | 0.0000 | 1.268 | 0.130 | — | — |
| 6000 | 0.0000 | 1.048 | 0.113 | — | — |
| 6500 | 0.0000 | 1.037 | 0.118 | — | — |
| 7000 | 0.0000 | 1.026 | 0.104 | — | — |
| 7500 | 0.0000 | 0.910 | 0.188 | — | — |
| 8000 | 0.0000 | 0.949 | 0.088 | — | — |

Loss jumps at 1500/3000 are curriculum phase changes (longer targets enter), not divergence.
Final 1500 steps plateau at tail50 ≈ 0.91–1.03. B final full-val exact = 0/500 in every
length bucket (≤25 chars: 0/155; 26–40: 0/128; >40: 0/217); B-shuffled = 0.000. A final
full-val exact = 0/500. Marker-row grad stayed tiny throughout (≤0.0015 abs sum).

## Diagnosis (B-step8000.pt, GPU0, teacher-forced + greedy on 128 rows)

- **The backbone does not use image identity.** Val128 teacher loss: real 6.42, shuffled
  6.43, blank 6.65 — permuting images against labels costs 0.01 nats. Train128: real 0.84
  vs blank 1.10. Pixels carry almost no usable signal to the answer head, on train or val.
- **Greedy output collapses to templates.** Val32 and train32 greedy exact = 0/32, char
  ratio ≈ 0.4; predictions cycle between two generic lines (`"train",` and
  `self.head = nn.Linear(D, P)`) regardless of target or image. Not near-misses.
- **Encoder is not dead.** Grad > 0 at every eval; out_proj grew (std 0.043 vs init ~0.02).
  But encoder output vectors have norm ≈181±6 (band vs rest identical: 181.6 vs 180.6),
  vs text embedding norms of ~5–15: patch tokens enter the stream at 20–30x token scale,
  and the highlighted band is not distinguished in output magnitude.
- **Format rows barely moved.** After 8000 steps at backbone lr 1e-4, `embed.a` row norms:
  user 0.088, assistant 0.071 (started 0), end 0.563, marker 12.2 with embedding-vector
  norm 30.8 (metric outlier vs ~5–15 for base tokens). The prefix format is carried by
  near-zero vectors; the marker is a spike. Secondary, not primary: the overfit probe
  memorized short rows from the same zero-start specials.
- **Component verdict: architecture/readout first, encoder scale second, data third.**
  The answer must retrieve one highlighted row's characters from a 1024-token patch span
  through 8 KDA layers (per-channel decay over ~1000 tokens) and 4 GQA layers; the trained
  model instead ignores which image is present (shuffled ≈ real). The encoder compensates
  with outsized output norms. Data difficulty compounds it (file-disjoint val, mean
  35-char targets, exact-match gate), but greedy outputs are templates, not 90%-correct
  lines, so strictness alone does not explain 0/500. Memorization of 8–12-char rows
  (49% @400 steps) shows the path is not severed; generalization through this readout is.

## Verdict

- **B gate FAIL: exact@128 = 0.000 at step 8000 (< 30%), full-val 0/500.** Neither lever
  (checkpoint-init, curriculum) nor 4x the original step budget moved exact-match off
  zero (best cell: 1/128 @1000). Token loss plateaued ≈0.95.
- **A control PASS: exact = 0.000 ≤ 2%** at matched init (blank arm loss 2.23 @2000 vs
  B's pixels already helping loss earlier, but neither arm transcribes).
- Both named levers are now tested at their design point and neither rescues the gate;
  the failure localizes to the readout (backbone use of the patch span), with encoder
  output scale as the secondary defect. Next lever candidates sit outside this task's
  named set (e.g. patch-span readout structure, encoder output normalization to token
  scale, shorter patch spans); more steps on this recipe are not recommended.

Artifacts: `runs/vision-smoke2/results-B.json`, `results-A.json`, `B.log`, `A.log`,
`B-step8000.pt` (738M; B-step2000.pt deleted, disk at 100%/1.6G free on 2026-12-13).
No commit made. Script changes are uncommitted in `tools/vision_smoke.py` (`--init-from`,
partial embed-row load, `--curriculum`, `--encoder-lr`, `--grad-checkpoint`, `--save-at/--save-dir`,
`--no-final-eval`, loss/grad curve fields, per-length final buckets).

## norm-fix probe

Follow-up DECISIVE probe of the scale diagnosis above, stated pre-run. Single change vs
the B run: encoder output is put at token scale before it enters the stream.

Implementation (`tools/vision_smoke.py` only, no src edits): `--norm-fix` wraps the
vision encoder with per-token RMSNorm **without affine** (each patch vector divided by
its own RMS), followed by a learned per-channel gain (768 params, encoder LR group).
Gain init per channel: `token_rms / pre_norm_rms_c`, where `token_rms` is measured at
probe start as the RMS over all entries of the init checkpoint table `embed.a@embed.b`,
and `pre_norm_rms_c` is the per-channel RMS of the per-token-normalised encoder output
on val[:16] calibration patches at init. Marker row: instead of the std redraw alone,
the redrawn row is rescaled so its embedding vector (`a_row@b`) has RMS = token_rms.
Measured at init (sanity run, seed 7): token_rms = 0.6532; pre_norm_rms mean/min/max =
0.873/0.270/3.229; gain init mean/min/max = 0.982/0.202/2.417; calibration output RMS
after fix = 0.6532 (= token_rms by construction on the calibration batch); marker
rescale factor 0.586 (RMS 1.116 → 0.653). Inner encoder pre-norm output RMS at init is
0.325 — the ~181 norms of the B run developed during training, they are not the init.
Everything else identical to B: same checkpoint init, curriculum, backbone lr 1e-4 /
encoder lr 1e-3, batch 16, grad-checkpoint, eval every 500. Launched with
`DORMOUSE_TRAIN_FUSED=off` (mid-run fused.py drift from the A run is still in tree).
Deviation forced by the script's own greedy path: a generated marker token (32773)
now terminates that row instead of crashing the next forward (two-markers refusal);
the previous B run never emitted it greedily, so B numbers are unaffected.

Pre-registered diagnostic gates at step 2000 (abort-rule form, stated pre-run):
(i) val128 teacher-forced loss shuffled − real ≥ 1.0 nat (image identity used);
(ii) encoder output RMS within 2× token_rms (0.5×–2× of 0.6532 = 0.327–1.306).
Control losses at the same checkpoint: blank and shuffled TF loss on val128, same
protocol as the B diagnosis. If BOTH pass, continue in the same run to 8000 under the
original gates (exact@128 ≥80% pass / ≥30% partial, full-val 500). If either fails,
STOP at 2000 (`stopped_diagnostic`): norm is not binding, report losses + RMS numbers.
No checkpoints are saved in this probe (disk guard); artifacts are
`runs/vision-smoke2/B_normfix.log` and `results-B_normfix.json`.

Result (STOPPED at step 2000, wall 3,431 s arm, GPU0 RTX 5070 Ti; disk free 22G before,
73G after — other sessions freed space during the run; no checkpoints saved):

Measured at init: token_rms = 0.6532 (RMS of checkpoint `a@b`); gain init per channel
`token_rms/pre_norm_rms_c`, mean/min/max 0.982/0.202/2.417; post-fix calibration output
RMS = 0.6532. Encoder output RMS at evals: 1.192 @500, 1.179 @1000, 1.169 @1500,
1.164 @2000 (settled ~1.78x token_rms, inside the 2x gate band 0.327-1.306).

Step-2000 diagnostic (val128 teacher-forced): real 6.392, blank 6.313, shuffled 6.399.
Gate (i) delta shuffled-real = 0.007 nat — FAIL vs >=1.0 required (blank is even
0.078 nats *below* real). Gate (ii) output RMS 1.164 within 2x token_rms — PASS.
Exact@128 curve matched the un-fixed B run almost cell for cell (0.000 @500,
0.0078 @1000, 0.000 @1500/@2000; loss_tail50 1.346/1.197/3.199/1.841 vs B's
1.306/1.214/3.137/1.855).

**Verdict: STOPPED-diagnostic. Norm was not binding.** Putting encoder outputs exactly
at token scale (and the marker row at token RMS) changes neither image-identity use
(delta 0.007 nat, same as the un-fixed model's 0.01) nor the exact-match curve through
2000 steps. The binding constraint is elsewhere in the readout (backbone use of the
1024-token patch span), not output scale. Not extended to 8000.
Artifacts: `runs/vision-smoke2/B_normfix.log`, `results-B_normfix.json` (rc=0).
