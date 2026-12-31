# Pure JEPA core (P) vs LLM+JEPA hybrid (H) vs plain LM (L)

Decisive comparison at the faithful-run scale (`research/JEPA-FAITHFUL.md`):
same 3L/d384 all-GQA backbone. Code: `src/dormouse_train/model/step_jepa2.py`
(faithful module, unmodified), synthetic harness
`tools/step_jepa2_action_test.py` (`--w-cot 0` = arm P), new text harness
`tools/step_jepa_pure_text_test.py`. No production config/code touched, no commit.

## Arms and protocol labels (deviations stated)

- **H**: faithful StepJEPA as-is. Synthetic numbers CITED from the faithful run
  (identical protocol: 2000 steps, batch 64, lr 1e-3, seeds 0,1, GPU).
- **L**: plain LM. Synthetic CITED from faithful arm A (same protocol). Text
  arm run here.
- **P**: pure JEPA core. Losses = JEPA transition + SIGReg + decoder rec/pdec
  + halt + answer readout `L_ans`; token CE removed everywhere (`w_cot=0`, no
  trace LM loss; decoder reconstruction is the only text grounding).
  **Screening label**: synthetic P ran 1000 steps (not 2000), seeds 0,1. At
  launch the GPU was saturated by other tenants (100% util; measured busy
  0.95 s/step vs 0.49 idle; CPU probe ≥55 s/step, infeasible), so the 2000-step
  ×2-seed protocol plus the text track did not fit the 75-min box. The 50%
  `lambda_J` ramp completes at step 500; the trajectory below is flat from
  step 500 to 999, so the verdict is not a steps artifact.
- **Text track**: one backbone cannot hold vocab 42 (synthetic) and 32768
  (text) without changing the faithful embedding/head, so text is a separate
  track, same backbone shapes, comparability within-track. Arms P/H/L, seeds
  0,1, **500 steps** (screening), batch 16 rows × 4 paragraphs × 48 tokens.
  H-text = P-text + cot (single-variable ablation; no answer loss exists on
  text). Segments = runs between sep token 683 in
  `data-pretrain-bound/train.bin` (uint16). `heldout.bin` is 0 bytes, so the
  held-out set is carved from offsets ≥310M of train.bin (128 rows, 20,793
  tokens, 69,704 bytes); training sampled offsets <300M only. Stream id 32770
  (0.13% of tokens, outside the 32768 vocab) mapped to PAD and masked out.

Decoder text CE computation (charge metric): held-out CE of `decode_steps`
from GOLD-encoded latents, teacher-forced canvas (gold prefix inside the
paragraph + latent of the whole paragraph, i.e. future peek). BPB = ΣCE(nats)
/ ln2 / Σ bytes, bytes = Σ len(decode([tok]).encode()) over valid tokens.
Also reported: CE from sequentially PREDICTED latents (no peek), denominator
matched to predicted tokens. L = LM next-token CE on the identical token set.

## Synthetic results (accuracy, n=1000/depth/seed; chance 0.031)

| Arm | seed | d2 | d3 | d6 | d8 |
|---|---|---|---|---|---|
| L cited (2000 st) | mean | 1.000 | 1.000 | 0.169 | 0.021 |
| H cited (2000 st) | mean | 0.385 | 0.298 | 0.057 | 0.036 |
| P screening (1000 st) | 0 | 0.056 | 0.031 | 0.026 | 0.036 |
| P screening (1000 st) | 1 | 0.062 | 0.050 | 0.025 | 0.029 |
| P mean | | 0.059 | 0.041 | 0.026 | 0.033 |

P failure point (depth 6, faithful diagnostic): gold-chain readout 0.034/0.029
vs predicted-chain 0.026/0.025: both chance, so the encoder latents never
carried the register. JEPA MSE trajectory (seed0): 1.84 → 0.068 @250 → 0.028
@500 → 0.019 @999, while gold-decode rec CE stalls at 0.62 (H cited: 0.001)
and answer loss sticks at ~2.9 (≈ ln 32). This is the pilot shortcut exactly:
without `L_cot`, latents encode only the given (op, arg), JEPA MSE collapses
to ~0.02, decoder cannot recover the result token. Final-50 losses P:
jepa_final 0.019/0.044, rec 0.608/0.599, pdec 0.914/0.907, ans 2.91/2.85,
done 0.555/0.553 (H cited done 0.557/0.551). Halt acc P depth6 0.434/0.417
(majority baseline 0.833); gold_std 0.83-0.84 (no norm collapse; content
collapse instead).

## Text results (held-out, 500 steps, seeds 0,1)

| Arm | seed | decoder/LM nats/tok | BPB (gold / pred latents) | JEPA MSE eval | halt acc |
|---|---|---|---|---|---|
| L (LM CE) | 0/1 | 4.991 / 5.016 | 2.148 / 2.159 | n/a | n/a |
| P gold-latent dec | 0/1 | 5.708 / 6.089 | 2.457 / 2.621 | 1.33 / 1.06 | 0.81 / 0.67 |
| P pred-latent dec | 0/1 | 5.747 / 6.134 | 2.473 / 2.640 | (same) | (same) |
| H gold-latent dec | 0/1 | 5.633 / 5.649 | 2.424 / 2.431 | 0.91 / 0.74 | 1.00 / 1.00 |
| H pred-latent dec | 0/1 | 5.677 / 5.686 | 2.443 / 2.447 | (same) | (same) |

Text JEPA transition never got predictive: train jepa_final P 1.28/1.05,
H 0.75/0.63 (uncorrelated LN-sphere baseline ≈ 2.0). Decoder rec ≈ pdec
(6.04/6.07 P s0) because the teacher-forced canvas prefix, not the latent,
does most of the work.

## Gates

- **Gate 1 (text within 10% of LM)**: FAIL. P gold BPB vs L: +14.3% (s0),
  +21.5% (s1); mean +17.9%. Predicted-latent BPB agrees (+15%/+22%). This is
  despite the decoder's peek advantages (gold prefix + gold whole-paragraph
  latent). H also misses (+12.6%/+12.9%) but beats P both seeds.
- **Gate 2 (synthetic depth6 ≥ H)**: FAIL. P 0.026 (both seeds at chance)
  < H cited 0.057 < L cited 0.169.
- **Catastrophe check**: NOT triggered on text (P/L BPB ratio 1.18×, not
  >2×). Pure JEPA does carry some language signal through the decoder, but
  strictly worse than hybrid and LM at equal steps, and on synthetic chains
  it collapses to the op/arg shortcut without any token loss.

## Verdict

**Pure JEPA core is rejected as an LLM replacement at this scale/protocol.**
Both gates fail. The token CE (`L_cot` / LM loss) is load-bearing twice: it
forces encoder latents to carry content the predictor is not given
(synthetic: without it JEPA MSE → 0.02 with chance readout), and it improves
decoder text CE (H < P both seeds). Hybrid aux remains the only JEPA role
supported by evidence, and even H failed its own faithful gate (depth6
0.057 vs 0.70); nothing here rescues JEPA as the primary objective.

## Commands, wall, device

```
cd /home/sehaxe/dormouse2/train
nvidia-smi  # RTX 5070 Ti; 100% util, ~8 GiB free at launch (other tenants); shared, nothing killed
.venv/bin/python -u tools/step_jepa2_action_test.py --arms b --w-cot 0 --steps 1000 --seeds 0,1 --batch 64 --lr 1e-3 --eval-n 1000 --log-every 250 --out research/step_jepa_pure_results.json   # GPU cuda; seeds 641s/495s
.venv/bin/python -u tools/step_jepa_pure_text_test.py --arm {l,p,h} --seed {0,1} --steps 500 --batch-rows 16 --log-every 250 --out research/pure_text_{l,p,h}{0,1}.json  # GPU cuda; 32-175s each
```

Wall: synthetic P 19 min (both seeds incl. eval); text track 13 min (6 runs;
first attempt crashed on eval OOM at 128-row batch, fixed by 16-row chunking,
rerun clean). Device: cuda (RTX 5070 Ti) for all reported numbers; CPU used
only for harness smoke tests. Raw outputs: `research/step_jepa_pure_results.json`,
`research/pure_text_*.json`, logs `research/pure_synth.log`, `research/pure_text2.log`.
