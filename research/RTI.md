# RTI — Recurrent Tape Interpreter (spec + decisive prototype)

## Why this is the candidate invention

Depth layers and looped blocks both only forward hidden state; neither has addressable
memory that persists across steps of an algorithm. RTI: loop pass = Turing step (read
tape by content → compute → write/erase → optionally shift head), state = (hidden, tape,
head position distribution). If it learns the ALGORITHM (copy/reverse/sort-by-insertion
on symbols), length generalization is by construction (more steps = longer input),
unlike attention extrapolation which failed at 64 for all forms measured today.

## Form (final; `tools/rti_proto.py`, CPU, threads=4)

State per sequence: `h [B,128]`, `tape [B,n,64]` (capacity CELLS=256, sliced to written
width n — exact, cells ≥n are never written/read), `head w [B,n]` distribution.

Load phase (construction, no loss, both arms): for t=0..n-1, `h ← Block(h + emb(a_t))`;
RTI also writes `tape[:,t] = tape_emb(a_t)` sequentially, adds learned START marker to
cell 0 and END marker to cell n-1 (NTM-style location features, stated). Head inits
one-hot at cell n-1.

Emit phase (n passes, CE loss at EVERY pass, task target per pass):

```
wc   = softmax(beta_c * cos(Wq h, tape) / 0.1)        # content read, beta_c learned (softplus+0.1)
s    = softmax(Ws h)  over {-1,0,+1}                  # learned shift mixture (NTM form)
lam  = sigmoid(Wl h)                                  # walk-vs-locate gate, per pass
w    ← normalize(lam * shift_conv(w, s) + (1-lam) * wc)
r    = sum_c w_c * tape_c                             # read vector
tape ← tape*(1 - w*erase) + w*add                     # gated emit write; erase=sigmoid(We h),
                                                      # add=tanh(Wa h), Wa zero-init (no-op at init)
h    ← Block(h + step_emb + Wr r)                     # residual + injection, NO post-LN
logits_t = Out(h)                                     # predict next output symbol
```

No damping β (not used; stability did not require it after zero-init of the block's
residual branch). Block = harness `LoopBlock` MLP sub-block form (pre-norm residual MLP,
d=128, ff=512, GELU): sequence length is 1 in RTI (single-vector state), so harness
attention is degenerate and omitted (stated deviation).

Reused harness forms: block/injection shape and per-pass CE (loop_inject_proto arm B:
`h←Block(h+x)`, no post-LN — iter3 lesson); cosine content read with tau=0.1 over a cell
bank, erase/add write projections (tape_reverse_proto ContentTape / loops_beat_depth L2);
data stream `Random(seed*1000003+step)` identical across arms; eval sets
`Random(777000+n)` shared across arms/seeds; param-shared-first init order.

Form history (measured probes, seed0, 1000–1200 steps — stated, not hidden):
v1 lam-mix (final form) reached token_acc first/last ≈1.0/0.99 at lengths 16–64 but
exact=0 everywhere (λ→0.07: content bypass via START/END markers, middle passes wrong).
v3 NTM product form `w←shift(norm(w*wc))` probed strictly worse (token acc collapses
with length: 0.99→0.47 first-token from 16→48; βc never sharpened at soft init).
Final run uses v1 mix at 1500 steps.

DEEP reference arm: skipped (stated) — a distinct-block arm at up to 96 emit passes
needs up to 96 blocks; not cheap. LOOP-B is the decisive control.

## Training / tasks

- Values uniform in Z_64 (harness form), duplicates allowed. Training n ~ Uniform{4..32}
  per step (whole batch), passes = n emit passes (+ n load applications). Batch 32,
  AdamW lr 3e-3 cosine to 0.1x, grad clip 1.0, steps 1500, seeds {0,1}, all arms identical.
- copy: targets a_0..a_{n-1} (head must content-locate START, then +1 walk, since head
  inits at END cell).
- reverse: targets a_{n-1}..a_0 (head inits at END; −1 walk).
- sort: bubble sort computed in data gen (trace generation: adjacent compare-exchange
  sweeps until sorted); supervision = final sorted sequence, one symbol per pass
  (intermediate bubble-sweep states NOT supervised — deviation from a full execution
  trace, stated).
- Test lengths {16,32,48,64,96}: extrapolation in execution length (input length grows
  accordingly). No convergence stop: fixed 1500 steps, so no passes-to-solve reported;
  per-pass token accuracy (first/last) is in the JSON detail.
- Params: RTI 186,821; LOOP-B 148,928 (from run JSON `params`).
- Ablation: zero tape read at eval (read_t forced 0 in emit), lengths {48} (stated
  truncation for wall), must collapse if tape execution is the mechanism.

## Results

Exact-match (n=200/length, greedy per-pass argmax, all n outputs correct), mean over
seeds {0,1}; per-seed values and token accuracies in `research/rti-results.json`.

| task | arm | 16 | 32 | 48 | 64 | 96 |
|---|---|---|---|---|---|---|
| reverse | RTI | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| reverse | LOOP-B | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| copy | RTI | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| copy | LOOP-B | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| sort | RTI | **0.778** (0.795/0.760) | 0.028 (0.035/0.020) | 0.000 | 0.000 | 0.000 |
| sort | LOOP-B | 0.010 (0.005/0.015) | 0.000 | 0.000 | 0.000 | 0.000 |

Token accuracy (first/last emit pass) and head statistics at len48 (seed0; seed1 in JSON):

- RTI reverse48: first 1.000 / last 1.000 (both seeds) — endpoints perfect at every
  length 16–64, yet exact=0: middle passes fail. head_move(−1,0,+1)=[0.017,0.006,0.977]
  (shift learned +1, wrong direction for reverse), lam_mean=0.062 (content bypass),
  head_pos_err=11.7 cells (ideal walk would be 0), beta_c=0.95.
- RTI copy48: first 0.425 (seed0; seed1 1.000) / last 1.000; head_move=[0.149,0.002,0.848],
  lam=0.040, head_pos_err=11.4. First-token accuracy decays with length (seed0:
  1.0@16 → 0.43@48 → 0.08@96): the START-locate content jump is what breaks.
- RTI sort48: first 0.900 / last 0.945 despite exact=0; lam=0.006 (pure content).
  Sort token accuracies stay ≥0.84 at all lengths; exact breaks 16→32 (0.778→0.028)
  even though 32 is inside the training range edge — per-token errors ~5–10% compound
  over n outputs (0.95^32≈0.19, 0.92^32≈0.07; observed 0.028, same ballpark).
- LOOP-B token accuracies are far lower (reverse48 first 0.26/last 0.06; copy48
  0.08/0.05): the tape read is used where RTI learns anything (sort16: RTI 0.778 vs
  LOOP-B 0.010 exact — the one place the tape is the active ingredient).
- Ablation zero-read @48 exact: 0.000 for all RTI runs — degenerate as a gate (base
  exact is also 0.000 at 48); mechanism-use evidence is the token-level RTI-vs-LOOP-B
  gap above, not the exact ablation. Stated, not claimed as a PASS.
- Params: RTI 186,821; LOOP-B 148,928. No convergence stop used (fixed 1500 steps),
  so no passes-to-solve; loss plateaus ~3.0 (copy/reverse) vs ~0.1–0.5 (sort, small n).

## Gates (falsifiable)

- RTI reverse48 exact ≥0.50 AND copy48 ≥0.80 → interpreter claim ALIVE.
- RTI ≥ LOOP-B by ≥15pts at length48 reverse → tape execution is the active ingredient.
- If RTI fails at 48 but passes 32: break length + head-move statistics reported.
- Ablation zero-read collapses at 48 → mechanism-use proof.

Verdicts:

- G1 (reverse48 ≥0.50 AND copy48 ≥0.80): **FAIL** — both 0.000. Interpreter claim DEAD
  at this scale/form. RTI does not beat the "0 at 64" prior on exact match; it matches it.
- G2 (RTI ≥ LOOP-B +15pts @reverse48): **FAIL** — 0.000 vs 0.000 (diff 0pts).
- G3 (partial): RTI fails exact at ALL lengths for copy/reverse, including in-range 16
  (does not even pass 32). Break is in middle passes: endpoints (first/last token)
  reach 1.000 up to length 64 via content locate of START/END markers, while
  head_pos_err grows ∝ n/4 (3.6@16 → 11.7@48 → 23.4@96) — the head does not execute a
  relative walk (learned shift is +0.98 for reverse, the wrong direction; lam→0.01–0.14
  content bypass in every run). For sort, exact breaks between 16 (0.778) and 32 (0.028).
- Ablation: zero-read exact @48 = 0.000 but base also 0.000 → **inconclusive as stated**;
  token-level gaps (sort16 exact 0.778 vs LOOP-B 0.010; reverse48 first-token 1.000 vs
  0.26) show the read path carries the learned behavior where learning happened.

Diagnosis (one line): content addressing learns marker-locate + value retrieval
(length-general, endpoints exact to 96), but the relative-shift execution walk never
wins against the content shortcut — the algorithm is not learned, only its endpoints.

## What integrating RTI into DormouseModel would require (NOT done here)

1. Block interface: current `Block` is per-token over a sequence (`[B,S,d]`, causal
   attention, RoPE/ALiBi). RTI state is single-vector per sequence with an external tape;
   integration needs either (a) a new `TapeInterpreter` module owning (h, tape, head)
   state across loop passes inside `loops.py`, replacing the per-position `apply_tape`,
   or (b) per-token tapes as in stock `tape.py` — but that was the measured failure mode
   (a position's tape only holds its own state). Option (a) is the honest port.
2. State plumbing: tape/head must live in the loop state (like `TapeState` in
   `model/tape.py`) and survive passes; head init (one-hot END vs uniform) and START/END
   marker writes are load-phase semantics that today map to sequential token writes —
   in-model this becomes "write token t to cell t during the first pass", which changes
   `apply_tape` from per-position bank to shared bank.
3. Supervision: per-pass loss already exists (`loop_log_pass_loss`); RTI needs the loss
   weighted at every pass with execution-step targets, which language-model training
   does not have — integration is meaningful only with trace data (synthetic execution
   traces), not next-token LM loss. Counters: `tape_write`/`tape_read` already counted.
4. Config: cells=256 capacity vs seq_len (tape width grows with sequence; slicing to
   written width keeps cost O(n·dt) per pass, O(n²·dt) per sequence — attention-like
   scaling, needs the same seq-len budget discipline).
5. `loop_form`/`run_pure` interplay: RTI's pass update is residual+injection (LOOP-B
   form); the skip-free pure form was not tested with a tape and would need its own arm.

## Commands

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= OMP_WAIT_POLICY=PASSIVE .venv/bin/python tools/rti_proto.py \
  --steps 1500 --seeds 0,1 --tasks reverse,copy,sort --arms rti,loopb \
  --batch 32 --lr 3e-3 --eval-n 200 --threads 4 --out research/rti-results.json
```

Wall: full matrix command 1884s (31.4 min, exit 0) on CPU threads=4 under sibling-proto
contention (load 34→15 on 20 cores during the run; per-step 0.07–0.37s depending on
arm/load). Three exploratory form probes (400–1200 steps, seed0) preceded it and are
reported in the Form history above; they are not part of the 1884s. No src edits
(verified: only new untracked files `tools/rti_proto.py`, `research/RTI.md`,
`research/rti-results.json`), no commit.
