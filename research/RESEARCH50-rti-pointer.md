# RESEARCH50 — RTI pointer revival: supervise the walk, delete the shortcut

Date: 2026-12-13. Researcher R15. Design-only (no code, no runs).
Prior: R13 (`RESEARCH50-tape-extrapolation.md`) proved a forced walk is
necessary. This note answers the remaining question: why the walk was never
learned, and what supervision makes it learnable. Claim scope: copy/reverse
execution traces only. Sort/two-pointer traces are out of scope (see §7).

## 1. Thesis

**RTI did not fail to learn walking because walking is hard to represent. It
failed because the architecture offered a strictly easier solution (content
locate of START/END markers) and the loss never penalised taking it. The
revival is a mechanism change, not a retune: (a) delete the content path from
the emit phase so no shortcut exists, (b) make the head walk the only way to
the target, and (c) supervise the trace directly — head-position loss and
shift-token loss against the gold execution trace, NPI-style. Prediction:
with the shortcut deleted and the walk supervised, copy and reverse both
extrapolate exact-match to 96 from training on 4–32; with either change
alone, at most one of the two does.**

## 2. Evidence base (local, measured)

1. **The failure is diagnosed, not hypothesised.** Final RTI form
   (`train/tools/rti_proto.py:147-191`): `w ← norm(λ·shift(w,s) + (1−λ)·wc)`.
   Measured: λ→0.01–0.14 in every run (content bypass), learned shift for
   reverse is +0.98 (wrong direction), head-position error grows ∝n/4
   (3.6@16 → 11.7@48 → 23.4@96), exact-match 0.000 at all lengths for copy
   and reverse, in-range included. Endpoints are exact to length 96 via
   marker locate (`train/research/RTI.md:90-136`,
   `train/research/rti-results.json`). Verdict on record: "the algorithm is
   not learned, only its endpoints" (`RTI.md:134-136`).
2. **The shortcut is architectural.** The same λ-gate mix exists in the
   stock tape: `gate·shifted + (1−gate)·addressed` (`model/tape.py:181-200`
   in `train/src/dormouse_train/model/tape.py`). Any loss that can be
   reduced by content addressing will be. Loss weighting cannot fix a
   pathway that gradient descent prefers; the pathway must not exist.
3. **Walking is learnable when it is the only path.** The standalone
   1-GRU tape machine copies at 100% @8/16/32 and 82.4% @64 with curriculum
   4–16 (`train/research/turing/REPORT.md:10-18`), emitting one token per
   recurrent step with the previous argmax fed back
   (`train/src/dormouse_train/tools/turing.py:58-66`). Its reverse is 0%
   at every length in 4000 steps: the direction switch (find separator,
   walk −1) was never learned from output loss alone
   (`train/research/turing/REPORT.md:42-47`). Copy walks +1 repeatedly —
   one repeated local decision. Reverse requires deciding −1 against the
   +1 habit. Output-only loss gives no gradient signal that distinguishes
   "walked correctly" from "located correctly", so the switch is the part
   that never forms. This is exactly the gap pointer supervision fills.
4. **Sharpening was missing and matters.** RTI's mix normalises but never
   sharpens; NTM documents that shift convolution disperses a one-hot head
   over repeated steps and adds a learned sharpening exponent γ≥1 for this
   reason (Graves et al. 2014, Eq. 9). RTI's v3 product-form probe
   (`w←shift(norm(w·wc))`, no sharpening) collapsed token accuracy with
   length (`RTI.md:50-51`; `rti_proto.py:18-22`).

## 3. Primaries (what external work licenses each ingredient)

- **NTM, Graves et al. 2014 (arXiv:1410.5401)** — read in full. Location-based
  addressing (interpolate → shift-convolve → sharpen, Eqs. 7–9) exists
  precisely because "providing location-based addressing as a primitive
  operation proved essential for some forms of generalisation" (§3.3). The
  learned copy solution it reports is: content-jump home once, then +1
  shifts; trained ≤20, copies to 120, failure mode is one duplicated vector
  pushing the tail by one (§4.1, Fig. 6). Two lessons RTI ignored: (i) the
  content jump is used *once*, at homing, not per step; (ii) sharpening is
  load-bearing for long walks. RTI used content every step and no
  sharpening.
- **NPI, Reed & de Freitas 2016 (arXiv:1511.06279)** — read in full. Trained
  on *fully supervised execution traces*: next-program, pointer-move
  arguments (LEFT/RIGHT), and halt are all loss terms (Eqs. 6–8). Result:
  bubblesort trained ≤20 sorts to 60 (failure at ≥60 is counting, not
  walking); addition sorts traces generalise to length 3000 with 100%
  accuracy, vs seq2seq failing beyond ~25 / ~2000 on the easy variant
  (§4.2, App. 6.3). NPI is the direct precedent that supervising pointer
  moves in traces buys length generalisation that I/O supervision does not.
- **DNC, Graves et al. 2016 (Nature 538:471–476)** — temporal linkage matrix
  L: `L·w` steps forward, `Lᵀ·w` backward through write order, selected by a
  3-way mode softmax {content, forward, backward}. DNC gets reverse
  traversal natively because backward is a *stored structure*, not a
  learned −1 shift. Role here: fallback (§6), not primary — L costs O(n²)
  and reintroduces a mode gate that can shortcut to content again.
- **Learning to Execute, Zaremba & Sutskever 2014 (arXiv:1410.4615)** —
  contrast case: I/O-only supervision plus curriculum, no trace losses.
  Helps (99% on 9-digit addition with combined curriculum) but errors are
  approximate-algorithm/off-by-one. It shows curriculum alone does not
  install exact local pointer discipline. RTI already trains on a length
  mixture (4–32); adding curriculum variants is retuning, excluded here.

## 4. Design: RTI-P (pointer-supervised, shift-only emit)

State, block, tape, dims unchanged from RTI for comparability
(`rti_proto.py:63-70,99-111`): h[128], tape[B,n,64] (capacity 256, sliced
to n), MLPBlock pre-norm residual, zero-init residual branch, no post-LN,
no damping. Everything below is a change to head mechanics + loss + data.

### 4.1 Load phase (unchanged except markers deleted)

Sequential writes `tape[:,t] = tape_emb(a_t)`; h updated per token as
before. **START/END markers are deleted.** They existed to make content
locate solvable; with content addressing deleted from emit (§4.2) they are
dead weight and a leak path (sort used them too).

### 4.2 Homing (by construction, stated ceiling)

Head is placed by construction: copy → one-hot cell 0; reverse → one-hot
cell n−1. No learned locate, no loss. This matches NTM's learned solution
structure (one home jump, then walk) with the home step factored out, and
isolates the claim under test: *can the walk be learned and extrapolated?*

> Ceiling, stated plainly: RTI-P as specified cannot be dropped into LM
> training, where no gold home exists. Learned homing (one supervised or
> content jump at t=0 only, then shift-only) is phase 2, gated on phase 1
> passing (§5). If phase 1 fails, phase 2 is moot. If phase 1 passes only
> with oracle homing, the honest claim is "walk extrapolation solved,
> homing open" — still a publishable narrowing, not a resurrection.

### 4.3 Emit phase (one Turing step per pass, shift-only head)

Params deleted: `Wq` (128×64), `Wl` (128×1), `beta_c`. Params added:
sharpening head `Wγ: h→1`, `γ = 1 + softplus(Wγ h)`; shift-token embedding
`emb_shift[3,128]` (see §4.4). Net ≈ 186,821 − 8,320 + ~500 ≈ **179k**.

```
s_t   = softmax(Ws h)                    # over {-1, 0, +1}  (existing Ws)
w̃     = shift_conv(w_{t-1}, s_t)         # zero-fill, no wrap (existing)
w_t   = w̃^γ / Σ w̃^γ                     # NTM sharpening, Eq. 9
r_t   = Σ_c w_t,c · tape_c               # read at walked head only
tape  ← gated erase/add at w_t           # unchanged, zero-init add
h     ← Block(h + step_emb + Wr r_t + emb_shift[ŝ_{t-1}])
logits_t = Out(h)                        # output symbol y_t
shift_logits_t = Ws_out h                # shift *token* for next step
```

No `wc`, no `λ`, no marker, no other path from h to w. The head can only
move ±1 cell per pass. Information-theoretically, reaching cell p* at pass
t now *requires* t correct local decisions — the algorithm is the only
implementation available.

### 4.4 Shift tokens (the walk is in the output stream)

Each pass emits a shift token `ŝ_t ∈ {<−1>, <0>, <+1>}` (3-way head, shared
weights with `Ws` dynamics but supervised as a token). `emb_shift[ŝ_{t-1}]`
is injected into the next block update (initial token `<0>` at t=0), so the
walk state is causally visible to the controller, exactly as
`TuringMachine.run` feeds back the emitted symbol
(`turing.py:65`). During training the soft distribution `s_t` drives
`shift_conv` (differentiable); the argmax token embedding is the
straight-through-free input actually fed (token embedding of argmax,
gradient through `s_t` only via the loss terms below). At eval, hard mode:
`w = one_hot(argmax w_{t-1} + ŝ_t)`, deterministic walk, no dispersion
accumulation. Soft/hard eval gap is itself a reported metric (§5).

### 4.5 Losses (the supervision RTI never had)

Gold trace from construction: copy `p*_t = t`, shift* ≡ +1 (last pass:
halt token, excluded from shift loss); reverse `p*_t = n−1−t`, shift* ≡ −1.

```
L = CE(y_t, y*_t)                        # output, every pass (existing)
  + α · CE(shift_logits_t, shift*_t)     # shift-token loss, α = 1.0
  + β · CE(w_t, δ_{p*_t})                # head-position loss, β = 1.0
```

Rationale for two pointer losses, not one: shift CE supervises the local
decision; head CE penalises accumulated drift, which shift CE alone does
not see under soft training (three locally-plausible +1s with blurred w
still put mass off-cell). Head CE is the term that directly minimises the
`head_pos_err` RTI reported at 11.7 cells. α=β=1.0 fixed a priori; a sweep
is retuning and is excluded from the decisive run. Sort traces (two
pointers, compare-exchange) are a separate design (§7) — do not smuggle
sort into this experiment.

### 4.6 What is explicitly NOT changed

Data stream (`Random(seed*1000003+step)`), training lengths 4–32 uniform,
batch 32, AdamW lr 3e-3 cosine, grad clip 1.0, 1500 steps, seeds {0,1},
eval lengths {16,32,48,64,96}, eval-n 200, Z_64 values with duplicates.
Identical harness to the dead run (`RTI.md:57-74,161-168`) so the only
variables are §4.2–4.5. DEEP arm remains skipped for the stated reason.

## 5. Decisive experiment

Factorial, because two changes are bundled (delete content path; add
pointer supervision) and credit must be assigned:

| arm | content path | pointer losses | question answered |
|---|---|---|---|
| A: RTI-orig | mix λ (existing) | none | baseline (already measured: exact 0) |
| B: RTI-Del | deleted, shift-only + sharpen + oracle home | α=β=0 | does deleting the shortcut alone force walk learning? |
| C: RTI-P | deleted, shift-only + sharpen + oracle home | α=β=1 | does supervision add what deletion cannot? |
| LOOP-B | no tape (existing) | n/a | tape-is-active-ingredient control |

Tasks: copy, reverse (sort excluded, §7). Runs: arms B, C × tasks ×
seeds {0,1} × 1500 steps. A and LOOP-B are re-evaluated from
`rti-results.json` numbers, not retrained (same harness/data; arms B/C
reuse its eval sets `Random(777000+n)`).

**Gates (falsifiable, fixed before running):**

- **G1 (interpreter claim, mirrors dead G1):** C exact@48 ≥ 0.80 (copy)
  AND ≥ 0.50 (reverse), AND exact@96 ≥ 0.50 both tasks. PASS → walk
  extrapolation by construction confirmed; RTI-P alive.
- **G2 (mechanism):** C `head_pos_err`【48】 ≤ 0.5 cells (vs 11.7 dead run),
  per-step shift accuracy ≥ 0.99 pooled over lengths ≤96, soft-vs-hard
  eval exact gap ≤ 5 pts (dispersion bounded).
- **G3 (credit assignment):** if C passes G1/G2 and B fails G1 by ≥15 pts
  @48 → supervision is the active ingredient (NPI mechanism confirmed
  locally). If B also passes G1 → claim narrows to "deletion suffices";
  publish that, drop the supervision claim. If C fails G1 but passes G2
  (head perfect, outputs wrong) → read/block bottleneck; walk solved,
  emission open. If C fails G2 → pointer supervision insufficient at this
  scale; see §6 fallbacks, do not retune α/β and rerun — that would be a
  new experiment needing a new gate.
- **Ablation (mechanism-use, now non-degenerate):** zero tape read at
  eval @48. Dead run's ablation was inconclusive because base exact was
  already 0 (`RTI.md:106-108,130-132`). Under C, base @48 > 0, so
  zero-read exact must collapse to ≤0.05 or the tape is not the mechanism.

Estimated wall: B/C arms ≈ dead RTI arm cost (~200–370 s/seed-task on
4 threads under contention) × 8 runs ≈ 30–45 min CPU. No GPU needed;
at 179k params GPU adds nothing measurable.

## 6. Fallbacks if G2 fails (pre-registered, not improvised)

1. **Dispersion:** if shift-token accuracy is high but head_pos_err grows
   with n, soft convolution blur is the cause → hard-argmax walk during
   training endings (curriculum soft→hard) or DNC temporal linkage
   (`L·w` / `Lᵀ·w`, §3) replacing `shift_conv`. Linkage stores write order,
   so backward traversal needs no learned −1 at all.
2. **Counting:** if walk is exact ≤64 but diverges at 96 (NPI's bubblesort
   failure mode past 60), the controller cannot count passes → add an
   explicit pass-counter input (position index embedding) and rerun as a
   new gated experiment; do not claim unbounded extrapolation meanwhile.
3. **Homing:** only after G1 passes. Replace oracle home with a single
   supervised locate at t=0 (content jump allowed once, banned after) and
   re-run G1. This is the bridge to LM integration; §4.2 ceiling applies
   until it passes.

## 7. Scope limits

- **Sort is excluded.** RTI sort16 (0.778) was content addressing doing
  priority selection, breaking 16→32 by compounding (`RTI.md:99-105`).
  A pointer-traced bubblesort needs two heads, compare-exchange tokens,
  and O(n²) passes (NPI §4.2 design). Bolting it onto this experiment
  would confound the walk claim. It is a follow-up spec, not a variant.
- **No LM claim.** Nothing here says supervised walking helps next-token
  LM, where gold traces do not exist. The integration path in
  `RTI.md:138-159` still applies and still requires trace data. RTI-P is
  an algorithm-learning result first; Dormouse integration is downstream
  of G1+G2+homing (§6.3).
- **Duplicates:** Z_64 with duplicates allowed is retained deliberately.
  Under shift-only reading, duplicate values are irrelevant (position,
  not content, addresses) — a feature: it proves content plays no role.
  A content-free control is inherent in the design.

## 8. Spec sheet (one-glance)

| item | value |
|---|---|
| architecture | RTI-P: (h, tape, w), shift-only emit, sharpen γ, oracle home, shift-token feedback |
| deleted vs RTI | content addressing `wc`, gate λ, `Wq`/`Wl`/`beta_c`, START/END markers |
| added vs RTI | `Wγ` sharpen head, `emb_shift[3,128]`, head-position CE (β=1), shift-token CE (α=1) |
| params | ≈179k (vs RTI 186,821; LOOP-B 148,928) |
| training | n~U{4..32}, batch 32, AdamW 3e-3 cosine, 1500 steps, seeds {0,1}, Z_64 |
| eval | exact-match greedy @ {16,32,48,64,96}, n=200/length, shared eval sets |
| arms | B delete-only, C delete+supervise (+ A/LOOP-B from existing JSON) |
| tasks | copy, reverse (sort excluded, §7) |
| gates | G1 exact@48/96 thresholds; G2 head_pos_err ≤0.5, shift acc ≥0.99; G3 credit assignment (§5) |
| falsifier | C fails G1 → RTI pointer line dead at this scale; no α/β retune permitted under same gate |

Sources: local `train/research/RTI.md`, `train/research/rti-results.json`,
`train/tools/rti_proto.py`, `train/research/turing/REPORT.md`,
`train/src/dormouse_train/tools/turing.py`,
`train/src/dormouse_train/model/tape.py`; Graves et al. arXiv:1410.5401;
Reed & de Freitas arXiv:1511.06279; Graves et al. Nature 538 (2016)
doi:10.1038/nature20101; Zaremba & Sutskever arXiv:1410.4615.
