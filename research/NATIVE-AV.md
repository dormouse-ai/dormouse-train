# Native audio + video: design stronger than GPT-6.3 Astra on efficiency/context axes

Date: 2026-12-12. Docs + CPU prototype measurements only. No `src/` edits, no commit.
GPU micro-bench: **SKIPPED** (GPU0/GPU1 held by other agents; queue-wait budget not
spent). Every GPU-rate number below is an ESTIMATE transferred from a MEASURED rate.

Labels, used throughout: **VERIFIED** = read in the primary source named beside it this
session. **REPORTED** = secondary source or a chart value not present in the fetched
primary text. **MEASURED** = a command run this session, or a repo measurement cited by
file:line. **DECISION** = judgment where evidence is absent. **ESTIMATE** = arithmetic
from measured inputs (inputs named) or an explicit assumption.

Reproduce the counts/rates: `.venv/bin/python tools/native_av_bench.py` (params, token
arithmetic, tone gen) and `python3 tools/native_av_bench.py` (PIL frame rate; system
python lacks torch, venv python lacks PIL — both measured this session).

## 0. Verdict

**DECISION: add audio and video as native stream spans behind one shared 2-layer patch
mixer (the existing vision-encoder template), at 50 audio tokens/s and 512 effective
video tokens/frame. One hour of video at 1 fps (1,843,200 tokens) plus its audio track
(180,000) fits the 4M stream inline (2,023,200 = 50.6%); longer material goes through
IVF moment retrieval and a high-fps re-examine span, mirroring Astra's revisit. Added
parameters on the 200M shape: +486,656 with the shared mixer (198,021,628 on the
NATIVE-multimodal base), staying under 200M where separate mixers (+4,055,808) do not.**

The two claims we can defend today are stream length and export size. Quality claims
are currently blocked behind smoke gates that have not passed yet for *any* modality
(the OCR smoke failed at its 2000-step budget, §1.3). This doc says so wherever it
matters instead of borrowing Astra's numbers.

## 1. Astra 6.3: what is verified, what is reported

Source fetched this session: `https://openai.com/index/introducing-gpt-6-3-astra`.

### 1.1 VERIFIED in the primary announcement

- Audio is native: Astra "can process sound directly as tokens, much as it does text
  and images," including tone/background detail a transcript would miss.
- Video is joint: it "can also encode video frames together, a form of compression
  that uses fewer tokens than processing each frame individually," and "can also
  decide when to revisit a few seconds of an hour-long video at a higher frame
  rate or listen again to a short exchange."
- "LVBench tests how well models answer questions about hour-long videos." (The
  announcement text defines the benchmark; the score/cost live in a chart image not
  present in the fetched text — see REPORTED below.)
- Persistent mode (Codex + Responses API): works "for hours, sometimes for more than
  a day"; given up to 24 hours per problem it scored 78.5% on open math research
  problems (vs 67.3% at max effort) and 76.5% on KernelGen 1P (vs 60.8%).
- Pricing, VERIFIED: $8/input, $0.40/cached input, $40/output per M tokens, unchanged
  from GPT-6.2 Astra. API id `gpt-6.3-astra`; audio/video understanding in ChatGPT,
  Codex, Responses API and Agents API.
- Terminal-Bench 4.1 table (VERIFIED, context only): 67.3% at $4.40/task.

### 1.2 VERIFIED-spec (OpenAI API model docs, not the announcement) and REPORTED

- Context spec, from `developers.openai.com/api/docs/models/gpt-6.3-astra` (OpenAI
  primary docs, retrieved via search this session — treat as VERIFIED-spec, weaker
  than the announcement): 1,050,000 context, 922,000 max input, 128,000 max output;
  inputs text/image/audio, output text.
- REPORTED (secondary summaries of the announcement chart; OpenAI self-reported,
  not independently measured): released 2026-12-11; LVBench 90.6% at ~$0.26/answer
  vs predecessor 89.5% at $5.11; persistent mode has no published price; requests
  over 272K input tokens bill at higher rates ($16/$60).
- **Not disclosed anywhere in the announcement: patch sizes, tokens/frame,
  tokens/second of audio, encoder parameters, or any internal architecture.** Every
  internals comparison below is therefore "ours vs Astra-unknown," and is labelled
  as a token-*budget* comparison (window, price), never as an architecture fact
  about Astra.

### 1.3 Our constraints, verified in repo

- Vision seam integrated: 512², patch 16 → 1024 tokens/image; encoder 1,989,376
  params at d=768 (`src/dormouse_train/model/vision_encoder.py:64-69`;
  `research/NATIVE-MULTIMODAL.md:150-164`). **Re-instantiated this session:
  1,989,376 exactly** (`tools/native_av_bench.py`).
- OCR learning gate **FAILED**: `runs/vision-smoke/results.json` — 2000 steps,
  batch 16, both arms exact_val 0.0 (one 0.0078 eval blip at step 1000), encoder
  grads > 0 (seam alive: grad abs-sum 1.66 arm B / 2.04 arm A), wall 1199.5 s / 1184.0 s.
  Load-bearing discrepancy: the design doc prescribes checkpoint-init from a text
  checkpoint (`NATIVE-MULTIMODAL.md:442-448`), but the as-run tool is a from-scratch
  small stack (`tools/vision_smoke.py:13-14` screening defaults; fresh init at
  `:160-161`; d_model=512, 58,086,576 params, encoder 1,923,840 at `:39-56`). The
  failure refutes *from-scratch at 2000 steps for ~50-char lines*; it does not test
  the checkpoint-init/curriculum variant. §8 inherits the untested variant.
- Context target 4M is a **scoped stream claim**, not exact attention:
  "KDA state carried across the whole stream, GQA layers attend a sliding window of
  8,192 tokens; exact attention beyond the trained 4,096 RoPE distances is
  unverified until a needle gate passes" (`NATIVE-MULTIMODAL.md:26-31,335-339`;
  `research/STACK.md:42-48`). KDA state 1,572,864 B ≈ 1.5 MiB constant (8 layers ×
  12 heads × 64×64 × 4 B, `NATIVE-MULTIMODAL.md:281-286`); GQA window 8192 KV =
  2048 B/token × 8192 = 16 MiB (`:313-322`).
- Compressed/sparse attention (CSA/MoBA-style over IVF) is **OFF / refuted at the
  current checkpoint**: GQA-sharpness gate fails 0/4 layers; ship state is
  window-only (`STACK.md:36`). `research/CONTEXT-CSA-HCA.md` is a design proposal,
  not shipped state. Re-enable gate: same protocol passes ≥3/4 layers on a new
  checkpoint.
- IVF episodic store: block-causal index in code (blocks of 256, per-block causal
  mask; `STACK.md:113` citing `keystore.py:35-38,729-743`); offline recall 1.000
  @3.79% scan at p=64 (256/256, read as ≥~0.99) and 0.910 @0.75% at p=16 on real KDA
  keys (`STACK.md:35`, `research/PYRAMID-IVF.md:3-7,50-60`). GPU wall UNKNOWN:
  NumPy p=64 1.518 s vs exact GEMM 0.240 s, 6.3× slower (`PYRAMID-IVF.md:65-70`).
  Needle recall@5 through IVF measured 0.859 @2.75% scan (0.902 @6.07%; gate
  ≥0.90 @≤5% — narrow fail, `research/INFINITE-CONTEXT.md` via
  `NEXT-MODEL-ARCH-v2.md:31`). Both numbers are load-bearing in §3/§5: IVF *index*
  recall on keys is proven offline; *moment localisation* quality is not.
- Ternary export ~2.17 bits/param is an **estimate** pending a P2 export audit
  (`STACK.md:72-73,103-105`): 199.6M-class ≈ 54.1 MB (`STACK.md:62-73`),
  197.5M multimodal shape ≈ 53.7 MB mixed-precision encoders
  (`NATIVE-MULTIMODAL.md:404-410`).
- Throughput anchor: median 25,344 tok/s on RTX 5070 Ti (journal median, steps
  >1000; `NATIVE-MULTIMODAL.md:350-353`, `research/LATENT-COMPRESS.md:140-142`).
  This is a text-training rate; multimodal prefill rate is unmeasured (§5 handles
  the transfer explicitly).
- Agent tool loop with real exit codes: fix3 checkpoint 3/3 resolved pass@1
  (csv/json/sort; `STACK.md:40`, `NEXT-MODEL-ARCH-v2.md:34`).

## 2. Audio tokenization (native)

### 2.1 Primary form (DECISION)

```
16 kHz mono ──STFT──> log-mel ──patch (time 10 × freq 16)──> 50 tok/s ──encoder──> stream
win 400 (25 ms)      80 bins       160 values/patch           1 marker + N positions
hop 160 (10 ms)      20–8000 Hz    grid/s: 10 time × 5 freq
n_fft 512            100 frames/s
```

- **50 tokens/second** (arithmetic: 100 mel frames/s ÷ 10-frame patches = 10 time
  steps/s × (80÷16 = 5) freq bands). Bench-verified arithmetic this session:
  1 min = 3,000 tokens; **1 h = 180,000 tokens**; 4M inline holds 22.2 h of speech.
- Encoder pass segment: **20 s = 1,000 patch positions** (200 time steps × 5 freq
  bands), deliberately near the vision encoder's 1024-token geometry so the shared
  mixer (§6) sees a familiar shape. One `<|audio|>` marker per clip (span length is
  fixed by the patch geometry, same single-open-marker rule as `<|image|>`,
  `NATIVE-MULTIMODAL.md:100-102`); the encoder windows internally at 20 s and the
  stream stays contiguous. Stream RoPE/KDA carries global order; the encoder adds
  only within-segment time (200) + freq-band (5) embeddings.
- Training window consequence: a 4096-token window holds 81.9 s of audio
  (arithmetic). Long audio at train time uses the existing cross-window KDA carry
  (`NATIVE-MULTIMODAL.md:365-373`); long-audio *questions* at inference use the
  retrieve-then-re-examine path of §3, not a 22 h inline span as the default.
- Front-end is hand-rolled `torch.stft` + a mel filterbank constant — **torchaudio,
  librosa, soundfile and scipy are all absent from `train/.venv`** (MEASURED this
  session, `find_spec`). P0 check named in §9: unit-test the filterbank against a
  known-frequency sine before any training data is encoded.
- Variant priced, not primary: patch time 5 → 100 tok/s (1 h = 360,000; segment
  time table 400×256). Doubles context cost for finer temporal resolution; adopt
  only if the §8 audio gate saturates at 50 tok/s (gate-named upgrade, DECISION).

### 2.2 Waveform patching: considered and rejected (DECISION)

Raw-waveform patches (e.g. 320 samples @16 kHz = 20 ms/patch → 50 patches/s) were
rejected for v1: (a) the encoder would have to learn a filterbank from scratch on
owned/synthetic data only — we have no natural-speech corpus to learn it from (§7);
(b) waveform patches are phase-sensitive with pitch periods of 53–200 samples at
16 kHz (F0 80–300 Hz), aliasing inside a 20 ms patch; (c) the mel front-end is a
zero-parameter, known-good inductive bias (log-frequency, phase-invariant) that
matches the patch-encoder template exactly. Revisit only if the mel smoke (§8)
passes its control arms but fails on real speech transfer (§9 falsifier).

## 3. Video tokenization

### 3.1 Primary form (DECISION): joint tubelets, Astra-shaped but ours

```
512x512 RGB frames ──sample @fps──> tubelet = 2 consecutive sampled frames
tubelet patch: 16x16 spatial x 2 frames x 3 ch = 1536 values -> 1 stream token
grid per tubelet: 32x32 = 1024 tokens  =>  512 effective tokens/frame
```

The patch vector contains both frames' pixels, so the input projection mixes time
before the stream ever sees it — joint encoding in the same sense as Astra's
VERIFIED description ("encode video frames together … fewer tokens than processing
each frame individually"), with our count disclosed instead of theirs. The encoder
pass is per-tubelet at the vision geometry (1024 positions, 32×32 spatial
row/col tables reused from the image encoder, §6); temporal order across tubelets
is carried by the causal stream. Caveat, stated plainly: at a 1 fps sampling rate a
tubelet spans 2 s of wall-clock, so within-tubelet motion is coarse (1 s frame
gap); fine motion only enters through the re-examine path (§3.3). Single-frame
tubelets (duplicated/zero second frame) were rejected: half the patch capacity
spent on a copy.

### 3.2 Token arithmetic and 4M fit (bench-printed this session)

| sampling | tok/s of video | 1 h tokens | % of 4M | inline max in 4M |
|---|---:|---:|---:|---:|
| 1 fps | 512 | 1,843,200 | 46.1% | 2.17 h |
| 0.25 fps | 128 | 460,800 | 11.5% | 8.68 h |

**1 h at 1 fps + its audio track: 1,843,200 + 180,000 = 2,023,200 tokens (50.6% of
4M) — fits inline with ~1.98M tokens spare for prompt, retrieved segments and
multi-clip sessions.** At 0.25 fps a 1 h clip costs 460,800 (11.5%); the saved
budget is the retrieve-first serving mode below. Temporal pooling across tubelets
(4-frame tubelets → 256 tok/frame effective) is a priced stretch variant, not the
primary: it halves 1 h cost to 921,600 but was not counted in §6 because the
in-projection doubles to 3072×256.

### 3.3 fps strategy: ingest low, index moments, re-examine high (DECISION)

1. **Default ingest at 1 fps** (512 tok/s). Above ~2.17 h of video, ingest at
   0.25 fps instead and rely on retrieval; the stream budget, not appetite, picks
   the rate.
2. **Moment index:** every sampled second contributes one IVF key — the mean-pooled
   tubelet-encoder output for that second (512 stream tokens → 1 key vector).
   Keys enter the existing block-causal IVF store (`STACK.md:35,113`); the index
   is the episodic store, so moments persist on disk across sessions (§5, axis 5).
3. **Re-examine (mirrors Astra's VERIFIED revisit, with our measured machinery):**
   a text query retrieves top moments (p=64 probes = the MEASURED 1.000 @3.79%
   scan operating point on keys); the selected **8 s segment is re-encoded at
   8 fps = 64 frames = 32 tubelets = 32,768 stream tokens (0.82% of 4M)** and
   appended immediately before the assistant marker (DECISION placement: closest
   to the answer position, countering KDA decay over early spans, §9). Short
   audio re-listens use the same segment path at native 50 tok/s.

Honesty bound on step 2/3: IVF recall 1.000 @3.79% was measured for *key
retrieval on real KDA keys offline*, not for video-moment localisation, and needle
recall@5 through the same index family measured 0.859 @2.75% scan against a
≥0.90 @≤5% gate (narrow fail, §1.3). Moment-R@5 on planted-needle video is a named
gate (§8/§5); until it passes, "retrieve" is a design, not a capability.

## 4. Marker allocation (DECISION)

Vocab stays exactly 65,536 rows (uint16 cap, `TOKENIZER-64K-DECISION.md:36-44`).
Existing 9 markers keep ids 65527–65535 **unchanged** (checkpoint compatibility;
table at `TOKENIZER-64K-DECISION.md:45-62`):

| id | token | status |
|---:|---|---|
| 65524 | `<\|video\|>` | new |
| 65525 | `<\|audio\|>` | new |
| 65526 | `<\|image\|>` | already decided (`NATIVE-MULTIMODAL.md:94-96`) |
| 65527–65535 | existing 9, incl. `<\|think\|>` 65534 / `<\|/think\|>` 65535 | unchanged |

BPE base shrinks 65,527 → **65,524 rows** to pay for audio+video. Cost, from the
MEASURED analog in `TOKENIZER-64K-DECISION.md:43-44`: a 9-row shrink changed
heldout token count by +9 on 2,795,932 tokens (+0.0003%); linear extrapolation for
3 rows ≈ +3 tokens per 2.8M (+0.0001%) — **ESTIMATE from a measured analog**, and
the binding final-mix fertility gate (≥10.0% fewer tokens than shipped 32k,
`TOKENIZER-64K-DECISION.md:193-203`) must be re-run on the retrain regardless.

Rejected alternative: dropping the think pair to free 2 rows. That breaks the
exactly-1-token structural-marker gate (`research/NEXT-MODEL-GATES.md` P6) and the
trained think format, to save ~2 tokens per 2.8M heldout — a bad trade (DECISION).
Factored-embed cost of the marker change: **0 params** (vocab row count unchanged;
`a[65536,128]` already counted in the 64k base, `TOKENIZER-64K-DECISION.md:144-148`).

## 5. Where we can be better, where Astra stays stronger

Each axis: claim + metric + gate that would prove it. Nothing here is claimed
proven today unless its status column says MEASURED.

| # | Axis | Claim (metric) | Gate that proves it | Status today |
|---|---|---|---|---|
| 1 | Inline stream length | 1 h AV @1fps fits one 4M stream: 2,023,200 tok (§3.2) vs Astra 1.05M window (VERIFIED-spec §1.2). Metric: tokens inline before retrieval is required (ours 2.17 h video; Astra window admits ≥1 h only via undisclosed compression) | §8 video smoke at 1 h scale + needle retrieval past 4096 RoPE (scoped claim §1.3) | Arithmetic MEASURED (bench); quality gate OPEN |
| 2 | Export bytes | ~54 MB file class (§1.3, ESTIMATE @2.17 b/p) vs API-only $8/$40 per M (VERIFIED pricing) | P2 export audit measures real bits/param (`STACK.md:72-73`) | ESTIMATE pending audit |
| 3 | Cost per hour-video analysis | Local prefill of 2,023,200 tok @ MEASURED 25,344 tok/s median = **≈80 GPU-s** (ESTIMATE: text-training median transferred; multimodal prefill unmeasured, encoder ≈+1.5% arithmetic per `NATIVE-MULTIMODAL.md:166-170`). Formula: cost = 80 s × ($/GPU-hour)/3600, all-in local, vs Astra LVBench ~$0.26/answer (REPORTED, per-answer with their compression+revisit — not whole-hour ingest) | Measured 1 h-video prefill wall on 5070 Ti (GPU bench SKIPPED this session, §0 header) | ESTIMATE; gate OPEN |
| 4 | OCR/patch fidelity | 16 px patches, 512 eff. tok/frame — we spend more tokens than Astra's undisclosed compressed frames and keep patch resolution (glyph ink spans ~2–4 patch tokens, `NATIVE-MULTIMODAL.md:255-266` MEASURED font metrics) | OCR smoke B ≥80% (§8) — currently **FAILED 0.0** | Claim BLOCKED behind failed gate; Astra is cheaper per frame by their VERIFIED "fewer tokens" description |
| 5 | Cross-session episodic memory | IVF store on disk, append-only, block-causal (`STACK.md:35,113`); moments/keys survive process restart. Astra persistent mode is within-request (hours, ≤24 h evals, VERIFIED) — a different axis, not a shared store | Cross-process round-trip: write in session A, retrieve in fresh process B @ p=64, recall@1 ≥0.99; plus moment-R@5 ≥0.90 @≤5% scan (§3.3 honesty bound) | Index recall offline MEASURED (1.000 @3.79%); cross-session + moment gates OPEN; GPU wall UNKNOWN (NumPy 6.3× slower than GEMM) |
| 6 | Verifiable tool loop | Local agent loop judged by real exit codes: fix3 3/3 pass@1 MEASURED (`STACK.md:40`). Not comparable to Terminal-Bench 67.3% (VERIFIED table) — different suite, no superiority claimed | Same-suite rerun after AV training shows no regression; exit-code judge unchanged | MEASURED today (text-only) |

**Where Astra remains stronger — no marketing:**

- **Absolute quality.** LVBench 90.6% REPORTED (self-reported chart). Ours: no
  video-QA measurement exists; the only multimodal learning result on disk is
  exact 0.0 at 2000 steps (§1.3). Axis 4 above is blocked, full stop.
- **Token efficiency on video.** Astra's joint encoding + revisit reached a
  REPORTED ~$0.26/answer, ~19.7× cheaper than its predecessor's $5.11. Our
  512 tok/frame is profligate by comparison until a temporal-pooling variant is
  measured; we do not know their tokens/frame and do not guess it.
- **Exact long-range attention.** Their 1.05M window (VERIFIED-spec) vs our exact
  8192 GQA window + KDA carry with sparse selection OFF/refuted at current
  checkpoint (`STACK.md:36`) and RoPE extrapolation past 4096 unverified.
- **Scale and training data.** Frontier pretrain vs a 200M-class model trained on
  owned/synthetic rendered data (§7: no natural audio or video on disk at all).
- **Serving maturity.** API speeds +25% and 3× usage increase, VERIFIED in the
  announcement; ours is a single-GPU research stack with an unmeasured IVF GPU wall.

## 6. Parameter delta on the 200M shape (MEASURED by instantiation, CPU)

Template reused from `VisionEncoder`: width 256, 2 mixer layers @ ff 1024, 4 heads,
RMSNorm, out-projection to d_model=768 (one mixer layer = 789,760 params MEASURED,
`NATIVE-MULTIMODAL.md:152-154`; re-verified via the full counts below).
Counts from `tools/native_av_bench.py` this session (`.venv/bin/python`, CPU):

| encoder | params | composition |
|---|---:|---|
| Vision (existing) | 1,989,376 | in-proj 196,608 + row/col 16,384 + mixer 1,579,520 + norm 256 + out 196,608 |
| Audio, separate mixer | **1,869,824** | in-proj (160×256) 40,960 + time 51,200 + freq 1,280 + mixer 1,579,520 + norm 256 + out 196,608 |
| Video, separate mixer | **2,185,984** | in-proj (1536×256) 393,216 + row/col 16,384 + mixer 1,579,520 + norm 256 + out 196,608 |

**DECISION (primary): one shared mixer for all three modalities** — modality
in-projections and position tables only are new; video reuses the image 32×32
row/col tables (identical grid); norm/out shared. Delta = audio 93,440
(40,960+51,200+1,280) + video in-proj 393,216 = **+486,656**. Separate mixers
(+1,869,824 +2,185,984 = +4,055,808) are the priced ablation arm, run only if the
§8 smokes show shared-mixer interference (DECISION).

| base | + shared (primary) | + separate (ablation) |
|---|---:|---:|
| NATIVE §6 base 197,534,972 (vocab64k 195,545,596 + vision 1,989,376; `NATIVE-MULTIMODAL.md:390-396`) | **198,021,628 ✓ <200M** (headroom 1,978,372) | 201,590,780 ✗ over |
| STACK §2a base 199,611,792 (incl. tape/keystore/routers, JEPA removed; `STACK.md:62-66`) | 200,098,448 (0.05% over nominal — "200M-class" only) | 203,667,600 ✗ |

DECISION: AV v1 counts against the NATIVE encoder-only base, per the existing rule
"multimodal v1 ships encoder-only; mechanisms join after the vision gate passes,
one at a time" (`NATIVE-MULTIMODAL.md:401-402`). If tape (1,772,544) is also in,
the 200M nominal is exceeded by the shared delta alone on the STACK base — reopen
the sum then (tape is the named defer candidate), do not silently absorb it.
Export delta of the shared encoders at 2.17 b/p (ESTIMATE): 486,656 × 2.17/8 ≈
+0.13 MB ternary vs +0.97 MB if kept bf16-dense — measure the ternary delta first,
then pick (inherited rule, `NATIVE-MULTIMODAL.md:404-410`).

## 7. Training data (owned/synthetic only)

Measured availability this session:

- **No natural audio or video on disk:** `find` to depth 3 (excl. `.venv`) found
  zero `.wav`/`.mp3`/`.mp4`. Owned images: 38 files (MEASURED prior,
  `NATIVE-MULTIMODAL.md:558`); owned natural-image diversity is not a pretrain
  supply there either. **DECISION: v1 AV training is synthetic-domain only** —
  rendered shapes/text/charts for video, synthetic tones (tier 0) then TTS speech
  (tier 1) for audio. Claim scope is mechanism, not natural-world capability (§9).
- **TTS does not exist on this system** (MEASURED): no `espeak`/`espeak-ng`/
  `festival`/`flite`/`piper`/`pico2wave` binary, no `pyttsx3` in system python.
  `ffmpeg` is present (`/usr/bin/ffmpeg`) with `sine`/`aevalsrc` filters — tones
  are available today; spoken words are not.
- **Tone generation rate (MEASURED, bench):** numpy DTMF-style 0.5 s utterances at
  12,637–18,868 utt/s single-proc across two runs (shared CPU; conservative figure
  1.26×10⁴/s used below). Raw tone math is never the bottleneck; mel extraction
  rate is UNMEASURED (hand-rolled front-end, §2.1 P0 check) and must be timed at
  build.
- **Frame rendering (MEASURED, bench):** PIL 512² moving-shape frames at
  5,766 frames/s conservative run (1,000 frames, `tobytes()`, no file write) to
  24,956/s first run (200 frames) — report the conservative end under shared load.
  Text-heavy frames are far slower: OCR corpus gen measured 39.6 img/s with PNG
  save (`NATIVE-MULTIMODAL.md:430-431,561`) and ≈82 img/s inferred from
  `data-ocr-smoke/` timestamps this session (meta 03:05:58 → 6,000-image train
  array 03:07:10; ESTIMATE-from-timestamps, `.npy` no PNG). Shape-animation supply
  (21k frames for §8) is seconds of render at the conservative rate; storage (`.npy`
  write) dominates and is measured at build.
- **Tier-1 speech supply (ESTIMATE, tool absent):** installing `espeak-ng`
  (system package — approval-gated per repo rules, not done here) unblocks spoken
  digits. Budget formula only: §8 needs 20k utterances ≈ 14k s of audio; at install,
  measure utt/s — if <5 utt/s the render exceeds 67 min wall (overnight acceptable).
  No rate is claimed until measured.
- Screen/terminal captures as video source: owned TUI `screen.txt` captures exist
  as text source only (`NATIVE-MULTIMODAL.md:559`); rendering them via PIL is just
  the OCR-shaped path above (39.6–82 img/s), e.g. scrolling-terminal animations for
  a later video arm. Not in the §8 gate.

## 8. Smoke gates (pre-registered, decisive, cheap)

What differs from the failed OCR smoke — each item addresses a named weakness of
the as-run (§1.3): **(a)** checkpoint-init from a text checkpoint, as the design
doc prescribed but the as-run omitted (P0 shape/vocab compatibility check first;
if the checkpoint shape does not match the smoke stack, the arm is labelled
from-scratch and interpreted per `NATIVE-MULTIMODAL.md:466-468` — its failure
would not refute the mechanism); **(b)** short targets (3 digits; a 2-field label)
instead of ~50-char exact lines; **(c)** length curriculum (digits 1→2→3; frames
2→4→6); **(d)** budget with the inherited abort rule — measure tok/s at step 50,
abort and re-plan if >3 h/arm (`NATIVE-MULTIMODAL.md:452-455`); **(e)** counters:
modality tokens counted and encoder grad-norm > 0 probed every eval (the
MissingReport discipline; a silent dead encoder is the known failure mode).
Common controls: blank-modality arm ≤2% exact, shuffled-modality arm ≤5% exact.
Wall estimates below scale the MEASURED vision-smoke wall (1199.5 s for
2000 steps × 16 × 1152 padded tokens = 36.9M tokens → ~30.8k tok/s implied on the
small GPU stack; arithmetic from `runs/vision-smoke/results.json`).

### 8.1 Audio tier-0 (available now): DTMF digit triples → exact text

- Data: two-tone (DTMF-style row+column freq pair) digits, triples at full
  curriculum; 12,000 train / 1,000 val, split by sequence-seed hash. Jitter arms
  (diagnostic, not gated): pitch ±3%, gain, added noise.
- Tokens/example: 3 × 0.5 s = 1.5 s → 75 audio tokens + 1 marker + ~6 prompt +
  3 answer + 1 end ≈ 86 → padded 128. Batch 32.
- Budget: 1,500 steps (curriculum thirds), 32 × 128 × 1500 = 6.1M padded tokens
  → **≈200 s/arm ESTIMATE** from the scaled wall above.
- Gates: **B ≥80% exact triple** on val 1,000 (greedy, answer span only);
  blank (silence) ≤2%; shuffled ≤5%. Per-digit-position accuracy reported
  (KDA-decay diagnostic, §9).
- Tier-1 (spoken digits): identical gates/sizes, starts only after a TTS install
  is approved and its rate measured (§7). No tier-1 number is claimed today.

### 8.2 Video: bouncing-shape direction+count → exact label

- Data: PIL shapes (square/circle) bouncing in a 512² field; answer is the exact
  text label `<direction> <count>`, e.g. `left 2` (direction 4-way × count 1–3).
  Clips: 6 frames (3 tubelets) primary; 3,000 train / 500 val, split by
  shape-parameter seed. Render supply: 3,500 × 6 = 21,000 frames ≈ 4 s at the
  conservative MEASURED 5,766 frames/s (ESTIMATE; `.npy` write timed at build).
- Tokens/example: 3 tubelets × 1024 = 3,072 + marker + ~8 prompt + ~3 answer +
  end ≈ 3,085 → padded 3,136 (64-grid; deliberately under the 4096 trained RoPE
  range, §1.3). Batch 8.
- Budget: 1,200 steps (frames curriculum 2→4→6 in thirds), 8 × 3136 × 1200 =
  30.1M padded tokens → **≈980 s/arm ESTIMATE** (encoder adds ~1.5% arithmetic,
  `NATIVE-MULTIMODAL.md:166-170`). Position-quartile diagnostic reported.
- Gates: **B ≥80% exact combined label** on val 500; blank-frame ≤2%;
  **reversed-tubelet-order ≤5% combined exact** (reversal flips direction, so a
  combined-label pass under reversal would prove leakage; count-only accuracy is
  reported as diagnostic, not gated, since reversal preserves count).
- Stretch (post-gate only): 8-frame clips and the §3.3 re-examine path
  (retrieve-then-8 fps segment) as a moment-retrieval test with planted needles —
  this is also the moment-R@5 gate of §5 axis 5.

## 9. Risks and falsifiers

- **KDA decay over long modality spans** (½-life ~38 tokens at init,
  `NATIVE-MULTIMODAL.md:463-464` via `STACK.md:37`): a 3,072-token video span's
  earliest tubelets are the most attenuated. Mitigations already in design: mixer
  (bidirectional within span), GQA window reaching back 8192, re-examine spans
  placed adjacent to the answer (§3.3). Falsifier inside §8: accuracy collapsing
  by answer-position quartile (first digit / first tubelets at chance while last
  are learned) → reopen span-internal position handling before scaling up.
- **Shared-mixer interference** across image/audio/video: priced ablation
  (separate mixers, §6) runs only on a §8 diagnostic showing it; not pre-emptively.
- **Ternary sensitivity of first layers** is unmeasured for the vision encoder
  (`NATIVE-MULTIMODAL.md:602-605`); AV encoders inherit the same caution — mixed
  precision until the delta is measured (§6 export arithmetic).
- **Hand-rolled mel front-end** (`torch.stft`, no torchaudio in venv): P0 gate =
  unit test recovering known sine frequencies within one mel bin, plus a timed
  extraction rate (replaces the §7 UNMEASURED label before any corpus build).
- **Synthetic-to-natural transfer**: passing tier-0 tones / rendered shapes proves
  the encoder+stream mechanism only. Falsifier for the whole geometry: tier-1
  spoken digits (or natural-video QA later) at chance while tier-0 passes →
  mel patch (10×16 @50 tok/s) or tubelet (2-frame) geometry is insufficient;
  adopt the priced variants (§2.1 patch-time-5, §3.2 4-frame tubelet) and re-gate.
- **Restated scope**: axes 1–3 (§5) are efficiency/context claims with named
  gates; none asserts quality parity with Astra. The honest one-line summary is
  the §1.3 scoped stream claim, extended: "4M-token stream, KDA carry + 8192 GQA
  window; 1 h of video fits inline at 1 fps on tokens-vs-window arithmetic;
  exactness past 4096 and all AV quality rest on the §8 gates."

## Appendix: measurement log (this session, reproducible)

- Astra announcement fetched in full (`openai.com/index/introducing-gpt-6-3-astra`);
  context-spec numbers via OpenAI API model docs search result (§1.2 labels).
- `tools/native_av_bench.py`: `.venv/bin/python` → vision 1,989,376; audio separate
  1,869,824 (shared delta 93,440); video separate 2,185,984 (in-proj-only 393,216);
  token arithmetic (50 tok/s → 180,000/h; 512 tok/frame → 1,843,200/h @1fps,
  460,800/h @0.25fps; AV hour 2,023,200; re-examine 32,768). `python3` (system) →
  tone gen 12,637 utt/s (second run; 18,868 first), PIL frames 5,766/s conservative
  (24,956 first run). CPU only; no GPU touched.
- Env checks: `which espeak*/festival/flite/piper` — none; `ffmpeg` present with
  `sine`/`aevalsrc`; system PIL 12.3.0; venv `find_spec` — numpy+torch only (no
  torchaudio/librosa/soundfile/scipy); `find` depth 3 — zero wav/mp3/mp4.
- `runs/vision-smoke/results.json` read directly: arms B/A exact_val 0.0, shuffled
  0.0, walls 1199.5/1184.0 s, encoder grads >0. `data-ocr-smoke/` timestamps used
  for the ≈82 img/s ESTIMATE (§7).
- Not measured here (all gated above): multimodal prefill tok/s, mel extraction
  rate, moment-R@5, cross-process IVF recall, ternary encoder delta, needle past
  4096, any AV learning curve.
