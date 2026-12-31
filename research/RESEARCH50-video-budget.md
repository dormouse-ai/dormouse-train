# RESEARCH50 — video token economics: settling 64 vs 512 tokens/frame

Date: 2026-12-13. Answers `TODO-IDEAL-350.md:353` (Q05). Inputs: `NATIVE-AV.md` §3/§8
(512 effective tok/frame, 1 fps) and `ARCH-BEST.md` §3.4–3.5 (64 tok/frame, 2 fps),
neither of which cites the other. Scope: token *budget* and geometry sufficiency for
long-video QA into the 4M stream. Encoder quality beyond the named smokes is not claimed.

Labels: **VERIFIED** = primary source read this session. **MEASURED** = command run this
session or repo measurement at file:line. **ESTIMATE** = arithmetic from named inputs,
computed this session. **DECISION** = judgment where evidence is absent.

## 0. Verdict

**DECISION: base ingest at 64 tok/sampled frame (patch 32, tubelet 4) @ 1 fps, plus a
mandatory patch-16 high-fps revisit for retrieved segments. Neither pure option stands:**
512 tok/frame as the *base* rate is rejected (it fits 4M arithmetically but spends
46–51% of the stream on coarse tasks the field solves at 16–144 tok/frame, §2–§4);
64 tok/frame *alone* is rejected for Key Information Retrieval (visual text/numbers),
because a 32 px patch at 512² destroys glyphs and the patch-16 OCR gate already failed
once (`NATIVE-AV.md:77-85`). The hybrid is not a compromise invented here — both docs
already contain a revisit policy at patch 16 (`NATIVE-AV.md:208-214`;
`ARCH-BEST.md:196-199`); this doc only assigns each rate to the task tier that needs it
and makes the 6-frame smoke (§6) the decisive test for the base geometry.

## 1. Anatomy of the discrepancy (ESTIMATE decomposition, both DECISIONs)

| | `NATIVE-AV.md` §3.1 | `ARCH-BEST.md` §3.4 |
|---|---|---|
| Spatial patch | 16×16 on 512² → 32×32 = 1024 grid | 32×32 on 512² → 16×16 = 256 grid |
| Tubelet depth | 2 frames → **512 tok/frame** | 4 frames → **64 tok/frame** |
| Base fps | 1 | 2 |
| Video tok/s | 512 | 128 |
| Audio partner rate | 50 tok/s (`NATIVE-AV.md:129-131`) | 12.5 tok/s (`ARCH-BEST.md:178-179`) |
| 1 h A+V | 2,023,200 (50.6% of 4M) | 505,800 (12.6% of 4M) |

The 8× per-frame gap is exactly 4× spatial (patch 16→32 quarters the grid) × 2× temporal
(tubelet 2→4). Provenance explains it: `ARCH-BEST.md:176` states "no NATIVE-AV doc
exists; designed here" — the two were written the same day (2026-12-12) under different
premises (NATIVE-AV reuses the tested patch-16 vision geometry and the <200M shared-mixer
budget, `NATIVE-AV.md:73-76,292-297`; ARCH-BEST assumes sufficient scale and designs
freely). Neither number is MEASURED; both are DECISION. Hidden cost in the 64 option:
its tubelet input vector is 4×32×32×3 = 12,288 values (`ARCH-BEST.md:194`), so the
in-projection at width 256 is 3,145,728 params vs 393,216 for NATIVE-AV's 1536-value
tubelet (ESTIMATE arithmetic) — ARCH-BEST never prices this.

Coincidence worth recording: 512 tok/frame @ 0.25 fps + 12.5 tok/s audio =
505,800 tok/h, identical to ARCH-BEST's AV hour. The docs disagree on *where* the budget
sits (spatial detail vs temporal density), not on whether 1 h fits — both fit easily.
The binding constraints are elsewhere (§4).

## 2. What the field actually spends per frame (VERIFIED primaries)

Tokens per sampled frame across video LMs, from the LongVA comparison table
(arXiv:2406.16852 Table 1, VERIFIED this session): LLaMA-VID 2, TimeChat 4, MovieChat 32,
Video-LLaVA 49, LLaVA-NeXT-Video 144 (12×12 pooled), ST-LLM/Video-ChatGPT 256, LongVA 144.
Tubelet classification models sit in the same band: ViViT/VideoMAE use 2×16×16 tubelets
@224² = 196 tok/tubelet = 98 tok/frame (arXiv:2103.15691; arXiv:2203.12602, VERIFIED).
Token-efficient long-video models go lower at the stream: SlowFast-LLaVA-1.5 feeds 128
frames in ~9K tokens ≈ 70 tok/frame average (fast pathway 4×4 = 16 tok/frame, slow
pathway 2×2-pooled at low rate; arXiv:2503.18943 Table 2 + §3, VERIFIED) and scores
LVBench 45.3 @7B; Apollo runs 2 fps within ~3K tokens total (VERIFIED, same table).
Video-XL (arXiv:2409.14485, VERIFIED) takes 144 tok/frame raw and then compresses KVs
up to 16× with "minimal compression loss" — i.e. the *retained* rate can be ~9 tok/frame.

Reading: production video QA operates at **16–256 tok/frame, centred on 64–144**.
512 tok/frame is above the entire observed range; 64 is inside it. No primary supports
512 as a *base* rate for QA (its only defence would be text fidelity, §5).

## 3. fps × tokens: density helps, selection helps more (VERIFIED)

- **LVBench (arXiv:2406.08035v3, VERIFIED this session):** 103 videos, 117 h, 1,549 QA,
  avg 4,101 s/video; six skills — Temporal Grounding, Summarization, Reasoning, Entity
  Recognition, Event Understanding, Key Information Retrieval. Frame-count ablation
  (0/1/4/8/50 frames vs dense 1 fps, on Seed1.5-VL/Gemini-2.5-Pro/Qwen2.5-VL-72B):
  1→8 frames gains modestly ("grasp general context… may fail transient cues"); the
  largest leap is **50 frames → 1 fps**; 0-frame is near random. Sparse-uniform is the
  failure mode LVBench punishes; dense matters.
- **Sampling-dilemma study (arXiv:2503.12496, ICCV 2025, VERIFIED):** on an *oracle*
  3-min segment, Qwen2.5-VL rises monotonically 49.6 (@0.1 fps) → 56.4 (@1 fps) with
  diminishing steps; on *full* 45-min video, uniform density gains diminish and sometimes
  **reverse** (LongVILA 64→256 frames: 58.3→51.9 oracle-setting aside, full-video flat/
  down); Gemini-2.0-Flash at true 1 fps full-video (56.2) still trails its oracle segment
  by 8.6 pp. Uniform density is an inefficient way to buy accuracy.
- **Adaptive sampling (AKS, arXiv:2502.21271, VERIFIED):** candidate fps 1 → 0.1 with
  keyframe selection is within ~±1–2 pp on LongVideoBench/VideoMME (e.g. 64 frames:
  62.7 @1 fps vs 61.8 @0.25 fps candidate rate). Selection substitutes for density.

Synthesis (DECISION): LVBench-class QA needs (a) *coverage* — no long unsampled gaps,
which kills fixed-32/64-frame policies, and (b) *density on demand* — transient cues and
text live in short segments. That is exactly ingest-low + revisit-high, provided moment
retrieval works (still UNMEASURED: `NATIVE-AV.md:216-220`). Until retrieval passes its
gate, base fps must not drop to 0.25: the LVBench ablation is the evidence for paying
1 fps at the cheap 64 tok/frame rate instead.

## 4. Budget math (ESTIMATE, computed this session; 4M stream)

| Base geometry | @1 fps/h | @0.25 fps/h | +audio 50/s @1 fps | Avg LVBench video (4,101 s) @1 fps |
|---|---:|---:|---:|---:|
| 512/f patch16 T2 (NATIVE-AV) | 1,843,200 (46.1%) | 460,800 (11.5%) | 2,023,200 (50.6%) | 2,099,712 |
| 256/f patch16 T4 | 921,600 (23.0%) | 230,400 (5.8%) | 1,101,600 (27.5%) | 1,049,856 |
| 128/f patch32 T2 | 460,800 (11.5%) | 115,200 (2.9%) | 640,800 (16.0%) | 524,928 |
| **64/f patch32 T4 (adopted base)** | **230,400 (5.8%)** | 57,600 (1.4%) | **410,400 (10.3%)** | **262,464** |

Three constraints bind before 4M fit does:

1. **Exact-attention window seconds.** The 8,192-token GQA window (`NATIVE-AV.md:86-92`)
   spans 16 s of video at 512/f@1fps, 64 s at 64/f@2fps, 128 s at 64/f@1fps; the 4,096
   training window spans 8 s / 32 s / 64 s respectively (ESTIMATE). Everything beyond is
   KDA carry + retrieval — cheaper geometry buys 4–8× more exact-attention time.
2. **Prefill wall.** At the MEASURED median 25,344 tok/s (`NATIVE-AV.md:111-112`,
   transferred to prefill as ESTIMATE there): 2,023,200 tok ≈ 80 GPU-s/h vs adopted
   410,400 ≈ 16 GPU-s/h.
3. **Revisit headroom.** 30 s @8 fps costs 122,880 @512/f (T2), 61,440 @256/f (T4,
   ARCH-BEST's policy), 15,360 @64/f. At the 512 base, one revisit is 3% of the stream;
   at the adopted base + T4 revisit, 26 revisits fit in the 1,612,800 tokens freed
   per hour vs the 512 base (ESTIMATE).

Task mapping (DECISION from §3 taxonomy): Temporal Grounding / Event Understanding /
Entity Recognition / Summarization / Reasoning are coarse-spatial, coverage-bound tasks
→ 64/f base. Key Information Retrieval is fine-spatial (visual text, numbers) → only the
patch-16 revisit can serve it, and only if the checkpoint-init OCR variant passes
(`NATIVE-AV.md:80-85` — the as-run from-scratch failure does not test it).

## 5. Adopted spec sheet (DECISION)

| Knob | Value | Source |
|---|---|---|
| Base geometry | patch 32×32 @512², tubelet 4, **64 tok/frame** | `ARCH-BEST.md:191-194` |
| Base fps | **1 fps** (64 tok/s); 2 fps only if moment-R@5 fails | §3, §4 above |
| Base hour cost | 230,400 video + 180,000 audio(50/s) = **410,400 (10.3% of 4M)** | ESTIMATE §4 |
| Revisit | patch 16, tubelet 4, 8 fps, ≤30 s → 61,440 tok (1.5%) | `ARCH-BEST.md:196-198` |
| Marker | `<\|video\|>` 65524, span = 256 positions/tubelet | both docs agree |
| In-projection params | 12,288×256 = 3,145,728 (must enter §6-style count) | ESTIMATE §1 |

Fallbacks, pre-registered: if the §6 smoke shows 64/f cannot learn coarse motion but
512/f can, base moves to 128/f (patch32 T2, 460,800/h @1fps) — not straight to 512.
If moment-R@5 ≥0.90 @≤5% scan passes (`NATIVE-AV.md:219-220` gate), base fps may drop
to 0.25 (57,600/h) and the savings fund more revisits. If the patch-16 OCR
checkpoint-init smoke fails again, KIR is struck from claims; the base rate is unaffected.

## 6. Decisive 6-frame smoke (spec; extends `NATIVE-AV.md` §8.2, iso-task 3-arm)

Task unchanged from `NATIVE-AV.md:386-400`: PIL square/circle shapes bouncing in 512²,
target exact label `<direction> <count>` (4-way × 1–3). All arms see **identical rendered
clips** (6 frames); only tokenization differs. The 64/f arm pads tubelet 2 with repeated
frame 6 (declared confound: direction remains readable from tubelet 1, frames 1–4).

| Arm | Geometry | Stream tok/clip | Padded len |
|---|---|---:|---:|
| A (NATIVE-AV primary) | patch16, T2 → 512/f | 3 × 1024 = 3,072 | 3,136 |
| B (spatial control) | patch32, T2 → 128/f | 3 × 256 = 768 | 832 |
| C (ARCH-BEST base) | patch32, T4+pad → 64/f | 2 × 256 = 512 | 576 |

Protocol (inherited, `NATIVE-AV.md:354-363,391-400`): checkpoint-init arm labelled as
such (from-scratch labelled from-scratch); curriculum 2→4→6 frames in thirds; 1,200 steps
iso-steps per arm (arm C is ~5× fewer padded tokens — iso-step is the conservative
choice, wall reported); 3,000 train / 500 val split by shape-seed; counters: modality
tokens counted, encoder grad-norm > 0 probed every eval; abort/re-plan if >3 h/arm at
step-50 tok/s. Gates per arm: **exact combined ≥80%** on val 500 (greedy, answer span
only); blank-frame arm ≤2%; reversed-tubelet-order ≤5% combined exact (count-only and
direction-only accuracy reported as diagnostics — reversal preserves count, flips
direction); position-quartile diagnostic reported (KDA-decay falsifier).

Decision rule: cheapest arm passing all gates = base geometry. A-only pass → 64/f base
rejected, adopt 128/f and retest B at longer budget before conceding 512. C pass → base
settled at 64/f; B/A arms then only price the revisit geometry. Wall ESTIMATE from the
scaled vision-smoke rate (`NATIVE-AV.md:365-367`): ~980 s (A), ~300 s (B), ~220 s (C).

Scope honesty: this smoke decides tok/frame sufficiency for coarse motion+count in
6-frame clips only. It does **not** decide 1 h KDA decay, moment retrieval, KIR/text,
or natural-video transfer — those keep their own named gates (§5 fallbacks). A pass at
64/f must never be quoted as "video works at 64 tok/frame" without the tier attached.

## 7. Risks

- **Retrieval is the load-bearing unmeasured piece.** The whole low-base design leans on
  moment-R@5 (IVF recall on keys is MEASURED; moment localisation is not,
  `NATIVE-AV.md:216-220`). If it fails, fps fallback in §5 applies and 1 h AV rises to
  640,800 tok — still 16% of 4M, so the design degrades gracefully rather than breaking.
- **Patch-32 base may lose entity identity** for small objects (ER skill) in a way the
  bouncing-shape smoke (large shapes) cannot detect. Falsifier: a small-object variant
  of the §6 task at arm C vs arm A; add only if C passes §6 (cheap, same harness).
- **In-projection width.** The 12,288-value tubelet vector (3.15M params) is 8× the
  NATIVE-AV video in-projection; on the <200M shared-mixer budget (`NATIVE-AV.md:301`)
  it must be re-counted before adoption, and may force the 256-width mixer down or the
  temporal patching to factorise (per-frame proj then pool). Unpriced today.
