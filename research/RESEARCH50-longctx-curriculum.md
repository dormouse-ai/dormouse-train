# RESEARCH50 — Long-context curriculum 4k→4M: earn 256k retrieval, then stream honestly

2026-12-13. Spec sheet only; no code, training, or git changes. Sources:
`NATIVE-MULTIMODAL.md` §4-5 (context accounting), `GQA-SHARP.md` (real-GQA
sharpness/sparse gate), `NUMBERS.md` §3 + breakthrough gate (needle bar),
`NIAH-FIX-RESULTS.md` (corrected harness), `CONTEXT-CSA-HCA.md` §0-2 (trained
compression), `NEXT-MODEL-ARCH-v3.md` §5 (builder debt). Tags: MEASURED
(repo anchor), DECISION, arithmetic (labelled, inputs cited).

## 0. Verdict

**DECISION primary: curriculum of 2× doublings in three distance units, never
a >2× jump in any unit, with the exact-attention window capped at 8,192 and
all span beyond it earned by trained compression (HCA dense latents on the
diffuse layers, CSA top-k on the sharp layer) plus KDA gist carry. Headline
gate unchanged from NUMBERS: ≥18/20 @256k AND ≥16/20 @1M on the corrected
harness, ≤2 GB resident state+window+latents.**

| claim | status today |
|---|---|
| Exact retrieval in trained 4,096 window | DESIGN; local control 19/40 @2k in a 1,024 window (`NIAH-FIX-RESULTS.md:30,47-50`) |
| KDA state carries a needle across one seam | MEASURED FAIL: 0/40 cross-seam, 0/40 @32k, 0/20 @256k (`NIAH-FIX-RESULTS.md:31-36`) |
| Sparse block selection = exact retrieval at ≤10% scan | MEASURED FAIL: 0/4 GQA layers, oracle also fails 3/4 (`GQA-SHARP.md:12-18,170-179`) |
| Plug-in mean-pool compression on a dense ckpt | MEASURED FAIL: relerr 0.69-0.92 vs gate ≤0.05 (`CONTEXT-CSA-HCA.md:11-16`) |
| 4M stream processing (KDA carry + 8,192 ring) | COSTED, fits; quality past 4,096 RoPE unverified (`NATIVE-MULTIMODAL.md:26-31,335-339`) |

Three consequences drive the whole schedule:

1. **KDA is demoted.** Detached cross-window carry is trained as gist only;
   no stage gate may pass on a KDA-carried needle (measured 0/40 across a
   single 1,024 seam after 3,000 steps). Exact needles outside the window
   must arrive via HCA/CSA, or the stage fails.
2. **No RoPE extrapolation past 2×.** Plain GQA exact windows stop at 32k in
   the fallback track (§7); the primary never extrapolates exact RoPE past
   the gated 8,192. Layers 2/5/8 are diffuse over 131k (top-64 mass
   0.46-0.62, GQA-SHARP §2), so a bigger exact window dilutes instead of
   retrieves; layer 11 is sharp (participation ~1.6) but mean/IVF selectors
   miss its spikes (0.270/0.275 mass @m=8 vs oracle 0.997) — a KL-trained
   indexer is the named fix, trained from scratch only.
3. **Compression in the loop from step 0.** CSA/HCA builder kinds do not
   exist today (`NEXT-MODEL-ARCH-v3.md:251-278` file list). Converting a
   dense-trained checkpoint later is the measured-fail plug-in path. The
   curriculum therefore starts at S0 pretrain, not from any current ckpt.

## 1. Accounting anchors (MEASURED, `NATIVE-MULTIMODAL.md` §5)

Shape: 12 layers, 8 KDA + 4 GQA-equivalent, d768, 2 KV heads, head_dim 64.

| quantity | value | source |
|---|---|---|
| KDA state, all layers | 1.5 MiB fp32, independent of T (+49,152 B conv) | §5.1 |
| GQA KV/token, 4 layers bf16 | 2,048 B/token | §5.1 |
| Full KV @4M | 8.192 GB (8.0 GiB @4,194,304); batch≥2 does not fit 16 GB | §5.1, §5.3 |
| Ring window 8,192 | 16 MiB; decode read 16.8 MB/token vs 8.19 GB full (488×) | §5.3 |
| Window 65,536 | 128 MiB but attn +403M MAC/tok ≈200% of all linear — rejected on compute | §5.3 |
| RoPE table @4M if materialised | 1.024 GB fp32/layer, 4.10 GB ×4 — never build; per-chunk relative angles | §5.2 |
| Trained RoPE range | distances 0..4095 at seq4096; 8,192 window = 2× extrapolation, needle-gated, fallback 4096 | §5.2-5.3 |
| Prefill @4M, primary | linear in T; at quoted 24-45k tok/s ≈89-167 s + ~25% window term | §5.4 |
| KDA decay @init | α≈0.982/token, half-life ~38 tokens; trained horizon unknown | §4.1 |

Per-token costs (arithmetic, this session): exact-attention MAC/token over
4 layers = 6144·W → W4096: 25M (~13% of ~200M MAC/tok linear), W8192: 50M
(~25%), W16384: 101M (~50%), W32768: 201M (~100%), W65536: 402M (~200%).
HCA dense-over-latents (c=512, 3 layers, DECISION dims per
`CONTEXT-CSA-HCA.md` §2-3): MAC/tok = 6·(T/128)·512 → @256k 6.3M (negligible),
@1M 25M, @4M 101M (~50% of linear). CSA top-k=512 ENTRIES is span-invariant.
Per-token cost is therefore ~constant until the 1M stage, then HCA grows —
measure tok/s at step 50, abort/re-plan if extrapolation exceeds budget
(the §7 abort rule of NATIVE-MULTIMODAL).

## 2. RoPE scaling: what each stage actually changes

Current mechanism (MEASURED): `ROPE_BASE=10_000`, head_dim 64,
freq_i = 10000^(−2i/64), i=0..31 (`model/gqa.py:44,116`), table sized
`max_seq=seq_len`, `seq>max_seq` refused (`gqa.py:146-151`).

Wavelengths λ_i=2π/freq_i (arithmetic): i=0 → 6 tok; i=8 → 63; i=15 → 471;
i=16 → 628; i=23 → 4,712; i=31 → 47,117 tok. Only ~8 of 32 pairs have
λ>4096 (i≥23): those are the dimensions an 8k window actually extrapolates.

**DECISION (primary, one extension only):** YaRN-style NTK-by-parts ramp
from L0=4096 to W=8192 at S1, then frozen forever:

- λ_i ≤ L0/32 (=128 tok): untouched (h=1, original freq).
- λ_i ≥ L0: full interpolation, freq_i / s with s=W/L0=2 (h=0).
- Between: h linear in log λ_i.
- Attention temperature: DECISION — pin the canonical YaRN temperature
  at P0 against a reference impl and record it in the stage journal. This
  spec fixes only the ramp rule above and the s=2 factor; the temperature
  constant is P0 work, not invented here.

NTK-aware base scaling (b′ = b·s^(d/(d−2)), d=64) and pure PI are controls
at S1-S2 only (arithmetic: s=2 → b′=20,452; s=4 → 41,829; s=8 → 85,550).
They are not carried past 16k: compressing every pair by s destroys the
high-frequency local discrimination the 4k window was trained on, and no
stage past S2 needs s>2 in exact space at all (primary, §3).

Compressed cores: latent/entry positions are counted in compressed units
(HCA latent index, CSA entry index), partial RoPE per `CONTEXT-CSA-HCA.md`
§1 (V4-claimed: last 64 dims, inverse rotation on output) — DECISION to pin
at P0 whether the adaptation keeps partial or full RoPE; either way the
curriculum doubles the *count* of trained latent distances per stage
(32→64→…→32,768 latent steps at 4M), so latent-space distance is trained,
never extrapolated >2×. Exact-space angles are always computed from
window-relative positions per chunk (§5.2 of NATIVE-MULTIMODAL); a 4M table
is a launch-blocking defect (4.10 GB measured-shape arithmetic).

## 3. Stage table (DECISION; gates are pass/fail per stage, no averaging)

Common to all stages: train chunk = 4,096-token micro-window, KDA chunk 64
tiles it; KDA state_out→state0 detached across micro-windows within a
document (values cross, gradients do not — `NATIVE-MULTIMODAL.md` §5.5),
reset per document; exact window = last 8,192 ring (from S1), KV entries
across a micro-window boundary detached like KDA state (training-time ring
carry is P0 code, §6 — today GQA sees only its own window, §5.5 ibid.);
counters `csa_indexer_selects`, `hca_latents_written`, `swa_window_tokens`,
`kda_carry_windows` armed from step 0 (MissingReport discipline — a zero
counter voids the stage). Gate protocol §4 applies at every stage.

| stage | span T | exact W | RoPE | HCA latents (T/128) | CSA entries (T/4) | 4k-windows carried | gate (headline) |
|---|---:|---:|---|---:|---:|---:|---|
| S0 foundation | 4,096 | 4,096 | base 10k, s=1 | 32 | 1,024 | 0 (in-row) | 18/20 @4k |
| S1 window | 8,192 | 8,192 | YaRN ramp s=2 (§2) | 64 | 2,048 | 1 | 18/20 @8k |
| S2 span×2 | 16,384 | 8,192 | frozen | 128 | 4,096 | 3 | 18/20 @16k |
| S3 | 32,768 | 8,192 | frozen | 256 | 8,192 | 7 | 18/20 @32k |
| S4 | 65,536 | 8,192 | frozen | 512 | 16,384 | 15 | 18/20 @64k |
| S5 | 131,072 | 8,192 | frozen | 1,024 | 32,768 | 31 | 18/20 @128k |
| S6 = NUMBERS | 262,144 | 8,192 | frozen | 2,048 | 65,536 | 63 | **18/20 @256k, ≤2 GB** |
| S7 | 524,288 | 8,192 | frozen | 4,096 | 131,072 | 127 | 18/20 @512k |
| S8 = NUMBERS | 1,048,576 | 8,192 | frozen | 8,192 | 262,144 | 255 | **16/20 @1M, ≤2 GB** |
| S9 | 2,097,152 | 8,192 | frozen | 16,384 | 524,288 | 511 | 16/20 @2M |
| S10 stream | 4,194,304 | 8,192 | frozen | 32,768 | 1,048,576 | 1,023 | 16/20 @4M else stream-only claim |

At every stage ≥S2, at least half the gate needles sit **outside** the
8,192 exact window at query time (distance >8,192 by construction), so a
pass cannot be earned by the window alone; distance slices are reported
(§4). S0 is the from-scratch pretrain itself (CSA/HCA in loop at 4k, where
HCA sees 32 latents and CSA top-k 512 of 1,024 entries — compression is
nearly redundant there, which is exactly why it must be present: the
indexer/compressor learn on easy spans before spans grow).

LR per post-S0 stage (DECISION): restart at 0.3× the S0 peak with cosine
to 0.1× over the stage budget, warmup 2% — extension stages are fine-tunes
of distance units, not re-pretrains; the S1 NTK/PI/YaRN controls run at
this LR on identical data order and diverge-or-die by S2 (§2).

## 4. Needle-gate protocol (every stage; corrected harness only)

Protocol (MEASURED basis, `NIAH-FIX-RESULTS.md:23-27`): stream =
`[filler…, fact, …, question]` → next token is the answer, exact match.
The retracted echo harness (answer fed as input, read at its own position;
6/8 with the fact deleted) is forbidden; any run using it is void.

Per stage, pre-registered before training starts:

- **Headline:** n=20 episodes at span T, depths {0.05, 0.50, 0.90} mixed,
  ≥10 with fact distance >8,192 tokens from the query. Bar: 18/20 (16/20
  from S8, NUMBERS verbatim). Greedy decode, answer span only.
- **Controls, same episodes:** fact-deleted ≤1/20 (echo/leak check —
  DECISION bar); fact-position shuffled against labels ≤2/20 (DECISION).
  A headline pass with a failed control is a FAIL.
- **Slices reported, gated at S6+:** accuracy by distance bucket
  (≤4k in-window / 4-8k edge / 8-32k / 32-128k / >128k) and by
  micro-window-crossing count. The >8,192 slice must be ≥14/20-equivalent
  at S6 (DECISION) — this is the slice that proves compression, not KDA,
  earned the pass (KDA measured 0/40 cross-seam).
- **Quality guard:** same-bytes heldout BPB at fixed 4k eval degrades
  ≤0.02 vs previous stage (DECISION), else stage FAIL regardless of needles.
- **Residency guard:** state+window+latents resident ≤2 GB at S6/S8
  (NUMBERS gate verbatim); measurement method pinned at P0 (weights bf16
  working set vs export file size are different numbers — §5.1 of
  NATIVE-MULTIMODAL).

Training data per stage: ≥90% natural LM stream (docs streamed in 4,096
micro-windows with carry — the planes/KDA learn in-context) + multi-needle
episodes (DECISION: 16 facts planted per long stream, queries grouped at
the end, loss on answers only; distances staggered so each stream covers
all buckets for its span). Minimum 200 needle instances per stage
(DECISION). Answer-only loss; filler LM loss on needle streams counts
toward the 90%.

## 5. Token budgets (DECISION budgets, arithmetic wall)

Post-S0 stage budget = max(50M LM tokens, needle-stream tokens for 200
needles at 16/stream = 12.5·T). Floor dominates until T=4M, so every stage
S1-S9 ≈ 50M, S10 ≈ 52M; total post-S0 ≈ 0.5B tokens. Wall at the quoted
24-45k tok/s (4096 rate; discrepancy unresolved in-source) = 3-6 h/stage;
long-stage tok/s is unmeasured and falls as HCA dense cost grows (§1) —
step-50 measurement + abort rule governs, not this table. S0 itself is the
base pretrain budget (3.83B-token Chinchilla figure for the 191M shape,
`train138m.toml:15`: MEASURED config comment) and is not charged to the
curriculum.

## 6. P0 code debt (blocks S0; from `NEXT-MODEL-ARCH-v3.md:259-278` + NATIVE §9)

1. `csa`/`hca` builder kinds + compressor/indexer (today `GQA.max_seq`
   refuses `seq>max_seq`; GQA-SHARP extraction ran 128×1,024 windows
   because no longer forward exists).
2. Training-time persistence across 4,096 micro-windows: KV ring (8,192),
   HCA latent plane, CSA entry plane + indexer state, KDA state+conv —
   all detached at boundaries, reset per document. Inference ring +
   per-chunk relative RoPE (never a 4M table) per NATIVE §5.3/§9.7.
3. Indexer KL warm-up (dense teacher, detached indexer input; recipe
   `CONTEXT-CSA-HCA.md` §1, V3.2-claimed) before S2 — layer 11's selector
   is the measured weak point (spike-miss), and it must be trained, not
   mean-pooled.
4. Counters (§3) wired into MissingReport from step 0; silent-zero plane
   = void stage.
5. Needle generator + corrected eval in the training harness (multi-needle
   streams, distance buckets, fact-deleted control) — eval-only scripts
   post-hoc are how the 6/8 echo survived.

## 7. Fallback track (plain GQA, only if CSA/HCA slips)

Exact-window doublings 4k→8k (YaRN s=2)→16k (s=4, NTK control b′=41,829)→
32k (s=8, b′=85,550) as true rows, same needle gates. STOP at 32k:
W=65,536 attention is ~200% of linear (measured-shape arithmetic §1) and
layers 2/5/8 dilute over long pasts (GQA-SHARP §2) — a plain-GQA 256k
exact claim is not made at any stage. KDA carry stays gist-only. Exit
claim ceiling: "exact retrieval ≤32k; stream processing beyond, retrieval
unverified." This track exists so a builder slip costs the 256k claim,
not the whole programme.

## 8. Claim ladder (the only sentences allowed, per stage passed)

- After S1: "exact attention ≤8,192 tokens (needle-gated); KDA state
  carried, gist only."
- After S6 (NUMBERS bar): "exact retrieval ≥18/20 @256k on the corrected
  harness via trained HCA/CSA compression + 8,192 exact window; KDA
  carries gist, not needles." (18/20 is a screening n — headline claims
  in external material should re-run n≥100; DECISION note, gate itself
  unchanged.)
- After S8: add "≥16/20 @1M".
- After S10 pass: "exact retrieval ≥16/20 @4M streamed (1,023 carried
  4,096-windows)." S10 fail or unrun: the NATIVE scoped sentence only —
  "4M-token stream: KDA state carried across the whole stream, GQA layers
  attend a sliding window of 8,192 tokens; exact attention beyond the
  trained 8,192-token RoPE range is unverified" (`NATIVE-MULTIMODAL.md:26-31,335-339`, window figure updated to the gated 8,192).

## 9. Risks that can kill stages (pre-registered, not post-hoc)

- **Indexer spike-miss persists:** layer-11 geometry (participation ~1.6)
  means one missed entry = whole needle lost. S6 >8,192-slice gate (§4)
  is the tripwire; remedy is a max-based selector arm, measured against
  the oracle ceiling in GQA-SHARP §3 — not a bigger top-k by default.
- **Detached-carry credit assignment:** weights writing into a carried
  state receive no gradient from later windows. If S4+ slices show
  distance decay, the DECISION remedy is 2-window truncated BPTT at that
  stage (cost stated then), not silent hope.
- **HCA dense-cost creep:** ~101M MAC/tok at 4M (§1). If step-50 tok/s
  misses budget, S9/S10 move HCA to chunked latent reads (amortised per
  64-token block, the INFINITE-CONTEXT §2 note) — a serving change,
  re-gated, never silent.
- **Needle overfit:** synthetic facts with natural filler at ≥90% LM
  share (§4) is the guard; BPB guard (§4) catches collateral damage.

## Appendix: arithmetic log (this session, python3)

NTK bases b·s^(64/62): s=2→20,452; 4→41,829; 8→85,550; 16→174,970;
64→731,887; 1024→12,805,791. Wavelengths: λ(0)=6, λ(8)=63, λ(15)=471,
λ(16)=628, λ(23)=4,712, λ(31)=47,117 tok. Window MAC/tok 6144·W and
KV 2048·W B: W8,192→50M MAC, 16 MiB; W65,536→402M MAC, 128 MiB.
Latent/entry/window counts per T in §3 table are T/128, T/4, T/4096.
RoPE table @4,194,304: 2·4,194,304·32·4 B = 1.07 GB/layer fp32 (×4 =
4.29 GB) — cf. NATIVE §5.2 decimal-GB figure 1.024 GB/layer.
