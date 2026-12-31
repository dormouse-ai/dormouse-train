# RESEARCH50 — native audio tokens: front-end choice

Date: 2026-12-13. Supersedes/complements the audio half of `NATIVE-AV.md` (§2, §6–§8);
that doc's mel-patch primary is re-tested here against codec tokens and Whisper-style
encoders. Scope: audio **understanding** front-end into the stream. Audio generation
out of scope.

Labels: **VERIFIED** = primary source read this session. **MEASURED** = command run
this session. **ESTIMATE** = arithmetic from named inputs. **DECISION** = judgment.

## 0. Verdict

**DECISION: mel patch at 50 tok/s is the v1 front-end (unchanged from `NATIVE-AV.md`
§2.1). Codec tokens enter only as summed embeddings (75 stream positions/s), never
flattened, and only as the priced fallback if the §5 smoke's tier-1 extension fails.
Whisper-style pretrained encoder rejected for v1**: it spends the same 50 positions/s
as mel patch but adds a frozen external encoder (7–629M params by size, §2) that breaks
the <200M / ternary-export story, and its fixed 30 s block pads a 1.5 s triple 20×.
Revisit Whisper only as a distillation teacher, never as a shipped component.

## 1. Candidates

| # | Front-end | Stream positions/s | What a position is | New trainable params | External weights needed |
|---|---|---:|---|---:|---|
| A | **Mel patch (PRIMARY)** | 50 | 160 log-mel values (10 frames × 16 bins) → shared 2-layer mixer | +93,440 (`NATIVE-AV.md:294-295`, MEASURED there) | none; hand-rolled `torch.stft` |
| B1 | Codec, flattened discrete | 150–2,400 | one codebook index per stream token (EnCodec/SoundStream RVQ) | 0 if frozen, but vocab blow-up (§3) | pretrained EnCodec/SoundStream |
| B2 | Codec, summed embeddings | 75 | sum of Nq codebook vectors per frame → 1 continuous position | projector only; codebooks frozen | pretrained EnCodec/SoundStream |
| C | Whisper-style encoder | 50 | pretrained encoder output vector (d 384–1280), projected to stream d | projector (e.g. 1280×768 = 983,040) | pretrained Whisper weights |

Primary sources: EnCodec — strides (2,4,5,8) = 320 samples/frame @24 kHz → 75 frames/s,
≤32 codebooks × 1024 entries (10 bits each), bandwidths 1.5/3/6/12/24 kbps at
Nq = 2/4/8/16/32 (Défossez et al., arXiv:2210.13438 §3.1–3.2, VERIFIED). SoundStream —
same strides/frame rate, RVQ with quantizer dropout, 3–18 kbps (Zeghidour et al.,
arXiv:2107.03312 §III, VERIFIED). Whisper — 16 kHz, log-mel 80 bins, hop 160 (100 mel
frames/s), conv stem stride 2 → 1,500 encoder positions per fixed 30 s block = 50/s,
d_model 384/512/768/1024/1280 for tiny/base/small/medium/large (Radford et al. 2022;
openai/whisper `audio.py`/`model.py`, VERIFIED).

## 2. Token-budget arithmetic (1 h of audio; ESTIMATE from §1 rates, computed this session)

| Front-end | tok/s | 1 h tokens | % of 4M stream | Hours inline in 4M | Fits 4096 train window for |
|---|---:|---:|---:|---:|---|
| A mel patch 50 | 50 | **180,000** | 4.5% | 22.2 h | 81.9 s |
| C Whisper cont. 50 | 50 | **180,000** | 4.5% | 22.2 h | 81.9 s (but see padding below) |
| B2 codec summed 75 | 75 | 270,000 | 6.8% | 14.8 h | 54.6 s |
| B1 codec flat 1.5 kbps (Nq2) | 150 | 540,000 | 13.5% | 7.41 h | 27.3 s |
| B1 codec flat 3 kbps (Nq4) | 300 | 1,080,000 | 27.0% | 3.70 h | 13.7 s |
| B1 codec flat 6 kbps (Nq8) | 600 | 2,160,000 | 54.0% | 1.85 h | 6.8 s |
| B1 codec flat 12 kbps (Nq16) | 1,200 | 4,320,000 | **108% ✗** | 0.93 h | 3.4 s |
| B1 codec flat 24 kbps (Nq32) | 2,400 | 8,640,000 | **216% ✗** | 0.46 h | 1.7 s |

Decisive rows: flattened codec at any musically credible bitrate (≥6 kbps) eats half
the 4M stream for audio alone and squeezes a 4096 training window to <7 s — unusable
for the retrieve-then-re-examine design (`NATIVE-AV.md` §3.3). At 6 kbps flattened,
one 1.5 s DTMF triple costs 900 positions vs 75 for A/C.

Padding tax (C only): Whisper's encoder requires exactly 3,000 mel frames (30 s). A
1.5 s triple natively spans 75 positions but must be zero-padded to a 1,500-position
block = **20× compute/token waste** on short clips (the smoke regime). Long-form
audio avoids this only by mandatory 30 s chunking, which also severs cross-chunk
encoder context — the stream's KDA carry then has to stitch blocks it never
co-trained on.

Storage per hour (ESTIMATE): A log-mel bf16 57.6 MB/h on disk (stream embeddings are
computed, not stored); B1 packed codes 2.7 MB/h @6 kbps (6000×3600/8) — cheapest
storage, bought with stream length; C same positions as A but each position is a
1280-dim frozen vector before projection (180,000×1280×2 B ≈ 461 MB/h if cached bf16).

Params (ESTIMATE, formula 12·d²·layers for a Whisper encoder block stack, excl.
stem/positions): tiny ≈7M, base ≈19M, small ≈85M, medium ≈302M, large ≈629M frozen
params on top of a 198M stream model. Even small (85M) ends the <200M claim and the
~54 MB ternary export (≈23 MB bf16 extra at 2 B/param, before ternary conversion of a
frozen net nobody measured). B2 codebook tables alone: Nq×1024×128 values = 1.05M @Nq8
(4.19M @Nq32), ESTIMATE from EnCodec codebook shape VERIFIED in §1 — also frozen,
also external.

## 3. Vocab cost kills B1 independently

Stream vocab is capped at 65,536 rows with 65,524 already spoken for
(`NATIVE-AV.md` §4). Flattened codec tokens need Nq×1024 fresh rows as stream
symbols: 8,192 rows @6 kbps = 12.5% of the vocab stolen from BPE, which must then
re-pass the ≥10% fertility gate on the final mix — a retrain-level risk to save
nothing A doesn't already provide at 12× fewer positions. B2/C avoid vocab cost
(continuous inputs) but pay projector + frozen-table storage instead. A pays
**0 vocab rows** (one `<|audio|>` marker, id 65525 already allocated).

## 4. Zero-shot data generation: tones now, TTS never (on this box)

Measured this session (re-confirms `NATIVE-AV.md` §7):

- **No TTS installed**: `which espeak espeak-ng festival flite piper pico2wave` —
  all absent; python `find_spec` — pyttsx3, torchaudio, librosa, soundfile, scipy,
  whisper, encodec all **False**. Spoken-word training data cannot be generated
  zero-shot today; tier-1 speech is gated on an approved install (system package,
  §7 of NATIVE-AV) whose rate must be measured before any budget is claimed.
- **Tones available now**: `ffmpeg` present with `sine`/`aevalsrc` filters; numpy
  DTMF-style 0.5 s utterances measured **2,878 utt/s** this session (2,000 utts;
  `NATIVE-AV.md` measured 12,637–18,868 utt/s on a quieter CPU — report the
  conservative 2.9×10³/s). The full §5 corpus (13,000 triples = 39,000 tones) renders
  in ≈14 s at the conservative rate. Raw generation is never the bottleneck;
  mel extraction rate is the UNMEASURED item (P0 in §5).
- **No natural audio on disk** (zero wav/mp3/mp4, `NATIVE-AV.md` §7) and no pretrained
  codec/Whisper weights vendored. B/C arms are therefore **not runnable zero-shot**:
  they need a weight download (supply-chain + license decision) before they can even
  enter the smoke. A is the only arm runnable today — an operational fact, not a
  quality claim.

What tones can and cannot teach, per front-end:

| Capability | A mel patch | B2 codec summed | C Whisper enc. |
|---|---|---|---|
| Frequency/duration binding (DTMF identity) | learnable from tones | learnable, but codec quantizes pure tones through speech/music-trained codebooks — off-distribution inputs, code usage unmeasured | learnable trivially (pretrained features already separate tones), but proves nothing about *our* training |
| Phonetics / speaker / noise robustness | **not from tones** — needs tier-1 TTS at minimum | inherited from pretrain data (DNS/CommonVoice/AudioSet/Jamendo, EnCodec §4.1 VERIFIED) — real advantage, unpriced until weights land | inherited from 680k h weak supervision (paper claim) — strongest prior, same download gate |
| Zero-shot today | **yes** | no (weights absent) | no (weights absent) |

Honest bound: passing the DTMF smoke proves the encoder+stream mechanism binds pitch
to symbols. It does not prove speech. The falsifier is tier-1 spoken digits at chance
while tier-0 passes (`NATIVE-AV.md` §9) — that outcome, and only that outcome,
promotes B2 (pretrained codec prior) over A.

## 5. Decisive smoke spec: DTMF triples (pre-registered)

Identical data, stream, budget, and gates across arms; only the front-end differs.
Arms B2/C run only after their weights are fetched and the fetch is recorded here;
until then the smoke decides A-vs-nothing and B2/C stay priced fallbacks.

- **Data**: two-tone DTMF-style digits (row+col freq pair, 0.5 s/digit), triples at
  full curriculum; 12,000 train / 1,000 val, split by sequence-seed hash. Jitter
  (diagnostic, not gated): pitch ±3%, gain, added noise.
- **Arms**: A = mel patch 50 tok/s (primary). B2 = frozen EnCodec 24 kHz @6 kbps,
  summed codebook embeddings, 75 pos/s, linear projector to mixer width. C = frozen
  Whisper base encoder (5
...[truncated 2117 chars]