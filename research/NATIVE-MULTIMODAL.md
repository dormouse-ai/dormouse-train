# Native multimodal design: image patches in the causal stream

Date: 2026-12-11. Research/design only. No code, config, GPU training, or git changes
were made for this report. Every load-bearing number is tagged **MEASURED** (file:line,
ls output, or a command run this session) or **DECISION** (judgment where evidence is
absent). Arithmetic from measured inputs is labelled as arithmetic, not measurement.

Amendments folded in, history not rewritten:
- **A1 (owner, 2026-12-11): 1024 tokens/image primary** (512x512, patch 16x16, 1 token
  per patch). The earlier 16/32/64-token compression arms are retained only as rejected
  comparisons in section 4.3.
- **A2 (owner, 2026-12-11): target inference context 4M tokens**, training window
  separate. Section 5 is the reworked context/memory section.

## 0. Verdict

**DECISION: buildable at ~197.5M params, no frozen external encoder, by replacing the
existing placeholder projector with a small native patch encoder that emits 1024 stream
positions per 512x512 image.** The repo already has the multimodal *seam* (config flags,
a projector, loss masking, counters, tests) but no encoder, no image data path, and no
image token id. The seam assumes external features at row start; native patches need the
insertion point moved to the `<|image|>` marker position (section 3). Training at
seq 4096 (1 image = 25% of window) is the multimodal default; 2048 remains viable for
single-image rows.

**Scoped 4M claim (DECISION, section 5): "4M tokens as a stream: KDA state carried
across the whole stream, GQA layers attend a sliding window of 8,192 tokens; exact
attention beyond the trained 4,096 RoPE distances is unverified until a needle gate
passes."** Full-KV 4M fits 16GB at batch 1 but is decode-bandwidth-bound and batch>=2
does not fit; window 65,536 fits memory but its attention FLOPs exceed all linear
compute combined. Both are costed in section 5.3.

## 1. Inventory: what vision code/data actually exists (MEASURED)

### 1.1 Code that exists in `train/src`

- `src/dormouse_train/model/vision.py:1-43` — `Projector`: a two-layer bias-free MLP
  `2*d_model -> d_model -> d_model` (3*d_model^2 = 1,769,472 params at d=768, counted
  by formula and by test `tests/test_model.py:304-308`). Docstring states the encoder is
  deliberately not part of the stack: features arrive from outside (vision.py:27-29).
- `src/dormouse_train/config.py:346-351` — `vision: bool = False`, `vision_tokens: int = 0`.
  `src/dormouse_train/model/model.py:231-244` builds the projector only when `vision`,
  and refuses `vision_tokens` outside `[1, seq_len)`.
- `src/dormouse_train/model/model.py:576-577` + `model/loops.py:643-668` (`project_vision`):
  the projector replaces the **first `vision_tokens` embedding positions of the row**
  (loops.py:664-668). Insertion is fixed at row start, not at an arbitrary marker.
- `src/dormouse_train/model/model_loss.py:427-435` (`_target_weights`) zeroes supervision
  at those placeholder positions; `model_loss.py:71` documents it.
- Counter `vision_tokens` is armed and counted (model.py:567-572, loops.py:666-667).
- Tests cover shape, loss-drop, gradient, round-trip, counter, and refusal cases
  (`tests/test_model.py:285-406`, `tests/test_config.py:513-533`).
- **Byte-patch mode (not vision):** `model/patch.py` + `model/local.py` implement the
  byte-level local encoder/causal local decoder. `patch.py:207-222` states the rule this
  design inherits: the encoder sees every byte of a patch and the encoded patch *is* the
  global stack's input; first-byte-only input would be invalid. `patch.py:146-155`
  (`image_bytes`) is a one-line greyscale flatten helper with no callers in `src/`
  (grep this session: only definition).
- Refusals that bind a vision run, measured in validators:
  `config_validate.py:144-162` refuses `vision` with `train.pack_docs > 1`;
  `config_validate.py:299-319` refuses `vision` with `keystore_bits`;
  `config_validate.py:350-365` refuses `vision` with `self_cost >= 0`;
  `model.py:328-348` refuses keystore with vision; `config_validate.py:1019-1026`
  validates the vision slot range.

### 1.2 Proven absence (grep this session, `train/src` + `train/tools`)

- No image encoder module, no patch-embedding layer for images, no Conv2d use for
  vision (all `conv` hits are KDA's short conv, `data/sft.py` "render a conversation",
  and false positives like "converted"/"converged").
- No PIL/torchvision import anywhere in `src/`; none in `tools/` either (grep
  `from PIL|Image.open|torchvision`: 0 hits in tools, 1 definition-only hit in src).
  Note: `train/.venv` has no PIL (`ModuleNotFoundError` this session); system python3
  has PIL 12.3.0 and matplotlib 3.11.2 (measured). A render pipeline must either use
  system python or add Pillow as a dev dependency — **DECISION** deferred to P0.
- No vision argument is ever passed by the trainer (`train/` grep for `vision` returns
  only the substring inside "supervision"). Trainers read uint16 token bins only
  (`configs/train138m.toml:47-51`).
- No shipped config enables vision: grep over `configs/` finds only
  `configs/archive/selfmod_anchor.toml:84-85` with `vision = false, vision_tokens = 0`.
- `tools/architecture_poster.py:216` draws a "frozen SigLIP 2 ViT-B/16" box in a poster.
  That is diagram text, not code. The frozen-encoder recommendation in
  `/home/sehaxe/dormouse2/research/vision/REPORT.md` is the previous project's answer;
  this design supersedes it per the native-only charge (**DECISION**).

### 1.3 Tokenizer markers (MEASURED)

- Current 64k candidate: BPE base 65,527 rows + 9 structural markers at ids
  65527-65535 = vocab exactly 65,536 (`research/TOKENIZER-64K-DECISION.md:36-44`,
  `tests/test_tokenizer64k.py:27-37,49-51`). The uint16 cap is why the base is not
  65,536 (`TOKENIZER-64K-DECISION.md:36-42`).
- `<|image|>` is **not** allocated anywhere. `research/SPECIAL-TOKENS.md:42-57`
  (the 32k plan) reserves ids 32778-33033 as structural and lists `<|image|>` as a
  candidate "when vision ships in the product" — no id assigned.
- **DECISION (vocab slot):** base BPE 65,526 rows + 10 markers = 65,536. Keep the
  existing 9 marker ids (65527-65535) unchanged; `<|image|>` takes 65526 (the former
  last BPE row). Cost: one fewer BPE merge. Measured analog: shifting the base by 9
  rows changed heldout token count by 9 tokens (`TOKENIZER-64K-DECISION.md:43-44`), so
  1 row is negligible — but the fertility gate in that doc section 5 must be re-run on
  the final-mix retrain, which is already required before any 64k corpus is encoded.
  Single open marker only, no `</|image|>`: the patch count is fixed by config (1024),
  so the parser knows where the span ends. A closing marker would cost a second BPE row
  for symmetry the fixed shape does not need (**DECISION**).

## 2. Native stream format

**DECISION.** One image occupies a contiguous span in the same causal stream:

```
<|user|> Transcribe the highlighted line. <|image|> P0 P1 ... P1023 <|assistant|> <line> <|end|>
                                                                      ^^^^^^^^^^^^
                                                answer tokens (supervised)
```

- `P0..P1023` are **not vocab tokens**. They occupy stream positions whose input ids are
  a placeholder (pad id 0) and whose embeddings are replaced by encoder outputs before
  block 0 — same replacement mechanism as today's projector (model.py:576-577), moved
  from row-start to the marker span. Code change list in section 9.
- Multi-image: one `<|image|>` + 1024 span per image. Fixed shape per image is a hard
  requirement for graph capture later (section 8.2); variable-K would need a graph per K.
- Loss: mask the whole patch span as targets (no token id to predict), exactly the
  existing placeholder rule generalised from `[0, vision_tokens)` to the marker span
  (`model_loss.py:432-433` is the line to change). The marker position itself predicts
  P0 (masked); the last patch position predicts `<|assistant|>` — **DECISION** mask it
  too, because generation is always handed the assistant marker by the template; keeping
  it would spend loss on a token the template supplies. Answer positions (assistant turn)
  are supervised as in SFT.

## 3. Encoder design (primary), 1 token per patch

### 3.1 Form

Input 512x512 RGB, patch 16x16x3 = 768 values, grid 32x32 = 1024 patches, raster order.

1. **Patch projection:** `Linear(768 -> 256, bias=False)`, shared across patches.
   Scales pixels to [-1, 1] first (**DECISION**; mean/std per patch vs global is a P0
   ablation, global is simpler and graph-safe).
2. **2D position:** factorised learned row+col embeddings at width 256:
   `row_emb[32,256] + col_emb[32,256]`, added before mixing. Rationale in section 4.1.
3. **Local mixer:** 2 non-causal `TransformerEncoderLayer(d_model=256, nhead=4,
   dim_feedforward=1024)` over the 1024 patch vectors. Non-causal by design: every
   patch is known before the stream position is reached, so bidirectional mixing here is
   what gives patch tokens whole-image context before the causal stack sees them
   (the full-patch-input rule of `patch.py:207-222`, applied at image granularity).
   This differs from the byte local encoder (`local.py:41-53`), which is causal because
   byte patches are predicted autoregressively; images are not.
4. **Out projection:** `Linear(256 -> 768, bias=False)` into the stream width, plus the
   existing stream RMSNorm convention at block entry (no extra norm params beyond one
   256-wide RMSNorm before the out projection).

### 3.2 Exact parameter count (MEASURED by instantiation this session)

`nn.TransformerEncoderLayer(256, 4, 1024)` instantiated on CPU: **789,760 params**
(self-attn in_proj 196,608 + bias 768, out 65,536 + 256, linear1 262,144 + 1,024,
linear2 262,144 + 256, norms 4x256).

| component | params |
|---|---:|
| patch proj 768x256 | 196,608 |
| row+col embeddings 2x32x256 | 16,384 |
| mixer layer 1 | 789,760 |
| mixer layer 2 | 789,760 |
| final RMSNorm (256) | 256 |
| out proj 256x768 | 196,608 |
| **encoder total** | **1,989,376** |

Compute per image (arithmetic from shapes): patch proj 1024*768*256 = 0.20 GMAC;
each mixer layer ~1.34 GMAC (projections 0.27G + attention scores/values 0.54G + FFN
0.54G); out proj 0.20 GMAC. Total ~3.1 GMAC ≈ 6.2 GFLOP per image, ~1.5% of the
1024-token main-stack prefill in section 5.4. The mixer attention is over 1024 patches
at width 256 only — it never touches the 768-wide stack quadratically.

**Ablation arm A (DECISION, cheaper):** direct-to-768 patch projection, no mixer:
`Linear(768->768)` 589,824 + row/col at 768 (49,152) + norm 768 = **639,744 params**.
In arm A, cross-patch mixing is left entirely to the causal stack: GQA layers let
answer tokens attend all patches, but early patch tokens never see later patches.
Arm A is the control that prices the mixer; the smoke test uses the primary form.

## 4. Positions, context, and token costs

### 4.1 Position handling: what breaks and what carries geometry

Measured stack facts:
- GQA applies RoPE by **absolute stream position** (`model/gqa.py:115-122` builds
  cos/sin tables of shape `[max_seq, 32]`; `gqa.py:146-151` refuses `seq > max_seq`;
  `max_seq` comes from `config.seq_len`, `model/block.py:149-158`). In the main path
  positions are simply `arange(seq)` (`gqa.py:199-201`); explicit `positions` exist only
  for compacted sequences (`block.py:242-249`, token-merge path).
- KDA has **no RoPE**: per-channel decay `alpha_t` replaces rotation
  (`model/kda.py:14-17`). At init alpha ≈ 0.982/token, half-life ~38 tokens
  (`kda.py:70-73`); the trained horizon is unknown and is a smoke diagnostic (section 7).
- Pattern is `["kda","kda","gqa"]` tiled over 12 layers = **8 KDA + 4 GQA**
  (`configs/train138m.toml:18-28`; same pattern in `configs/production.toml:17-20`
  with the comment "KDA carries the context; one GQA layer every two blocks is the
  measured mix"). Note `production.toml` itself is a 3-layer file (line 9) — the
  12-layer next-model shape is the one costed here, per the charge.

Consequences (**DECISION** design):
- Patch tokens get ordinary sequential stream positions. In-stream RoPE then encodes
  *raster* distance: vertically adjacent patches (32 apart in raster order) get the
  same RoPE distance as patches 32 columns apart. True 2D geometry is carried **only**
  by the encoder's row/col embeddings added before the mixer. This is accepted for v1;
  the alternative (per-token custom position ids for GQA) needs the `positions` plumbing
  threaded through every block call and is listed as a P2 ablation, not v1.
- KDA sees patches in raster (reading) order. Decay over a 1024-patch span means early
  image rows are attenuated in KDA state by the time the answer is read; the mixer
  (bidirectional, pre-stream) plus the 4 GQA layers' KV are the compensating paths.
  The smoke test reports accuracy by highlighted-line row to measure this directly.
- `rope=False` (NoPE) exists as a config (`config.py:105-106`) and would make all GQA
  layers position-free, leaving geometry entirely to the encoder. Primary stays
  `rope=True` (production value); NoPE is a one-key ablation.

### 4.2 Training window: 4096 multimodal default (DECISION)

| tokens/image | % of 2048 window | % of 4096 window | verdict |
|---:|---:|---:|---|
| 16 (compressed, A1-rejected) | 0.8% | 0.4% | rejected: OCR needs spatial tokens |
| 32 (compressed, A1-rejected) | 1.6% | 0.8% | rejected |
| 64 (compressed, A1-rejected) | 3.1% | 1.6% | rejected |
| **1024 (primary)** | **50%** | **25%** | **adopted** |
| 2048 | 100% | 50% | v2 full-page variant, section 4.3 |
| 4096 | 200% (impossible) | 100% | rejected, section 4.3 |

- At seq 2048 one image leaves 1024 positions for prompt+history+answer: usable for a
  single screenshot + short turn.
- At seq 4096 one image (1024) + ~3000 text tokens fill the window: the agent/chat
  composition (screenshot + code context + history). **DECISION: 4096 is the multimodal
  training default.** The 2048 text-only recipe stays for text-only runs; a 2048-trained
  checkpoint is not silently promoted to 4096 inference (RoPE distances to 4095 are
  untrained) — the GQA layer refuses `seq > max_seq` today (`gqa.py:146-151`), and any
  4096 serving of a 2048 checkpoint is an experiment, not a default.
- Config constraints check out arithmetically: 4096 % 64 (`kda_chunk`) == 0
  (`config_validate.py:1083-1086` requires tiling), RoPE table at 4096 is 1 MiB/layer.
- Relative step cost at the same tokens/step, 4096 vs 2048 (DECISION estimate from
  layer shapes): linear parts (projections, FFN, KDA chunk-linear) are per-token
  constant. Only GQA score compute grows: per GQA layer per token, attention MACs =
  2*S*768 = 3.15M at S=2048 vs 6.29M at S=4096, on top of ~15.54M projection+FFN
  MACs/token/layer. Summed over 8 KDA + 4 GQA layers: ~200M MAC/token at 2048 vs
  ~213M at 4096, i.e. **~+6% FLOPs per token** (same batch tokens). Kernel efficiency
  at 4096 is unmeasured; P0 must measure it. KDA layers are unaffected by S beyond
  chunk count (chunk fixed at 64), which is the measured reason the hybrid exists.

### 4.3 2048-token and patch-8 variants (evaluated, rejected for v1)

- **2048 tokens/image, sane form:** 512x1024 portrait page, patch 16 → grid 32 cols x
  64 rows = 2048 patches. (724x724 does not tile: 45x45=2025.) Cost: 100% of a 2048
  window (no text room — rejected at 2048), 50% of 4096. Prefill linear cost doubles
  vs primary (~809 GFLOP by the 2NT rule). **DECISION:** v2 full-page OCR variant at
  seq 4096, gated on the primary smoke passing.
- **Patch 8 on 512x512 = 4096 tokens:** grid 64x64, patch values 192, projection to 256
  costs only 49,152 params, but the token count is 4x primary: 100% of a 4096 window
  (no text), 4x prefill (~1618 GFLOP linear), 4x KV per image. Rejected: needed only
  if font <12px is illegible at patch 16, which the smoke test font sweep measures
  first. Upgrade path exists (same encoder form, patch 8) if it fails that way.

### 4.4 OCR geometry at patch 16 (MEASURED font metrics, PIL `getlength`)

DejaVu Sans Mono / Liberation Mono / Noto Sans Mono all measure the same advance:
font 14 → 8.4px/char (60.8 chars per 512px line), font 16 → 9.6px/char (53.1/line),
font 20 → 12.0px (42.7/line), font 24 → 14.4px (35.4/line). At the smoke font (16px,
line height 24px, 21 lines/image):
- horizontally one 16px patch column covers ~1.7 characters;
- vertically a 16px glyph (ascent 15 + descent 4 = 19px) straddles 2 patch rows;
- each character's ink is therefore spread over ~2-4 adjacent patch tokens, and the
  mixer + GQA answer attention must compose it. This is the normal ViT-patch situation
  at this scale and is exactly what the smoke gate tests; font 14 (60.8 chars/line,
  glyph 17px tall) is the stretch arm.

## 5. Inference context 4M (A2 section, 2026-12-11)

Training window (4096, section 4.2) is not the inference context. This section costs
processing a 4,000,000-token stream on the 12-layer hybrid (8 KDA + 4 GQA, n_kv_heads=2,
head_dim=64, `configs/train138m.toml:18-28`).

### 5.1 KV bytes and KDA state (arithmetic from config dims)

GQA KV per token per layer = 2 (K and V) x 2 kv_heads x 64 head_dim x 2 bytes (bf16)
= 512 B. All 4 GQA layers: 2048 B/token.

- **Full KV at 4M: 2048 x 4,000,000 = 8,192,000,000 B = 8.192 GB (7.63 GiB)**
  (at 4x1024^2 = 4,194,304 tokens: exactly 8.0 GiB).
- KDA state per layer is constant: one `S` per query head,
  `[batch, 12 heads, 64, 64]` (`model/kda.py:287-296` broadcasts kv to query heads;
  state allocated `model/kda.py:495`; decode carries it fp32,
  `model/decode.py:54-56`). Per layer fp32: 12*64*64*4 = 196,608 B.
  **8 KDA layers: 1,572,864 B ≈ 1.5 MiB, independent of sequence length.** Short-conv
  history adds 3 rows x packed width 1024 x 2 B x 8 layers = 49,152 B (bf16).
- Weights working set if served dequantised bf16: 197.5M x 2 B ≈ 0.40 GB
  (the export file itself is ~53.7 MB, section 6). **DECISION** serving form; the file
  size is not the RAM working set unless kernels read ternary directly.

Totals at 4M, text-only stream (images change nothing at this scale, section 5.5):
full KV ≈ 8.19 GB KV + 0.40 GB weights + 1.6 MB KDA state ≈ **8.6 GB at batch 1**,
before activations/workspace. It fits a 16GB card at batch 1 and nothing else:
batch 2 needs ~17 GB of KV alone in bf16.

### 5.2 The RoPE table trap at 4M (MEASURED code shape)

Each GQA layer owns fp32 cos/sin buffers `[max_seq, 32]` (`gqa.py:115-122`). Building
them at max_seq=4M would cost 2 x 4M x 32 x 4 B = **1.024 GB per GQA layer, 4.10 GB
total**, plus cached bf16 copies (`gqa.py:125-132`). **DECISION:** inference must never
materialise a 4M table. With a sliding GQA window (section 5.3), rotations are computed
per chunk from the 32-float frequency vector using positions relative to the window,
which is mathematically identical (RoPE attention depends on relative distance) and
keeps every angle ≤ window + chunk. This code path does not exist today; it is P0 work.

A second honesty constraint: training at seq 4096 only ever trains RoPE distances
0..4095. Any inference distance beyond that is extrapolation, quality unknown. The
scoped claim in section 0 carries this caveat, and section 5.3 picks the window
accordingly.

### 5.3 Mitigation options, costed (DECISION primary: sliding window 8192)

KV bytes/token across all GQA layers is 2048 B, so window W costs 2048*W bytes total,
and decode reads that many bytes per generated token. Prefill attention FLOPs per token
across GQA layers = 4 layers x 2 x W x 768 MACs.

| option | KV total | decode KV read/token | prefill GQA attn vs linear | verdict |
|---|---:|---:|---:|---|
| full KV (4M) | 8.192 GB | 8.192 GB | quadratic in T | fits batch1 only; bandwidth-bound decode |
| window 4096 | 8.4 MB (8 MiB) | 8.4 MB | +25M MAC/tok (~13% of ~200M) | zero RoPE extrapolation; fallback |
| **window 8192 (primary)** | **16.8 MB (16 MiB)** | **16.8 MB** | **+50M MAC/tok (~25%)** | **2x trained distance; needle gate required** |
| window 65536 | 134.2 MB (128 MiB) | 134.2 MB | +403M MAC/tok (~200%: attn > all linear) | rejected on compute, not memory |
| window 262144 | 536.9 MB (512 MiB) | 536.9 MB | ~1600% of linear | rejected |
| all-KDA (12 KDA, 0 GQA) | 0 beyond 2.25 MiB state | 0 | linear (chunk) | rejected as primary: the measured mix is kda,kda,gqa (`production.toml:17-18`); quality delta unknown, it is an ablation arm, not the default |
| fp8 KV quantization | halves any row above | halves reads | same FLOPs | compatible add-on (**DECISION**), not a substitute for windowing |

Eviction rule for the primary (**DECISION**): strict ring buffer of the most recent
8192 tokens per GQA layer (no sink tokens in v1 — sinks are a P2 variant; the ring is
the smallest correct implementation and its KV cost is exact, not estimated).
Implementation notes measured from current code: decode allocates the GQA pool at
`max_seq` (`decode.py:78-80`) with a `[1,1,1,max_seq]` mask (`decode.py:168-171`), so
the ring buffer + window mask is new code; KDA carry already exists in both training
(`state`/`state_out`, `model.py:420-437`) and decode (`_KDAState`, `decode.py:39-62`).

**Scoped claim (the one sentence the product may use): "4M-token stream with KDA state
carry and GQA sliding window 8,192; exact attention is guaranteed only within the
trained 4,096-token range, and 4,096 < distance <= 8,192 is pending a needle-retrieval
gate."** If the needle gate fails at 8192, the fallback primary is window 4096
(8 MiB KV, no extrapolation) with the same sentence edited — a one-constant change.

### 5.4 Prefill and decode big-O; where the image sits

Per layer type, at stream length T (fixed chunk 64, fixed window W):
- KDA: O(T) time (chunkwise form is exact for any tiling, `kda.py:41-43`), O(1) state.
- GQA windowed: O(T*W) time, O(W) KV. GQA full: O(T^2) time, O(T) KV.
- FFN/projections/encoder: O(T) (encoder O(1024) per image, section 3.2).

With the primary mitigation the whole model is **linear in T** with constant
~200M MAC/token + GQA-window term. Measured-rate transfer (**DECISION** estimate):
training throughput is quoted at 45k tok/s in `configs/train138m.toml:5` and at median
25,344 tok/s (nominal 24,000) in `research/NEXT-MODEL-ARCH.md` section 2.5 — both
labelled, discrepancy unresolved. At 24-45k tok/s, 4M-token prefill is
4M/45k..4M/24k ≈ **89-167 s**, plus the ~25% windowed-attention term at W=8192.
Decode is bandwidth-bound on KV reads: 16.8 MB/token windowed vs 8.19 GB/token full
(a 488x difference in bytes read per token; absolute tok/s depends on the card, which
is not measured here).

One image prefill (1024 tokens): linear 2*N*T with N=197.5M ≈ 405 GFLOP, plus GQA
scores ~13 GFLOP at that span, plus encoder ~6 GFLOP — **~0.03% of a 4M prefill**.
Images are not the long-context
problem; total sequence length is. N images inside a
4M stream add N*1024 tokens to T; under full KV each image adds 1024*2048 B = 2 MiB of
KV, i.e. 0.026% of the 4M-token KV per image — negligible either way.

### 5.5 Training windows with cross-window KDA carry (DECISION)

- Pretrain stream unit: sequential 4096-token windows of one document. KDA `state_out`
  of window t becomes `state0` of window t+1, **detached** at the boundary (**DECISION**:
  truncated carry — values cross, gradients do not; this is the cheap streaming form and
  the memory cost stays per-window. The plumbing exists: `model.py:426-429` documents
  gradient reaching the earlier chunk when undetached, so detach is a one-line choice,
  not new machinery. Packed-document reshape (`model.py:454-455`) resets carry per
  document, which is the correct reset point.)
- GQA in training sees only its own window (positions restart per window/doc,
  `model.py:431-437`). That is precisely why inference window 8192 is extrapolation
  (section 5.3): nothing in training ever attends across a window boundary.
- Window composition: mixed windows = 1 marker + 1024 patch tokens + ~3070 text tokens
  (image 25% of window). To hit an image-token share s of all pretrain tokens, the
  fraction of mixed windows is f = s*4096/1024 = 4s: share 2% → 8% of windows are
  mixed; **share 6% → 24% mixed, 76% text-only**; share 10% → 40% mixed. Image-heavy
  windows (3 images + 1k text) are rejected as primary: modality imbalance inside a
  step's gradient, and agent/chat rows are single-screenshot by construction.
- Tokens/step: vision refuses `pack_docs > 1` (measured, section 1.1), so at seq 4096
  use batch=1, accum=2 → 8192 tok/step, matching the current 2048x pack4 step size.
  Whether accum steps see one mixed + one text window or two mixed is randomised per
  window (Bernoulli f), never blocked, so no step is modality-pure by construction.

## 6. Parameter and export budget (arithmetic from measured counts)

| line | params | source |
|---|---:|---|
| base, vocab 32768 | 191,351,292 | MEASURED `configs/train138m.toml:9-14` |
| vocab 65536 total (base+markers) | 195,545,596 | MEASURED `TOKENIZER-64K-DECISION.md:144-147` (delta vs 32778 atomic +4,193,024; vs 32768 base +4,194,304 = 32768 rows x rank 128) |
| marker change (65526 base + `<\|image\|>` at 65526) | 0 | same 65536 rows, section 1.3 |
| patch encoder (primary, section 3.2) | +1,989,376 | MEASURED instantiation |
| **total** | **197,534,972** | headroom to 200M: 2,465,028 (1.2%) |
| ablation arm A instead (no mixer) | 196,185,340 | section 3.2 |

Deferred mechanisms: adding tape+StepJEPA heads (+2,134,402 measured in
`NEXT-MODEL-ARCH.md` section 1.3) would land at 199,669,374 — still under 200M but with
330k headroom. **DECISION:** multimodal v1 ships encoder-only; mechanisms join after
the vision gate passes, one at a time.

Export size at the quoted 2.17 bits/param average (`TOKENIZER-64K-DECISION.md:150-152`,
method labelled estimate there):
- base 64k model: 195,545,596 x 2.17/8 ≈ 53.04 MB.
- encoder, all ternary: 1,989,376 x 2.17/8 ≈ +0.54 MB → ~53.6 MB total.
- encoder mixed (recommended, section 8.3): +0.63 MB → ~53.7 MB.
- encoder, naive bf16 dense: +3.98 MB. The choice is worth 3.4 MB; measure accuracy
  first, then pick (section 8.3).

## 7. Decisive smoke test (design only, not run)

Task (A1 form): a 512x512 rendered code image (21 lines, font 16) with one line
highlighted → transcribe the highlighted line exactly as text.

Sequence per example: `<|user|> Transcribe the highlighted line. <|image|>`
+ 1024 patch positions + `<|assistant|> <line> <|end|>`. Loss on answer tokens only.
Tokens/example ≈ 12 prompt + 1 marker + 1024 patches + 1 + ~20 answer + 1 ≈ **1059**
(prompt/answer BPE counts are estimates at 64k fertility; the 1024 is exact).

Data generator spec (**DECISION**, all inputs owned):
- Source lines: owned code in `train/src` + `train/tools` — 256 .py files, 62,994 lines
  measured this session. Split **by file**: train files vs held-out files disjoint.
- Render (PIL, system fonts measured present: DejaVu Sans Mono, Liberation Mono,
  Noto Sans Mono at `/usr/share/fonts/...`): 512x512, background/foreground pairs
  (dark terminal primary), font 16 primary (font 14 stretch, 20 control), line height
  24px, highlight = filled band behind one uniformly chosen line, lines capped at
  50 chars (font 16 advance 9.64px measured → 51 chars fit with 8px margins).
- Pairs: 20,000 train + 2,000 held-out. Render cost measured: 20-image 512x512 batch
  in 0.50s = 39.6 img/s single-proc (with PNG save, avg 25,354 B/img) → 20k in ~8.4 min.
  Number-only renders at 256px measured 500/s, for the optional cheaper pre-check.

Arms (identical init, identical data order):
- **B (native):** primary encoder, real image.
- **A (text-only control):** same init, image replaced by the constant mean image.
  Its encoder output carries no information, so exact-line accuracy must collapse to
  chance (~0 for a ~50-char line). Gate: **A ≤ 2%**.
- **B-shuffled:** B evaluated with images permuted against labels. Gate: **≤ 5%**
  (proves the answer comes from pixels, not from a leaked label position).

Init (**DECISION**): smoke runs at vocab 32k from the existing text checkpoint
(`train-frozen/runs/cont_v2/ckpt.pt` exists, 1,150,503,424 B, measured ls; its config
`configs/cont_v1.toml:36` is vocab 32773) with `<|image|>` added in the reserved range
(`SPECIAL-TOKENS.md:44-54`) and the encoder freshly initialised. This isolates vision
learning in ≤2000 steps and is fast. It does **not** validate the 64k production
tokenizer — production trains from scratch per the 64k decision; the smoke validates
the encoder+stream mechanism, which is vocab-size independent.

Training budget: batch 16 rows, seq padded to 1152 (multiple of KDA chunk 64),
2000 steps × 16 = 32,000 examples seen = 1.6 epochs over 20k pairs;
33.9M unpadded tokens seen (36.9M padded). Nominal wall at measured 24-45k tok/s:
14-26 min/arm pure compute; short-sequence launch overhead is unmeasured, so the
gate rule is **measure tok/s at step 50, extrapolate, abort and re-plan if >3 h/arm**
(**DECISION**). CUDA graph off for the smoke (eager; data path is new code).

Gates (pre-registered):
- **B ≥ 80% exact line match** on the 2,000 held-out lines, greedy decode of the
  answer span only. Per-character accuracy reported as diagnostic, not the gate.
- A ≤ 2%, B-shuffled ≤ 5% (above).
- Counters: `vision_tokens` > 0 every step and encoder grad-norm > 0 at eval probes
  (the project's MissingReport discipline; a silent dead encoder is the known failure).
- Diagnostics reported, not gated v1: accuracy by highlighted-row quartile (KDA decay
  check, section 4.1), by font size, by line length.

From-scratch variant (no checkpoint init) is a stretch arm after the primary gate;
2000 steps from scratch must also learn the answer language, so its failure would not
refute the mechanism — it is labelled as such if run.

## 8. Risks specific to this stack

### 8.1 KDA chunk geometry with mixed modality

Chunk is 64 (`kda_chunk=64`); a forward whose seq does not tile 64 is refused
(`kda.py:265-271`), and seq_len must tile it in config (`config_validate.py:1083-1086`).
1024 patches = exactly 16 chunks *if* the span starts chunk-aligned; the prompt before
`<|image|>` shifts the span by an arbitrary offset, so chunks straddle the modality
boundary in general. The chunk form is exact for any tiling (`kda.py:41-43`), so this
is correctness-safe; the risk is representational: per-channel decay (half-life ~38
tokens at init, `kda.py:70-73`) attenuates early patches within KDA layers. Mitigations
already in the design: bidirectional mixer before the stream, GQA KV in 4 layers.
Smoke diagnostic: section 7 row-quartile accuracy.

### 8.2 CUDA graph capture with images

Capture records fixed shapes and refuses device-reading control flow
(`train/graph.py:8-22`). Fixed 512x512 input, fixed K=1024, fixed seq → one capture
shape per (images-per-row, seq) combination is capturable in principle; **variable
image count per row is not** (each count is a new graph). Also measured: graph arms
refuse several mechanisms already (graph.py:10-19), IVF builds lazily inside capture
(`config_validate.py:295-298`), and vision refuses `pack_docs > 1` (section 1.1), so
the measured pack4 throughput path is unavailable to vision runs until that refusal is
revisited with a per-doc position scheme. **DECISION:** eager for smoke and first
pretrain; graph only after fixed-shape multimodal steps are measured eager.

### 8.3 Ternary quantisation of the patch encoder (first-layer sensitivity)

Measured analog: 48% of the 2-bit damage sits in block 0, repaired by int4 there
(`config.py:195-198`; `production.toml:21` "0.18 MB repaired 48% of the damage";
model builds block 0 at int4 via `model.py:251-258`). The patch projection is this
stack's analogous first layer: its input is raw pixels, and a ternary projection sums
signed, scaled pixel values — fine stroke detail is exactly what coarse weights blur.
**DECISION:** patch proj + out proj at int4 (like block 0), mixer ternary; export cost
0.63 MB (section 6). Also measured: quantisation is applied per-Block in
`block.py:211-221`, so a standalone encoder module will **not** be ternarised
automatically — P0 must apply quantisation explicitly and the export bit-audit must
count encoder params, or the encoder silently ships bf16 (3.98 MB) / silently trains
dense while the file accounting says ternary. Either silent outcome is a defect; the
smoke's checkpoint audit must print encoder dtypes and bits.

### 8.4 Tape / StepJEPA segment definitions with image tokens

- StepJEPA segments are maximal supervision-mask runs pooled by mean
  (`model/step_jepa.py:151-170`): an image span (mask 0) would either vanish from
  segments or, if included, dominate a mean over 1024 positions. **DECISION:** JEPA
  off in multimodal v1. Later definition: image span is its own segment, pooled over
  patch positions only, predicting the following assistant segment — a segmenter change,
  not a mask tweak. (JEPA is refused with byte-patch mode, `model.py:364-379`, but not
  with vision today; that absence is not evidence it composes.)
- Tape writes per position (`model/tape.py` via `loops.py` apply path; state is
  per-sequence, `model.py:487`). 1024 patch writes per image would spend tape cells on
  raster noise. **DECISION:** mask tape writes at patch positions when tape joins a
  multimodal arm; tape off in v1 (section 6 deferral).

### 8.5 Position/distance extrapolation (training 4096 → inference 4M)

Covered in sections 5.2-5.3. The honest summary: KDA's recurrence is the same function
at any length, so its carry is exact-as-trained; GQA exact attention is trained only
to distance 4095. The 8192 window is a measured-gate question (needle test at
distances 4k/8k/64k), not an assumption.

## 9. Minimal code changes this design requires (P0 list, DECISION)

1. Tokenizer: 64k retrain at base 65526 + 10 markers, `<|image|>` = 65526 (section 1.3);
   smoke-only 32k variant adds the marker in the reserved range instead.
2. `model/vision.py`: replace `Projector` with the native patch encoder (section 3.1),
   or add it beside the projector behind a new config key; delete the row-start
   assumption in `loops.project_vision` (insert at marker span, section 2).
3. `model_loss._target_weights`: zero the marker span, not `[0, vision_tokens)`.
4. Data path: new collator binding an image file to (token row with marker id, patch
   tensor `[B,1024,768]`, answer-only mask). No such loader exists (section 1.2).
   Rendered-text generator per section 7 spec (PIL; fonts measured present).
5. Quantisation: explicit int4/ternary application to encoder submodules + export
   bit-audit counts (section 8.3).
6. Config: `seq_len=4096`, `pack_docs=1`, `accum=2` for multimodal pretrain;
   `vision`-refusal with pack>1 stays until a per-doc scheme exists.
7. Inference (4M): GQA ring-buffer KV at W=8192, relative-position RoPE computed per
   chunk (never a 4M table), chunked prefill carrying (KDA state, conv history, KV ring)
   across 4096-token windows (section 5.3). None of this exists in `decode.py` today
   beyond the KDA state carry.

## 10. Data supply (owned first)

Measured this session:

| source | supply | rate / cost |
|---|---|---|
| Existing PNG files | 38 files: `wt/site/deck/light/rendered` 14, `wt/site/deck/rendered` 7, `wt/site/assets` 2, `train/docs` 5, dormouse2 root 10 (deck slides + demo captures) | unique scenes ~35; crops/tiles → hundreds of pairs, not a pretrain supply |
| TUI captures | 3 `screen.txt` (~3.9 KB each) under `wt/demo-fix/demo-tui/captures/`; capture pipeline is a browser/server script (`capture.sh`), not a batch renderer | text source only; render via PIL like any lines |
| Owned code lines (train/src+tools) | 256 files, 62,994 lines | non-overlapping 21-line images ≈ 3,000/epoch; x10 augmentation variants (font/bg/highlight/position) ≈ 30k visually unique images per pass |
| PIL rendered text/code/numbers | fonts present (section 7) | **measured 39.6 img/s at 512x512 (~25 KB/img); 500/s at 256px number cards** |
| matplotlib charts | `tools/architecture_*.py` pattern (Agg save) | **measured 10.5 img/s** (64-chart batch) → ~900k/day single-proc theoretical; CPU contention with training makes the practical rate a scheduling decision |
| hard15 decoded text | ~2B tokens on disk (per `TOKENIZER-64K-DECISION.md` section 1) | arbitrary line windows renderable; decode time, not render time, is the cost |

Pretrain image counts at 1024 tok/image (arithmetic): image-token share 2% of 3.83B
tokens = 74,805 images; **6% = 224,414 images**; 10% = 374,023 images. Render time for
224k images at the measured 39.6/s ≈ 94 min single-process (render only). Rendering is
not the bottleneck for the rendered-text domain; unique *natural-image* diversity is:
owned natural photos/screenshots number ~38 files. **DECISION:** v1 multimodal training
is rendered-text + charts + the ~38 owned images tiled/augmented; natural-image
caption data is out of scope until the OCR gate passes.

External fallback (only if a natural-image arm is later required): **Openverse API
filtered to CC0 (`license=cc0`)**, resized to 512x512 on ingest. Verdict: **PASS by
construction if the CC0 filter and per-image license field are recorded at ingest;
FAIL for redistribution if the filter is dropped** (mixed CC-BY-SA in the default pool
contaminates dataset licensing). Size is controlled by query count (5,000 images at
512x512 ≈ tens of MB after resize, well under 5 GB). No external download was made for
this report; COCO was checked and rejected as unverified this session (its terms page
did not render machine-readable text), so it carries no verdict here.

Smoke supply check: the 20k+2k pairs of section 7 come entirely from owned lines and
system fonts in ~9 min of rendering. The external option is therefore **not required
for the smoke gate** — it exists only for a future natural-image arm.

## Appendix: measurement log (this session, reproducible)

- Font metrics: PIL `ImageFont.getlength` on DejaVuSansMono/LiberationMono/
  NotoSansMono at sizes 14/16/20/24 (advance 8.4/9.6/12.0/14.4 px/char).
- Render timing: 20x 512x512 code images with highlight band, 0.50 s total, PNGs to
  `/tmp/opencode/ocr_batch_*.png`; 200x 256x128 number cards, 0.40 s; 64 matplotlib
  charts, 6.08 s. System python3 (PIL 12.3.0, matplotlib 3.11.2); `train/.venv` lacks
  PIL (measured import error).
- Encoder params: `nn.Linear`/`nn.TransformerEncoderLayer(256,4,1024)` instantiated
  under `train/.venv` python, params counted by `sum(p.numel())` = 789,760/layer.
- KV/KDA/RoPE arithmetic: section 5 formulas from `configs/train138m.toml:18-28` dims;
  KDA state shape confirmed in `model/kda.py:287-296,495` and `model/decode.py:54-56`.
- Asset counts: glob/ls over `wt/site/deck`, `train/docs`, dormouse2 root,
  `wt/demo-fix/demo-tui/captures` (section 10 table).
- Checkpoint existence: `ls train-frozen/runs/cont_v2/` — `ckpt.pt` 1,150,503,424 B.

Explicitly not measured here (all DECISION until P0 measures them): 4096-window kernel
efficiency, smoke tok/s at short sequence, needle retrieval beyond 4096 RoPE distance,
encoder ternary-vs-int4 accuracy delta, KDA trained decay horizon, any wall-clock for
the full 3.83B-token pretrain at seq 4096.
