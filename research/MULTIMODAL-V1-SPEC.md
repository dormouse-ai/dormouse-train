# MULTIMODAL V1 SPEC: 650M on the v3 engine, one 16 GB card

Date: 2026-12-18. Read-only design, doc only. Tags: **MEASURED** = command/file/run on disk this session; **PAPER** = external primary; **DESIGN** = decision or arithmetic from measured inputs.

## 0. Verdict and honest prior

**DECISION (amended 2026-12-21: image budget up to 4096 tokens — see the Amendment section at the end): v1 is image-only, native 512x512 pages through a 256-token merged tower, seq_len 2048, gated by a P1 tower pilot before any P2 joint-training spend.** Audio is a later optional modality; video is out of scope for v1.

- Base engine and shape: `wt-v3/configs/train600m_smoke.toml` and `train600m_run.toml` build **649,638,543 params** (15 layers, d_model 1280, 20 heads, 2 kv heads, head_dim 64, d_ffn 5120, vocab 32773, seq_len 2048, `kda,kda,gqa` = 10 KDA + 5 GQA, ternary_native, nvfp4 read, embed_rank 128, 1 shared + 1 expert FFN, loop_passes 1) [MEASURED: wt-v3 configs; summary.json `params_exact_meta`].
- The v3 engine has **no vision path today**. `wt-v3/src` has no encoder, no marker, no image inputs. The old row-start `Projector` lives only in `wt-v3/sandbox/dormouse_sandbox/vision.py:1-76`, and configs naming `vision*` are refused as moved to sandbox (`wt-v3/src/dormouse_train/config_validate.py:404-407`) [MEASURED]. The marker-span encoder exists only in the older tree (`train/src/dormouse_train/model/vision_encoder.py` + `model/loops.py:672-724`), not in v3 [MEASURED].
- The v3 data path is text-only: `TokenBin` reads flat uint16 streams (`wt-v3/src/dormouse_train/data/bin.py:40-146`); `SFTBin` scans assistant marker sequences in the stream and returns a per-window mask (`data/sft.py:135-289`); there is no image binding [MEASURED].
- Measured negatives to beat, not repeat: 1024-token patch16 smoke B hit exact 0/500 at 8000 steps, TF real 6.42 vs shuffled 6.43 / blank 6.65 (delta 0.01 nat); norm-fix probe stopped at 2000 with delta 0.007 nat (`VISION-SMOKE2.md:94-128,178-197`). Tower v2 (256 merged tokens, span aux, 2D emb, RMS) failed mechanism gate at 2000: real 3.807, blank 3.808, shuffled 3.807, exact 0, char-cell acc <=0.0023 (`RESEARCH50-vision-tokens.md:396-414`). Strip8 OCR specialist v3 reached unseen CTC exact 10.9% / CER 0.430 at 3200; v6 plateau at 25,600 steps gave unseen CTC 9.57% / CER 0.434, AR 20.7% / 0.413, stripCE seen/unseen 90.1/80.2 (`OCR-SPECIALIST.md:253,403-429`). Tesseract unseen baseline 38.7% / 0.213 (`RESEARCH50-ocr-readers.md:46-56`) [all MEASURED].
- **DECISION:** v1 ships a gated mechanism plus a pre-registered kill. No OCR or image-understanding claim is granted by wiring; P1 must pass before P2, and P2 starts only after the text non-regression plan is approved.

## 1. Scope and token accounting

### 1.1 v1 scope

- Image primary: 512x512 RGB (greyscale replicated to RGB), patch 16, grid 32x32 = 1024 patches, 2x2 merge after the mixer = **256 stream positions + 1 `<|image|>` marker = 257 positions per image** [DESIGN].
- One image per row/window in v1; multi-image rows refused by name [DESIGN].
- Audio optional later: 16 kHz mono log-mel (80 bins, 25 ms win, 10 ms hop = 100 frames/s), patch 10 frames x 16 bins = 50 tokens/s, one `<|audio|>` marker per clip span [PAPER/DESIGN: `NATIVE-AV.md:118-149`, `RESEARCH50-audio-tokens.md:13-26`].
- Video: no for v1. Zero video files exist in the repo trees; no video encoder/generator is ported to v3; token budget 64 to 512 tok/frame is documented in `RESEARCH50-video-budget.md`, deferred [MEASURED/DESIGN].

### 1.2 Token shares (arithmetic from 2048 and 4096 windows)

| modality | tokens/item | share of seq 2048 | share of seq 4096 | text positions left at 2048 / 4096 |
|---|---:|---:|---:|---:|
| image, merged (v1) | 256 (+1 marker) | 12.50% (12.55%) | 6.25% (6.27%) | 1791 / 3839 |
| image, unmerged (alt) | 1024 (+1 marker) | 50.00% (50.05%) | 25.00% (25.02%) | 1023 / 3071 |
| audio mel | 50/s | 50.0 s = 2500 tok = 122% | 81.92 s = 4096 tok = 100% | 40.96 s fits 2048 |
| video (deferred) | 64/frame @1 fps | 32 s | 64 s | not in v1 |

- Audio: 1 min = 3,000 tokens, 1 h = 180,000 = 4.5% of a 4M stream; 2048 holds 40.96 s, 4096 holds 81.92 s [DESIGN, arithmetic from `NATIVE-AV.md:129-142`, `RESEARCH50-audio-tokens.md:39-50`].
- Image mix arithmetic at 500M training tokens: 2% = 10M image tokens = 39,063 images at 256 tok (9,766 at 1024); **3% = 15M = 58,594 images (14,648 at 1024)**; 6% = 30M = 117,188 images. Mixed-window fraction f = share x S / K: at 3%, (S=2048,K=256) f=24%, (4096,256) f=48%, (2048,1024) f=6%, (4096,1024) f=12% [DESIGN arithmetic].
- v1 target mix: **3% image tokens** (12 of every 50 mixed 2048-windows by the f=24% Bernoulli draw); 2% is the minimum diagnostic mix, 6% the stretch before text non-regression [DESIGN].

## 2. Architecture

### 2.1 Native patch tower (v1, width 1280)

Input `[B, 1024, 768]` patches in [-1,1] (patchify from uint8 pixels, channel-major; same as `train/src/dormouse_train/model/vision_encoder.py:33-46`) [MEASURED template].

| component | shape | params |
|---|---|---:|
| patch projection | Linear(768 -> 256, no bias) | 196,608 |
| factorised 2D pos | row+col, 32 x 256 each | 16,384 |
| bidirectional mixer | 2 x TransformerEncoderLayer(256, 4 heads, ff 1024) | 2 x 789,760 = 1,579,520 |
| encoder RMSNorm | 256 | 256 |
| 2x2 merge (post-mixer tap) | reshape 32x32 -> 16x16; concat 4x256 = 1024; Linear(1024 -> 1280, no bias) | 1,310,720 |
| post-merge 2D emb | row+col, 16 x 1280 each | 40,960 |
| token-RMS gain | 1280 (init token_rms/pre_norm_rms_c on val[:16]) | 1,280 |
| **tower total** | | **3,145,728** |
| pilot-only aux: char CTC head on pre-merge 1024 patch tokens | Linear(256 -> 96) | 24,672 |
| pilot-only aux: highlight head on merged grid | Linear(1280 -> 2) | 2,562 |
| **tower + pilot heads** | | **3,172,962** |

- The mixer tap is before `out_proj` (so no 256->1280 out_proj exists); matches R41's measured tap (inner encoder 1,792,768 at width 256) and fixes its 32px-macro-cell supervision defect: **v1 aux labels sit on the 1024 pre-merge 16px patch tokens, not the 256 merged cells** (32px macro cell = 3.3 chars at 9.64 px advance; 16px = 1.66 chars; strip8 = 0.83 char) [MEASURED metrics `NATIVE-MULTIMODAL.md:255-266`; DESIGN change].
- Parameter totals: 649,638,543 base + 128 (one marker row, factored rank 128) + 3,145,728 tower = **652,784,399**; with pilot aux heads **652,811,633** [DESIGN arithmetic; base MEASURED].
- FLOPs per image: tower forward ~3.22 GMAC (patch proj 0.20, 2 mixers 2.68, merge 0.34) = **6.44 GFLOP fwd, ~19.3 GFLOP train (3x)**; aux ~0.05 GFLOP train [DESIGN from dimensions]. Main stack at measured 3.898 GFLOP/train-token (see section 4): 256 tokens = **0.998 TFLOP train** (4x 1024 tokens = 3.991 TFLOP). Tower is 1.9% of a 256-token image's train FLOPs and 0.5% of a 1024-token image's. Image cost at measured 31.9 TFLOP/s equiv: ~32 ms (256 tokens) vs ~126 ms (1024 tokens) per image [DESIGN arithmetic].
- Precision/export: tower stays bf16 under v3 `train.shadow_dtype="bf16"` (trainer casts the full model; `trainer.py:216-225`), +6.0 MiB weights. v3 quantises only `Block` via `quant.native_ternarize(self)` (`block.py:262-270`); a standalone tower is **not** auto-quantised, so `model/bits.py` and export-size accounting must include it explicitly or it ships silent bf16 [MEASURED code; DESIGN]. Ternary/int4 tower is post-gate.

### 2.2 Stream insertion at `<|image|>` and text-path bit-identity

Row layout (one example):

```
<|user|> Transcribe the highlighted line. <|image|> 0 0 ... 0 <|assistant|> <line> <|end|>
                                         marker     K=256 placeholder ids   answer (supervised)
```

- Marker id is a real atomic special token; its embedding is kept. The K positions after it are collator placeholder ids (pad 0) whose embeddings are overwritten by tower outputs before block 0, matching the old `insert_vision_encoder` scatter (`train/src/dormouse_train/model/loops.py:672-724`) [MEASURED template/DESIGN].
- Insertion point in v3: in `DormouseModel._hidden` after `h = self.embed(x)` (`wt-v3/src/dormouse_train/model/model.py:280`), call `insert_image_tokens(ids=x, h=h, images=images, counters=counters)`: run tower `[N_images, 1024, 768] -> [N_images, 256, 1280]`, find the unique marker per image row, refuse 0 or >1 markers and span overflow, scatter into `[marker+1, marker+K]`; marker position untouched; tail positions untouched; count `vision_tokens += K * n_images` [DESIGN].
- Loss: collator supplies `mask [B, seq]` (existing `model.loss(x, y, mask=...)` path, `model_loss.py:33-63`); zero on marker, all K patch positions, and the last patch position whose shifted target is `<|assistant|>`; supervise answer tokens including `<|end|>` [DESIGN; old rule `NATIVE-MULTIMODAL.md:120-125`]. Model refuses `images is not None` without a mask that zeroes the full span, and refuses marker-bearing rows without images [DESIGN].
- Bit-identity: with vision fields off (no tower built), `state_dict` keys equal the text-only 650M model; fixed-input logits/loss are bitwise equal to the pre-change reference; markers absent means no scatter and no tower call; rows before the marker are bit-identical because attention is causal and scatter touches only `[marker+1, marker+K]`; a text-only micro-batch calls the unchanged text path [DESIGN, gate G0a].
- v1 training batch shape: `batch=1`, `pack_docs=1`, `accum=4` at seq 2048 (8192 padded tok/step, same as measured 600M config). Each micro-batch is either a text window (no mask/images, unchanged path) or one image row; modality is drawn Bernoulli per micro, never blocking a whole optimizer step to one modality [DESIGN]. `cuda_graph=false` for v1: trainer refuses graph with `accum != 1` and with per-batch masks (`trainer.py:335-351`), and graph cannot capture variable images/masks without fixed shape pools; measured eager is already 8,195.65 tok/s [MEASURED/DESIGN].

### 2.3 1024 vs 256 tokens: decision

**DECISION: 256 tokens (2x2 merge) is the v1 primary.**

- 1024: 50% of a 2048 window and 25% of 4096; 4x image-span and 4x per-image train FLOPs; KDA decay across 1024 positions (init half-life ~38 tokens, 0.982^1024 ~ 1e-8) plus raster-RoPE search over 1024 tokens was the diagnosed readout weakness; measured exact 0/500 at 8000 steps and norm-fix fail [MEASURED `NATIVE-MULTIMODAL.md:182-210`, `VISION-SMOKE2.md:94-197`].
- 256: 12.5% / 6.25% of the window, 4x cheaper per image, 16x16 macro grid gets 2D row/col addresses, and leaves 1791 text positions at seq 2048; R41 already measured a failure at 256, so v1 pairs it with the pre-merge patch-level aux (section 2.1) and gates it; 1024 is **not** the default, only a later diagnostic if P1 shows patch-level glyph info is learnable but merge blurs it [MEASURED/DESIGN].
- Named fallbacks if P1 fails, in order: strip8 line-crop tokens (64 tokens/line, measured best OCR specialist 10.9-20.7% unseen exact, CER ~0.41-0.43) inserted in the same marker-span stream; then cross-attention graft (R41 arm C, invasive, breaks stream-only premise) [MEASURED `RESEARCH50-ocr-readers.md:46-56`; DESIGN].

### 2.4 Required v3 config / code / data changes

- Tokenizer: add `<|image|>` atomic added token to `tokenizer32k_special.json` (recommended id 32773, vocab 32774; atomic tokenizer already uses 32773-32777, see Q1); extend vocab whitelist `config_validate.py:133-141` beyond {32768,32773,257}; initialise marker row at token-table std/RMS, not zero [MEASURED refusals; DESIGN].
- `config.py` `ModelConfig`: add `vision`/image fields (`vision_image_size=512`, `vision_patch=16`, `vision_merge=2`, `vision_tokens=256`, `vision_marker=32773`, `vision_encoder_dim=256`, `vision_encoder_layers=2`, `vision_aux=true` pilot only). Loader already reads every declared field via `dataclasses.fields` (`config_load.py:103-127`); remove the `"the vision interface"` family from `_MOVED_MODEL` (`config_validate.py:404-407`) [MEASURED code].
- `model/model.py`: build tower only when vision on; add optional `images` to `forward`/`_hidden`/`loss`; `model_loss.py`/`loss.py` reuse existing weights mask; `model/vision_encoder.py` new v3 module (port patchify, marker span, tower, 2x2 merge, pre-merge aux). Delete/do not promote the old row-start sandbox `Projector` path [DESIGN].
- `data/`: new `MultimodalBin` (or `data/mm.py`) returning `(x, y, mask, images, image_row_mask)` with `x` holding marker id + K zero placeholders, `images` uint8 `[B,3,512,512]` (or `[B,512,512]` greyscale replicated), manifest + tokenizer sha like `manifest.py`, prefetch depth >=2; trainer wiring in `trainer.py` and `train_step(x, y, mask=, images=)` (`train/step.py:63-225`); config validation refuses `pack_docs>1` with multimodal data (analogous to `config_validate.py:103-109`); `graph.py` refuses multimodal capture until a fixed-shape pool exists; decode/prefill (`model/decode.py`) accepts image spans for eval/generation [DESIGN].
- Counters: enable `vision_tokens` (must equal 256 x image rows every step) and `vision_encoder_grad` probe (grad norm >0 at eval) through `Counters`; register mechanisms in `preflight.py` [DESIGN].
- Export/bit audit: include tower params in `model/bits.py`/size accounting (`max_file_mb` 220) [DESIGN].
- v1 config deltas from `train600m_smoke.toml`: vocab 32774, add vision fields, `data.kind="multimodal"`, train `batch=1, pack_docs=1, accum=4, tokens=500000000` (P2; P1 uses seq_len=384, batch=16, accum=1, tokens ~12.3M), `cuda_graph=false`; keep ternary_native, nvfp4, hi_precision_blocks=1, grad_checkpoint=true, optimizer=adamw8bit, shadow_dtype=bf16, seed 7 [DESIGN].
- Window: v1 keeps **seq_len=2048** (measured config and RoPE table); 4096 is the named upgrade (agent context) and requires retraining RoPE positions 2048-4095, +~4% GQA attention FLOPs/token at matched tokens, and a new memory measurement; GQA refuses seq > max_seq today (`model/gqa.py:132-136`) [MEASURED code; DESIGN].

### 2.5 Data: what exists now and what must be built

| source | what is on disk | use |
|---|---|---|
| `train/data-ocr-smoke/` | 6,000 train + 500 val 512x512 greyscale uint8 npy (1.6 GB total) + jsonl {text, source_file, highlight_line, font, theme}; file-disjoint split; generator `train/tools/gen_ocr_smoke.py` (font 16 DejaVuSansMono, 21 lines, 1 highlighted line) | P1 pilot directly; read by `vision_smoke.py`-style loader, not v3 |
| `train/runs/ocr_specialist/data/` | 16,000 train + 512 seen + 512 unseen 512x64 strip lines (`meta.json`: 26 train font families, 9 unseen; 558 MB); generator `train/tools/ocr_specialist_proto.py`; v6 ckpt `ckpt-xattn-curriculum_v6_25600-cont.pt` 8.3 MB | fallback strip8 arm; baseline numbers and tesseract comparison |
| `train/data-pretrain-bound/train.bin` | 319,775,678 uint16 tokens (639,551,356 B); heldout `train/data-agentic-special/heldout.bin` 230,195 tokens, bytes_per_token 2.911783; tokenizer32k_special | text stream for P2 mix and text BPB; note local pretrain bin is 0.32B tokens, not 12B |
| owned code text | 323 `.py` files / 109,095 lines in `train/src` + `train/tools` (measured today) | source lines for rendering; file-disjoint train/val; 256 files 62,994 lines was Dec-11 count |
| owned images | `wt/site` 23 png, `train/docs` 5, root 10 png (deck/demo); `wt` total 338 png; no natural-image dataset | tiny diagnostic set only, not pretrain supply |
| audio | zero wav/mp3/flac/ogg/mp4/mkv/webm files; `/usr/bin/ffmpeg` present; no espeak/festival/flite/piper; venv lacks scipy/soundfile/torchaudio/librosa; `train/tools/native_av_bench.py` exists | tones only zero-shot; TTS needs approved install |
| render env | system python3 PIL 12.3.0 + matplotlib 3.11.2; `wt-v3/.venv` and `train/.venv` lack PIL; measured 39.6 img/s PNG 512x512, 500/s 256px numbers, ~10.5/s matplotlib charts; disk 59 GB free | generator runs under system python3; render is not the bottleneck |

- **Must build:** (1) multimodal token bin + manifest + `MultimodalBin` loader/collator (marker token, 256 zero placeholders, answer-only mask, image sidecar index, file-disjoint train/val); (2) generator extension converting owned lines to those rows with font/theme/highlight-position augmentation, unseen-font val split, and optionally number cards/charts; target 20k train + 2k val (render ~8.4 min at 39.6 img/s; 20k greyscale npy = 4.88 GiB, or PNG ~0.5 GB); 3% of 500M = 58.6k draws = 2.9 epochs of 20k; (3) eval harness in v3: teacher-forced real/shuffled/blank losses, greedy exact and CER, length/font buckets; (4) audio only after image gate: mel front end (hand-rolled STFT + unit test against known sine), tone generator path already benchmarked [MEASURED/DESIGN].

### 2.6 Stages and GPU-hour estimates (single 16 GB card)

| stage | content | tokens / steps | GPU-hours (estimate) |
|---|---|---|---|
| P0 wiring + smoke | tokenizer marker, v3 config fields, tower module + scatter, mask/images plumbing, MultimodalBin, counters, text-off bit-identity + causality + refusal tests; 20-100 step smoke, measure tok/s and peak | 20-100 x 8192 = 0.16-0.82M tok | **1-2 GPU-h** (tests CPU; smoke arithmetic from 8195.65 tok/s MEASURED) |
| P1 tower pilot | 650M model, 2000 steps x batch16 x seq384 = 12.29M padded tok; primary tower + blank-image arm; shuffled and full val eval-only; extend to 8000 only on partial pass; one named retry only if gate rule says so | 12.3M per arm (0.43 h pure at 8195 tok/s; 0.6-1.0 h with small-seq overhead) | **1.2-2.0 h** for 2 arms; +2.5-4 h if 8000-step extension; cap **8 GPU-h** before stop |
| P2 joint training | 650M multimodal pretrain mix, seq2048, pack1, accum4, 3% image share; first short run 500M tokens = 61,035 steps (61,035 x 8192 tok) | 500M tokens = 16.95 h pure at 8195.65 tok/s; tower adds 0.06% FLOPs at 3% share | **18-20 GPU-h** at +5-15% eager/micro overhead; full 12B-token budget 406.8 h pure, ~430-470 h with overhead (measure first on 500M run) |

Note: GPU0 is currently owned by Phase 0 training; all estimates are for a free solo card and exclude eval/checkpoint disk stalls [MEASURED context/DESIGN]. Abort rule at step 50: measure tok/s, recompute wall; if P1 >3 h/arm, stop and re-plan [DESIGN, inherited].

## 3. Pre-registered gates and kill criteria

**P0 (wiring) gates**
- **G0a bit-identity:** vision-off config has identical `state_dict` keys and fixed-batch logits/loss bitwise equal to the pre-change engine reference; marker-free rows never call tower and leave `vision_tokens` at 0; text-only micro-batch path unchanged. Fail = no P1.
- **G0b causality/refusals:** perturbing any token or pixel after position t leaves logits at <=t unchanged; perturbing an image changes only positions after the image span; exact-one-marker, span-fit, shape and mask refusals raise named `LoudError`s; `vision_tokens` increments by 256 per image row. Fail = no P1.
- **G0c memory/throughput:** measured peak <=14.5 GiB (14.9 GiB usable measured at 600M smoke) for pilot and P2 config; step-50 tok/s recorded and abort/re-plan if P1 >3 h/arm. Fail = reduce seq/accum or kill config.

**P1 (tower pilot, step 2000 pre-registered; val 500 file-disjoint + unseen-font val 500; val128 probe)**
- **G1 mechanism (binding):** teacher-forced answer loss on val128: **shuffled - real >= 1.0 nat AND blank - real >= 1.0 nat**. Reference failures are 0.01, 0.007, -0.00003 nat [MEASURED prior]. TF deltas reported on full val 500 too. Fail at 2000 = **STOP** (no extension; kill native 512²/256 prefix readout; manager chooses strip8 line-crop fallback or cross-attn arm C; do not start P2).
- **G1 exact/CER vs baseline:** greedy answer-span exact@128 >= **30%** partial pass (extend same run to 8000 under original gates; full val500 >= **80%** pass); unseen-font full val exact >= **30%** and CER < **0.40** to beat the v6 specialist plateau (unseen CTC 9.57% / CER 0.434, AR 20.7% / 0.413 [MEASURED]); report CER, length/font buckets, controls: blank-image exact <=2%, shuffled-image exact <=5%. If mechanism passes but exact stays below partial at 8000: readout works, geometry/aux is the limit; next lever is strip geometry, not more steps.
- **G1 survival:** `vision_tokens` == 256 x image rows every step; encoder grad norm >0 every eval; aux patch char accuracy and highlight accuracy reported as diagnostics only (R41's macro char head was ill-posed; do not gate on it).
- **G1 text drift:** text heldout BPB at same eval windows must not worsen by > +0.02 BPB during the pilot (same seq/heldout; pre/post check).

**P2 (joint training, gates read from checkpoint)**
- **G2 text BPB non-regression on the same tokens:** same heldout bin (`data-agentic-special/heldout.bin`), same 16 eval batches x 2048 tokens, same bytes_per_token 2.911783; compare against a text-only twin at matched optimizer tokens/schedule (pre-registered control, not just step 0). Pass: **delta BPB <= +0.01 BPB** (+0.0202 nat/token). Any larger regression kills the mix/share; report both absolute BPB and delta.
- **G3 image-conditioned loss:** end-of-P2 full val 500 answer CE real vs shuffled/blank **>= 1.0 nat** (shuffled and blank), and real answer CE must be below the text-only/blank baseline; fails = kill image mix (rollback to text-only), do not claim multimodal.
- **G4 OCR exact/CER vs baseline:** on file-disjoint val500: pass >=80% exact, partial >=30% exact@128; on unseen-font val500 must beat v6 (9.57% exact, 0.434 CER) and report CER; tesseract unseen 38.7%/0.213 is the external reference, not an internal gate [MEASURED baselines].
- **G5 counters:** `vision_tokens` exact every step; encoder grad >0 at every eval; no eval with zero encoder gradient. Fail = dead encoder, stop.

## 4. Memory and FLOPs accounting at 650M on 16 GB

- Measured base (600M smoke, eager, 8192 tok/step, seq 2048 pack 4): params 649,638,543; static 7 B/param = **4.235 GiB** (weights bf16 1.21, grads 1.21, adamw8bit moments 1.21, EMA 0.61); measured peak **10.061 GiB**; usable 14.9 GiB; headroom **4.839 GiB** [MEASURED `wt-v3/runs/train600m_smoke/summary.json`].
- Training FLOPs: 6NT with N = 649,638,543 = **3.898 GFLOP/token**; measured 8195.65 tok/s = 31.9 TFLOP/s dense-equivalent (35.3% of 90.5 TFLOP/s bf16 peak) [MEASURED summary]. Per image: 256 tokens = 0.998 TFLOP + tower 0.019 TFLOP = **1.017 TFLOP**; 1024 tokens = 3.991 + 0.019 = **4.011 TFLOP**; at 3% image share the tower adds 0.06% total FLOPs [DESIGN arithmetic].
- v1 memory projections (all + tower static 3.15M params x 7 B = 22 MB, weights 6 MiB):
  - P1: 650M, seq384, batch16 = 6144 tok/step (75% of measured tokens/step); tower batch16 activations: uint8 images 12 MiB, patch tensor 24 MiB bf16, mixer/SDPA transients <0.5 GiB; projected peak <= ~11 GiB, gate <=14.5 GiB; measure.
  - P2 v1: seq2048, batch1, pack1, accum4 = 8192 tok/step in four 2048-token micro-forwards; tower runs on 1 image per image micro (<0.1 GiB), text micros unchanged; projected peak ~10.3-10.6 GiB (<= measured 10.061 + tower/data margins), measure and gate <=14.5 GiB.
  - seq4096 upgrade (not v1): accum2, forward 4096 tok/micro; 5 GQA layers add ~4% attention FLOPs/token (4*S*d per query: 52.4 MFLOP/token at 2048 vs 104.9 at 4096 before x3 backprop, 4-8% of 3.898 GFLOP); q/k/v per GQA layer 4096 x 1280 x 2 B x 3 = 31.5 MiB; SDPA flash/mem-efficient avoids S² materialisation; estimated peak ~10.5-11.5 GiB, must be measured in P0/P2 before claiming 4096 [DESIGN arithmetic].
- Inference arithmetic at 650M: GQA KV = 5 layers x 2 (K,V) x 2 kv_heads x 64 x 2 B = **2560 B/token**; 2048 = 5.0 MiB, 4096 = 10.0 MiB, 4M = 9.54 GiB (full KV; windowed 8192 = 20 MiB as in NATIVE-MULTIMODAL §5.3, not v1 scope). KDA state fp32 = 10 layers x 20 heads x 64 x 64 x 4 B = **3.125 MiB**, constant over sequence. Weights bf16 1.21 GiB. Training/inference of 2048-token window fits with >4 GiB headroom; 4M inference is a separate windowed/state-carry design, not claimed by v1 [DESIGN arithmetic].

## 5. Open questions for the manager

1. **Marker id / tokenizer:** use `<|image|>` = 32773 on `tokenizer32k_special.json` (vocab 32774, validator whitelist extended) vs adopt `tokenizer32k_atomic.json` (ids 32773-32777 already planned) and use 32778 (vocab 32779)? Recommendation: 32773 now on the tokenizer `train600m_run.toml` already uses; atomic ids are absent from the corpus and SPECIAL-TOKENS says no dead rows [MEASURED/DESIGN].
2. **Init for P1/P2:** no 650M checkpoint exists on disk today (600M smoke `ckpt.pt` was deleted per its summary; Phase 0 arm a has no retained `.pt`; existing `train/runs/cont_v1_init.pt` is old shape 191M/d768). Should P1 run from random init (labelled from-scratch, weaker test), from the first Phase 0 650M checkpoint, or from a fresh 650M text pretrain? Recommendation: start P1 only from a 650M text checkpoint when one exists; otherwise run it labelled and do not treat failure as mechanism refutation.
3. **Gate-first kill of the 512² page readout:** do you accept that P1 failure kills the native page claim and next spend is strip8 line-crop (measured positive but 9.6-20.7% unseen exact) or cross-attention graft (unmeasured in 650M, breaks stream-only block path)?
4. **Window:** keep seq_len 2048 for v1 (measured config, 12.5% image share) or move to 4096 now (agent composition, +~4% attention FLOPs, untrained RoPE positions, needs seq retrain)? Recommendation: 2048 v1, 4096 after gate.
5. **Tower precision/export:** keep tower bf16 (+6.0 MiB weights, ~3.15M params in bit audit) for v1, or spend P0 on explicit int4/ternary tower integration? Recommendation: bf16 v1 with mandatory accounting; quantise only after P1 passes.
6. **Eager vs graph:** accept `cuda_graph=false` for v1 (trainer refuses graph + accum/mask today; measured eager 8,195.65 tok/s already), or require a fixed-shape captured mixed step before P2? Recommendation: eager v1, measure graph later.
7. **Data scope/licensing:** v1 uses only owned rendered code pages (and owned images as diagnostic), no external natural images; is the Openverse CC0 path needed for v1, or deferred until P1/P2 pass? Recommendation: deferred.
8. **Audio/video:** confirm audio waits until image gates pass (no TTS installed; only DTMF tones runnable zero-shot; 50 tok/s = 180k tok/h), and video stays out of v1 entirely.


## 6. Manager decisions (2026-12-18)

1. Marker: `<|image|>` = 32773 on `tokenizer32k_special.json` (vocab 32774); validator whitelist extended. No tokenizer switch now.
2. Init: P1 tower pilot from random init (mechanism gate, labelled); P2 joint training initialises from the 500M-token text checkpoint, which is retained on disk for that purpose. No old 191M checkpoints reused.
3. Gate-first kill accepted: P1 failure kills the native 512-square page readout claim; the next spend needs a new spec (strip8 line-crop or cross-attention graft), not a retune of this one.
4. Window: seq_len 2048 for v1; 4096 only after the gate.
5. Tower precision: bf16 for v1; quantisation only after P1 passes.
6. Eager for v1 (trainer refusal of graph+accum/mask stands); graph for the mixed step is a later task.
7. Data: owned rendered code pages only for v1; external image corpora (Openverse etc.) deferred until P1/P2 pass.
8. Audio after image gates (50 tok/s, 180k tok/h); video out of v1 entirely.


## Amendment 2026-12-21: image budget up to 4096 tokens

User decision: with the 4M-context target, an image may use up to **4096 stream positions** (0.1% of 4M; 1024 images would fit a 4M stream).

- **Resolution arithmetic.** At 32x32 px per token (patch16 + 2x2 merge): 4096 tokens = **2048x2048 px**; a 2560x1440 desktop = 80x45 = **3600 tokens** (fits whole). At 16x16 px per token (patch16, no merge): 4096 tokens = 1024x1024 px, finer for small text. Pick per-task: merged for pages/desktops, unmerged for OCR crops.
- **Budget is dynamic, not fixed.** 64 (icon) ... 256-512 (default page) ... up to 4096 per image chosen by resolution (and per tile: a large screenshot may be tiled, each tile <= 4096 tokens, tile markers in the stream).
- **Training arms.** Multimodal training rows use seq_len >= 4096 (image + text); the trunk attention over 4096 image tokens costs 16x the 256-token v1 case (4096 x 1.3 GFLOP = ~5.3 TFLOP fwd per full image at 650M).
- **Tower cost.** The 2-layer d=256 pre-merge mixer must use windowed/local attention beyond 1024 patches: full attention over 4096 (unmerged 1024x1024) or 16384 (merged 2048x2048) patches is too expensive; keep the 1024->1280 merge linear as is for the merged path.
- **Gates unchanged**: P1 tower pilot, text-BPB non-regression <= +0.02 (at the new seq_len), memory <= 14.5 GiB, shuffled-real delta >= 1.0 nat.
