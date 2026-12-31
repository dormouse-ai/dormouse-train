# Next model v3: CSA+KDA context, non-stalled shape choice

Date: 2026-12-12. Docs + CPU meta-builds only. No training, no commit.
Supersedes `research/NEXT-MODEL-ARCH-v2.md` (incl. §6 JEPA amendment)
where §5 below says so. Tags: **MEASURED** (file:line or command),
**DECISION** (judgment), **PENDING** (named gate, no measurement yet).

Evidence read this session (all on disk): `NEXT-MODEL-ARCH-v2.md`
(§6: JEPA ON weight 0.1, total 199,615,493, 200M cap retired),
`SCALING-LADDER.md` (600M recommendation §7: 412.4 h bare / 721.7 h at
loops ×1.75, 6.09 GiB as-configured, 12.0B Chinchilla tokens),
`CONTEXT-CSA-HCA.md` (V4 CSA/HCA verified §1, split-layer DECISION §2,
plug-in measurement FAIL §0/§5), `GQA-SHARP.md` (0/4 layers pass sparse
gate, L11 sharp §0/§2), `THREE-BLOCK.md` (shapes built §1, training
NOT MEASURED §3/§6), `NATIVE-MULTIMODAL.md` (1024 tok/img, encoder
1,989,376p §3.2, window 4096 train §4.2, 4M inference §5),
`LOOP-DEQ.md` (**verdict exists at read time**: stability PASS,
accuracy FAIL, §"Gates"/Verdict), `JEPA-FAITHFUL.md` incl. v2 B2
chunked iteration (§"V2 iteration", gates fail :279-294),
`configs/production.toml`, `configs/train138m.toml`,
`configs/three_block_{a,b}.toml`.

## 1. Layer pattern: KDA + CSA + HCA (DECISION)

Repeating period-4 cycle **["kda","kda","csa","hca"]** tiled over the
distinct-layer variants (A12 ×3, C600 ×5); the 3-block looped variant
uses period-3 ["kda","csa","hca"] (§2). Counts: A12 = 6 KDA / 3 CSA /
3 HCA; C600 = 10 / 5 / 5.

Token-starvation answer (owner concern): **KDA layers process every
token, every layer, through their recurrent state** — no selection, no
dropped positions. CSA/HCA layers also receive every token as a query;
only the KV side is compressed (block representatives, not single
tokens). The gist of the full stream is therefore always carried by
the KDA half of the stack even where a compressed layer's KV side is
lossy. This is the CONTEXT-CSA-HCA split-layer plan generalised from
the legacy 4 GQA slots (8 KDA kept, diffuse→HCA, sharp→CSA,
`CONTEXT-CSA-HCA.md:23-28,111-115`) to a repeating cycle.

Role assignment, not copied indices (DECISION): `GQA-SHARP.md` shows
why the two compressed roles differ — diffuse layers (2/5/8:
participation 255–1,200, top-64 mass 0.46–0.62, oracle fails at every
scan) cannot be served by selection at all, so they get **HCA dense
over all latents** (selection error becomes compression error); the
sharp layer (11: participation ~1.6, top-64 mass 1.000, oracle 0.997
at m=8 but mean-selector 0.473) needs a **learned spike scorer**, i.e.
CSA's KL-trained lightning indexer (`GQA-SHARP.md:16-35,90-95,170-189`).
A new model trains CSA/HCA from scratch (learned compressor + indexer
KL warm-up per `CONTEXT-CSA-HCA.md:82-89,345-357`), so sharp/diffuse
behaviour is not inherited from the old checkpoint: the cycle simply
alternates both roles through depth (CSA then HCA within each period)
so the network can place retrieval behaviour at multiple depths,
matching DeepSeek-V4's interleaving (paper-claimed,
`CONTEXT-CSA-HCA.md:78-80`). Plug-in mean-pool HCA on the current
checkpoint FAILS its gate on 4/4 layers (`CONTEXT-CSA-HCA.md:11-21`);
that rejects zero-shot compression, not trained-from-scratch CSA/HCA
(`:300-311,386-394` debt carried in §6).

CSA/HCA parameters (DECISION, from `CONTEXT-CSA-HCA.md` §2/§6):
training window 4096 (carried: CONTEXT §6, NATIVE-MULTIMODAL §4.2);
CSA m=4 (overlapping, stride 4, 2m-token receptive field), indexer
top-k=512 entries, H_I=8 heads × c^I=64; HCA m′=128 non-overlapping
dense; exact sliding window (SWA) 8192 at inference, window-capped at
4096 in training; separate K/V compressed entries per kv head
(2 kv × 64), compressor = learned per-channel softmax-weighted sum
(Z projection shared by K/V, slot bias B) started from mean-pool.

**Training-token accounting (window 4096, last query; arithmetic):**

| layer kind | per-token path | compressed entries in window | keys attended/query |
|---|---|---|---|
| KDA | every token updates+reads recurrent state | n/a (state, chunk 64 exact) | 0 KV keys; whole past via state |
| CSA | every token queries | 4096/4 = 1024 entries, top-512 selected | 512 entries ≈ 512×4 = **2048 source-token equivalents** + SWA exact (≤4096 in-window) |
| HCA | every token queries | 4096/128 = 32 latents, all dense | 32 latents representing 4096 source tokens + SWA exact (≤4096) |

**Decode accounting at T=4M (per query; arithmetic):**

| layer kind | keys/layer | source span represented |
|---|---|---|
| KDA | 0 (state 12×64×64 fp32/head-set, §4) | all 4M via state |
| CSA | 512 selected + 8192 SWA = **8,704** | ≤ 8192 + 4×512 = 10,240 distinct tokens |
| HCA | 31,250 latents (4M/128) + 8192 SWA = **39,442** | all 4M lossily + 8192 exact |

Indexer cost per selection round per CSA layer =
2×(T/4)×H_I×c^I = 1.024 GFLOP at 4M (CONTEXT §4); DECISION reuse
selection over 128-token chunks (CONTEXT §2), i.e. 8.0 MFLOP/token
amortised per CSA layer. Prefill stays chunked/streaming under every
variant; no prefill wall-clock is claimed (CONTEXT §4).

## 2. Shapes at two sizes (MEASURED meta-builds + DECISION overheads)

Method: `DormouseModel` built on the meta device (CPU, no training)
with CSA/HCA slots proxied by GQA — legitimate because the §1 design
keeps separate K/V per kv head at identical projection shapes
(CONTEXT §2), so q/k/v/o counts are unchanged; compressor/indexer
params are then added as the stated DECISION allowance below, not
pretended built. Backbone equations (builder-true):

- MLP/block = 2 SwiGLU (moe_shared=1 + moe_experts=1, `train138m.toml:35-38`)
  × 3·d·d_ffn = **6·d·d_ffn**. Meta-verified steps: A12 +64 d_ffn =
  12·6·768·64 = 3,538,944; B3 +64 = 3·6·1536·64 = 1,769,472;
  C600 +32 = 20·6·1024·32 = 3,932,160 (all diffs reproduced exactly).
- GQA-proxy attn/block (h·64 = d at every chosen shape):
  q d·d + k d·128 + v d·128 + o d·d = **2d² + 256d** (`gqa.py:104-107`).
  KDA attn differs (c_lat=64 bottleneck + conv/gates, `kda.py:126-235`);
  the meta total is authoritative, component splits at d768 in
  `THREE-BLOCK.md:40-48`.
- Factored embed (rank 128, vocab 65536): **128·(65536+d)**
  (`embed.py:44-47`). Norms 2d/block + final d; block-0 int4 −16
  accounted inside the meta count.
- Verification: meta build at 12L/d768/d_ffn3072/vocab65536 =
  **195,545,596**, diff 0 vs v2 base (command in appendix).

Overheads scaled from v2 sums (formulas verified by instantiation at
d768 this session: tape 1,772,544, keystore 197,378, encoder
1,989,376, faithful-JEPA 106,753 — all exact):

| overhead | formula | source |
|---|---|---|
| vision encoder | 1,792,768 + 256·d | `vision_encoder.py:88-104` (fixed mixer/proj + out 256·d) |
| tape | 3d² + 4d | `tape.py:62-66` (key/erase/add d² + shift 3d + mix d) |
| keystore | 257d + 2 | `keystore.py:120-130` (4×64d + gate d+1 + temp 1) |
| faithful JEPA | 139d + 1 | `step_jepa2.py:163-173` (dz=64,K=2; §2 counts it, §5 flips weight) |
| HCA allowance/layer | 128d + 128·128 | Z proj d×128 (Cw=n_kv·64) + slot bias B[128,128] |
| CSA allowance/layer | 128d + 8·128 + 1032d | Z + B[8,128] + indexer (k d×512 + q d×512 + w d×8) |

Loop gates/pass-signals are inside the meta "built" count (built with
the §3 loop config per shape). Totals (target ±2%):

| shape | layers × pattern | d_model (heads×64, kv2) | d_ffn (ratio) | built (meta) | overheads incl. CSA/HCA allow. | **TOTAL** | vs target |
|---|---|---|---|---|---|---|---|
| **A12 density** | 12 × [kda,kda,csa,hca] | 768 (12×64) | 3040 (3.96) | 193,616,220 | 7,085,827 | **200,702,047** | **+0.35%** |
| **B3 looped** | 3 × [kda,csa,hca], passes 8 full-window | 1536 (24×64) | 5952 (3.875) | 188,669,813 | 11,874,051 | **200,543,864** | **+0.27%** |
| **C600 absolute** | 20 × [kda,kda,csa,hca] | 1024 (16×64) | 4320 (4.219) | 587,670,048 | 12,291,843 | **599,961,891** | **−0.006%** |

Overhead splits — A12: encoder 1,989,376 + tape 1,772,544 +
keystore 197,378 + JEPA 106,753 + CSA-allow 2,675,712 (3×891,904) +
HCA-allow 344,064 (3×114,688). B3: 2,185,984 + 7,084,032 + 394,754 +
213,505 + 1,782,784 + 212,992. C600: 2,054,912 + 3,149,824 + 263,170 +
142,337 + 5,944,320 (5×1,188,864) + 737,280 (5×147,456). Excluding
the JEPA line (if §5 flip applied): A12 200,595,294, B3 200,330,359,
C600 599,819,554 — all still in band.

Layer-count status (DECISION/PENDING): 12L-equivalent vs 3-block-looped
is **not decided**. Three-block training is QUEUED, not measured
(`THREE-BLOCK.md:78-85,131-138`: GPU busy, no 800-step BPB curve).
Exact gate (`THREE-BLOCK.md:5-6`): **B within 0.02 BPB of A at 800
steps ⇒ viable backbone; A wins by >0.05 ⇒ 12L stands.** The
0.02–0.05 grey zone has no registered rule; DECISION closure for v3:
adopt B3 only inside the 0.02 band, else A12 — because B3 also changes
the pattern share (KDA 1/3 of distinct blocks vs 1/2), so a grey-zone
result cannot be attributed to looping alone. Caveat: the queued
supervisor arms are the old GQA B (`three_block_b.toml`: kda,kda,gqa,
vocab 32768, seq 2048), not v3-B3 (kda,csa,hca, vocab 65536, seq 4096);
their verdict transfers as loop-vs-depth evidence only — a v3-pattern
B3 rerun is still owed if B wins (DECISION interpretation).

Scale consequences (SCALING-LADDER §2/§3 formulas: 29.10 TFLOP/s
median, C=120N², 8 B/param + 1.62 GiB; loop applications ×2.0 for
passes=3 on half the layers):

| shape | Chinchilla D=20N | hours bare | hours ×2.0 loop apps | train VRAM est. | export MB (2.1667 bp) |
|---|---|---|---|---|---|
| A12 (200.70M) | 4.01B | 46.1 | 92.2 | 3.12 GiB | 54.4 |
| C600 (599.96M) | 12.00B | 412.3 | 824.6 (34.4 d) | 6.09 GiB | 162.5 |

C600 rows match `SCALING-LADDER.md:54,86,105` (their ×1.75 scenario =
721.7 h). 600M is the ladder's recommendation (largest rung whose
wall stays in weeks; density fallback 350M not carried into v3 —
DECISION: non-stalled choice is A12 for density, C600 for absolute).

## 3. Loop integration in shape

| variant | window | passes | layers looped (pattern) | form |
|---|---|---|---|---|
| A12 | middle half [3:9] (frac .25–.75) | 3 fixed, sampling off | hca,kda,kda,csa,hca,kda (3K/1C/2H) | residual+injection, no post-LN |
| C600 | middle half [5:15] | 3 fixed, sampling off | 5K/3C/2H of 10 | same |
| B3 | full [0:3] | sampled 2–8/step (existing keys) | kda,csa,hca every pass | same |

Loop form primary = **residual + input injection + NO post-LN**
MEASURED at proto scale (v2 D2, `LOOP-INJECT.md` iter3: d2 .773/d3
.377 vs post-LN .115/.040; scalar gate-blend and ω harmful). Middle-half
placement remains DECISION, unmeasured for the winning form (v2 D3).
Production-wiring gap carried as P2: shipped residual loop blends
`h+beta(Window(h)−h)` + anchor-mix, not the proto's literal per-pass
`h+x` (`THREE-BLOCK.md:68-70`, v2 D2) — verify before trusting §3.

**DEQ verdict (MEASURED, exists at read time): FAIL on accuracy.**
Damped fixed-point form is stable (state RMS ratio 1.12 over 128
passes, input-dependent fixed point) but chance at every pass count
(d3 .032–.040); gate overall FAIL, equal-params FAIL vs DEEPWIDE,
PASS-depth-eq only vacuously at chance (`LOOP-DEQ.md:180-186,228-241`,
seed 0 only). DECISION: DEQ damping is **not adopted** in v3; loops
promote at the trained pass count (v2 D4), no per-pass tables that
extrapolate, no ω. *(Superseded v3.1 §7: loops not in pretrain base.)*

## 4. Context claim v3 (4M)

Formulas (CONTEXT-CSA-HCA §3/§4 arithmetic, scaled to v3 shapes;
KV/token/layer bf16 = 2·n_kv·64·2·2B = 512 B at n_kv=2, both shapes):

- KDA state/layer = heads·64·64·4 B fp32. SWA/layer = 8192·512 B.
- HCA/layer = (T/128)·512 B bf16 (fp8 = half). CSA KV/layer =
  (T/4)·256 B fp8. CSA indexer keys/layer = (T/4)·64 B fp8
  (CONTEXT §3 formula; see caveat). Workspace/layer = 512·512 B.
- Decode core MFLOP/token = Σ_compressed 4·heads·64·keys/layer
  (CONTEXT §4 convention), + indexer scan amortised /128.

| tier @T=4M | A12 (6K/3C/3H, heads12) | C600 (10K/5C/5H, heads16) |
|---|---:|---:|
| KDA state (VRAM) | 1.12 MiB | 2.50 MiB |
| SWA 8192 bf16 (VRAM) | 24.0 MiB | 40.0 MiB |
| HCA latents bf16 (VRAM) / fp8 | 45.8 / 22.9 MiB | 76.3 / 38.1 MiB |
| CSA KV fp8 (RAM/disk) | 732.4 MiB | 1,220.7 MiB |
| CSA indexer keys fp8 64B/entry (RAM/disk) | 183.1 MiB | 305.2 MiB |
| selected workspace (VRAM) | 0.75 MiB | 1.25 MiB |
| VRAM-resident total (bf16 weights+HCA+SWA+KDA+ws) | **0.477 GB** | **1.326 GB** |
| decode core (excl. indexer scan) | 443.7 MFLOP/tok | 986.0 MFLOP/tok |
| + indexer amortised /128 (per-token selection: ×128) | 24.0 (3,072) MFLOP/tok | 40.0 (5,120) MFLOP/tok |

Caveats, load-bearing: (1) indexer-key storage uses CONTEXT §3's
64 B/entry formula; a literal H_I×c^I=512 B/entry store is 8× larger
(488 MiB/layer at A12 heads) — P2 must pin the stored key shape
before any RAM-tier claim beyond VRAM. (2) fp8 CSA/HCA storage error
is unmeasured (CONTEXT §7); bf16 rows are the no-assumption ledger.
(3) Exact attention past the trained 4096 RoPE range is unverified;
the 8192 window already doubles it.

**The one scoped sentence (use verbatim):** *"4M-token stream
processing at ~0.48 GB VRAM on the density shape: KDA recurrent state
(1.12 MiB, fp32) and an exact 8,192-token sliding window stay resident
with dense HCA latents (45.8 MiB bf16 at 4M), CSA compressed KV and
indexer keys live fp8 off-GPU (915.5 MiB at 4M), and no exact
attention beyond the trained 4,096-token RoPE range is claimed until
a needle gate passes on a compression-trained checkpoint."*

## 5. Config/key deltas vs v2 (only changes)

| # | delta | status |
|---|---|---|
| 1 | `seq_len` 2048 → **4096** (train window; RoPE max_seq follows) | DECISION carried (CONTEXT §6, NATIVE §4.2) |
| 2 | `attn_pattern` ["kda","kda","gqa"] → ["kda","kda","csa","hca"] (A12/C600); B3 ["kda","csa","hca"] | DECISION §1; **kinds do not exist in builder — P2 below** |
| 3 | New keys needed (none exist): `csa_m=4`, `hca_m=128`, `csa_topk=512`, `swa_window=8192`, `indexer_heads=8`, `indexer_dim=64` (names DECISION) | P2 |
| 4 | `vocab=65536` unchanged conditional (v2 D8 final-mix gate), but validator rejects it today: vocab set {32768,32773,257} at `config_validate.py:406-412` (meta-builds bypass `validate()`) | P2 extend gate with 64k tokenizer |
| 5 | `step_jepa_weight` 0.1 → **0** (flip): §6's own flip condition is now triggered — faithful gate fails and B2 chunked iteration fails both gates (gold d6 best 0.109 vs 0.70; predicted d6 0.030–0.042) `JEPA-FAITHFUL.md:279-294`. Reason is measured gate failure, never param count. Totals in §2 still count the JEPA line as reserved *(superseded v3.1 §7: removed)*; keeping ON requires an explicit owner waiver recorded in the launch journal | MEASURED fail + DECISION flip |
| 6 | Loop keys unchanged for A12/C600 (passes=3, frac .25/.75, sampling off, no ω, no DEQ keys); B3 uses existing `three_block_b.toml` keys (passes=8 sampled, full window) *(superseded v3.1 §7 for pretrain: loops off by default, SFT/research only)* | MEASURED form / PENDING placement |
| 7 | Token budgets: A12 4.01B, C600 12.00B Chinchilla (20N at §2 totals); v2's 3.83B superseded. Data mix/shares carried from v2 D10 + SCALING §6 caps (chat/agent reallocated to web at 600M) | DECISION carried |
| 8 | Required counters add (names DECISION): `csa_indexer_selects`, `csa_kl_loss`, `hca_latents_written`, `swa_window_tokens`; under MissingReport discipline from step 0 | P2 wiring |
| 9 | Pre-existing builder refusals carried, not silently combined: keystore refuses `loop_passes>1` (`model.py:361-377`); vision refuses keystore in validators (NATIVE §1.1); faithful JEPA refuses loops/keystore/vision/factored-embed (`step_jepa2.py:127-154`) and is not wired into `DormouseModel` — `step_jepa_weight>0` builds only the bolt-on head (`model.py:409-414`) | P2 (lift refusal or launch one-mechanism-off) |

**P2 implementation debt — CSA/HCA kinds do not exist in the train
builder** (verified: `ATTENTION_KINDS = ("gqa","kda","parallax")`
`config.py:38`; `expand_pattern` rejects unknown kinds
`config.py:647-659`; `Block` dispatches kda-else-GQA
`model/block.py:119-158`; grep `csa|hca` over `train/src` = 0 hits;
CSA/HCA-named code exists only in sibling `app/` worktrees, not
importable here). Exact files to touch:

- `src/dormouse_train/config.py` — add "csa"/"hca" to `ATTENTION_KINDS`
  (:38), new ModelConfig fields beside `attn_pattern`/`c_lat` (:321-329).
- `src/dormouse_train/config_load.py` — parse new keys (pattern parse
  at :244-246 is the template).
- `src/dormouse_train/config_validate.py` — vocab gate (:406-412);
  geometry validators (seq%hca_m, window%kda_chunk, topk ≤ entries).
- `src/dormouse_train/model/block.py` — kind dispatch (:137-158),
  `is_gqa` loop-KV semantics (:136).
- new `src/dormouse_train/model/csa_hca.py` — compressor + indexer +
  compressed core (one public class per module or `__concepts__`).
- `src/dormouse_train/model/model_loss.py` — indexer KL aux loss
  (dense teacher, detached indexer input; CONTEXT §6 design).
- `src/dormouse_train/model/decode.py` — SWA ring + HCA latent append
  + CSA plane/indexer selection (today's pool is sized `max_seq`,
  NATIVE §5.3).
- `src/dormouse_train/train/resume.py` — add new keys to resume
  identity beside `attn_pattern` (:72).
- `src/dormouse_train/train/graph.py` (+ validate graph refusals) —
  fixed-shape capture is train-window only; decode selection outside
  the captured graph (CONTEXT §6).

## 6. Blockers (what settles each, in order)

| blocker | status | settles it |
|---|---|---|
| Three-block 3-seed confirmation | **CONFIRM PENDING** — screening B ahead (B 2.9977 vs A 3.2705 @800, `runs/threeblock_b/run.jsonl:903`, `runs/threeblock_a/run.jsonl:810`); backbone NOT flipped | 3-seed agent (running) @800; gate §2 / `THREE-BLOCK.md:5-6` (B within 0.02 ⇒ viable; A by >0.05 ⇒ 12L stands) |
| FFN delta C verdict | **PENDING** — widened-dense B beats MoE A by 0.4975 @800; C ternarized (50.54 MB) untrained (`MOE-VS-DELTA.md:217,251-254,275-286`) | C train @800: C beats B 3.1078 and fits ⇒ delta, else B stands (`MOE-VS-DELTA.md:293-294`) |
| fp4-dw 2000-step gate | **PENDING** — dw unit fix proven, no cliff @500 (`SPEED-100K.md:612-616,633-640,665-674`) | ≥2000-step paired run averaging eval noise (`SPEED-100K.md:671-673`); no `fp4fast` promotion until then |
| Multimodal learning gate | **FAILED at smoke budget** — 2000 steps exact_val 0.0 both arms (`runs/vision-smoke/results.json:103,196`), encoder grads >0 (`:104,197`) | checkpoint-init / longer / curriculum variant passes B≥80% gate (`NATIVE-MULTIMODAL.md:442-460`) before pretrain inclusion |
| Tape content-vs-shift second seed | **PENDING** — reverse 200/200 confounded by seed + cells (`TAPE-PROD.md:79-84`) | second-seed reverse arm; flag experimental until then |
| CSA/HCA trained quality | **PENDING** — no compression-trained checkpoint exists; plug-in FAIL only (`CONTEXT-CSA-HCA.md:386-394`) | indexer-only KL warm-up measurement, then short compression-in-loop run re-running §5 protocol |
| CSA/HCA builder kinds | **PENDING P2** (§5 file list) | implementation + counters + causality bit-identity test |
| Vocab 65536 validator + final-mix fertility gate | **PENDING** (v2 D8 gate unchanged) | tokenizer retrain gate; validator extension |
| TSCT rank 3-seed, IVF GPU wall | carried from v2 §4 | unchanged |

## 7. Amendment v3.1 (2026-12-12): measured verdicts applied

Supersedes §2/§3/§5/§6 where they conflict; originals kept as record.
D-numbers are v2 decisions (`NEXT-MODEL-ARCH-v2.md` §1). Closed
blockers removed from §6 (DEQ accuracy FAIL, JEPA line, tape in-model
test in production form, loop wiring as a pretrain blocker — wiring
check remains owed for the SFT/research arm only, §3); pending
confirmations added above. Remaining blockers: **9**.

**D1 FFN — OLD:** base shape = 2 SwiGLU/block via MoE 1+1 (§2 MLP equation).
**NEW:** base FFN = **widened dense** (single SwiGLU 6144 @191M shape),
pending delta-C verdict; MoE removed from base-shape discussion.
Evidence: B beats A by 0.4975 BPB@800 (`MOE-VS-DELTA.md:214-217`); A
router grad exactly 0 (`MOE-VS-DELTA.md:20-25`); C ternarized 50.54 MB,
B stands unless C beats 3.1078 @800 (`:251-254,293-294`); C pending
training (`:275-286`). Swap is param-neutral in band (arm B −9,260
vs A @191M, `MOE-VS-DELTA.md:98`).

**D2/D3 loops — OLD:** residual+injection+no-post-LN, passes=3
middle-half, "loops promote at the trained pass count" (§3, §5 row 6).
**NEW:** loops **NOT in pretrain base by default**; fixed-6 B-none
remains **SFT/research arm only**; no "promote at trained passes"
pretrain claim. Evidence: real-text arbiter REJECTED for pretrain —
LOOP BPB 1.753 journal / 1.938 ckpt vs DEEP 1.566
(`LOOP-REALTEXT.md:89-93,153-160`); pass curve degrades past P2
(P4 3.12 → P32 5.87, `:119-130`); state RMS 4.4→120.7 (`:137-149`).
Fixed-6 B-none proto form: `LOOP-INJECT.md:488-490`.

**D5 JEPA — OLD:** weight 0 flip triggered, params "still count the
JEPA line as reserved" (§5 row 5); v2.1 default was weight 0.1 ON
(`NEXT-MODEL-ARCH-v2.md:233-247`).
**NEW:** weight **0**, JEPA params **removed** (not reserved); line closed.
Evidence: v2 chunked gates fail (`JEPA-FAITHFUL.md:281-285`); v3
isolation pred d6 0.037/0.048 (`:373-385,400-406`); v4 curriculum
pred d6 0.083/0.068, verdict stop the JEPA line (`:501-518`). Flip
condition (v2.1) met on measured gate failure, never param count.
Param arithmetic (JEPA removed, §2 overhead splits): A12
200,702,047 − 106,753 = **200,595,294** (+0.30%); B3 200,543,864 −
213,505 = **200,330,359** (+0.17%); C600 599,961,891 − 142,337 =
**599,819,554** (−0.03%). All still in ±2% band; Chinchilla unchanged
rounded (A12 4.01B, C600 12.00B).

**D6 tape — OLD:** content tape behind flag; in-model learning test PENDING.
**NEW:** tape = **in-distribution working memory only**; flag stays
**experimental**; no pretrain-default claim. Evidence: learns
copy/reverse in-distribution at full scale (exact ≥196/200 @16/32
content arms, `TAPE-PROD.md:74-76`); copy exact ties shift/attention,
ablation no-op on copy (`:29-32,45-46,64-69`); reverse content exact
200/200 vs shift 3/9 but confounded by seed + cells (`:31-32,78-84`);
extrapolation exact 0/200 @64 every arm (`:34`).

**D11 multimodal — OLD:** encoder seam + count; decisive smoke designed, not run.
**NEW:** seam **integrated+tested**, learning gate **FAILED at smoke
budget**; pretrain inclusion requires the next named lever to pass;
1024 tok/img design kept. Evidence: 2000 steps, exact_val 0.0 arms B
and A (`runs/vision-smoke/results.json:12,20,103,113,196`); encoder
grads nonzero (`:104,197`), so not a dead encoder. Gate was B≥80%
(`NATIVE-MULTIMODAL.md:457-460`). Next lever: checkpoint-init variant
(`NATIVE-MULTIMODAL.md:442-448`; run smoke was from-scratch small
stack, `tools/vision_smoke.py:13-14`) or longer/curriculum arm — must
pass the ≥80% gate before pretrain inclusion.

**Three-block — OLD:** NOT MEASURED, queued (§2, §6).
**NEW:** screening **B ahead** (B 2.9977 vs A 3.2705 @800,
`runs/threeblock_b/run.jsonl:903`, `runs/threeblock_a/run.jsonl:810`)
— **CONFIRM PENDING**, backbone NOT flipped. Gate: 3-seed @800
confirmation (running agent) under `THREE-BLOCK.md:5-6` thresholds;
v3-pattern (csa/hca, 64k, seq4096) B3 rerun still owed if B wins (§2).

**Speed (fp4) — OLD:** no fp4fast promotion; gates unmeasured.
**NEW:** fp4-dw = **candidate**, 2000-step gate PENDING; dx+graph
**refused at load**; no fp4fast promotion until the gate. Evidence:
dw scale-grad rel err median 0.278→0.0044 iid n=20
(`SPEED-100K.md:612-614`); no cliff @500, pre-fix onset 359
(`:633-640,665-667`); Δeval@499 ≤0.02 gate not met (+0.063), ≥2000-step
paired run named next (`:641-650,668-674`); dx/both under graph
segfaults in cuGraphLaunch and is refused at load (`:307-314,332-341`).

**Sparse context — no change.** GQA sharpness 0/4 pass
(`GQA-SHARP.md:178-179`); CSA/HCA trained-from-scratch stands as
design debt (§1). The scoped 4M sentence in §4 is kept **verbatim**.

## Appendix: commands (CPU/meta, this session)

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= .venv/bin/python /tmp/opencode/v3_shape.py    # grid + v2-backbone verification (diff 0)
CUDA_VISIBLE_DEVICES= .venv/bin/python /tmp/opencode/v3_refine.py   # A12/C600 refine + 4M ledgers
# B3 d_ffn5952 confirm: inline DormouseModel meta-build, built=188,669,813 (see §2)
```

Scripts in `/tmp/opencode/` (scratch, not committed). No `src/`,
config, or checkpoint files modified; this doc is the only repo write.
