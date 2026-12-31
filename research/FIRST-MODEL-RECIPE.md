# First-model recipe: consolidated from measured verdicts

Date: 2026-12-12. Docs/CPU only; no training launched by this document.
Tags: **MEASURED** (cited file:line, journal, or this session's meta-build),
**ESTIMATE** (formula shown), **DECISION** (judgment, binding if adopted),
**UNKNOWN** (absent fact + the measurement that fills it). No claim below
goes beyond the cited docs; where docs conflict, the later measured verdict
wins and the conflict is stated.

Evidence read: `NEXT-MODEL-ARCH-v3.md` incl. v3.1 §7, `STACK.md`,
`SCALING-LADDER.md`, `STABLE-SCALE.md`, `BEST-DATA.md`,
`TOKENIZER-64K-DECISION.md`, `TOKENIZER-FINALMIX.md`, `TRAIN-UNDERSTANDING.md`,
`EFFICIENCY-BUDGET.md`, `SPEED-100K.md` (dw sections), `MOE3B.md`,
`MOE-VS-DELTA.md`, `THREE-BLOCK.md` (incl. §7 confirm), `NATIVE-MULTIMODAL.md`,
`runs/vision-smoke/results.json`, `LOOP-REALTEXT.md`, `JEPA-FAITHFUL.md`,
`TAPE-PROD.md`, `GQA-SHARP.md`, `INFINITE-CONTEXT.md`, `NEXT-MODEL-GATES.md`,
`AA-TOP1.md`, `configs/train138m.toml`, `configs/first600m_smoke.toml`,
`configs/sft_posttrain_fix3.toml`. Meta-builds this session (CPU, meta device,
`tools/stable_scale_check.py` cfg accounting, `hi_precision_blocks=1`):
C600@64k = 612,208,334 total / 603,623,118 non-embed; C3B@64k =
2,859,840,996 / 2,851,190,244; A12-widened@64k = 195,536,336. The 32k C600
rebuild (608,014,030) reproduces `STABLE-SCALE.md:57` (608,014,042) minus the
12 block-0 int4 scale params, validating the accounting.

## 1. Shape decision (defaults when a pending gate fails)

| Mechanism | Default in v1 pretrain | Evidence / gate |
|---|---|---|
| Backbone depth | **18 distinct layers, no looping** (12L-stands verdict scaled to the 600M candidate) | Three-block 3-seed CONFIRM landed after v3 §7 was written: A mean BPB@800 3.3646 vs B 4.4496, diff +1.0850 > 0.05 ⇒ "12L stands" (`THREE-BLOCK.md:175-178`). Divergence-driven caveat, stated not hidden: B seed2 exploded ~step 500 (max loss 29671.9 @534); excluding it B-s0/s1 beats A by 0.1333 (`THREE-BLOCK.md:179-186`). Default still stands: a backbone that diverged 1/3 seeds at width 1536 is not launchable, and B wall ~4× A (`:185-186`). |
| FFN | **Single widened dense SwiGLU** (`moe_experts=0`, one FFN/block) | Widened dense B beats MoE-1+1 A by 0.4975 BPB@800 (3.1078 vs 3.6053) (`MOE-VS-DELTA.md:212-217`); delta-C measured on GPU1: 3.5774, loses to B by 0.4697 ⇒ "B stands" (`MOE-VS-DELTA.md:321-336`). Delta-C is **closed**, not pending. MoE only via the unmeasured isoFLOP pilot (`MOE3B.md:11-14,186`). |
| Loops | **OFF** (`loop_passes=1`) | Real-text arbiter REJECTED: LOOP 1.753 journal / 1.938 ckpt vs DEEP 1.566 BPB, pass curve degrades past P2, state RMS 4.4→120.7 (`LOOP-REALTEXT.md:89-93,119-149,151-160`); v3.1 D2/D3 (`NEXT-MODEL-ARCH-v3.md:312-320`). Fixed-6 B-none stays SFT/research only. |
| JEPA | **weight 0, params removed** | Faithful gates fail three times: v2 chunked pred d6 0.030–0.042 (`JEPA-FAITHFUL.md:281-285`), v3 isolation 0.037/0.048 (`:373-385,400-406`), v4 curriculum 0.083/0.068, verdict "stop the JEPA line" (`:501-518`); v3.1 D5 (`NEXT-MODEL-ARCH-v3.md:322-334`). |
| Tape | **OFF pretrain** (`tape_cells=0` explicit) | In-distribution only: copy exact ties shift (196 vs 199) and zero-read ablation is a no-op on copy; reverse 200/200 vs 3/9 confounded by seed+cells (`TAPE-PROD.md:29-34,45-49,74-84`); v3.1 D6 (`NEXT-MODEL-ARCH-v3.md:336-343`). Second-seed reverse arm still owed before any content claim. |
| IVF keystore | **OFF v1** (`keystore_bits=0` explicit) | Recall proven offline (1.000 @3.79% scan, p=64, `STACK.md:35` via `PYRAMID-IVF.md`) and a −0.0216 BPB pretrain win was measured at 138M scale (`KEYSTORE-PRETRAIN-WINS.md:3,12`), but the GPU wall is UNKNOWN (NumPy p=64 1.518s vs exact GEMM 0.240s, `STACK.md:35`) and no C600-shape config enables it measured. Branch: a C600 smoke config with `keystore_bits>0, search=ivf` showing tok/s ≥0.9× off-arm and BPB@800 ≤ off-arm flips this ON before launch; absent that, OFF. |
| Multimodal | **Encoder OFF v1**; stage-2 arm defined (§5 note) | Smoke gate FAILED: 2000 steps, exact_val 0.0 both arms, encoder grads >0 (`runs/vision-smoke/results.json:103-104,196-197`); gate was B≥80% (`NATIVE-MULTIMODAL.md:457-460` via v3.1 D11 `NEXT-MODEL-ARCH-v3.md:345-354`). The run was from-scratch at 32k, not the checkpoint-init lever (`:351-354`). |
| Sparse GQA selection | **OFF** (window-only) | 0/4 layers pass the sharpness gate under both RoPE continuations; oracle fails L2/5/8 at every m (`GQA-SHARP.md:12-18,177-189`). CSA/HCA from scratch remains design debt: kinds do not exist in the builder (`NEXT-MODEL-ARCH-v3.md:251-256`). |
| fp4-dw backward | **OFF at launch** (`lowbit_backward` absent ⇒ "off") | 2000-step paired gate FAILS the literal \|Δeval@1999\|≤0.02: Δeval = −0.1738 loss / −0.0690 BPB (dw-better direction, ctrl excursion @999–1199 contaminates the pair); no dw cliff in 2000 steps; dw slower on GPU1 (13,873 vs 15,342 tok/s) (`SPEED-100K.md:692-695,701-746`). Unit fix proven (rel err median 0.278→0.0044, `:612-616`). Branch: ON only if a rerun with larger `eval_batches` (less noisy eval) passes \|Δeval\|≤0.02. `configs/first600m_smoke.toml:51` sets `"dw"` for speed measurement; that is a probe, not promotion. dx/both stay refused under graph (`NEXT-MODEL-ARCH-v3.md:369-370`). |
| TSCT FFN rank | **OFF** (`ffn_tsct_rank=0`) | Dead under MoE, tie at rank 128/256/512 is 1-seed screening (`STACK.md:29` via `RANK-CHOICE.md`). |

**Pending confirmations explicitly carried** (each with its v1 default above):
three-block (RESOLVED by confirm §7 → distinct layers; listed because v3 §7
text still says PENDING — superseded), delta-C (RESOLVED fail → dense B),
dw 2000-step gate (FAIL literal → OFF), multimodal lever (FAIL smoke → OFF +
stage-2 arm), tape second seed (→ OFF), width-sweep muP slope (§3 below),
CSA/HCA builder kinds (not in v1 shape), vocab-65536 validator (blocker, §7),
dedup A/B (§2 branch), text-fact compositional eval build (§5), `.scale`
positivity clamp absent (`STABLE-SCALE.md:75` axis 7 — canary: journal
min/max scale, abort on sign crossing).

## 2. Size and tokens

Primary shape (DECISION, launchable in today's builder): the STABLE-SCALE
600M candidate — L18, d1536, heads 24×64, kv2, d_ffn 6144, pattern
`["kda","kda","gqa"]`, `embed_rank=128`, ternary QAT, block-0 int4
(`STABLE-SCALE.md:57`; single dense FFN confirmed by `tools/stable_scale_check.py`
cfg default `moe_experts=0` and `configs/first600m_smoke.toml:6-11`).
At the adopted 64k vocab: **612,208,334 params built** (MEASURED meta-build
this session; +4,194,304 vs the 32k candidate = 32,768 rows × rank 128,
formula `NEXT-MODEL-ARCH-v3.md:108`). The v3 C600 shape (599,819,554,
`NEXT-MODEL-ARCH-v3.md:330-334`) is NOT the launch shape: it assumes CSA/HCA
kinds that do not exist and the superseded 2-FFN MoE form.

| Tier | Tokens D | Steps @8192 | GPU0 5070Ti (29.10 TFLOP/s MEASURED) | GPU1 5060Ti (ESTIMATE 17.62 TFLOP/s¹) | 1×H100 rented (ESTIMATE²) |
|---|---:|---:|---|---|---|
| Chinchilla 20N (exact N) | 12,244,166,680 | 1,494,650 | 429.3 h (17.9 d) | 709.0 h (29.5 d) | 31.6 h @395.6 TF/s → $85–166 |
| Chinchilla (nominal 600M) | 12,000,000,000 | 1,464,844 | 412.4 h (17.2 d) | 681.0 h | 30.3 h → $82–160 |
| Reduced, fit-to-data (BEST-DATA §4 table verbatim) | 3,830,000,000 | 467,530 | 134.3 h (5.6 d) | 221.8 h | 9.9 h → $27–52 |

¹ GPU1 rate ESTIMATE: 6·191,351,292·15,342 tok/s = 17.62 TFLOP/s from the
GPU1 ctrl arm median (`SPEED-100K.md:694`); GPU1 tok/s are not comparable to
GPU0 (`MOE-VS-DELTA.md:298-299`). ² H100 ESTIMATE: peak 989 TFLOP/s
(spec-sheet), MFU 40% central ⇒ 395.6 TFLOP/s effective, prices VERIFIED
RunPod Community $2.69/hr / Secure $4.39 / Clusters $5.27 (`AA-TOP1.md:151-162`);
range at MFU 33–50% widens hours ×0.8–1.21. TOP3B's alternative assumption
(300 TFLOP/s effective, `TOP3B.md:165-167`) gives 41.6 h / $112–219 for the
exact-Chinchilla tier. MFU transfer to this stack on H100 is UNMEASURED —
measurement that fills it: the P10 1200-step smoke (`configs/first600m_smoke.toml`)
run once on each target device.
Formulas: C=6·N·D; hours=C/(TFLOP/s·10¹²)/3600; tok/s=TFLOP/s/(6N) =
7,922 tok/s on GPU0 at N=612,208,334 (ESTIMATE from the MEASURED 29.10
TFLOP/s median, `SCALING-LADDER.md:13-14`; ladder's own 600M row: 8,083 tok/s,
412.4 h bare, 6.09 GiB, `SCALING-LADDER.md:54,86`). At exact N: VRAM
ESTIMATE 6.18 GiB as-configured (8 B/param + 1.62 GiB overhead formula,
`SCALING-LADDER.md:71-81`); checkpoint ≈3.68 GB/file (6.012 B/param MEASURED,
`SCALING-LADDER.md:15`); export ≈166 MB (612.2M×2.1667/8 ESTIMATE,
`SCALING-LADDER.md:97-99`) ⇒ `max_file_mb` must not stay 90.

**DECISION:** launch Chinchilla tier if the §2 data build completes; the
reduced 3.83B tier is the pre-registered fallback (never backfill with a
second epoch, `BEST-DATA.md:323`). At 600M the reduced tier is 6.3 tok/param
— undertrained vs Chinchilla; ladder central BPB projection @600M/12B is
0.698 (range 0.566–0.698, ESTIMATE extrapolation, `SCALING-LADDER.md:136-154`).

**Stretch ≤3B-non-embedding shape arithmetic:** STABLE 3B candidate
L48/d2048/d_ffn8192 = 2,855,646,704 @32k (`STABLE-SCALE.md:58`). At 64k:
total **2,859,840,996**, non-embedding **2,851,190,244 ≤ 3.0B** (MEASURED
meta-build this session); factored embed+head = 128·(65,536+2048) =
8,650,752 (8.65M; the 8.72M figure in the task brief does not reproduce —
formula `embed.py:44-47` via `NEXT-MODEL-ARCH-v3.md:108`). Both total and
non-emb satisfy ≤3B. Cost ESTIMATE: 60B Chinchilla tokens, C=1.03e21 ⇒
9,828 h GPU0 (410 d) or 723 h on 1×H100 @395.6 TF/s ($1,945–3,810). This is
a stretch goal only; monolithic 3B needs a rented 80GB card (23.05 GiB
states for the MoE variant, `MOE3B.md:10,82-92`).

## 3. Data pipeline (in order)

Mix at 600M (scaled shares, `SCALING-LADDER.md:164-170`): web+math 72%
(≈8.81B), code 18% (≈2.20B), chat capped at the Smol-SmolTalk unique pool
(~450–530M tok ESTIMATE, `BEST-DATA.md:191`), agent =
min(4% seen, 4× effective-unique pool) (gate `BEST-DATA.md:257-258`), all
freed tokens to FineWeb-Edu. Never a second epoch on web/code.

1. **Owned rows first (no network).** Byte files on
   `/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-bytes-final/*.bytes`
   (10,148,988,322 B total, 9 files, `BEST-DATA.md:41`), split on `\x00`:
   dclm row, stack-dedup (489.0M tok), Nemotron-CC-Math (503.6M pool),
   OpenMathReasoning (148.9M), OpenR1 (33.3M), wikipedia (258.0M),
   smollm-corpus (169.0M). Exclude hard15 `synth` (provenance UNKNOWN,
   `BEST-DATA.md:52-53`) and `fw2_rus` (English-priority, `:54-55`).
   Pick hard15-v1 rows; v1/v2/v3 overlap, never summed (`:50-51`).
2. **Streams.** FineWeb-Edu `HuggingFaceFW/fineweb-edu` score≥3 (sha prefix
   `87f09149ef47`, resolve full sha at freeze, `BEST-DATA.md:141`);
   DCLM-baseline (access FAILED unauthenticated 401 once, `:151-152` ⇒
   fallback FineWeb-Edu 1,100M→1,563.4M at 191M scale, `:318`); StarCoderData
   `bigcode/starcoderdata` per-language shards (gated-auto; FINALMIX probe
   got 401 unauthenticated, `TOKENIZER-FINALMIX.md:21-23` ⇒ fallback owned
   stack-dedup slice only, code 18%→12.8% reallocated, `BEST-DATA.md:319`);
   Smol-SmolTalk `HuggingFaceTB/smol-smoltalk` (971 MB file, Apache-2.0,
   `:191-201`). Order by value: owned → FineWeb-Edu → chat → top-ups (`:323`).
3. **Dedup branch (both must work).** Branch A (default): exact sha256 dedup
   + `MinHashDeduper` per-source then cross-source vs owned+heldout
   (`BEST-DATA.md:285-296`; signature cost MEASURED 2.8ms/3k-char doc,
   cross-source merge UNKNOWN `:294-296,417-418`). Branch B (if the dedup
   A/B fails — the ×1.52 claim is UNVERIFIED, `EFFICIENCY-BUDGET.md:71`,
   decided by the ≤0.16 GPU-h paired test `EFFICIENCY-BUDGET.md:211-216`):
   raw+filter recipe = upstream filters only (FW-Edu classifier, DCLM
   Bloom+fastText, Stack dedup) + exact dedup, no cross-source MinHash;
   token counts unchanged because every row is sized on unique upstream
   pools. Agent gate fires in both branches.
4. **Tokenizer (before any corpus encode).** Variant B adopted:
   base 65,524 + 12 markers incl. `<|video|>`/`<|audio|>`/`<|image|>` at
   65524–65526, token-identical to A (+6 tok on 5.46M), final-mix gate
   PASSED at sample scale: −11.25% tokens vs shipped 32k ≥10.0%
   (`TOKENIZER-FINALMIX.md:8-13,54-56,79-83`). Production retrain at full
   final-mix scale (RU at final-mix proportions, `:71-75`) is still owed
   before encoding; the sample candidate sha is not the production sha.
   Re-encode ESTIMATE (formulas from MEASURED rates: single-string
   225,003 tok/s, batch 744k–1.60M tok/s, `TOKENIZER-64K-DECISION.md:234-248`,
   `TOKENIZER-FINALMIX.md:53-55`): 12.24B new tokens = 15.1 h single-string,
   **2.1–4.6 h sharded batch**. Bin = 24.5 GB uint16 on /mnt (stream-delete
   raw shards, peak temp cap 2 GB, `BEST-DATA.md:335-336`).
5. **Compositional eval splits built BEFORE training** (disjoint by tuple,
   not doc; `TRAIN-UNDERSTANDING.md:149-161`):
   - Math: hold out (template × name × number-set × op-sequence) combos;
     train depths ≤3, test exact-match at depths 6/8.
   - Agent: hold out (file-type × operation × leaf/template) cells from the
     288 tasks (238 train / 50 heldout identities, 8 families,
     `BEST-DATA.md:80-83`); per-family ≥2M effective-unique or share cut (`:259-267`).
   - Text facts: Wikipedia (entity × relation) cluster holdout — **PENDING
     build** (`TRAIN-UNDERSTANDING.md:160`); UNKNOWN until built from the
     owned 258.0M-tok row. Measurement that fills it: the §3.3 build itself.
   - Random base heldout ~8M tokens from the same pools, per-source
     bytes/token in manifest (`BEST-DATA.md:269-274`).
6. **Counterfactual transforms: budget 0 in pretrain-main** until gate A-0
   (parser recomputes ≥99% of a 10k-doc audit sample) passes; caps then
   ≤1% main / ≤5% anneal (`TRAIN-UNDERSTANDING.md:124-138`). Safe coverage
   today is UNMEASURED outside SFT oracle slices.

## 4. Training config

Draft TOML (train138m skeleton; every changed key listed below the draft):

```toml
[model]
layers = 18            # 12 -> 18 (600M candidate)
d_model = 1536         # 768 -> 1536
n_heads = 24           # 12 -> 24 (1536/64)
n_kv_heads = 2
head_dim = 64
d_ffn = 6144           # single dense FFN; was 2x3072 via moe 1+1
vocab = 65536          # 32768 -> 65536 (tokenizer B; validator P2, §7)
seq_len = 2048         # unchanged: every measured run; see decision note
attn_pattern = ["kda", "kda", "gqa"]
c_lat = 64
kda_chunk = 64
weight_qat = "ternary_native"
lowbit_mode = "nvfp4"
# lowbit_backward absent = "off" (dw gate failed literal, §1)
hi_precision_blocks = 1
factor_bits = 2
embed_rank = 128
ffn_tsct_rank = 0
moe_experts = 0        # widened dense B stands; moe_shared/topk/dispatch omitted (inert defaults)
loop_passes = 1        # loops OFF pretrain (LOOP-REALTEXT rejected)
loop_start_frac = 0.0
loop_end_frac = 1.0
loop_form = "residual"
loop_spectral = 0.0
loop_no_skip = false
tape_cells = 0         # explicit OFF (in-distribution only)
keystore_bits = 0      # explicit OFF v1 (GPU wall UNKNOWN)
step_jepa_weight = 0.0 # explicit OFF, params removed
activation_store = "bf16"

[data]
train = "/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-first600m/train.bin"
heldout = "/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-first600m/heldout.bin"
tokenizer = "tokenizer64k_finalmix_b.json"  # retrain at build; sha pinned then
dtype = "uint16"

[train]
tokens = 12244166680   # Chinchilla 20 x 612,208,334; reduced branch: 3830000000
batch = 1
pack_docs = 4          # 1 x 4 x 2048 = 8192 tok/step (measured geometry)
lr = 5e-6              # muP x(768/1536) on train138m 1e-5; see below
warmup = 0.02
schedule = "wsd"
min_lr_ratio = 0.1
seed = 7
out = "/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/runs-first600m"
eval_batches = 8
eval_every = 200
ckpt_every = 10000     # 2000 -> 10000: 149 ckpts x 3.68GB needs rotation, §7
grad_clip = 1.0
param_clip = 4.0
param_clip_decay = 0.99
weight_average = 0.995
bytes_per_token = 0.0  # MUST be recomputed from 64k manifest at build; 3.63578 is 32k
grad_checkpoint = true
cuda_graph = true      # dw/dx off-path graph-safe; delta-C graph crash moot (no delta)
shadow_dtype = "bf16"
optimizer = "adamw8bit"
max_file_mb = 0.0      # 90MB anchor cap refuses 166MB export; 0 disables
```

Changed keys vs `configs/train138m.toml` (reason each): `layers/d_model/
n_heads/d_ffn` = 600M candidate shape (`STABLE-SCALE.md:57`); `vocab` =
adopted tokenizer B (`TOKENIZER-FINALMIX.md:8-13`); `moe_experts=0` and
omitted `moe_shared/topk/dispatch` = widened dense B verdict
(`MOE-VS-DELTA.md:217,330-331`; validator refuses capacity dispatch without
experts, `configs/first600m_smoke.toml:34-36`); `tape_cells/keystore_bits/
step_jepa_weight=0` explicit OFFs (§1); `tokens` = Chinchilla at exact N
(reduced branch 3,830,000,000 per §2 DECISION); `lr` below; `ckpt_every`
10000 steps = 81.9M tok/cadence (149 saves over the run — rotation policy
UNKNOWN in trainer, disk arithmetic in §7); `bytes_per_token` placeholder 0
forces manifest recompute (P7 gate refuses stale denominator,
`NEXT-MODEL-GATES.md:49`); `max_file_mb=0.0` per smoke-config precedent
(`configs/first600m_smoke.toml:32-33`); `out` on /mnt (§7 disk).
Unchanged: pattern, c_lat, ternary, nvfp4 fwd, hi_precision_blocks=1,
factor_bits=2, embed_rank=128, pack geometry, WSD, clips, EMA 0.995,
adamw8bit, graph on.

LR/schedule (DECISION): `lr=5e-6` = train138m's 1e-5 (MEASURED config,
`configs/train138m.toml:59-66`, via `MOE-VS-DELTA.md:81`) × (768/1536) per the STABLE muP
table for Adam embed/hidden groups (`STABLE-SCALE.md:81-88`), applied
globally because the trainer has one scalar lr (precedent:
`configs/first600m_smoke.toml:18-22`). The muP slope is a hypothesis until
the width sweep fits it (`STABLE-SCALE.md:90-108`, 16 runs ≈4–6 GPU-h
ESTIMATE); if the sweep lands before launch, its fitted slope replaces
5e-6. WSD with warmup 2%, `min_lr_ratio=0.1` (train138m values); anneal =
final 10% inside D with math 12%→14% is BET-A2 (`TRAIN-UNDERSTANDING.md:66,255-258`),
not in the base launch unless adopted as a recorded variant.
Init-width risk at d1536 is real and UNPINNED: no fan-in rule in code,
delta RMS grows with width (`STABLE-SCALE.md:35-50,69`); the §6 checklist
item (width-grid flatness after fix) is a launch gate, or the run launches
with the risk journalled and the P10 smoke as the detector.

Seq len DECISION: **2048** for v1. Every measured verdict (train138m,
three-block, MoE arms, loop realtext) ran 2048×pack4; 4096 costs ~+6%
FLOPs/token (DECISION estimate, `NATIVE-MULTIMODAL.md:233-240`) with kernel
efficiency UNMEASURED (`:602-605`), and multimodal is OFF v1. The scoped
claim then covers exactly the trained window: no exact attention beyond
2048 is claimed, and the 8192-window claim stays gated on a needle pass
(`INFINITE-CONTEXT.md:357-359`). Stage-2 multimodal arm (§5) uses 4096.

Watchdogs armed from step 0 (values MEASURED protocol,
`NEXT-MODEL-GATES.md:79-87`): W1 alarm |BPB_live−BPB_avg|>0.05, abort
quarantine >0.20 or live worse >0.05 at 2 consecutive evals; W2 abort
held-out >base×1.02 (2%), >1.5× jump, or tied-table norm move >1% — band
never widened; W6 abort on any ON-mechanism counter delta 0 over a
`gate_every` window (v1 ON set: base CE counters only — every OFF mechanism
above is OFF precisely so W6 has nothing silent to miss). JEPA W3 / loop W4 /
tape W5 do not apply while those mechanisms are OFF. C1 reload-probe at
every save (§5).

## 5. Eval gates at checkpoints

Cadence anchors: eval every 200 steps, base gate every `gate_every`=50 in
SFT only (pretrain has no base to forget; W2 applies to posttrain), C1
reload-probe at **every** save (`ckpt_every`=10000): fresh model from the
checkpoint's own spec, scored on fixed 2-batch probe, rel diff ≤1e-3 GPU
(exact CPU), fail = quarantine `ckpt.<step>.bad`, promotion refused
(`NEXT-MODEL-GATES.md:93-95`). Promotion is by **reload score, never
journal**; if W1 divergence >0.05 BPB at promotion, newest weights are
quarantined and only the average may promote, labelled as such (`:151-163`).

| Milestone | Tokens | Gate (all on reload-scored weights) |
|---|---|---|
| 200-step P10 smoke (pre-launch) | 1.6M | Held-out loss @50/100/200 within pre-registered band: ≤ max(5% relative, 0.05 nats) of reference curve, step-200 < step-0; `bpb_gate` invoked by wrapper, exit code saved, ≥200 steps/arm (`NEXT-MODEL-GATES.md:52`). Reference curve = `first600m_smoke` 1200-step journal at the same shape (32k smoke is a speed/shape probe only — BPB across tokenizers is not comparable, `TOKENIZER-64K-DECISION.md:159-179`). |
| 1k steps | 8.2M | C1 pass on first save; W1 journalled from eval 1; counters §7 P4 all firing (CE path). Abort: any non-finite pass/loss or W1 >0.20. |
| 10k steps (first ckpt) | 81.9M | Reload BPB printed with manifest provenance (live + avg, `NEXT-MODEL-GATES.md:167-176` reporting shape). No absolute BPB band: DECISION — a band here would be fitted to the ladder ESTIMATE (0.698 @12B, `SCALING-LADDER.md:140`), which is a projection, not a measurement. Stop rule: W1 abort or C1 fail twice ⇒ rollback to last C1-pass checkpoint. |
| 100k steps | 819M | First full compositional suite (§3 splits) + random BPB side by side. Promotion rule vs incumbent (`TRAIN-UNDERSTANDING.md:163-180`, thresholds DECISION pre-registered): (1) random BPB delta ≤ +0.01 vs incumbent rescored on the SAME 64k heldout; (2) compositional aggregate (mean of math/agent/text-fact exact rates) improves ≥1.0 pt, 95% CI over 3 seeds excludes 0; (3) no domain regresses >2.0 pts; (4) BPB improvement with any domain regression = REFUSED. Incumbent = train138m/cont_v1 line, last clean reading 0.9432 BPB @1.9B on the OLD 32k heldout (`SCALING-LADDER.md:27-31`) — it must be rescored on the new heldout before any comparison; cross-tokenizer BPB deltas are invalid. |
| Full (1,494,650 steps) | 12.24B | DECISION guardrail: reload BPB ≤0.75 to proceed to SFT promotion (central ESTIMATE 0.698, range top 0.698, `SCALING-LADDER.md:140`; 0.75 leaves the range top +0.05 for tokenizer-denominator shift). >0.75 ⇒ stop, diagnose data/config, no SFT on this checkpoint. Compositional rule (1)–(4) decides promotion. Needle: only gates window claims beyond trained 2048 — corrected harness currently 0/20 @256k, gate ≥18/20 @256k AND ≥16/20 @1M (`NUMBERS.md:91-92,229` via `EFFICIENCY-BUDGET.md:196`); v1 makes no such claim. |

Rollback/stop: on C1 failure mid-run revert to the last checkpoint that
passed C1 (never the last saved), journal `rollback` row with both probe
numbers (`NEXT-MODEL-GATES.md:157-160`). Degenerate-live (cont_v2 shape:
live 47.70 vs avg 1.1745 BPB, `:24`) is never resumed from live weights.

Stage-2 multimodal arm (defined, not v1): warm-start from the promoted v1
checkpoint, encoder freshly init, `seq_len=4096, pack_docs=1, accum=2`
(8192 tok/step, `NATIVE-MULTIMODAL.md:383-387,545-546`), 1024 tok/img;
entry gate = checkpoint-init smoke passes B≥80% / A≤2% / shuffled≤5%
(`:442-460`); 4096 serving of a 2048-trained checkpoint is an experiment,
not a default (`:228-230`).

## 6. Posttrain stages

**Stage S1 — full-body SFT (fix3 lineage).** Recipe shape inherited
verbatim from `configs/sft_posttrain_fix3.toml`: corpus = fix2 stream +
240 contrastive json-binding oracle docs (40 skeletons × 6 prompted
targets), built by `tools/build_sft_posttrain_fix3.py`, checker-verified in
workspace, 0 held-out collisions (`TRAIN-UNDERSTANDING.md:24-30`); for v1
the corpus is **rebuilt at the 64k tokenizer** with the same generators
(sort/edit/json-binding families, `BEST-DATA.md:70-71`). Keys: `trainable =
"all"`, `replay_fraction=0.25` (replay stream = the v1 pretrain bin),
`init_from` = promoted C600 checkpoint, cosine schedule, `min_lr_ratio`
0.1, seed 7, gate every 50 steps with W2 abort at >base×1.02, never widened
(`NEXT-MODEL-GATES.md:82`). Oracle floor: ≥15% of supervised tokens
MEASURED in fix3 (15.11%, `TRAIN-UNDERSTANDING.md:127`). LR: fix3's 1.5e-6
was a continuation LR on a 191M model (config header); carrying it unscaled
to d1536 is a DECISION with UNKNOWN width scaling — the W2 gate fails safe
(abort >2%), and a 200-step SFT smoke in-band (P10 rule) is required before
the full SFT. Exit gate: agent 50-heldout pass@1 on reload ≥20/50 at
≤$0.10/task (gate from `NUMBERS.md:231` via `AA-TOP1.md:245`); fix3 today
stands at 3/3 on a 3-cell heldout slice (`TRAIN-UNDERSTANDING.md:25-26`),
which does not satisfy the 50-task gate.

**Stage S2 — RLVR: SKIPPED by default.** Measured refusal: pass@8 =
pass@1 = 6% on 288 tasks, 94% of groups have no success to learn from
(`TRAIN-UNDERSTANDING.md:87-91` via `POST-TRAIN-EVIDENCE.md:24-34`). Entry
gate (DECISION): train-split pass@8 − pass@1 ≥10 pts with pass@1 ≥20% on
train identities, measured after S1 (`TRAIN-UNDERSTANDING.md:190`). If S2
ever runs, its gate includes the post-ternary-export delta (RL gains must
survive export, `STACK.md:40`).

## 7. Launch checklist

Dependency first: **PR1 infra must land before launch** — freeze patterns,
`code_identity`, `--allow-code-drift`, fla pin (`PR1-PREPARATION.md` verdict:
pipeline list not cherry-pickable as written; minimal port = 4 patches +
hand ports, patches dry-run clean on origin/main). Tree state at prep:
197–198 dirty entries (`PR1-PREPARATION.md:8-10`) ⇒ P1 cannot pass on this
tree today.

Disk (MEASURED `df` this session): `/home` 9.3G free of 464G (98%);
`/mnt/e43497ab-…` 349G free of 1.8T. `runs/` on /home = 65G (largest:
speed100k 5.4G, dense2 4.1G, moe_vs_delta 3.3G). DECISION cleanup before
launch: archive ≥50G of `runs/` to /mnt (keep journals/manifests), put the
24.5GB token bin and `out=` on /mnt (draft TOML already does); 149 ckpts ×
3.68GB = 549GB > 349G free ⇒ checkpoint rotation (keep last N + milestone
saves) must be configured or operator-enforced — trainer rotation policy
UNKNOWN, measurement that fills it: `ckpt_every` save behaviour in
`train/trainer.py` at P2.

| # | Gate | Concrete command (from `train/`) | Pass |
|---|---|---|---|
| P1 | Clean tree + code identity + preflight | `git status --porcelain`; `dorm-train preflight --config configs/first600m.toml --yes` | exit 0; porcelain empty, or dirty list journalled and launch explicitly accepted (`NEXT-MODEL-GATES.md:43`); requires PR1 landed |
| P2 | Parser round-trip, every field | `.venv/bin/python -m pytest tests/test_config_keys.py tests/test_step_jepa.py::test_toml_weight_reaches_the_model_config tests/test_keystore_ivf.py::test_config_round_trips_the_ivf_keys -q` | all pass incl. `test_every_model_config_field_round_trips_through_a_toml` (`:44`) |
| P3 | Build-from-config echo | `dorm-train plan --config configs/first600m.toml` + smoke journal `start` record | every ON mechanism shows its real built value; `null`/absent for ON = fail; shape named `ffn2`/dense, not `moe` (`:45`) |
| P4 | Counters fire step 0 | `dorm-train train --config configs/first600m.toml --steps 3` → `runs/smoke_p4_prelaunch`; `tests/test_pass_loss_counters.py tests/test_tape.py tests/test_replay.py::test_the_counters_see_the_replay_mass -q` | `MissingReport` does not raise; CE counters >0 (`:46,60-69`) |
| P5 | Per-pass loss applied | smoke journal + `tests/test_pass_loss_counters.py` | n/a while `loop_passes=1` (no depth claim); if loops ever ON: `loop_loss_weight>0` and `pass_loss>0` (`:47`) |
| P6 | Markers exactly 1 token | `.venv/bin/python -m pytest tests/test_structural_tokens.py -q` | every marker in `STRUCTURAL_MARKERS` = 1 id in the B tokenizer (`:48`) |
| P7 | Tokenizer sha == manifest; bpt from own split | `dorm-train doctor --config configs/first600m.toml`; `tests/test_manifest.py tests/test_bpb.py::test_the_heldout_denominator_comes_from_its_own_manifest -q` | violations empty; sha match (`:49`) |
| P8 | Vocab gate + built params exact | `tests/test_config_keys.py::test_a_model_smaller_than_its_tokenizer_is_refused tests/test_config.py::test_wrong_vocab_is_refused tests/test_declared_params.py -q` | **BLOCKED today**: validator accepts only {32768, 32773, 257} (`config_validate.py:406-412` via `NEXT-MODEL-ARCH-v3.md:244`); reproduced this session — `load_config` with vocab=65536 raises ValueError. Extension + C600 declared-params pin (612,208,334) is a required pre-launch code change. |
| P9 | Warm-start acceptance | smoke with real `--init-from`; `tests/test_checkpoint.py -k warm_start -q` | only allowlisted missing keys; vocab mismatch refused (`:51`). Fresh v1 pretrain: init = none; this gate binds S1 SFT. |
| P10 | 200-step loss sanity + gate wired | reference-band smoke (seed 7, same heldout batches); wrapper runs `tools/bpb_gate.py`, stdout+exit saved under run dir | within `max(5% rel, 0.05 nats)` of reference @50/100/200, step200 < step0 (`:52`) |

Launch record L1–L9 (`NEXT-MODEL-GATES.md:123-149`): all P1–P10 green in
order, W1/W2 armed from eval 1, C1 manual run once on the init checkpoint,
rollback target named (v1: none — first C1-pass checkpoint becomes the
target). No P4 long run until every item is green or its mechanism is
explicitly OFF in the launch config (`STACK.md:124-128`).

## Appendix: unknowns and the measurement that fills each

| UNKNOWN | Fills it |
|---|---|
| muP LR slope at d1536 (5e-6 is provisional) | Width sweep, 16 runs ≈4–6 GPU-h ESTIMATE (`STABLE-SCALE.md:95-108`) |
| Init fan-in behaviour at d1536 trained weights | Width-grid flatness script after fix (`STABLE-SCALE.md:136`); trained check = P10 smoke hidden_rms |
| Dedup ×1.52 multiplier | Paired 800-step dedup on/off A/B ≈0.16 GPU-h (`EFFICIENCY-BUDGET.md:211-216`) |
| dw quality at ≤0.02 BPB | Rerun paired gate with larger `eval_batches` (`SPEED-100K.md:743-746`) |
| IVF GPU wall at C600 shape | `keystore_bits>0` smoke tok/s vs off-arm (§1 branch) |
| Text-fact compositional eval | Build from owned Wikipedia row (`TRAIN-UNDERSTANDING.md:160`) |
| Production 64k tokenizer sha + `bytes_per_token` | Full-mix retrain at build (§3 step 4); P7 then pins both |
| H100 MFU on this stack | One `first600m_smoke` run per target device at P10 |
| Checkpoint rotation behaviour | Read `train/trainer.py` save path at P2; disk math §7 |
| CSA/HCA trained quality | Builder P2 (`NEXT-MODEL-ARCH-v3.md:251-278`) + KL warm-up measurement — post-v1 |

Reproduce the meta-builds:
`cd /home/sehaxe/dormouse2/train && CUDA_VISIBLE_DEVICES= .venv/bin/python`
with `tools/stable_scale_check.py` `cfg/meta_params` at
`hi_precision_blocks=1, moe_experts=0` (this session: C600@64k total
612,208,334; non-embed 603,623,118).
