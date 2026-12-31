# Next model v2: decisions revised with 2026-12-11 measured verdicts

Date: 2026-12-11. Documentation only. Supersedes `research/NEXT-MODEL-ARCH.md`
(D1–D10, 2026-12-11 earlier) where the table in §1 says so.

Evidence inventory (all read this session; `ls research/` verified):
**present** — `LOOP-INJECT.md` (349 lines, iters 1–5, iter5 MAX-B run
appended-at-run note only at `:346-349`), `LOOPS-EQ-DEPTH.md`,
`LOOPS-BEAT-DEPTH.md`, `JEPA-FAITHFUL.md`, `JEPA-INTEGRATION.md`,
`TAPE-REVERSE.md` (incl. GPU reruns appended), `PYRAMID-IVF.md`,
`INFINITE-CONTEXT.md`, `NATIVE-MULTIMODAL.md`, `RANK-CHOICE.md`,
`TOKENIZER-64K-DECISION.md`, `BEST-DATA.md`, `NEXT-MODEL-DATA.md`,
`NEXT-MODEL-GATES.md`. **Absent: none of the 14 listed files.**
Also read: `LOOP-GRAPH-AUDIT.md`, `LOOP-DEQ.md` (verdict TBD, `:117`).

Status tags: **MEASURED** (file:line given), **DECISION** (judgment),
**UNKNOWN/PENDING** (no measurement yet; named owner file in §4).

## 1. Decisions table v2

| # | Decision (v2) | Status | Evidence | Supersedes |
|---|---|---|---|---|
| D1 | **TSCT stays OFF in the P4 base.** The dense production config (`ffn_tsct_rank=256`) is a 17.8M model; the 191M MoE shape cannot apply rank at all today (`MoEFFN` builds both SwiGLUs bare). Rank sweep at matched params: tie 128/256/512 (BPB@800 2.2169/2.2184/2.2103, all within 0.0081); r64 ruled out (+0.029–0.036 BPB, slowest). Recommend **rank 128 pending 3-seed**; r512 is +12% tok/s if the tie confirms. Scope warning: the sweep moved `d_ffn` to hold params fixed; it does not license rank128 at `d_ffn=3072`. **Bug to fix in integration:** block 0 (`hi_precision_blocks=1`) gets int4 attention linears but its FFN factors still swap at `factor_bits=2` (all 9 factors read bits=2 on the built model) — the int4 pin only fires for a top-level `int4_native` config. | MEASURED (audit+sweep), DECISION (128 pending 3-seed) | `RANK-CHOICE.md:10-11,28-44,101-124` | v1 D1 (TSCT128 gated arm; v1 correctly flagged dead-under-MoE, but did not know rank256 was alive in production dense, nor the tie) |
| D2 | **Loop form primary = residual + input injection + NO post-LN** (`h ← Block(h+x)`, fixed passes). Seen-depth champion: d2 .773 / d3 .377 (4000 steps, 3 seeds) vs proto token .381/.146 and vs same form with post-LN .115/.040. **Post-LN is the dominant suspect** (+66 pts at d2 when removed, on residual; nothing on pure). **Scalar gate-blend harmful** (Bg d2 .285 vs .773 ungated; learned β≈0.13). **ω harmful + extrapolation hazard** (d2 .432 vs .773; untrained ω rows 6/7 = 1.0 re-apply full updates at test, state blows up). **Skip-free pure is unfixed in every variant tried** — LN/no-LN, scalar gate, per-token proto gate (d2 .043), ω-clamp (.040), W_in projection (.032, period-2 limit cycle), cap/no-cap, h0=x/0; iter4 2-seed salvage, seed 2 lost twice to timeouts. v1's pure+anchor primary is **reversed**. Production wiring check still owed: verify the shipped residual loop actually implements per-pass `h+x` injection (the proto form); if not, that is a P2 code change, not a config key. | MEASURED (proto) | `LOOP-INJECT.md:248-300` (iter3), `:320-344` (iter4), `:193-195` (sampled≈fixed-6 regime cleared) | v1 D2 (pure+anchor primary) — **reversed** |
| D3 | **Depth generalization fails ALL forms at proto scale** (train depths 1–3 → test 6/8): best d6 = .047 (B-none), d8 = .033; DEEP also at chance. Pass curves flat at chance on unseen chains in every arm. **Loops=depth at equal applications: numeric tie but vacuous** at d6/d8 (both near chance); the seen-depth tie is real (LOOP-B matches DEEP-8 at d2/d3 with 7.5× fewer params). **At equal params, DEEP-WIDE wins** (d2 .334 vs .234) with ~8× less FLOPs-proxy. Beats-depth gate (tape/adapters > DEEP8 by ≥3 pts at d6+d8): **FAIL** — tape helps seen depths only (d2 +9.2/+5.2 pts per seed), adapters weakly, no additivity. Window (middle-half blocks [3:9]) remains **DECISION, unmeasured for the winning form**; single-block harnesses cannot express it. Do not claim "loops fixed" from seen depths. | MEASURED (proto, budget-8/1-seed eq-depth; 1500-step/2-seed beat-depth) | `LOOP-INJECT.md:284-288`; `LOOPS-EQ-DEPTH.md:139-156,170-172`; `LOOPS-BEAT-DEPTH.md:121-148` | v1 D3 (middle-half window as decision — kept, but now explicitly unproven for the D2 form; v1's depth hopes are withdrawn) |
| D4 | **No ω, no gate-blend, no per-pass tables that extrapolate.** Depth sampling vs fixed passes: regime cleared (fixed-6 reproduces sampled within noise on every arm) — sampling is not the underfit cause. Eval/decode: promote at the **trained** pass count; untrained-pass behaviour (ω=1.0 rows, clamped gates at 0.05) is a hazard, not a feature. DEQ-style damped fixed-point form (per-token sigmoid gate, shared across passes, spectral cap ≤1.0) is the named candidate to repair pass-count extrapolation — **verdict TBD/PENDING** (`LOOP-DEQ.md:117`). Spectral cap on FFN only: removing it ×1.75s retained distance, buys no accuracy (v1 §2.3 stands for the cap; it is not a fix). | MEASURED (regime, ω, gates); PENDING (DEQ) | `LOOP-INJECT.md:193-195,264-283`; `LOOP-DEQ.md:90,117,124` | v1 D4 (Uniform{2,3} sampling, mean 2.5, promote P=3 — superseded: promote at trained P; sampling optional, not load-bearing) |
| D5 | **Bolt-on JEPA is CLOSED.** Evidence table: segmentation ✗ (tool-call worse than turn; turn cosdist 0.0131→0.0044 after training), anti-collapse ✓ fixed (94%→15.8% share at init, ≤0.0098 magnitude), predictor init + InfoNCE ✗ (NCE near chance 1.76→1.78 first→last 100; trained predictor identity-equivalent, predictor-vs-identity MSE 0.0003). Arm C held-out 1.2910 vs control 1.2898, cells 0/3 all arms. Head stays in tree experiment-only, `step_jepa_weight` default 0. **Faithful 4-role JEPA also FAILS its gate** (B depth6 0.057 vs required ≥0.70 and ≥A+20pts; A mean 0.169): predictor precision (JEPA MSE plateaus 0.11–0.26/dim) and readout length overfit (gold-chain readout d6 0.042/0.127) fail in sequence; no collapse, latents causal under shuffle. **v2 fix (gold-mixed readout, predictor precision) is running — PENDING**, not measured. Do not ship JEPA in the P4 base. | MEASURED (both) + PENDING (v2 fix) | `JEPA-INTEGRATION.md:313-381` (esp. `:372-377`); `JEPA-FAITHFUL.md:106-107,150-181` | v1 D5 (JEPA weight 0.1, paragraph segmentation, contrastive 0.1 as primary) — **closed/reversed** |
| D6 | **Tape: content-addressed shared bank integrated behind flag** (`tape_address_mode="content"`, one bank per sequence, sequential write, causal cosine read; stock per-position shift bank remains the control). Causality fixed in code: content mode **refuses `tape_cells < seq_len`** (`config_validate.py:187-190`; `tape.py:151` loud error) — positions past the last cell would clamp. Proto verdicts: in-distribution copy works and the read is **load-bearing** (zero-read: copy exact16 195→13, TF32 0.314→0.087); reverse barely uses the read once trained to 32 (189→187). **Extrapolation fails both forms**: exact match 0/200 at 64/128 for stock and content alike; training-length coverage (4–32) moved the wall 16→32 for both equally — the tape is irrelevant to length extrapolation (attention/positions own that failure). Content-mode counters armed in wiring (`tape_content_reads`). **In-model learning test (does content tape help the real model, not just copy?) is PENDING.** | MEASURED (proto GPU reruns) + integrated (code) + PENDING (in-model) | `src/.../model/loops.py:671-733`; `config_validate.py:177-190`; `TAPE-REVERSE.md:213-225,330-335,438-449` | v1 D6 (learned α=0.1, content-only addressing as ablation) — superseded by integrated shared-bank form |
| D7 | **IVF integrated behind flag, with BLOCK-CAUSAL index fix.** Production `read_all` processes cells in fixed blocks of 256 with per-block causal masking (`keystore.py:35-38,729-743`) — the audit HIGH2 class (index built from future cells) is closed in code. Recall: **1.000 small-synthetic/real** (256/256) and offline real **1.000 @ 3.79% scan, p=64, k=1024** (read as ≥~0.99; 95% CI bound ~1.2% miss). Fast path p=16: recall 0.910 @ 0.75% scan. **GPU wall still unmeasured** — NumPy p=64 took 1.518s vs exact GEMM 0.240s (6.3× slower); the gate passes on scanned fraction, not wall time. Keep p=16 train-thinking / p=64 recall-path split; GPU-wall measurement is a P3 gate, not assumed. | MEASURED (offline recall) + integrated (code); UNKNOWN (GPU wall) | `PYRAMID-IVF.md:3-7,50-70`; `src/.../model/keystore.py:35-38,729-743` (`INFINITE-CONTEXT.md:53-55` wall caveat) | v1 D7 (p=16/p=64 split kept; rebuild/write-mask detail from v1 §5 stands, now + block-causal fix) |
| D8 | **Vocab 65536 adopted CONDITIONAL on the final-mix fertility gate.** Primary measurement: −11.01% tokens vs shipped 32k on held-out (gate ≥5% pass), +2.19% params (gate ≤3% pass), export +1.14MB. **Risk flag:** same-sample decomposition is only **−4.52% pure-vocab** on the EN/math slice (−13.33% on the RU slice; remainder corpus-match — the shipped 32k was not trained on this corpus). Binding gate before any corpus is encoded: retrain on the FINAL mix at full scale and hold **≥10.0% fewer tokens vs shipped 32k** (within 1 pt of −11.01%); if it fails, the vocab decision reopens. Fertility is not BPB — no BPB claim for 64k is licensed yet. Embed rank stays 128 at both vocabs (audited, not swept). | MEASURED (conditional) | `TOKENIZER-64K-DECISION.md:8-13,85-105,186-203`; `RANK-CHOICE.md:126-139` | new (v1 silently kept 32778) |
| D9 | **Context: GQA window 8192 + block-sparse attention is UNVERIFIED.** Both pre-stated gates fail on available evidence: needle IVF recall@5 best 0.859 @2.75% scan (0.902 @6.07%, gate ≥0.90 @≤5% — narrow fail); ideal-retrieval mass ≥0.99 @≤10% scan: zero configs pass (best mass 0.359). The only real q/k on disk is **KDA, not GQA** — whether trained GQA logits are sharp enough for block selection is **unmeasured** (the KDA arm failed all selectors; JEPA-latent index keys retrieve 0/148 — rejected). Honest scoped claim (use verbatim): *"Unbounded-length stream processing at constant VRAM: KDA state carried across the whole stream, GQA layers attend an exact 8,192-token window plus IVF-selected distant blocks from an append-only block index; exact-quality attention beyond the trained 4,096-token range is unverified, because on the real KDA keys available block-sparse selection captures at most 0.36 of full-attention mass at ≤10% scan, and the same measurement on trained GQA logits has not been run."* `cuda_graph=false` stays primary (v1 C3/D8 stands: sampling/IVF refusals). | MEASURED (gates fail) + UNKNOWN (GQA sharpness) | `INFINITE-CONTEXT.md:18-41` | v1 D8 (`cuda_graph=false` primary — kept; context claim is new and scoped down) |
| D10 | **Data: BEST-DATA mix, 3.83B seen tokens** (web+math 72% / code 18% / chat 6% / agent 4% shares kept; web = FineWeb-Edu + DCLM-baseline streamed new + owned hard15 rows; math = owned Nemotron-CC-Math/OpenMathReasoning; code = owned Stack-dedup + StarCoderData top-up; chat = Smol-SmolTalk). **Disk staging on `/mnt` (349GB free), not `/home` (28GB free)** — primary bin home is `/mnt`; `/home` fits only with stream-delete staging. **Agent generation is diversity-bound, not throughput-bound:** fresh-seed MinHash keep **18.9% (sort) / 3.0% (edit)** of submitted tokens; ~650/~170 tok/s effective-unique single-stream. Agent gate: seen = min(153.2M, 4× effective-unique pool after dedup), freed tokens to FineWeb-Edu. Owned-assets-only ceiling ≈3.57B seen at ~99.8% web/code — the full mix needs the external streams. Note: 3.83B is Chinchilla for 191M; at the v2 param sum (§2, 199.67M) Chinchilla is 3.99B — 3.83B = 0.96×Chinchilla, kept as DECISION (unique-supply bound, not param bound). | MEASURED (disk, keep-rates, inventory) | `BEST-DATA.md:9-24,251-267,347-350` + `:209` (MinHash row); `NEXT-MODEL-DATA.md:7-9,222-245`; `TOKENIZER-64K-DECISION.md:205-230` | v1 D10 (3.83B/2.5B fallback — budget kept, mix and staging replaced) |
| D11 | **Multimodal: 1024 tok/img primary** (512×512, patch 16×16), native patch encoder **1,989,376 params** (measured instantiation), no frozen external encoder. Vision refuses `pack_docs>1` and keystore_bits in validators — multimodal arm is a separate run shape, not the P4 text base. Param total **redone in §2** (vocab65536 + encoder + JEPA + tape): **199,673,220** with bolt-on JEPA head counted, **199,508,740** with JEPA off (the P4 default); faithful-JEPA at full 768² slot width would breach 200M (see cut proposal §2). | MEASURED (encoder count) + DECISION (off in P4 base) | `NATIVE-MULTIMODAL.md:9,152-164,392-402` | new (v1 had no vision row; v1 §1.3 total 193.49M superseded by §2) |
| D12 | **Agent SFT recipe: full-body trainable + oracle synthetic.** Best checkpoint **`runs/sft_posttrain_fix3/ckpt.pt`** scores **3/3 resolved** (csv/json/sort, pass@1 1.0, `runs/sft_posttrain_fix3/fix3_at1.json`). Lesson chain: frozen format slice (17.7M of 193M trainable) cannot learn the call format — `trainable="all"` full-body is the fix (`configs/sft_posttrain_full.toml:3-12,73`); fix3 = fix2 + 240 contrastive json-binding oracle docs (155,746 tok), heldout byte-identical to fix2. P4 pretrain does not change this; posttrain inherits it unchanged. | MEASURED | `runs/sft_posttrain_fix3/fix3_at1.json`; `configs/sft_posttrain_fix3.toml:1-11`; `BEST-DATA.md:71,209` | new |

## 2. Parameter sum v2 (recomputed from components)

Base = vocab-65536 dense-MoE 12L/d768 model (D8 conditional; if the
final-mix gate fails, subtract 4,193,024 → vocab-32778 base).

| component | params | source |
|---|---:|---|
| Base @ vocab 65536 (191,351,292 @32768 + 32,768×128 embed delta) | 195,545,596 | `TOKENIZER-64K-DECISION.md:144-147` |
| Native patch encoder (1024 tok/img primary) | +1,989,376 | `NATIVE-MULTIMODAL.md:395` |
| Tape projections (64→2048 cells is state, not params; width-priced) | +1,772,544 | v1 §1.3 built `Tape(64,768)` |
| Step-JEPA bolt-on head (K=2×64) — **counted, default OFF (D5)** | +164,480 | v1 §1.3 built `StepJepaHead(768)` |
| KeyStore projections (IVF store) | +197,378 | v1 §1.3 built `KeyStore(768,bits=4)` |
| LoopGates (passes=3) + PassSignals embed + anchors/alphas | +3,846 | v1 §1.3 |
| **Total, everything counted** | **199,673,220** | headroom to 200M: **326,780 (0.16%)** |
| **Total, P4 default (JEPA weight 0, head not built)** | **199,508,740** | headroom 491,260 |

Arithmetic: 195,545,596 + 1,989,376 = 197,534,972; + 1,772,544 =
199,307,516; + 164,480 = 199,471,996; + 197,378 = 199,669,374;
+ 3,846 = **199,673,220**. (The 197.5M figure in `NATIVE-MULTIMODAL.md:396`
already included vocab-65536; tape+JEPA+keystore add the remaining
2,134,402 + 3,846.)

**Over-200M risk:** faithful 4-role JEPA at paper slot width
(`W_in,W_out ∈ R^{768×768}` = 1,179,648 vs the 164,480 bolt-on head,
+1,015,168) lands at ~200.69M — **over the 200M target**. Cut proposal,
in order: (1) JEPA stays OFF in P4 (already the D5 default — costs
nothing, head not built); (2) if faithful JEPA joins later, use the
measured slot-width-64 projections (~98k, `JEPA-FAITHFUL.md:51`) instead
of full 768²; (3) only then cut KeyStore (−197,378) from pretrain.
TSCT is **not** in this sum: threading rank128 through both MoE SwiGLUs
would cut ~134.48M (v1 §1.2) and produce a ~65M model — a different
model with its own budget, gated on the D1 3-seed result + P2 threading.

Export estimate at 2.17 bits/param: 199.67M × 2.17/8 ≈ 54.2MB body
(estimate; P2 export audit measures the real average).

## 3. Config draft v2 (sketch — not runnable until §4 blockers clear)

Defaults are safe/off where unproven (D5 JEPA off, D6 tape content arm
behind flag, D11 vision off in text pretrain). `bytes_per_token` must be
recomputed from the final-mix manifest (G2) — never copied.

```toml
# next_model_v2 draft (P4 pretrain). NOT runnable until: final-mix corpus
# built on /mnt, tokenizer final-mix gate (D8) green, P2 wiring checks in §4.
[model]
layers = 12
d_model = 768
n_heads = 12
n_kv_heads = 2
head_dim = 64
d_ffn = 3072
vocab = 65536                        # D8 CONDITIONAL (>=10% final-mix fertility gate)
seq_len = 2048                       # training window; GQA 8192/block-sparse = inference design, UNVERIFIED (D9)
attn_pattern = ["kda", "kda", "gqa"]
c_lat = 64
kda_chunk = 64
embed_rank = 128                     # kept at both vocabs (RANK-CHOICE.md:135-139)
weight_qat = "ternary_native"
lowbit_mode = "nvfp4"
hi_precision_blocks = 1              # NOTE: block0 FFN factors at factor_bits=2 — D1 bug, fix in integration
factor_bits = 2
ffn_tsct_rank = 0                    # D1: dead under MoE today; dense-arm rank128 pending 3-seed
moe_experts = 1
moe_topk = 1
moe_shared = 1
moe_dispatch = "capacity"
format_rank = 0
delta_experts = 0
# loops: D2 winner form. VERIFY production residual loop does per-pass h+x
# injection before trusting this; pure form is NOT the primary any more.
loop_passes = 3                      # promote at TRAINED passes (D4); DEQ verdict may change this
loop_start_frac = 0.25               # middle half [3:9] — DECISION, unmeasured for D2 form (D3)
loop_end_frac = 0.75
loop_form = "residual"
loop_no_skip = false
loop_pure_norm = false               # no post-LN on carried state (D2 dominant factor)
loop_spectral = 0.0                  # cap exonerated as cause; probe, don't enforce (v1 §2.3)
# loop_omega: no such key may be enabled — ω measured harmful + extrapolation hazard (D4)
loop_pass_signal = "embed"
loop_loss_weight = 0.5               # per-pass CE required for any depth claim
loop_loss_passes = 0
loop_depth_sampling = false          # regime cleared as cause either way; fixed-trained-P is the honest default
loop_agree_stop = 1.0                # off
activation_store = "bf16"
tape_cells = 2048                    # content mode REQUIRES cells >= seq_len (validator); cells are state
tape_address_mode = "content"        # D6 shared bank; "shift" = stock control arm
tape_read_mode = "learned"
tape_read_alpha = 0.1
keystore_bits = 4
keystore_search = "ivf"              # D7 block-causal index; probes 16 train / 64 recall path
keystore_ivf_clusters = 1024
keystore_ivf_probes = 16
step_jepa_weight = 0.1               # v2.1 amendment: JEPA ON by default (owner); flips to 0 only on measured harm, never on param count
step_jepa_var_weight = 0.01
step_jepa_cov_weight = 0.02
step_jepa_contrast_weight = 0.0      # bolt-on contrastive stays off; faithful v2 uses SIGReg, not InfoNCE
vision = false                       # D11: separate run shape (refuses pack_docs>1, keystore); encoder params reserved in §2
vision_tokens = 0

[data]
kind = "pretrain"
train = "/mnt/<disk>/data-next/train.bin"     # D10: stage on /mnt (349GB), not /home (28GB)
heldout = "/mnt/<disk>/data-next/heldout.bin"
tokenizer = "tokenizer64k_atomic.json"        # retrained on final mix at full scale (D8 gate); sha pin updates with it
dtype = "uint16"

[train]
tokens = 3_830_000_000               # D10 BEST-DATA mix; 0.96x Chinchilla @199.67M (3.99B)
batch = 1
pack_docs = 4                        # text pretrain only; vision arm needs pack_docs=1
accum = 1
lr = 1e-5
warmup = 0.02
schedule = "wsd"
min_lr_ratio = 0.1
seed = 7
out = "runs/next_model_v2"
eval_batches = 8
eval_every = 200
ckpt_every = 2000
grad_clip = 1.0
param_clip = 4.0
param_clip_decay = 0.99
weight_average = 0.995
weight_average_start = 0.5
bytes_per_token = 0.0                # PLACEHOLDER: recompute from final-mix manifest (G2), never copy
grad_checkpoint = true
cuda_graph = false                   # D9: sampling/IVF refusals stand; graph = ablation arm
shadow_dtype = "bf16"
optimizer = "adamw8bit"
max_file_mb = 90
```

**Required counters (MissingReport armed, smoke steps 0–2):** loops
`loop_fwd`, `loop_bwd`, `pass_loss`; tape `tape_write`, `tape_read`,
`tape_content_reads` (content mode); keystore+IVF `keystore_write`,
`keystore_read`, `keystore_ivf_scanned`, `keystore_ivf_probes`;
ternary/nvfp4 `ternary_ste_bwd`, `lowbit_calls`. JEPA counters only if
`step_jepa_weight > 0` (it is 0 in P4). Resume-identity keys per v1 §6
plus `tape_address_mode`, `vocab`, `vision/vision_tokens`.

## 4. P4 launch prerequisites (PENDING blockers)

P4 does not start until every blocker below is green or explicitly
waived with the unproven mechanism OFF in the launch config
(`NEXT-MODEL-GATES.md:121-147` L1–L9 order stands).

| blocker | what settles it | owner file/agent to watch |
|---|---|---|
| **DEQ loops verdict** — damped fixed-point form may replace D2's fixed-pass rule; current `LOOP-DEQ.md` verdict is TBD | DEQ proto gate lines (`LOOP-DEQ.md:117,124`): PASS-depth-eq or FAIL, at budget + 3 seeds | loop-deq agent — `research/LOOP-DEQ.md`, `tools/loop_deq_proto.py` |
| **JEPA v2 fix** — faithful 4-role failed on predictor precision + readout length overfit; gold-mixing/predictor fix running | B depth6 ≥0.70-style gate re-run (`JEPA-FAITHFUL.md:106,170-181` fix order a/b/c) | jepa2 agent — `research/JEPA-FAITHFUL.md`, `src/dormouse_train/model/step_jepa2.py` |
| **Tape in-model learning test** — content tape proven on copy/reverse proto only; does it help the real model? | In-model A/B (content vs shift vs off) at equal tokens, held-out BPB + zero-read ablation must move output | tape-integration agent — `src/dormouse_train/model/loops.py:671-733`, `research/TAPE-REVERSE.md` |
| **GQA sharpness measurement** — block-sparse (D9) unverified; only KDA q/k exists on disk | Same mass/relerr protocol on **trained GQA** logits (`INFINITE-CONTEXT.md:22-26,228`) | infctx agent — `research/INFINITE-CONTEXT.md`, `tools/infctx_proto.py` |
| **Tokenizer final-mix check** — D8 conditional gate: ≥10.0% fewer tokens vs shipped 32k on final-mix heldout, full-scale retrain | `TOKENIZER-64K-DECISION.md:193-203` §5 gate, same-sample 32k control + RU slice reported | tokenizer agent — `research/TOKENIZER-64K-DECISION.md`, `tools/train_tokenizer64k.py` |
| **Rank 3-seed** — 128/256/512 tie is 1-seed screening; D1 recommendation (128) pending confirmation | 3-seed matched-param rerun, tie band <0.01 BPB (`RANK-CHOICE.md:110-118`) | rank-sweep agent — `research/RANK-CHOICE.md`, `runs/rank_sweep/` journals |
| IVF GPU wall (D7 secondary) | GPU wall vs exact scan at p=16/64 on real keys at P3 (`PYRAMID-IVF.md:65-70` caveat) | ivf agent — `research/PYRAMID-IVF.md`, `src/dormouse_train/model/keystore.py:729-743` |

Non-blocking (flags already default them off): JEPA (D5), vision (D11),
TSCT-under-MoE threading (D1; P2 code change, only if the 3-seed dense
arm is adopted into a dense variant).

## 5. Contradictions resolved

- **Loop pass-curve graph (5.23→4.84): provenance unverified.** The six
  numbers exist only in prose; zero journal eval rows match, no
  checkpoint backs them (`LOOP-GRAPH-AUDIT.md:14-37`); a 600-step
  screening retrain in current code is flat (7.9715→7.9659→7.9659→
  7.9659, `:158-168`). Never cite the graph as a measurement.
- **Loop-form attribution:** by config/git the blue curve's intended
  recipe was skip-free pure (`loop_no_skip=true`, `e5f5752`), contradicting
  `LOOPS-TRUTH.md`'s "residual" prose (`LOOP-GRAPH-AUDIT.md:56-71`) —
  but the numbers themselves are unverified either way (above). The
  measured form question is settled independently by `LOOP-INJECT.md`
  iters 3–4: residual+injection+no-post-LN learns seen depths; pure does
  not, in any variant.
- **TSCT claims:** both prior claims were true for different configs —
  alive in the production dense path at rank256, silently dead under
  `moe_experts=1` (`RANK-CHOICE.md:10-11,28-37`); no config ever set 128.
  Block-0 factors at 2 bits despite int4 linears is confirmed on the
  built model (`RANK-CHOICE.md:39-44`) — integration bug, D1.
- **Tokenizer 64k "+11% fertility":** real but mostly corpus-match;
  pure-vocab same-sample effect is −4.52% on the EN/math slice
  (`TOKENIZER-64K-DECISION.md:99-105`). Hence the conditional D8 gate,
  not unconditional adoption.
- **"Loops beat depth":** retracted as stated. Equal-applications tie
  at d6/d8 is vacuous (both at chance); equal-params loses to DEEP-WIDE
  (`LOOPS-EQ-DEPTH.md:139-156`); tape/adapters fix seen depths only
  (`LOOPS-BEAT-DEPTH.md:121-148`). Seen-depth learning and depth
  generalization dissociate completely in every proto measured.

## 6. Amendment v2.1 (2026-12-11, owner): JEPA ON in the default; parameter count is not a JEPA argument

This section supersedes D5, the §2 JEPA/cap rows, and the §3 JEPA weight
where they conflict. The v2 text above is kept as the record of what was
measured; nothing below rewrites it silently.

**D5 (v2.1 wording): JEPA aux loss is ON in the next-model pretrain
default at weight 0.1.** Rationale from evidence, in order: (a) the
measured harm was at bolt-on weight **1.0** (B2 held-out 1.3095 vs
control 1.2898, `JEPA-INTEGRATION.md:248,256-260`) — a full-strength aux
loss competing with CE, not an argument against a small-weight aux;
(b) v1's original D5 recommendation was already 0.1, inside JEPA §9's
untried 0.05–0.2 sweep range (`NEXT-MODEL-ARCH.md` §3, citing
`JEPA-INTEGRATION.md:155-156`) — at 0.1 the JEPA gradient is ~1% of CE
scale, i.e. a regularizer, not a second objective; (c) the faithful v2
gate now running separately uses paper weights (unit loss assembly,
`step_jepa2.py:46-51`) and will produce the keep/kill measurement at
paper scale. **Flip condition, stated explicitly:** if the JEPA v2 gate
fails, the default flips to `step_jepa_weight = 0` and the reason
recorded in the launch journal is *measured harm at the tested
weights* — never parameter count. W3 watchdogs gate the run meanwhile
(`NEXT-MODEL-GATES.md:83`): alarm at 2 consecutive probes if
`last_latent_std <= 0.05`, or mean consecutive cosine `> 0.99`, or
weighted anti-collapse share `> 0.50`; benefit claim aborted at share
`> 0.90` sustained or predictor grad norm == 0.

**Parameter cap honesty.** The 200M line in §2 was an artificial
constraint (inherited from the v1 "~191M sweet spot" framing), not a
measured quality law. The exact faithful-JEPA count at production dims
(d=768, slot width d_z=64, K=2), counted tensor-by-tensor from
`src/dormouse_train/model/step_jepa2.py` (`:163-173`, `extra_params`
`:182-198`) and verified this session by instantiating
`FaithfulStepJEPA` on a d768 backbone (`extra_params = 106753`):

| tensor | shape | params | code |
|---|---|---:|---|
| roles (6 role embeddings) | 6×768 | 4,608 | `step_jepa2.py:163` |
| pool_queries (K=2 encoder queries) | 2×768 | 1,536 | `:165` |
| draft_init (K=2 draft slots) | 2×768 | 1,536 | `:167` |
| w_in (d_z→d, bias-free) | 768×64 | 49,152 | `:170` |
| w_out (d→d_z, bias-free) | 64×768 | 49,152 | `:171` |
| halt_head (d→1 + bias) | 768+1 | 769 | `:173` |
| **faithful JEPA total** | | **106,753** | buffer excl.: SIGReg directions 128×64=8,192 non-param (`:178`) |

Faithful JEPA (106,753) is *smaller* than the closed bolt-on head
(164,480) — the §2 "full-width 768² slot" breach scenario was a
paper-width hypothetical, not the shipped slot-64 form. New total with
faithful JEPA ON: 195,545,596 + 1,989,376 (encoder) + 1,772,544 (tape)
+ 197,378 (keystore) + 3,846 (loop misc) + 106,753 (faithful JEPA) =
**199,615,493** — under even the artificial 200M line, let alone 202M.
**No cut is needed.** Had the total exceeded 202M, cuts ranked by
measured cost would be: embed rank 128→96 (saves (65,536+768)×32 =
2,121,728 params; quality cost UNKNOWN = DECISION, `RANK-CHOICE.md:135-139`
kept 128 unmeasured); KeyStore removal (−197,378, loses D7 mechanism);
tape cells cutting saves **0 params** (cells are state, not params —
stated so nobody "cuts" it for params). Replacement metric for the
retired cap: **intelligence density = held-out BPB at fixed export MB**
(2.17 bits/param estimate → 199,615,493 × 2.17/8 ≈ 54.15MB), with
Chinchilla tokens recomputed for the new total: 20 × 199,615,493 =
**3,992,309,860 ≈ 3.99B** (the D10 3.83B budget is 0.96× this;
unique-supply bound, not param bound — unchanged).

**Config draft (§3) updated by this amendment:** `step_jepa_weight = 0.1`
in the next-model draft only (no shipped repo config changes); counters
armed — `step_jepa_loss` required >0 (`wiring.py:148-154` shape), journal
decomposition `(mse, var, cov)` + `last_latent_std` per W3. JEPA-v2
components (chunked/Markov readout `readout_chunked_*`, `step_jepa2.py:454-565`;
draft passes M) are **pending-verdict**: they join the default only if
the v2 gate passes. **Fallback branch, explicit:** if v2 fails →
`step_jepa_weight = 0`, reason recorded as measured harm (D5 flip
condition above). There is no paragraph-bolt-on fallback at low weight —
the bolt-on is closed (`JEPA-INTEGRATION.md:372-377`); low weight is the
*default*, not the fallback. Integration debt stands: `FaithfulStepJEPA`
is experimental-only today, refuses loops/stores/factored embedding
(`step_jepa2.py:127-154`), and is not wired into `DormouseModel`/trainer
(`:3-10`) — P2 wiring lands before P4, with the W3 counters armed from
step 0.

**Why intelligence density favors JEPA-on even unproven at our scale.**
The paper's claim is a density claim: a 124M StepJEPA model beat a 1B
CoT model on out-of-distribution depth generalization at <1% param
overhead in our slot-64 counting (106,753 / 199.6M = 0.05%) — if the
mechanism transfers at all, it is nearly free in the metric the owner
optimizes (quality per parameter / per export MB), and the shared
backbone means the JEPA passes also train the trunk. Our contrary
measurement is narrow: bolt-on pooling (no roles, no decoder grounding,
no rollout) at weight 1.0 on SFT turns whose consecutive latents are
near-identical (cosdist 0.0044) — a segmentation where there is
provably nothing to predict (`JEPA-INTEGRATION.md:360-367`). The bet is
sized accordingly: weight 0.1 (downside ≈1% of gradient scale), W3
abort watchdogs journalled every eval, and a pre-registered flip to 0
on measured harm. Expected cost if wrong: a bounded small degradation
caught by W3/held-out gates before promotion. Expected gain if right:
depth-generalizing latent computation the token-loop arms provably lack
(D3). That asymmetry, not param minimization, is the reason JEPA is on.
