# Next model (~191M): loops + tape + Step-JEPA + IVF, integrated correctly

Date: 2026-12-11. Design only. No code, config, GPU or git changes.
Frame: `.bulba/plan-next-model.md` (owner rule: no bare negatives — every mechanism
names flaw + fix + measurement). Every choice below is tagged **MEASURED** (source
file:line or run given) or **DECISION** (judgment where evidence is ambiguous/absent).

Evidence read this session (all exist, verified by reading): `research/JEPA-STEP-PROTO.md`,
`research/JEPA-INTEGRATION.md`, `research/PYRAMID-IVF.md`, `research/NEXT-MODEL-DATA.md`,
`research/NEXT-MODEL-GATES.md`, `research/LOOPS-LITERATURE.md`, `research/LOOPS-TRUTH.md`,
`research/ONLY-RESIDUAL-SEES.md`, `research/SPECTRAL-EXONERATED.md`,
`research/loops/CORRECTION.md`, `research/TAPE-TURING-TRUTH.md`,
`configs/sft_posttrain_full.toml`, `configs/cont_v1.toml`, `configs/train138m.toml`,
`configs/production.toml`, `src/dormouse_train/model/loops.py` (header + pass/Tape code),
`src/dormouse_train/model/tape.py`, `model/step_jepa.py`, `model/keystore.py`, `model/ivf.py`,
`model/block.py`, `model/model.py`, `model/passsignals.py`, `config.py`, `config_validate.py`,
`train/wiring.py`, `train/resume.py`, `train/trainer.py`. Parameter counts below were
recomputed this session by building `DormouseModel(load_config('configs/train138m.toml'))`
on CPU (`CUDA_VISIBLE_DEVICES=`) and by instantiating the four mechanism modules alone.

## 0. Corrections to the brief's premises (load-bearing, read first)

- **C1 TSCT rank128 is not in any measured 191M config, and the code cannot apply it
  there.** `configs/train138m.toml:34` and `configs/cont_v1.toml:46` set
  `ffn_tsct_rank = 0`; no config in `configs/` sets 128 (grep `ffn_tsct_rank = 128`: 0 hits).
  Worse, `MoEFFN` builds both SwiGLUs with no rank argument (`model/moe.py:65-68`), so
  `ffn_tsct_rank` is silently inert whenever `moe_experts=1` — the 191M shape. Threading
  rank128 through both MoE SwiGLUs cuts 134,479,872 params (§1). **DECISION D1:** the
  measured dense FFN stays in the base; TSCT128 is a separately gated arm behind a P2
  code change, with its own total and token budget. The plan's line "TSCT rank128 both
  factors ternary" (`plan-next-model.md:16`) matches no measured build.
- **C2 The 5.23→4.84 curve's loop form is contradicted inside the repo.**
  `research/LOOPS-TRUTH.md:7` says that measurement was **residual** form, d384, 12k steps,
  `loop_loss_weight=0.5`. `research/loops/CORRECTION.md:30` calls the same numbers a
  "skip-free model". `research/ONLY-RESIDUAL-SEES.md:34-37` again says residual and that
  pure-form measurements are invalid. All three agree on the numbers
  (5.2319/5.0165/4.8815/4.8424 at 1/2/4/8 passes, `LOOPS-TRUTH.md:11-14`); they disagree on
  which form produced them. Therefore "middle-half pure improved 5.23→4.84" is **not**
  MEASURED. Window and form below are DECISION, and P1 must re-measure form × window.
- **C3 `cuda_graph=true` + loop depth sampling + IVF + KeyStore-with-loops are mutually
  refused by today's validators.** Depth sampling ∧ graph:
  `config_validate.py:864-868`. IVF index build inside a capture:
  `model/keystore.py:507-511`. KeyStore ∧ `loop_passes>1`: `model/model.py:324-343`.
  The primary draft (§6) therefore runs `cuda_graph=false`; keeping the graph is an
  ablation arm (§2.6), not a silent default. MEASURED graph benefit is 1.44×
  (`research/GRAPH-1.44.md:7-19`, older arm) — the P3 smoke must re-measure it here.
- **C4 Tape counters fire in code but are not armed.** `apply_tape` counts
  `tape_write`/`tape_read` (`loops.py:712-714`) but `train/wiring.py` has no tape arm
  (same debt listed in `NEXT-MODEL-GATES.md` §Implementation debt #1). P2 must arm both
  or `MissingReport` cannot catch a dead tape.
- **C5 The shipped JEPA segmenter yields zero pairs on pretrain streams.**
  `StepJepaHead.segment_loss` segments by SFT-mask runs (`model/step_jepa.py:115-124`);
  pretrain mask is all-ones (`NEXT-MODEL-DATA.md:173`), i.e. one run per row, no pair.
  §3 specifies a pretrain segmenter; without it JEPA-on-pretrain is inert by construction.

## 1. Backbone (unchanged where measured) + parameter arithmetic

MEASURED pattern (`configs/train138m.toml:18-45`, identical in `cont_v1.toml:30-57` and
`sft_posttrain_full.toml:20-50` except vocab/seq): 12 layers, `d_model=768`, `n_heads=12`,
`n_kv_heads=2`, `head_dim=64`, `d_ffn=3072`, `attn_pattern=["kda","kda","gqa"]` tiled
(8 KDA + 4 GQA), `c_lat=64`, `kda_chunk=64`, `embed_rank=128`, `weight_qat="ternary_native"`,
`factor_bits=2`, `hi_precision_blocks=1` (block 0 int4), `moe_experts=1, moe_topk=1,
moe_shared=1, moe_dispatch="capacity"` (two dense SwiGLU FFNs per block; the 1-expert
router is inert, `research/ROUTER-INERT.md:44-54` — counted here, renamed `ffn2` is a
P2 naming option, not a shape change), `lowbit_mode="nvfp4"`, `cuda_graph=true` in the
measured runs (see C3 for the next-model draft).

Vocab: **32,778** atomic (`NEXT-MODEL-DATA.md:6,43` MEASURED ids: 32768 `<|user|>`,
32769 `<|assistant|>`, 32770 `<|end|>`, 32771 `<|tool|>`, 32772 `<|result|>` retired,
32773 `<tool_call>`, 32774 `</tool_call>`, 32775 `<|system|>`, 32776 `<|think|>`,
32777 `<|/think|>`; re-verified this session against `tokenizer32k_atomic.json` via
`token_to_id`). Embed delta vs the 32,768 base: 10 rows × rank128 (`embed.py:44`) = **+1,280**.

### 1.1 Re-derived sum (base, before mechanism heads)

Built-model total for `train138m.toml` this session: **191,351,292** (matches
`tests/test_declared_params.py:6` and `cont_v1.toml:11`). Analytic cross-check:

| component | arithmetic | params |
|---|---|---:|
| Embedding factors `a[32768,128]`, `b[128,768]` | 4,194,304 + 98,304 | 4,292,608 |
| Per KDA block: attn (latent proj 163,840 + conv 5,120 + a_down/a_up 98,304 + a_bias 768 + beta 9,228 + gate 589,824 + head_norm 64 + proj 589,824 = 1,456,972) + norms 1,536 + MLP (2 SwiGLU × 7,077,888 + router 768 = 14,156,544) | | 15,615,052 |
| Per GQA block: attn (768×768 + 2×768×128 + 768×768 = 1,376,256) + norms 1,536 + MLP 14,156,544 | | 15,534,336 |
| Blocks: 8 KDA + 4 GQA | 8×15,615,052 + 4×15,534,336 | 187,057,760 |
| Final norm | 768 | 768 |
| Ternary/int4 scale params (built total − analytic) | 191,351,292 − 191,351,136 | 156 |
| **Total** | | **191,351,292** |

One dense SwiGLU: 3 × (768×3072) = 7,077,888 (`block.py:98-100`, built and counted).

### 1.2 TSCT rank128 arm (DECISION D1 — specified, not in base)

`FactorLinear` at rank128, both factors ternary (`tsct.py:77-78,119-124`, `factor_bits=2`):
gate/up `u[768,128]+v[128,3072]` = 491,520; down `u[3072,128]+v[128,768]` = 491,520;
per SwiGLU 1,474,560 (built and counted: `SwiGLU(768,3072,rank=128)` = 1,474,560).
Threaded through both MoE SwiGLUs (P2 must pass `rank=` in `moe.py:65-68`):
saving per block 2×(7,077,888−1,474,560) = 11,206,656; ×12 = 134,479,872.
TSCT128 total ≈ 191,352,572 (vocab 32778) − 134,479,872 ≈ **56.87M** (±~100 scale params;
recount from the built model at P2, gate `test_declared_params`). That is ≤195M but it is
not the ~191M sweet spot, and its Chinchilla budget is 20×56.87M ≈ 1.14B tokens, not
3.83B. **Mechanism to measure it:** P1/P3 arm `ffn_tsct_rank=128` vs base at equal tokens,
held-out BPB delta with 3 seeds (`NEXT-MODEL-GATES.md` §4 gate-4 rule). Do not bank the
3.83B budget on it.

### 1.3 Mechanism overheads (counted from built modules this session)

| mechanism | params | source |
|---|---:|---|
| Step-JEPA head (K=2×64) | 164,480 | `StepJepaHead(768)` built: to_slots 98,432 + slot_bias 128 + predictor 65,920 |
| Tape (64 cells × 768; cells are state, not params) | 1,772,544 | `Tape(64,768)` built: key/erase/add 3×589,824 + shift 2,304 + mix 768 |
| KeyStore projections (key/value dim 64) | 197,378 | `KeyStore(768,bits=4)` built: 4×49,152 + gate 769 + temperature 1 |
| LoopGates, passes=3 | 1,538 | 2 gates × (768+1); built even though pure form ignores beta (`loops.py:346` vs 332-344) |
| PassSignals `embed`, passes=3 | 2,304 | 3×768 (`passsignals.py:61`) |
| loop_anchor scalars (passes−1) | 2 | `model.py:131-133` |
| tape_alpha scalars (passes−1) | 2 | `model.py:140-144` |
| **Next-model total (dense base + vocab + all heads)** | **193,490,820** | ≤195M ✓ |

Export estimate: plan's measured ~2.17 bits/param → ~52MB body
(`plan-next-model.md:33`) + dense mechanism heads 2,134,402 params at bf16 ≈ 4.3MB →
≈56MB. DECISION: treat as estimate; P2 export audit measures the real bit average.

## 2. Loops, including the skip-free (pure) form

### 2.1 Supported modes and the chosen primary equation

Two modes stay supported behind `loop_form` (ablation is one key):

- `residual` (MEASURED production form, `production.toml:38`): `h ← h + β_p(h)·(Window(h) − h)`,
  β from `loops.py:7-8`. Valid depth evidence exists only here (`LOOPS-TRUTH.md:7`, C2).
- `pure` + `loop_no_skip=true` (required pair, `config_validate.py:539-543`): block as map
  `mlp(norm2(attn(norm1(x))))` with no identity term (`block.py:253-272`).

**Primary for the next model (DECISION D2): pure form with Huginn-style input injection
via the existing anchor**, because bare pure is MEASURED blind (prompt-swap Δ=0.000000
in all four arms, `ONLY-RESIDUAL-SEES.md:7-14`; Δ1.9e-6 after pass 2,
`SPECTRAL-EXONERATED.md:28-29`) and published injection ablation is decisive
(without injection PPL 39.85→9349 at R=64; with, 22.29→22.71, `LOOPS-LITERATURE.md:23,32`).
Equation, for window input `x` and max passes `P`:

```
h_0 = x
h_{p+1} = (1 − λ_p) · Norm(WindowPure(h_p + e_p)) + λ_p · x ,   λ_p = sigmoid(θ_p)
```

`Norm` is the model's final RMSNorm applied between passes (`loop_pure_norm=true`,
`loops.py:344`); `WindowPure` runs `run_pure` per block (`loops.py:158-172`);
`λ_p` is the existing learned per-pass anchor (`loop_anchor`, init 0.1 MEASURED-as-used
in archive damp arms; code `loops.py:348-352`, anchor = window input
`model.py:621-630,738`). This is the Huginn additive choice over `Norm(Block(h+x))`:
it reuses shipped code (ponytail rung 2) instead of a new input path, and its fixed
point depends on `x` by construction. Pass 0 harmonisation: today the first outer
traversal runs unanchored/unnormalised (`run_dual` comment, `loops.py:427-428`); P2
must apply the same equation from pass 0 or document pass 0 as a stem — one rule, tested.

### 2.2 State, pass embedding, window

- `h_0 = x` = window input after pre-window blocks (not raw embedding; raw-embedding
  `h_0` only if the window were the whole stack). MEASURED code path `model.py:628-635`.
- Pass embedding (DECISION): `loop_pass_signal="embed"` — one zero-init learned vector
  per pass added before the window (`passsignals.py:60-61,84-89`); 2,304 params at
  passes=3. Zero at init ⇒ step-0 function identical across arms. Requires
  `activation_store="bf16"` (`config_validate.py:557-562`).
- Window (DECISION D3): **middle half**, `loop_start_frac=0.25, loop_end_frac=0.75`
  → blocks `[3:9]` = KDA,KDA,GQA,KDA,KDA,GQA (6 blocks, 2 GQA). These are also the
  code defaults (`config.py:144-145`). Not MEASURED for pure form (C2); P1 ablation
  grid is {whole stack, middle half} × {residual, pure+anchor}.

### 2.3 Spectral treatment

**DECISION: `loop_spectral=0.0` (no cap), `loop_lipschitz=0.0` (no calibration),
Lipschitz probed, not enforced.** MEASURED basis: removing the 0.9 bound left blindness
bit-identical (`SPECTRAL-EXONERATED.md:16-22`) and production already ships 0.0
(`production.toml:40-41`). The 0.9 cap was exonerated as the cause; reinstating it
would reintroduce the suspect the ablation cleared. Watchdog instead:
`measure_lipschitz` probe (`loops.py:519-529`) at each eval; alarm if >1.0 sustained
(operator-norm caveat: finite-difference probes under-read by ~2.6×,
`research/loops/CORRECTION.md:18-26` — use power iteration on JVP in the probe).

### 2.4 Depth sampling, per-pass loss, eval/decode rule

- Training depth (DECISION D4): `loop_passes=3` (max trained), `loop_depth_min=2`,
  `loop_depth_sampling=true` → per step `P ~ Uniform{2,3}` (`trainer.py:528-535`),
  mean **2.5**. P=1 excluded per shipped finding that including one collapses gates
  (`config.py:156-159`). Published basis: randomised depth trains any-depth use;
  fixed-depth full-BPTT extrapolates badly (`LOOPS-LITERATURE.md:36,70`).
- Per-pass loss (MEASURED): `loop_loss_weight=0.5`, `loop_loss_passes=0` (all sampled
  passes supervised). 0.5 is the only valid depth measurement's value
  (`LOOPS-TRUTH.md:7,24`); 0.0 invalidates depth claims (`NEXT-MODEL-GATES.md` P5).
  Known cost on the residual arm: +13% throughput for 0.0023 BPB
  (`LOOPS-LITERATURE.md:69`) — re-measure on pure+anchor at P3.
- Eval/decode (DECISION): eval scores the pass curve at P ∈ {1,2,3} (P=1 labelled
  ablation-only, untrained depth) and promotes at **P=3**; decode runs fixed **P=3**.
  `loop_agree_stop=1.0` (off, `production.toml:45`) until an agreement rule is trained;
  adaptive/gate halting stays off in the base.

### 2.5 Throughput cost

Let `f` = window fraction (0.5 middle-half, 1.0 whole stack), `P̄` = mean passes.
Step multiplier vs 1-pass bare: `M = (1−f) + f·P̄` (embed/head/outer blocks run once).
Bare measured rate: median 25,344 tok/s, nominal 24,000 (`NEXT-MODEL-DATA.md:213-218`,
train138m journal). JEPA aux wall measured +5.2% at weight 1.0 (`JEPA-INTEGRATION.md:100-105`).

| mean passes P̄ | M (f=0.5) | tok/s @24k bare | 3.83B wall (graph-equiv.) | M (f=1.0) |
|---|---:|---:|---:|---:|
| 2.0 | 1.50× | 16,000 | 66.5 h | 2.0× (88.7 h) |
| 2.5 | 1.75× | 13,714 | 77.6 h | 2.5× (110.8 h) |

Graph-off penalty (C3, MEASURED 1.44× on an older arm): divide tok/s by 1.44 →
P̄=2.5 ≈ 9,524 tok/s, 3.83B ≈ 112 h. Tape adds ≈1.87M MACs/token/extra-pass
(3×768² projections + 64-cell read) ≈ +1.5% of step MACs at P̄=2.5 (DECISION estimate
from module shapes; P3 smoke measures). Token budget: **3.83B primary / 2.5B fallback**
if the unique-supply audit fails (MEASURED arithmetic, `NEXT-MODEL-DATA.md:222-245`).

### 2.6 P2 changes loops require

(1) Lift KeyStore∧loops refusal for the §5 attachment or keep the arms separate (§5);
(2) pass-0 anchor/norm harmonisation (§2.1); (3) depth-sampling∧graph stays refused —
the graph arm is `loop_depth_sampling=false, loop_passes=3, cuda_graph=true` as an
explicit P3 ablation, never silently combined.

## 3. Step-JEPA on pretrain streams

Prototype basis (MEASURED): step-JEPA rolls to unseen depth 6/8 at 0.852/0.667 exact vs
token-loop 0.033/0.027, with named confounds (`JEPA-STEP-PROTO.md:3-8,80-85`).
Real-model basis (MEASURED negative under the old recipe): turn-pooled segments gave
MSE 0.050→0.002 collapse and 0/3 cells both arms (`JEPA-INTEGRATION.md:226-235,256-260`).
Flaw + fix + measurement per mechanism is in §7; design:

- **Segmentation (DECISION D5). Primary: paragraph spans within a document** —
  maximal runs ending at blank-line token `ĊĊ` (id 1101 in `tokenizer32k_atomic.json`,
  verified this session) or single `Ċ` (id 201), merged to ≥32 tokens, capped at 512;
  consecutive paragraphs of one document are the steps (causally related, unlike
  consecutive packed documents). **Fallback: `<|end|>` (32770) document chunks** for
  rows with <2 paragraph spans. Precedence in chat/agent components (10% of mix):
  `<tool_call>…</tool_call>` blocks (ids 32773/32774, MEASURED §1) > assistant turns >
  paragraphs > EOS chunks. Sentence splitting is rejected: `.` merges into BPE tokens
  variably (session probe: `'.'` alone and `'par'+'a'+'.'` both occur), no single id.
- **Slots/normalisation (MEASURED recipe, `JEPA-INTEGRATION.md:178-204`):** K=2 slots ×
  64 dims, per-vector LayerNorm without affine on encoder **and** predictor output
  (`step_jepa.py:56-58,108,113`); stop-gradient targets (`step_jepa.py:139`).
- **Predictor (DECISION, flips shipped init):** residual MLP as built
  (`step_jepa.py:91-95`) but final layer init `N(0, 0.02²)`, **not zero** — zero-init
  starts at the identity answer when consecutive latents are similar, the diagnosed
  MSE-collapse path (`JEPA-INTEGRATION.md:227-229`). Gate: step-0 `‖pred−prev‖ > 0`
  and predictor grad norm > 0 (existing test shape, `JEPA-INTEGRATION.md:72-73`).
- **Anti-collapse calibration (MEASURED):** `step_jepa_var_weight=0.01`,
  `step_jepa_cov_weight=0.02` — weighted anti-collapse ≤25% of JEPA loss at init
  (measured 15.8% at step 0, `JEPA-INTEGRATION.md:188-192,219`). Watchdog W3 alarm
  at share >50% over 2 probes (`NEXT-MODEL-GATES.md` W3).
- **Contrastive negatives (DECISION, new):** InfoNCE on unit slots, weight 0.1,
  τ=0.1, negatives = other segments' targets in the same step (same-row excluded).
  Rationale: §10's fix removed variance domination but left MSE≈0 signal; negatives
  penalise the near-identical-latent solution directly. P2 adds
  `step_jepa_contrastive_weight` (default 0.1 in draft, ablatable) + counter
  `step_jepa_contrastive`. Ablate on/off at P3 — unproven until measured.
- **Loss weight vs CE (DECISION):** `step_jepa_weight=0.1` (JEPA §9's untried
  0.05–0.2 sweep range, `JEPA-INTEGRATION.md:155-156`; weight 1.0 measured
  inconclusive-to-worse, `:137-144`). P3 arms {0, 0.05, 0.1, 0.5}.
- **Counters (MEASURED names):** `step_jepa_loss` (required, `wiring.py:148-154`),
  journal parts `step_jepa_mse/var/cov`, `last_latent_std > 0.05`, pairs/step ≥90%
  of steps over 200 (`NEXT-MODEL-GATES.md` P4 table). New: `step_jepa_contrastive`.
- **Packed batches:** segmenter runs per packed-doc row (`[batch×pack_docs, seq]`);
  pairs never cross row, packed-doc seam, or batch row; spans cut by the window edge
  are dropped and counted (`step_jepa_spans_dropped`, DECISION counter). With
  `pack_docs=4` a 2048-token row still holds multiple paragraphs → pairs exist;
  with `pack_docs=1` the same holds intra-document (unlike the old mask segmenter, C5).
- **Overhead:** 164,480 params (§1.3); wall +5.2% measured at weight 1.0, expect ≤1%
  at 0.1 (DECISION, re-measure at P3).

## 4. Tape

Existing module (`tape.py`): measured flaws are (a) shift addressing fails reverse
(0/200 at len32, `plan-next-model.md:12`; copy 16→32 and reverse 16→32 both 0%,
`TAPE-TURING-TRUTH.md:41`) and (b) read share 0.03% of state norm (700 vs 2,027,484,
`TAPE-TURING-TRUTH.md:19-29`) making zeroing the read invisible.

- **Attachment (DECISION):** one tape, between loop passes over the §2 window
  (`apply_tape` after each extra pass, `loops.py:359,671-716`) — not per block
  (per-block would ×6 the 1.77M projection params for no measured reason).
  State persists across passes within a forward, resets per sequence
  (`model.py:481`); decode carriage across generated positions is a P2 wiring gap
  (no tape path in `decode.py` today — listed, not assumed).
- **Cells/dim (MEASURED configuration):** `tape_cells=64`, width = `d_model=768`
  (`model.py:134`; 64 is the measured run's bank, `TAPE-TURING-TRUTH.md:7`).
- **Read/write equations (existing code, content-addressing made primary):**
  addressing `w = softmax(8 · cos(W_k q, cells))` (`tape.py:59-68`), hard one-hot
  option exists for inference (`tape.py:65-67`); write
  `cells ← cells ⊙ (1 − w⊗σ(W_e v)) + w⊗tanh(W_a v)` (`tape.py:109-115`);
  read `r = Σ_c w_c · cell_c` (`tape.py:70-72`). The shift term in `move()`
  (`tape.py:117-128`) is ablated to zero in the primary arm via a new P2 key
  `tape_shift_weight=0.0` (DECISION D6; 1.0 = shipped control). Content-only is the
  plan's named fix (`plan-next-model.md:12`); its measurement is the reverse32 gate
  in §7, not this document.
- **Visibility (DECISION):** `tape_read_mode="learned"`, `tape_read_alpha=0.1` —
  per-pass learned scalar rescales the read to 10% of row state norm at init
  (`tape.py:74-107`, `model.py:139-144`). `add` (raw, 0.03%) is the MEASURED-decorative
  control arm. New counter `tape_read_share = ‖visible(r)‖/‖h‖` journalled (DECISION);
  alarm if <1e-3 sustained (W5 shape, `NEXT-MODEL-GATES.md`).
- **Loop interaction:** tape step runs after the anchor blend each extra pass, so
  pass p+1 reads cells written by pass p at the same token position
  (`loops.py:359-362` order: pure/anchor → tape → scratchpad).
- **Overhead/memory:** 1,772,544 params (+2 alpha). Inference state per sequence:
  2048 × 64 × 768 × 2B (bf16) = **192 MiB** + head 0.25 MiB. Counters `tape_write`,
  `tape_read` (arm in wiring, C4).

## 5. IVF knowledge store (KeyStore + TwoLevel IVF)

Storage (MEASURED shapes): per cell key 64 dims + value 64 dims at `keystore_bits=4`
(`keystore.py:65-77,115-118`; 4 is the measured A/B arm, `configs/keystore_k1.toml:17`),
quantised symmetric per token with STE (`keystore.py:231-251`); keys are the causal
4-gram of input embeddings, values the next-token embedding (`model.py:571-583`).
Attachment: read before the final block, causal mask j<i (`model.py:623-627`,
`keystore.py:682-734`). Overhead 197,378 params (§1.3).

- **Clusters/probes (MEASURED curve, `PYRAMID-IVF.md:50-57`):** k=1024 clusters;
  p=16 → recall@1 0.910 at 0.75% scan, 0.044s (5.4× faster than exact 0.240s);
  p=64 → recall 1.000 (256/256, read as ≥~0.99) at 3.79% scan, 1.518s in NumPy
  (6.3× *slower* — gathers, not a GPU wall measurement; plan gate requires GPU wall
  vs exact, `plan-next-model.md:32`). **DECISION D7: training fast path
  `keystore_ivf_probes=16` (existing default, `config.py:396-398`); recall path
  probes=64 for eval/export scoring.** Gate to hold: recall@1 ≥0.95 at scan ≤10%
  measured at p=64 on real keys at P3 (`NEXT-MODEL-GATES.md` §4 IVF row).
- **Rebuild cadence:** today the cache clears on every write/reset and builds lazily
  per row on first read, seed-fixed (`keystore.py:459-460,496-514`; build
  `ivf.py:38-113`, k-means++ on ≤8192 sample, 6 Lloyd iters, cap-bisect). For the
  in-window store that is **once per window write** (one write per forward,
  `model.py:583`). For a persistent 1M-fact store (DECISION): rebuild on bulk-load
  completion or every ≥10k new facts, freeze between rebuilds, and exact-scan the
  tail written since the build (new P2 feature — today's clear-on-write cannot do
  this). Counter exists as buffer `builds` (`keystore.py:173`); journal rebuilds/step.
- **Memory at 1M facts (packed arithmetic, `keystore.py:777-790`):** cells
  1M × (64+64) dims × 4 bits = 64 MB; per-cell fp16 scales 2×2B×1M = 4 MB;
  centroids 1024×64×2B = 128 KB; inverted-list ids 1M×4B = 4 MB. **≈72 MB.**
  (Training-window buffers are one cell/token/row, not 1M-deep.)
- **Write-masking rule (DECISION):** a cell is written iff supervision mask = 1,
  position > 0 (value needs a next token), and token ∉ {`<|end|>`, `<pad>`};
  prompts with mask 0 in SFT never write. Causal reads already enforce j<i
  (`keystore.py:711-712`); persistent-fact reads use `exclude_last=8` query margin
  (`keystore.py:677`). Counter `keystore_read`/`keystore_write` required
  (`wiring.py:34-45`); masked-write count journalled at P2.
- **Conflicts (C3):** IVF refuses inside capture (`keystore.py:507-511`) and
  KeyStore refuses `loop_passes>1` (`model.py:324-343`). P2: remove the loops
  refusal (read sits after the loop, before block 11 — cells are written from
  embeddings pre-loop and stay causal), keep graph-off for IVF arms. Both are
  code changes with tests, not config wishes.

## 6. Config draft (in this report only — not written to `configs/`)

Mechanisms ON, each ablatable by its flag. Two keys do not exist yet and are
commented as P2-required (`tape_shift_weight`, `step_jepa_contrastive_weight`) —
enabling them before their loader/field/test land is exactly the JEPA loader bug
(`JEPA-INTEGRATION.md:54-65`). `bytes_per_token` is a required field
(`config.py:497`) whose hardcoding caused the 17.7% denominator error
(`NEXT-MODEL-DATA.md:264-268`): value below is the hard15 whole-stream number,
**replace from the data-next manifest at corpus build (gate G2), never copy**.

```toml
# next_model_arch draft (P4 pretrain). NOT runnable until: data-next corpus built,
# P2 keys/changes in §2.6/§3/§5 landed, bytes_per_token recomputed from manifest.
[model]
layers = 12
d_model = 768
n_heads = 12
n_kv_heads = 2
head_dim = 64
d_ffn = 3072
vocab = 32778                    # atomic, ids §1 (MEASURED)
seq_len = 2048
attn_pattern = ["kda", "kda", "gqa"]
c_lat = 64
kda_chunk = 64
embed_rank = 128
weight_qat = "ternary_native"
lowbit_mode = "nvfp4"
hi_precision_blocks = 1          # block0 int4 (MEASURED, plan-next-model.md:16)
factor_bits = 2
ffn_tsct_rank = 0                # D1: dense MoE FFN measured; 128 = §1.2 ablation arm
moe_experts = 1
moe_topk = 1
moe_shared = 1
moe_dispatch = "capacity"
format_rank = 0
delta_experts = 0
# loops: skip-free primary (D2), residual = loop_form="residual", loop_no_skip=false
loop_passes = 3                  # max trained; sampled {2,3} below
loop_start_frac = 0.25           # middle half -> blocks [3:9] (D3)
loop_end_frac = 0.75
loop_form = "pure"
loop_no_skip = true
loop_pure_norm = true
loop_spectral = 0.0              # exonerated cap, §2.3
loop_anchor = 0.1                # Huginn injection lambda_p init
loop_pass_signal = "embed"
loop_loss_weight = 0.5           # MEASURED valid-depth value
loop_loss_passes = 0             # 0 = all sampled passes
loop_depth_sampling = true
loop_depth_min = 2               # mean passes 2.5 (D4)
loop_agree_stop = 1.0            # off
loop_gqa_every = 1
activation_store = "bf16"        # required by loop_pass_signal
tape_cells = 64
tape_read_mode = "learned"
tape_read_alpha = 0.1            # D6
# tape_shift_weight = 0.0        # P2-required new key (content-only primary)
keystore_bits = 4
keystore_search = "ivf"
keystore_ivf_clusters = 1024
keystore_ivf_probes = 16         # train fast path; recall path = 64 at eval (D7)
step_jepa_weight = 0.1           # D5
step_jepa_var_weight = 0.01      # <=25% anti-collapse share at init (MEASURED calib.)
step_jepa_cov_weight = 0.02
# step_jepa_contrastive_weight = 0.1   # P2-required new key

[data]
kind = "pretrain"
train = "data-next/train.bin"        # DECISION: build per NEXT-MODEL-DATA §2
heldout = "data-next/heldout.bin"
tokenizer = "tokenizer32k_atomic.json"
dtype = "uint16"

[train]
tokens = 3_830_000_000                # Chinchilla @193.49M ≈ 19.8 tok/param (see §2.5 fallback 2.5B)
batch = 1
pack_docs = 4                         # D9: measured-throughput basis; G7 pack=1 is the P3 alternative
accum = 1
lr = 1e-5                             # train138m measured start @8192 tok/step
warmup = 0.02
schedule = "wsd"
min_lr_ratio = 0.1
seed = 7
out = "runs/next_model"
eval_batches = 8
eval_every = 200
ckpt_every = 2000
grad_clip = 1.0
param_clip = 4.0
param_clip_decay = 0.99
weight_average = 0.995
weight_average_start = 0.5
bytes_per_token = 3.63578             # PLACEHOLDER hard15 value — recompute (G2)
grad_checkpoint = true
cuda_graph = false                    # C3: required by sampling+IVF today; graph arm §2.6
shadow_dtype = "bf16"
optimizer = "adamw8bit"
max_file_mb = 90
```

**Resume-identity keys** (`train/resume.py:36-138` list today) — P2 must add:
`model.tape_cells, model.tape_read_mode, model.tape_read_alpha, model.tape_shift_weight,
model.keystore_bits, model.keystore_search, model.keystore_ivf_clusters,
model.keystore_ivf_probes, model.step_jepa_weight, model.step_jepa_var_weight,
model.step_jepa_cov_weight, model.step_jepa_contrastive_weight, model.loop_depth_sampling,
model.loop_depth_min, model.loop_omega, model.loop_lipschitz, model.factor_bits,
model.hi_precision_blocks, model.kda_chunk`. Twin-resume bit-exact check at first
resume (`NEXT-MODEL-GATES.md` C3) covers the depth-sampling RNG draw.

**Expected counters per mechanism (smoke, steps 0–2, `MissingReport` armed):**

| mechanism ON | required counters >0 |
|---|---|
| loops (passes>1) | `loop_fwd`, `loop_bwd`, `pass_loss` (weight>0) |
| Step-JEPA | `step_jepa_loss`, pairs, `step_jepa_contrastive` (P2) |
| tape | `tape_write`, `tape_read` (arm in wiring, C4) |
| keystore+IVF | `keystore_write`, `keystore_read`, `keystore_ivf_scanned`, `keystore_ivf_probes` |
| ternary/nvfp4 | `ternary_ste_bwd`, `lowbit_calls` (`wiring.py:85-108`) |

Ablation deltas (one key each): loops `loop_passes=1`; pure→residual
`loop_form/loop_no_skip`; JEPA `step_jepa_weight=0` (logits bit-identical test exists,
`JEPA-INTEGRATION.md:69-71`); tape `tape_cells=0`; store `keystore_bits=0`;
IVF→exact `keystore_search="exact"`; TSCT `ffn_tsct_rank=128` (§1.2).

## 7. Risks: measured failure → fix → the measurement that catches its return

| # | mechanism: measured failure (flaw) → fix in this design → gate |
|---|---|---|
| R1 | Loops pure: input-independent fixed point, prompt-swap Δ0, Δ1.9e-6 by pass 2 (`ONLY-RESIDUAL-SEES.md:14-26`) → anchor injection + pass embedding + per-pass loss (§2.1) → P1 contraction distance `‖h_p−h_{p−1}‖` + prompt-swap Δ>1e-3 and pass-curve BPB at P=1/2/3 (plan gate, `plan-next-model.md:31`) |
| R2 | Loops spectral red herring: 0.9 cap blamed, removal changed nothing (`SPECTRAL-EXONERATED.md:21-22`) → cap off, probe instead (§2.3) → power-iteration Lipschitz probe each eval; alarm >1.0 |
| R3 | Loops depth claims from untrained passes: `loop_loss_weight=0` twice (`NEXT-MODEL-GATES.md:23`) → weight 0.5 + P5 gate → `pass_loss>0` counter test; `pass_loss_recorded` alone fails the claim |
| R4 | JEPA collapse: anti-collapse 94.6% of loss, then MSE 0.050→0.002 on near-identical turn latents (`JEPA-INTEGRATION.md:127-133,226-235`) → unit vectors + 0.01/0.02 weights + non-identity predictor + paragraph/tool-call segments + contrastive (§3) → W3 probe: share>50%, `last_latent_std≤0.05`, cos(z_t,z_{t+1})>0.99 alarms; depth-6 exact ≥0.80 proto gate |
| R5 | JEPA segmenter inert on pretrain: mask-runs = 1 segment/row (C5) → token-id paragraph/tool-call segmenter (§3) → `step_jepa_loss` pairs>0 from step 0, ≥90% of steps/200 |
| R6 | Tape decorative: read 0.03% of state, zeroing invisible (`TAPE-TURING-TRUTH.md:19-29`) → learned visibility α=0.1 (§4) → `tape_read_share` journalled; zero-read ablation must change output (`tests/test_tape.py` shape) |
| R7 | Tape addressing: shift fails reverse 0/200 len32 (`plan-next-model.md:12`) → content-only primary, shift ablated (§4) → reverse32 exact ≥0.50 gate (plan acceptance); shift arm as control |
| R8 | IVF: pyramid bound scans 84.5% (`PYRAMID-IVF.md:17-19`); IVF wall 6.3× slower than exact GEMM at p=64 in NumPy (`:65-70`) → IVF index + exact rescore, p=16 train / p=64 recall (§5) → recall@1≥0.95 @scan≤10% **and** GPU wall vs exact measured at P3; `keystore_ivf_scanned/probes` counters |
| R9 | Integration rot: loader silently dropped `step_jepa_weight` once (`JEPA-INTEGRATION.md:54-65`) → every new key ships with round-trip sentinel test (§6) → `test_every_model_config_field_round_trips` + built-object journal echo (Gates P2/P3) |
| R10 | Checkpoint ≠ journal: live-vs-average divergence 46.5 BPB once (`NEXT-MODEL-GATES.md:24`) → reload-and-rescore every save (C1) → promotion by reload score only, newest quarantined on divergence >0.05 BPB |

Skipped on purpose: MoR routing, loop scan/cascade, scratchpad, delta experts,
second tape banks — each needs its own P1 measurement before it earns budget in a
16GB/193M run. Upgrade path for each is the ablation row in §6, not a new mechanism.

## Appendix: DECISION list

D1 TSCT128 as gated arm, dense FFN base (§1.2). D2 pure+anchor primary, residual
supported (§2.1). D3 middle-half window [3:9] (§2.2). D4 depth sampling
Uniform{2,3}, mean 2.5, eval/decode fixed P=3 (§2.4). D5 JEPA weight 0.1,
paragraph-primary segmentation, non-identity init, contrastive 0.1 (§3).
D6 tape learned α=0.1, content-only addressing (§4). D7 IVF p=16 train / p=64
recall, 1M-fact rebuild cadence + write mask (§5). D8 `cuda_graph=false` primary,
graph = ablation delta (§6). D9 `pack_docs=4` measured-throughput basis vs
G7 `pack_docs=1` (§6). D10 token budget 3.83B / 2.5B fallback (§2.5).
