# SPEED-FLOPS-LEDGER 2026-12-18 — 600M v3 (649,638,543 params), RTX 5070 Ti 16 GB

Tags: **[M path:line]** = measured/read from journal or source constant; **[E formula]** = derived estimate, not profiled.
Scope: read-only analysis of `wt-v3` (HEAD ed9e76d tree) and `wt-phase0-snap` (same tree, Phase 0 journals).
Journals: `wt-phase0-snap/runs/loop_ab/a/run.jsonl` (4000 steps complete, graph=true, clean) and `a2` (live, attnres P1).
No GPU, no profiler, no training run was executed for this doc. All kernel-time attributions below are estimates until §5 is run.

**Two facts that change the reading of the prompt**
1. `lowbit_gemm_share` is a **FLOP ratio, not a time share** (`trainer.py:546-557`): `lowbit_flops/replay / (6*body*seen*loop_factor)`. `0.3203` (`run.jsonl:4034`) does **not** measure "GEMM = 0.29 s". See §2/§3.
2. KDA recurrence uses the **FLA Triton backend** in these runs, not the eager 640-iteration `_chunks` loop: wrapper default is `DORMOUSE_KDA_FLA unset -> 1` (`model/kda_fla.py:20-22`), `fla 0.6.1` is installed in the venv, and the live Phase 0 process env has no `DORMOUSE_KDA_FLA` override. The eager loop (`kda.py:264-371`) only runs with `DORMOUSE_KDA_FLA=0`.
   Conflict to resolve: `dormouse-kernels/src/dormouse_kernels/engine/kda_fla.py:25-33` says default OFF and FLA refuted (+0.0986 dBPB old paired gate), while the v3 wrapper defaults ON. Verify intended backend before interpreting quality or speed.
3. Old 191M reports' "already in tree" fixes are **not** in this v3 snapshot: `moe.py:113-199` has no experts=1 identity fast path; `eightbit.py:616-646` still launches one Triton kernel per parameter (515 param tensors); `loss.py` has no `_ChunkCE`; `quant.py` step code cache exists but defaults off.

## 1. Parameter + FLOPs ledger

Geometry [M config: `configs/train600m_run.toml:32-56`]: L=15, d=1280, heads=20, d_kv=1280, n_kv=2 (128), head_dim=64, d_ffn=5120, vocab=32773, embed_rank=128, attn 2:1 KDA:GQA (10 KDA, 5 GQA), c_lat=64, kda_chunk=64, MoE experts=1 topk=1 shared=1 dispatch=capacity (`loops/kda` config lines 40-52), grad_checkpoint=true, cuda_graph=true, seq 2048 × pack_docs 4 = **T=8192 tokens/step** [M `configs/train600m_run.toml:67,82-83`; TokenBin span `trainer.py:642-643`; `model.py:262-275`].

### Parameters [E shape sums; total agrees meta-count 649,638,543 at `configs/train600m_run.toml:4`]
| Module | Params | Notes |
|---|---:|---|
| Factored embed/head (tied) | 4,358,784 | `a[32773,128]` 4,194,944 + `b[128,1280]` 163,840 (`embed.py:43-45`) |
| Final RMSNorm | 1,280 | `model.py:105` |
| KDA attention (per block, no scales) | 3,737,428 | latent q/kv 262,144 (`projections.py:78-82`), conv 7,680, a 163,840, beta 25,620, gate/proj 3,276,800, a_bias 1,280, head_norm 64 (`kda.py:119-146`) |
| GQA attention (per block) | 3,604,480 | q 1,638,400, k/v 163,840 each, o 1,638,400 (`gqa.py:92-95`) |
| MoE/FFN (per block) | 39,322,880 | shared SwiGLU 19,660,800 + 1 routed SwiGLU 19,660,800 + router 1,280 (`moe.py:67-71`) = **90.80% of all params** [E 15×39,322,880/649,638,543] |
| Block norms | 2,560 | norm1+norm2 (`block.py:213,239`) |
| Ternary scale params | 199 | 9 KDA×16 + 5 GQA×11, 1 scalar/linear |
| **Total** | **649,638,543** | block0 int4 has no scale params; 1 KDA int4 + 9 KDA tern + 5 GQA tern |

### FLOPs ledger (matmuls only; 2 FLOPs/MAC; T=8192 tokens/step)
Multipliers: block matmuls ×4 = forward + checkpoint recompute (2) + backward dx and dw (2); head ×4 (recomputed inside `chunked_loss` checkpoint `loss.py:167-170`); embed ×3 (1 fwd + 2 bwd). `[E: shape products; lowbit rows cross-check exact counter]`

| Component | Fwd GFLOP/tok | Actual GFLOP/tok | Actual TFLOP/step | Basis |
|---|---:|---:|---:|---|
| FFN shared SwiGLU (15) | 0.58982 | 2.35930 (×4) | 19.3274 | `block.py:149-151,187-189`; 2·T·19,660,800 |
| FFN routed expert (15) | 0.62899 | 2.51597 (×4) | 20.6108 | M=slots=8736 not 8192 (`moe.py:149-155,190-193`): +6.64% rows |
| Router linear (15) | 0.00004 | 0.00015 (×4) | 0.0013 | [1280→1], bf16 fallback |
| KDA projections (10, incl beta) | 0.07457 | 0.29827 (×4) | 2.4434 | latent + a_down/up + beta + gate + proj (`kda.py:231-262`) |
| KDA conv (10, depthwise w=4) | 0.00015 | 0.00061 (×4) | 0.0050 | 1536 ch ×4 weights (`kda.py:119-126,237`) |
| KDA recurrence math (10) | 0.00778 | 0.03113 (×4) | 0.2550 | [E batch 4×20×64 tiles×1.245 MFLOP/tile; FLA chunk64 same order] |
| GQA projections (5) | 0.03604 | 0.14418 (×4) | 1.1811 | `gqa.py:166-176` |
| GQA SDPA (5) | 0.02621 | 0.10486 (×4) | 0.8590 | [E causal half: batch4×heads20×2·S²·64, S=2048] |
| Factored head (tied) | 0.00872 | 0.03487 (×4) | 0.2857 | [E 2·T·(128·1280+128·32773); `embed.py:52-54`] |
| Embedding b matmul | 0.00033 | 0.00098 (×3) | 0.0081 | [E 2·T·128·1280; `embed.py:48-50`] |
| **Matmul total** | **1.37266** | **5.49032** | **44.9767** | ×8192 tok/step |

Non-matmul ledger (not in 6N): norms 2 per block + final, RMSNorm/GLU/residual elementwise [M `fused.py:153-216`]; CE loss eager bf16 over 8192×32773 = 268.48M logits, ~14 FLOPs/logit ×3 forward/recompute/backward ≈ **3.76 GFLOP/step** [E], logits 0.537 GB per full pass [E 2 B×268.48M], memory-bound; optimizer AdamW8Bit ~20 FLOPs/param×649.6M ≈ **13 GFLOP/step** [E], memory-bound 6.50 GB/step [E grad 1.30 + shadow 2.60 + m/v 2.60 GB]; EMA ~same class, 25 GB/step [E fp32 expand+stochastic re-code]. CE and optimizer are bandwidth/latency costs, not FLOP costs.

**Totals vs 6N**: total params N=649,638,543 → 6N = **3.89783 GFLOP/token** [E 6×N] = **31.931 TFLOP/step** [E ×8192]. Actual matmul = **5.49032 GFLOP/token, 44.9767 TFLOP/step**, ratio **1.4086×** [E]. Composition of the excess: 4/3=1.333× from grad-checkpoint recompute (one extra full forward pass: 11.245 TFLOP/step [E]), ×1.029 from MoE capacity slots (+544 rows/block on routed expert = +1.284 TFLOP/step actual [E]), ×1.025 from attention/conv activation matmuls not in 6N (+1.119 TFLOP/step [E]), ×1.005 from tied embed/head used as both input and output (head recomputed ×4, embed ×3 [E]).

**Journal cross-checks** (journal a, 4000 steps):
- `lowbit_flops = 81,281,450,770,432,000` [M `run.jsonl:4032` counters] → **20.32036 TFLOP/step** [E /4000/1e12] = forward + recompute of the 14 ternary blocks; single forward = **10.16018 TFLOP/step**, matching shape reconstruction to <1e-12 [E 2·8192·sum(lowbit weights)+capacity rows].
- `lowbit_bwd_dx_dense = lowbit_bwd_dw_dense = 10.16018 TFLOP/step` each [M `run.jsonl:4032`; 704,000 calls/4000=176/step], so lowbit projections alone = **40.6407 TFLOP/step = 90.4% of all matmul FLOPs** [E 40.6407/44.9767]; 20.320 fp4 forward (incl recompute), 20.320 bf16 backward (dx+dw).
- Remaining 4.336 TFLOP/step [E 44.9767−40.6407] = block0 int4 projections 2.9070 (bf16 all 4 passes, [E 4×0.72674 fwd]), tern beta/router 0.0163, head 0.2857, embed 0.0081, GQA SDPA 0.8590, KDA recurrence 0.2550, conv 0.0050.

## 2. Time ledger

### Measured step wall time (journal a)
| Window | Median step_s | Mean step_s | Tok/s (median) | Evidence |
|---|---:|---:|---:|---|
| steps 0–1998 (no EMA) | **0.7946 s** | 0.7945 s | **10,310** | [M `run.jsonl` steps 0..1998; step 1998 `run.jsonl:2013`] |
| step 1999 first EMA update | 0.9093 s | — | 9,009 | [M `run.jsonl:2014`] |
| steps 1999–3999 (EMA every step) | **0.8938 s** | 0.8939 s | **9,165** | [M `run.jsonl` steps 1999..3999] |
| step 3999 (quoted 0.895 s/step) | **0.8957 s** | — | **9,146.1** | [M `run.jsonl:4030`] |
| Whole run 0–3999 | 0.8827 s | **0.8442 s** | 9,280 / 9,737 | [M `run.jsonl`] |

**EMA cost is directly measured**: median jumps +0.0992 s (+12.5%) between step 1998 and 1999 [E 0.8938−0.7946], exactly where `progress=(step+1)/4000` first reaches `weight_average_start=0.5` (`config.py:157`; update call `trainer.py:695-704`; `ema.py:83-116`), and `weight_avg_updates=2001/4000` [M `run.jsonl:4032` counters]. EMA adds **99 ms/step** during the second half of the run (≈50 ms averaged over the full 61,035-step 500M-token run; ~5.8% of total wall time). `step_s` timer includes data load (`trainer.py:649-662`), graph replay + eager optimizer step (`graph.py:521-522`), EMA update, excludes eval/ckpt (`trainer.py:639-708,744-832`).

`a2` (same + attnres P1, live journal): at step 944, median >=10 **1.309 s** [M `wt-phase0-snap/runs/loop_ab/a2/run.jsonl` steps 10..944], latest 1.30–1.36 s, min 1.072 s; no EMA yet (50% start is step 1999). Prompt's ~1.10 s/step is not reproduced in the live journal; observed cost vs arm a pre-EMA is ~+0.51 s/step [E 1.309−0.7946]. Treat a2 figures as live/partial.

### What `lowbit_gemm_share=0.3203` actually says
`gemm_share = lowbit_flops/replay / (6·body·seen·loop_factor)` (`trainer.py:546-557`), replay=2 (`trainer.py:544`), body=**645,278,479** block params [E 649,638,543−4,358,784−1,280], seen=32,768,000 tokens, loop_factor=1 (`config.py:97-100`). Check: `(81.28145e15/2)/(6·645.278479e6·32.768e6) = 0.32034` → **0.3203** [E, matches `run.jsonl:4032,4034`]. It means lowbit forward GEMM FLOPs = 32.0% of nominal 6N body FLOPs; it is not a time fraction.

**Call / quantise reconciliation (verified in journal):**
- `lowbit_calls` = **352/step** every step [M `run.jsonl` step records; total 1,408,000 = 4000×352 at `run.jsonl:4034`]. Count: 176 lowbit linears = 9 ternary KDA blocks×14 (8 attn: q_lat,q_up,kv_lat,kv_up,a_down,a_up,gate,proj + 6 FFN: shared+routed gate/up/down) + 5 GQA×10 (4 attn +6 FFN). Each runs twice (forward + checkpoint recompute) = **352** [E 2×(9·14+5·10)]. Block0 int4 is `NativeInt4Linear` and never calls `lowbit_mm` (`lowbit.py:82-92`); beta (bias) excluded (`lowbit_mm.py:524`); router shape [1,1280] fails `%64` (`lowbit_mm.py:527-530`). Backward runs once per linear: `lowbit_bwd_dx_dense=dw_dense=176/step` [M `run.jsonl:4032`], `lowbit_fp4` = calls =352/step [M].
- `lowbit_quantise` = **240/step** [M `run.jsonl` steps; total 960,000 (`run.jsonl:4034`); `lowbit_quantise_fp4=960,000` at `run.jsonl:4032`]. Count: 120 distinct activation quantise tensors per forward ×2 checkpoint recompute =240. Per KDA block 10: normed shared by q_lat/kv_lat/gate, q_lat out, kv_lat out, `work_x` fp32 for a_down, a_down out, proj/gated, shared FFN input, shared down input, routed input, routed down input. Per GQA block 6: normed shared q/k/v, attention out→o_proj, shared in/out, routed in/out. 9×10+5×6=120 [E]. Cache `_PACKS` (`lowbit_mm.py:206-229`) is reused only within a live tensor; recompute makes new tensors.
- `code_builds` = **176/step** [M `run.jsonl:4032` counters 704,000/4000]. `lowbit_mm.prepare` force-builds all 176 modules (`lowbit_mm.py:294-316`), then **each of the 352 forward calls rebuilds them again** because `_code_cache=False` under body_only/grad-checkpoint (`trainer.py:233-241`; `graph.py:355-359,398`) and `_step_cache` env default off (`quant.py:45`; `cached_read` early-returns `build()` at `quant.py:187-207`). So per step: 176 prepare builds + 352 call builds = **528 weight-code rebuild sets** (3 per module) [E]; this is a real non-GEMM cost and an env-only lever (§4).

### GEMM floor vs non-GEMM residual (not a profile)
Measured peaks: fp4 GEMM 483 TFLOP/s, bf16 dense 90.5 TFLOP/s [M prompt/card]. Using actual FLOPs from §1:
- fp4 forward GEMM 20.320 TFLOP/step → **42.1 ms** at 483 TF [E 20.320/483].
- bf16 tensor-core GEMMs 24.396 TFLOP/step (lowbit dx+dw 20.320 + block0 2.907 + GQA SDPA 0.859 + head 0.286 + embed/router/beta 0.024) → **269.6 ms** at 90.5 TF [E 24.396/90.5].
- KDA recurrence fp32 math 0.255 TFLOP/step → **2.8 ms** even at 90.5 TF [E 0.255/90.5], optimistic; small kernels likely much slower.
- **Peak-rate GEMM floor = 314.5 ms/step (0.315 s)** [E 42.1+269.6+2.8], ceiling **26,051 tok/s** at 100% peaks and zero non-GEMM [E 8192/0.3145]. At realistic 70–80% GEMM efficiency, GEMM alone = **0.393–0.449 s** [E].
- Therefore on the late step (0.8938 s): EMA measured 0.0992 s; remaining after peak GEMM floor = **0.4801 s** [E 0.8938−0.0992−0.3145] of non-GEMM work **plus GEMM inefficiency**. At 70% GEMM efficiency the unaccounted non-GEMM is ~0.346 s [E 0.8938−0.0992−0.449]. The common "GEMM 0.29 s / non-GEMM 0.61 s" split is not measured; 0.29 s is close to the 100%-peak floor and cannot be the actual GEMM time if bf16 GEMM runs below peak.

### Where non-GEMM time probably goes (ranked; all unprofiled items need §5)
| # | Site | Estimate / measured | Basis + what confirms |
|---:|---|---|---|
| 1 | **EMA update** (active steps ≥1999) | **99 ms measured**; ~25 GB/step → 34 ms bandwidth floor [E] | Exact step 1998→1999 discontinuity [M `run.jsonl:2013-2014`; `ema.py:83-116`]; confirm by CUDA-event timing `avg.update` + torch.profiler around it |
| 2 | **Weight-code rebuild 3×/step** (prepare + both forward calls) | **EST 25–60 ms** [E: 528 rebuild sets ×176-module kernels ~15 kernels each ≈ 7.9k nodes; traffic 10–16 B/param×3×601.85M ≈ 18–29 GB → 25–40 ms at 729 GB/s] | `lowbit_mm.py:294-316,206-229`; `quant.py:187-207,45`; `graph.py:298-299,359,398`; counters `code_builds=176` [M `run.jsonl:4032`]. Confirm profiler: `Abs`/`copy_`/`aten::to` counts and graph capture/nodes |
| 3 | **Activation quantise 240 kernels/step** (fp4 GEMM operand pack) | **EST 15–25 ms**; 3.84B elements/step → ~10.0 GB traffic → 13.7 ms floor [E: 1.919B elem/fwd×2 recompute×(2B read+0.5B write)] | `lowbit_mm.py:216-229,262-279`; counts 240 [M `run.jsonl:4034`]. Confirm profiler kernel rows `_quant_fp4_kernel` / quantise ops |
| 4 | **`param_clip` loop inside graph** | **EST 15–50 ms**; 515 param tensors × ~9 tiny kernels ≈ 4.6k graph nodes; grad traffic ~6.5 GB → 9 ms floor [E] | `gradclip.py:67-89`; 515 tensors [E 2 embed+1 norm+15 blocks: 23+9×41+5×24]; `param_clip_scaled=42.6/step` [M `run.jsonl:4032` 170,551/4000]. Confirm profiler/A-B clip-off arm; old 138M fused-clip +2.3% number is dated |
| 5 | **AdamW8Bit eager launch loop** (outside graph) | **EST 10–30 ms**; 515 Triton launches + 6.5 GB traffic → 8.9 ms floor [E] | `eightbit.py:616-646`; `graph.py:521-522` body_only; old 191M profile had 28 ms self-CUDA +24 ms CPU at 395 params (dated). Confirm isolate `optimizer.step()` with CUDA events/profile |
| 6 | **Block0 int4 dequant every forward+recompute** | **EST 15–40 ms**; 43.05M weights × 8-level compare (temp [W/32,32,8] ≈ 344M elems ≈ 688 MB bf16 per op) ×2 passes → ~5 GB; plus block0 bf16 forward 1.453 TFLOP/step → 16 ms floor vs ~3 ms if fp4 [E] | `lowbit.py:35-48,82-92`; `block.py:265-270`; block0 weights 43.05M [E 3,728,384+39,322,880]. Confirm profiler int4 ops + isolated GEMM timing |
| 7 | **FLA KDA casts/project tails** | **EST 10–40 ms**; adapter casts q/k/v/beta float32 + g log; 10 layers × [4,20,2048,64]=10.49M elem/tensor (~42 MB each) → ~3–8 GB traffic [E]; KDA fp32 mats floor 2.8 ms [E] | `model/kda_fla.py:20-37`; `dormouse-kernels/.../kda_fla.py:70-107`; `kda.py:231-262,285-294`. Confirm profiler kernel names / FLA chunks; *not* the eager 640-iter loop unless `DORMOUSE_KDA_FLA=0` |
| 8 | **Eager bf16 CE + chunked head recompute** | **EST 5–30 ms**; logits 0.537 GB/full pass; 3–4 passes ≈ 1.6–2.1 GB → 2.2–2.9 ms floor [E]; eager cross_entropy extra casts/softmax | `loss.py:30,110-136,167-170`; bf16 logits fail fp32 fused-CE test (`loss.py:119`; `embed.py:52-54`), so `F.cross_entropy` fallback; `ce_fused.py:132-141` needs fp32, `linear_ce` unwired (`ce_fused.py:376-397`). Confirm profiler CE/copy rows |
| 9 | **MoE capacity routing + padding** | **EST 8–25 ms**; +544 rows on routed expert = +6.64% routed = **+1.284 TFLOP/step actual** [E] (~3 ms fp4 + ~6 ms bf16 floors) + sort/gather/index_add ~2 GB → 2.8 ms floor [E] | `moe.py:113-199`, slots `149-155`; router/topk/counts still run despite experts=topk=1 [M source]; config `moe_dispatch="capacity"` `run.toml:52`. Confirm profiler gather/index_add kernels + dense-path timing |
| 10 | **Fused norm/GLU/residual remainder** | **EST 20–50 ms**; elementwise traffic over 8192-wide hiddens (GLU hidden [8192,5120] bf16 =84 MB per read/write) × recompute+bwd | `fused.py:153-216,194-216`; `block.py:329-338`; `kda.py:258-262`. Confirm profiler |

## 3. Ceiling arithmetic

Current actual matmul rate at 0.895 s/step: **50.3 TFLOP/s** [E 44.977/0.895] = **10.4% of fp4 peak** (or nominal 6N 31.931/0.895 = 35.7 TF/s). The naive 31.93 TFLOP / 0.29 s = 110 TF = 23% of 483 TF mixes nominal 6N against actual 44.98 TFLOP/step and compares bf16 backward FLOPs to the fp4 peak; the binding number is the bf16 backward floor: **22.36 TFLOP/step /90.5 TF = 0.247 s/step**, i.e. **33.15k tok/s ceiling** [E 8192/0.247] even with zero forward/non-GEMM time.
- **100k tok/s** = step **81.92 ms** [E 8192/100000], 10.9× faster than 0.895 s. Nominal 6N requires **389.8 TFLOP/s** = 80.7% of measured 483 TF fp4 peak with every FLOP fp4 and zero non-GEMM [E 3.8978e9×1e5]. Actual current FLOPs 5.490 GFLOP/tok require **549.0 TFLOP/s > 483 TF peak** [E], so impossible before cutting FLOPs (dropping recompute ×0.75 → 33.73 TFLOP/step still needs 412 TF = 85% fp4 peak for all GEMM). **100k as configured: not reachable on this card.**
- **25k tok/s** = **327.7 ms/step** (2.73× current) [E]; **30k** = **273.1 ms/step** (3.28×) [E]. Current bf16 backward GEMM alone floors at 247 ms; at 70% bf16 MFU it is 353 ms > the entire 25k step. So 25–30k **requires fp4 backward** (at minimum dw; dx+dw for margin), non-GEMM cut several-fold, and GEMM at ≥75–85% of peaks. Per-token useful rates: 25k=97.4 TF, 30k=116.9 TF (>bf16 dense peak 90.5 TF, so bf16-everything cannot reach even 25k).
- **Sober range for a fused/mega-kernel program** [E using peak-floor scenarios × 0.7–0.8 GEMM efficiency + assumed fused non-GEMM budget 0.06–0.15 s/step]:

| Program | GEMM peak floor | 0.7–0.8 MFU GEMM + 0.06–0.15 s non-GEMM | Sober tok/s |
|---|---:|---|---:|
| Fused/mega kernels only, bf16 backward (current dtypes) | 314.5 ms [E] | 0.45–0.60 s | **13.7–18.1k** |
| + fp4 dw (allowed under graph today; `graph.py:132-140`) | 223.2 ms [E fp4 30.48/483 + bf16 14.24/90.5 + rec] | 0.34–0.47 s | **17.5–24.2k** |
| + fp4 dx+dw (needs dx-under-graph segfault fix `graph.py:132-141`) | 132.0 ms [E fp4 40.64/483 + bf16 4.08/90.5 + rec] | 0.23–0.32 s | **25.6–35.6k** |

Thus fused/mega-kernel work alone lands ~14–18k; **25–30k requires full fp4 backward + reducing non-GEMM from current ~0.35–0.55 s (incl. 99 ms EMA) to ~0.08–0.15 s** (≈3–5× cut) and 75–85% GEMM MFU. Reaching 25k at 70% MFU + 0.10 s non-GEMM needs full fp4 bwd (0.289 s total, 28.4k); at 30k requires 0.265–0.315 s total, i.e. near the 25k/30k top of the sober band and no bf16 backward.

## 4. Ranked attack list

| Rank | Lever | Expected gain (estimate unless marked) | Cost / risk | Confidence | File:line seam | Cheap verification (GPU-free later) |
|---:|---|---|---|---|---|---|
| 1 | **`DORMOUSE_STEP_CODE_CACHE=1`** (env only) — prepare-once, forward hits cached codes; kills 352 of 528 rebuild sets | **EST 20–50 ms/step** (3–6%); removes ~5k tiny graph nodes; no FLOP change | Low: capture/memory test; CPU tests already exist (`tests/test_step_code_cache.py`); cached code copies ~2.1 GB already exist in graph pool | High | `quant.py:45,182-207`; `lowbit_mm.py:294-316`; `graph.py:298-299,359,398` | 20-step arm env=1 vs 0 on temp config: step_s, peak, loss parity, graph replay clean [M code cache default off] |
| 2 | **Fused EMA update** in one Triton/device kernel (or disable EMA at ~0.018 BPB quality cost) | EMA measured **99 ms/step** second half [M]; fused floor ~34 ms → **save 60–80 ms late** (~3.5–4.5% full run); disable saves 99 ms late | Medium for fused kernel; low if frequency/off change (quality risk) | High on baseline; High fusion floor reachable | `ema.py:83-116`; `trainer.py:695-704`; `config.py:157` | Isolate `avg.update` CUDA-event ms + profiler; validate fused int8 stochastic rounding vs reference on 2 steps |
| 3 | **Enable fp4 dw** (`lowbit_backward="dw"`, graph-safe) — moves 10.16 TFLOP/step dw bf16→fp4 | **EST 50–110 ms/step** net (bf16 dw at 70% ≈160 ms vs fp4 ≈35 ms minus transpose/pack ~15–30 ms) | Medium: extra `quantise_transposed`/pair packs; quality/grad parity gate; config default off | Medium (packing/capture overhead unmeasured at 600M) | `lowbit_mm.py:391-405`; `fp4_bwd.py:290-339`; `graph.py:132-140`; `config.py:53` | 20-step graph arm + parity/loss vs baseline; profile dw packs; memory peak |
| 4 | **Selective grad-checkpoint off for k blocks** using 5.46 GiB headroom (peak 10.07 vs 15.53 GiB usable [M prompt/journal]) | Each uncheckpointed block removes 0.745 TFLOP/step fwd (1.66% actual) + forward non-GEMM; **EST 60–180 ms** if 4–8 blocks fit (7–20%) | Medium-high: OOM/graph-pool/EMA-boundary risk; code edit; must re-test code-cache interaction | Medium | `model.py:207-223`; `trainer.py:233-241`; `graph.py:309-339` | Memory probe per-block saved activations; partial-ckpt arm with loss parity and peak ≤13.5 GiB margin |
| 5 | **Fuse param-clip (+ optional AdamW small-param bucketing/EMA tail)** | clip **EST 15–50 ms**; AdamW launches **EST 10–30 ms**; merged tail could save ~40–100 ms late | Medium (Triton kernels, Philox counter-based rounding, graph capture) | Medium; clip node count known (515 params) | `gradclip.py:67-89`; `eightbit.py:616-646`; `eightbit_triton.py:38-95` | Profile named clip/Adam ops; time clip/Adam in isolation; synthetic parity 3 steps |
| 6 | **Block0 int4 dequant once/step or fused Triton dequant** (optionally packed 4-bit forward) | **EST 10–30 ms**; removes half of 43.05M-weight 8-level compare traffic; optional fp4 fwd saves ~13 ms more | Medium: cache invalidation after optimizer; parity int4 grid | Medium | `lowbit.py:35-48,82-92`; `block.py:265-270` | Profile int4 kernel rows/count; time block0 forward vs blocked fp4 arm |
| 7 | **Wire fused linear+CE / bf16-safe fused CE** (`linear_ce` exists unwired; cast/route fp32) | **EST 5–25 ms**; cuts eager CE cast/softmax traffic | Low-medium: fp32 requirement; loss/grad parity; chunk recompute interaction | Medium | `loss.py:110-136`; `embed.py:52-54`; `ce_fused.py:132-141,376-397` | Profile CE/copy rows; parity loss/grad on one chunk; 20-step speed |
| 8 | **MoE experts=1/topk=1 identity fast path + exact slots=8192** (no routing, no +544 padding rows; currently absent in v3) | **EST 10–25 ms**; saves +1.284 TFLOP/step actual + routing copies/kernels; exact math (softmax top1 =1) | Low: structural fallback for experts=topk=1; preserve `dropped`/counters; router grad None divergence | High math; medium gain | `moe.py:113-199,149-155` | Unit parity loss/grads vs current; 20-step timing; verify capacity drop semantics |
| 9 | **Fuse activation quantise into norm/GEMM producer epilogues + KDA project epilogues** (norm+pack, GLU epi, KDA alpha/beta/gate epilogues) | **EST 10–25 ms** for quantise; more for KDA epilogues; floor ~13.7 ms quantise traffic [E] | High: many new kernels/parity anchors | Medium-low initial | `lowbit_mm.py:206-229,262-279`; `kda.py:231-262`; `block.py:153-189` | Profile quantise/KDA elementwise rows; parity shape-by-shape |
| 10 | **Port missing v3 fixes / fusions from old 191M branch** (Chunk CE, Adam bucket, MoE identity, step cache were on other branch; only cache exists in v3) | Overlaps ranks 1,5,7,8; avoid double-count | Low-medium merge/testing | Medium | compare `loss.py`, `eightbit.py`, `moe.py`: v3 lacks them [M source] | Diff behavior/parity tests on v3; 20-step arm |

**Rust / own-language answer.** Quantified dispatch evidence: at 191M a launch-bound bench collapsed 203.6 ms→9.88 ms (20.6×) with CUDA graph (dated fact [M prior `SPEED-TECH.md`]); at 600M, CUDA graph already captures the whole forward+checkpoint recompute+backward+param-clip+finite mask+global clip (`graph.py:289-339,497-525`), so Python host dispatch inside those phases is gone. Prompt's 9262 vs 9231 tok/s (0.33%) says dispatch is hidden; our journals show eager smoke median 0.9806–0.9975 s/step (8,212–8,354 tok/s) [M `wt-v3/runs/loop_ab/a/run.jsonl` steps 1..199, `runs/train600m_smoke/run.jsonl`] vs graph pre-EMA 0.7946 s (10,310 tok/s) [M `run.jsonl`], but those are different runs/dirty tree, not a clean A/B (0–23% range). What remains outside the captured graph is 515 Triton optimizer launches (`eightbit.py:625-646`), the eager EMA Python/torch loop (~99 ms measured, bandwidth-bound ~25 GB), data copies, and one replay launch; a Rust/non-Python host can at most cut the ~515 launch/Python overhead (single-digit to low-tens ms; e.g. 515×5–30 µs =2.6–15 ms [E]) and cannot change GPU kernels or the 247 ms bf16 backward floor. A custom DSL only moves the number if it emits the same fused CUDA/Triton kernels (mega-kernel work); rewriting the host language today is **not** a speed lever for the 0.895→0.3 s gap.

## 5. Open measurements for the manager (GPU free)

1. **Run the profiler driver below** (`tools/profile_step.py` is stale: it uses fp32 model/plain AdamW/no pack_docs/AdamW8Bit). Do both eager (kernel names) and graph (CPU/tail/replay) modes; capture chrome traces in `/tmp/opencode/`. If Kineto collapses graph replay to `cudaGraphLaunch`, also profile around `GraphStep(...)` capture or eager `train_step`, and rely on CUDA-event component timings. `nsys`/`ncu` are not installed (`which nsys` empty); if installed, use `nsys profile --cuda-graph-trace=node --trace=cuda,nvtx`.
2. Record: top rows by `self_cuda_time_total` and `self_cpu_time_total`; kernel counts for weight rebuild (`Abs`, `copy_`, `aten::to`, shifts), quantise, clip, Adam, EMA, CE, int4, KDA/FLA, MoE gather/index_add. Compare measured ms to §2 estimates; do not report an unprofiled split.
3. Isolated CUDA-event timings: `avg.update`, `optimizer.step`, `graph.graph.replay`, `graph.step`, TokenBin batch copy, and a step with `weight_average=0` (skip `avg.update`). Confirm EMA 99 ms and measure Adam/clip floors.
4. 20-step measurement arms (temporary config copy with `out=/tmp/opencode/...`, same data/seed): (a) `DORMOUSE_STEP_CODE_CACHE=1` vs 0 — step_s, peak, loss parity, replay clean; (b) `lowbit_backward="dw"` with graph=true vs off — speed, parity, memory, check `lowbit_bwd_dw_fp4` counters; (c) MoE identity/exact-slots unit parity then speed; (d) block0 dequant cache/arm.
5. Partial-checkpoint memory probe: log saved-tensor bytes per block or try uncheckpointing k blocks; target peak ≤13.5 GiB (headroom above measured 10.07 GiB) and check EMA boundary/graph replay; measure step gain per k.
6. Resolve backend/quality intent: confirm `DORMOUSE_KDA_FLA` should be unset (FLA active) vs 0; if FLA active, recheck the adapter's refuted-quality note before using speed numbers; run 20-step FLA=0 vs 1 only if needed (eager loop expected much slower).
7. Clean graph-vs-eager A/B on the same snapshot/config (20–50 steps, same window) to settle 9262 vs 9231 tok/s vs journal 8.2–10.3k; test `lowbit_backward="both"` eager for quality/speed and whether dx+graph segfault still reproduces (keep graph refusal until proven).
8. Re-measure `a2` after it finishes (attnres P1 cost is already large in live journal); do not quote the prompt's ~1.10 s without the journal's final median.

Exact profiling command (writes only `/tmp/opencode`; run with the GPU free, from `wt-phase0-snap`):

```bash
cat > /tmp/opencode/profile_600m.py <<'PY'
import argparse, statistics, torch
from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import build_optimizer
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.gradclip import PerParamClip
from dormouse_train.train.ema import WeightAverage
from dormouse_train.train.step import train_step
from dormouse_train.data.bin import TokenBin

p = argparse.ArgumentParser(); p.add_argument("--mode", choices=["eager", "graph"], required=True)
p.add_argument("--steps", type=int, default=3); a = p.parse_args()
cfg = load_config("configs/loop_ab/a.toml")
torch.manual_seed(cfg.train.seed)
model = DormouseModel(cfg.model, grad_checkpoint=cfg.train.grad_checkpoint).to("cuda").to(torch.bfloat16)
opt = build_optimizer(model, cfg, 4000)
clip = PerParamClip(model.parameters(), multiple=cfg.train.param_clip, decay=cfg.train.param_clip_decay)
tok = TokenBin(cfg.data.train, cfg.data.dtype)
span = cfg.model.seq_len * cfg.train.pack_docs
x, y = tok.batch(0, cfg.train.batch, span, cfg.train.seed)
def ev(fn, n=5):
    torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(n): fn()
    e.record(); e.synchronize(); return s.elapsed_time(e) / n

if a.mode == "graph":
    avg = WeightAverage(model, decay=cfg.train.weight_average, start=0.0)
    avg.update(model, progress=0.6)  # seed mix state so timing is steady-state, not first-copy
    g = GraphStep(model, opt, batch=cfg.train.batch, seq_len=span,
                  clip=cfg.train.grad_clip, device="cuda", param_clip=clip, body_only=True)
    for _ in range(3): g.step(x, y, lr=cfg.train.lr)
    print("ema_ms", ev(lambda: avg.update(model, progress=0.6)))
    print("opt_ms", ev(lambda: opt.step()))
    print("replay_ms", ev(lambda: g.graph.replay()))
    print("step_ms", ev(lambda: g.step(x, y, lr=cfg.train.lr)))
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False) as prof:
        for _ in range(a.steps):
            g.step(x, y, lr=cfg.train.lr); avg.update(model, progress=0.6)
        torch.cuda.synchronize()
else:
    for s in range(2):
        xs, ys = tok.batch(s, cfg.train.batch, span, cfg.train.seed)
        train_step(model, opt, xs.to("cuda"), ys.to("cuda"),
                   clip=cfg.train.grad_clip, param_clip=clip)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False) as prof:
        for s in range(2, 2 + a.steps):
            xs, ys = tok.batch(s, cfg.train.batch, span, cfg.train.seed)
            train_step(model, opt, xs.to("cuda"), ys.to("cuda"),
                       clip=cfg.train.grad_clip, param_clip=clip)
        torch.cuda.synchronize()
prof.export_chrome_trace(f"/tmp/opencode/dorm600_{a.mode}_trace.json")
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=80))
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30))
PY
cd /home/sehaxe/dormouse2/wt-phase0-snap
PYTHONPATH=src:/home/sehaxe/dormouse2/core/src CUDA_VISIBLE_DEVICES=0 \
  /home/sehaxe/dormouse2/wt-v3/.venv/bin/python /tmp/opencode/profile_600m.py --mode graph
PYTHONPATH=src:/home/sehaxe/dormouse2/core/src CUDA_VISIBLE_DEVICES=0 \
  /home/sehaxe/dormouse2/wt-v3/.venv/bin/python /tmp/opencode/profile_600m.py --mode eager
```
