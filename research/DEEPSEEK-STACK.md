# DeepSeek stack steal-list for our minimal engine

Date: 2026-12-12. Research only: no `src/` edits, no commit. Working tree
`/home/sehaxe/dormouse2/train`.

Labels: **VERIFIED** = primary fetched this session, URL + section/file named.
**REPORTED** = secondary/news or a primary abstract-level claim only.
**UNKNOWN** = not disclosed in fetched material. **ABSENT** = searched in the
fetched primary and not present (scope stated). Nothing below invents an
unpublished DeepSeek internal.

Our-engine fit baseline (local, cited once): 1-2 consumer GPUs (RTX 5070 Ti
16 GB + RTX 5060 Ti 16 GB, PCIe P2P, **no NVLink**,
`research/TWO-GPU-DDP.md` header); ternary weights in the 191M production
config with `lowbit_mode="nvfp4"` forward, bf16 backward
(`research/SPEED-100K.md:3-7`); clean reference 25,340 tok/s, step_s median
0.3233 s, peak 3.045 GiB, 191,351,292 params (`research/ENGINE-PRO.md:9-13`);
backward non-GEMM is the wall (55% of step in the retracted-era profile,
`research/SPEED-100K.md:31-36`); ENGINE-PRO target modules: `core/` 900 LOC,
`data/` 650, `model/` 2,400, `kernel/` 1,300, `train/` 1,100, `serve/` 450,
whole-step CUDA-graph capture is THE step, banned host-sync patterns R1-R7
(`research/ENGINE-PRO.md` §2-3). Fit columns below judge against that.

## Sources fetched (primary)

1. DeepSeek-V3, arXiv:2412.19437v2 HTML (`https://arxiv.org/html/2412.19437v2`):
   §2.1.1 MLA, §2.1.2 MoE/bias balancing, §2.2 MTP, §3.1-3.4 infra/FP8/PD
   serving, §4.2 hyper-parameters, §4.5.1-4.5.2 + Tables 4-5, §5.4.3, App. B.
   Abstract page for totals (`https://arxiv.org/abs/2412.19437`).
2. DeepSeek-R1, arXiv:2501.12948v2 HTML (`https://arxiv.org/html/2501.12948v2`):
   §2.1 GRPO, §2.2 rewards, §2.3, §3 pipeline + cold start, §3.1 reward models,
   §3.2.1-3.2.2 RL stages, Table 3 stage results, App. B.3.1-3.2 data/cold-start.
3. GitHub `deepseek-ai/*` READMEs/code fetched raw or via `github.com`:
   DeepEP `README.md`; DeepGEMM `README.md` (raw); FlashMLA `README.md`;
   DualPipe `README.md`; EPLB `README.md` (raw); DeepSeek-V3 `README.md` (raw),
   `inference/generate.py` (raw), `inference/model.py` (raw).
4. Adjacent primaries (abstract-level only): SGLang arXiv:2312.07104,
   vLLM/PagedAttention arXiv:2309.06180 (SOSP 2023). Everything deeper on
   those two is marked UNKNOWN below.

## Practices

### Snapshot table

| # | Practice | Measured gain claimed (conditions) | Fit here? | Steal cost |
|---|---|---|---|---|
| 1 | MLA latent KV compression (§2.1.1) | KV cache = latent + decoupled RoPE key only; "performance comparable to MHA" at 671B/128K ctx. No isolated tok/s in fetched V3 sections. | Train-from-scratch only; plug-in already rejected locally. | 5-8 c |
| 2 | MoE aux-loss-free bias balance (§2.1.2) | Ablation Table 5 (HTML rows): e.g. 37.3->39.3, 51.0->51.8, 27.1->29.6 on most benchmarks; 15.7B/1.33T + 228.7B/578T arms. Benchmark labels lost in HTML table rendering. | Dormant: prod MoE is experts=1 (inert). Cheap to add when MoE>1 revives. | 0.5-1 c |
| 3 | Sequential MTP depth-1 (§2.2, §4.5.1, §5.4.3) | Table 4 (HTML rows): e.g. 39.0->41.4, 20.7->26.8, 25.4->31.4, 10.7->12.6; inference 2nd-token acceptance 85-90%, 1.8x TPS with speculative decoding (§5.4.3). | Retest DeepSeek-exact form at 191M; our prior MTP form/scale differed. | 2-3 c + run |
| 4 | FP8 fine-grained training (§3.3, App. B) | Rel. loss err vs BF16 <0.25% at ~16B/1.33T and ~230B/0.9T; GEMMs "theoretically doubles" bf16 speed. | Design principles stealable; kernels not drop-in (SM90/SM100 only). | 3-5 c |
| 5 | DualPipe (§3.2.1, DualPipe repo) | Bubble (PP/2-1)(F&B+B-3W) vs 1F1B (PP-1)(F+B); full comm overlap at compute:comm ~1:1, PP16/EP64. | No at 1-2 GPUs (why below). | N/A |
| 6 | DeepEP all-to-all (§3.2.2, DeepEP repo) | 160 GB/s NVLink vs 50 GB/s IB; 20 SMs saturate both; ≤4 nodes/token. No end-to-end tok/s in fetched README. | No on PCIe/no-NVLink 2-GPU (requirements break, below). | N/A |
| 7 | EPLB redundant experts (§3.4.1-3.4.2, EPLB repo) | Prefill: 32 redundant experts (1/GPU extra); decode: EP320, 64 GPUs host replicas. No isolated % in paper. | No without EP fleet; planner idea only. | N/A (fleet) |
| 8 | PD disaggregation (§3.4) | Prefill unit 4 nodes/32 GPU (TP4×DP8, EP32); decode unit 40 nodes/320 GPU (TP4×DP80, EP320). SLO+throughput rationale, no isolated speedup %. | No at 2 GPUs now; KV-transfer arithmetic below. | N/A now |
| 9 | Speculative decoding deployment (§5.4.3) | 85-90% acceptance, 1.8x TPS (DeepSeek's own eval, V3). Eagle prod numbers: ABSENT. | Only if MTP acceptance passes our 40% gate locally. | bundled with #3 |
| 10 | CUDA graphs in DeepSeek inference code | Demo `generate.py`/`model.py`: ABSENT (no graph, no compile; per-token Python loop, per-expert Python loop). DeepEP/DeepGEMM READMEs mention graph use in comm/masked-GEMM contexts. Fleet serving: UNKNOWN. | We are ahead: graph step + decode capture already shipped. | 0 (keep ours) |

### 1. MLA vs our GQA/CSA/HCA

WHAT: cache only a compressed KV latent `c^KV = W^DKV h` (d_c=512) plus a
decoupled RoPE key `k^R` (64/head); keys/values are up-projected from the
latent at use (`c^KV`, `k^R` are the blue-boxed cached vectors). Query
compression d_c'=1536. Production: 128 heads x 128 dims, 61 layers, d=7168.
SOURCE: VERIFIED, V3 §2.1.1 equations (1)-(11), §4.2 hyper-parameters.
Demo code: `inference/model.py` MLA class, `attn_impl="absorb"` default:
`kv_cache` shape `[max_batch, max_seq_len, kv_lora_rank]` +
`pe_cache` `[..., qk_rope_head_dim]`; naive arm expands to per-head caches.
GAIN: paper claims comparable-to-MHA quality with "significantly reduced KV
cache" (§2.1.1). No isolated tok/s number in fetched sections: UNKNOWN.
FIT: our GQA is 2 kv-heads x 64 dims x2 (K+V) = 512 B/token/layer bf16
(`research/CONTEXT-CSA-HCA.md` §2-3); HCA compresses over time (m'=128),
MLA compresses over heads/dimension per token. They compose in principle
(V4 CSA/HCA keeps an MLA-style shared latent per
`research/CONTEXT-CSA-HCA.md` §1), but our separate-K/V adaptation defers
the shared latent explicitly (§2 "Deferred"). Plug-in mean-pool HCA failed
(relerr 0.69-0.92 vs gate 0.05, §5.2 there); trained compression is a
different claim (§5.3 there: learned compressor, RMSNorm, sink, trained
from scratch). COST: 5-8 c for a from-scratch variant in `model/`
(attention protocol) + `serve/` decode state. RISK: high; needs its own
compression-trained checkpoint before any quality claim.

### 2. MoE aux-loss-free balance + fine-grained/shared experts

WHAT: 1 shared + 256 routed experts/layer (first 3 layers dense), top-8
routed, intermediate 2048, sigmoid affinities normalized over the selected
set. A per-expert bias `b_i` is added **only for top-K selection**; gating
values use raw affinities. Each step `b_i -= gamma` if overloaded,
`+= gamma` if underloaded (gamma=0.001 for first 14.3T tokens, 0.0 for the
last 500B). Tiny sequence-wise aux loss alpha=0.0001 remains. No token
dropping; routing limited to at most M=4 nodes/token.
SOURCE: VERIFIED, V3 §2.1.2 eqs. (12)-(20), §4.2. Demo `model.py` Gate:
`bias` parameter exists **only when `dim == 7168`**, added to scores for
group/topk selection, weights gathered from pre-bias scores.
GAIN: VERIFIED direction + Table 5 numbers (labels lost in HTML rendering,
so cite next to the table, not as named benchmarks): aux-loss-free beats
aux-loss on most benchmarks at both scales. Expert-specialization claim
§4.5.3/App. C (16B models, Pile loads).
FIT: production `moe_experts=1` makes the router mathematically inert
(softmax over 1 element = 1.0, router grad exactly 0;
`research/MOE-VS-DELTA.md` §1, `research/ROUTER-INERT.md`). Our `moe.py`
already has a `balance_bias` updated from local hits (the same idea,
hard-file finding #8 in `research/TWO-GPU-DDP.md`). Steal is the exact
discipline (bias routing-only + batch-wise γ update + near-zero α),
~30-60 LOC in `model/moe.py`. COST: 0.5-1 c. RISK: low as code, dormant
until MoE>1 returns; at experts=1 it proves nothing.

### 3. MTP multi-token prediction

WHAT: sequential (not parallel-head) depth-D modules; D=1 in production.
Each module concatenates RMSNorm(prev-depth hidden) with RMSNorm(shared
embedding of token i+k), projects `M_k in R^{d x 2d}`, runs one Transformer
block, predicts via the **shared** output head. λ=0.3 (first 10T) then 0.1.
MTP modules discarded at inference, or reused for speculative decoding.
SOURCE: VERIFIED, V3 §2.2 eqs. (21)-(25), §4.2 (D=1, λ schedule), §4.5.1,
§5.4.3. Model weights: MTP module = 14B of the 685B HF total (VERIFIED,
DeepSeek-V3 `README.md` §3 note).
GAIN: VERIFIED Table 4 direction ("consistently enhances ... most
benchmarks", 15.7B/1.33T and 228.7B/540B arms; HTML numbers in snapshot
table). Training cost: one extra Transformer block per depth (~1/61 of
forward at D=1) plus head; exact wallclock delta: UNKNOWN (not stated).
Inference: 85-90% 2nd-token acceptance, 1.8x TPS with speculative decoding
(§5.4.3, their eval conditions = "various generation topics").
FIT: our `model/mtp.py` exists but is FLAG-class (154 code lines,
`research/MINIMAL-ENGINE.md` §2). Our measured MTP verdict used other
forms at 17.8M params: shared head worse by 0.40-0.62 BPB, separate heads
neutral (+0.0064) but 2.4x slower, acceptance t+2 = 10.84% shared / 2.87%
separate vs our 40% gate (`research/MTP-DEAD.md:7-25`). That does not test
the sequential causal-chain form at 191M. COST: 2-3 c adapt + one 800-step
run. RISK: scale threshold (see Contradictions).

### 4. FP8 mixed-precision training

WHAT: all three Linear GEMMs (Fprop/Dgrad/Wgrad) in FP8 (E4M3 everywhere);
embedding, head, gating, norms, attention stay BF16/FP32; master weights,
grads, optimizer moments: FP32 master/grads, BF16 moments. Fine-grained
online scaling: activations 1x128 tiles, weights 128x128 blocks; FP32
promotion on CUDA cores every N_C=128 MMA elements; FP8 cached activations;
FP8 dispatch in MoE (combine stays BF16).
SOURCE: VERIFIED, V3 §3.3.1-3.3.3, App. B.1-B.2 (block-wise Dgrad diverges
at ~16B/300B tokens; tile-wise 1x128 required). DeepGEMM README confirms
the kernel side now: SM90 needs FP32 scale factors, SM100 packed UE8M0;
"up to 1550 TFLOPS on H800" news line (VERIFIED as README text, conditions
in linked PRs not fetched).
GAIN: VERIFIED rel. loss error <0.25% vs BF16 at both ablation scales.
FIT: contrast with our stack is instructive. Our nvfp4 path computed a
different function: same-checkpoint CE 6.7651 (nvfp4 fwd) vs 10.1807 (dense),
per-row E2M1 quantiser L2 error 11.49%; absorbed on healthy checkpoints
(0.0012-0.022 nat) but catastrophic and masking on a diverged one (3.42 nat);
fix was eval under `autocast(enabled=False)` + `lowbit_mode=off` default,
costing the +16% nvfp4 speed (`research/NVFP4-WAS-WRONG.md`). DeepSeek's
guards (high-precision islands, online per-tile max, periodic FP32
promotion) are exactly the missing class. But DeepGEMM drop-in is
impossible here: VERIFIED requirements are SM90/SM100 + CUDA 12.9+
(DeepGEMM `README.md`); our consumer cards are not in that list.
Steal = design (blockwise scales + promotion interval + precision islands),
implemented in our `kernel/lowbit_mm.py` / `scaled_mm`, gated same-window.
COST: 3-5 c. RISK: medium; FP8 on sm120 consumer tensor cores is its own
kernel problem, and our wall is 55% non-GEMM anyway (`SPEED-100K.md`).

### 5. DualPipe

WHAT: bidirectional pipeline schedule; within an F/B chunk pair, attention,
dispatch, MLP, combine (backward split into input/weight parts) are
rearranged so all-to-all + PP comm are hidden; SM split tuned by hand.
SOURCE: VERIFIED, V3 §3.2.1 + Table 2; `DualPipe/README.md` schedule table
(DualPipeV variant, same bubble formula, PP/2 devices).
GAIN: bubble (PP/2-1)(F&B+B-3W) vs 1F1B (PP-1)(F+B) at 2x params/device;
meaningful only with PP stages x microbatches. Production: PP16.
FIT: N/A at 1-2 GPUs. With PP=1 there is no bubble to hide; with PP=2 on
PCIe the formula's premise (many stages, comm:compute ~1:1 from cross-node
EP) does not hold, and our full 191M replica fits one 16 GB card
(`research/TWO-GPU-DDP.md` #17). COST: do not spend. RISK: adopting it
would force pipeline splits + recapture boundaries onto a graph step that
already runs whole-step captured.

### 6. DeepEP all-to-all overlap

WHAT: expert-parallel dispatch/combine kernels (incl. FP8 dispatch) over
NVLink intra-node + IB inter-node; token first IB to same-index GPU on
target node, then NVLink to the expert GPU; ≤4 nodes/token; 20 SMs
(warp-specialized, 10 channels) saturate both links.
SOURCE: VERIFIED, V3 §3.2.2 (NVLink 160 GB/s ≈ 3.2x IB 50 GB/s); DeepEP
`README.md` (EPBuffer dispatch/combine, deferred epilogues for overlap,
`do_cpu_sync=False` GPU-side counts for decode).
GAIN: comm overhead "near-zero" / fully hidden under DualPipe at their
compute:comm ratio (§3.2.1). No standalone tok/s in fetched material.
FIT — what breaks at 2 consumer GPUs (VERIFIED requirements, DeepEP
README): Linux, Python ≥3.10, **Hopper-or-newer GPUs**, CUDA 13.1+,
PyTorch ≥2.10, NCCL ≥2.32.3, **NVLink intranode + RDMA internode**; EP
dispatch/combine "require GPU SMs". We have no NVLink (PCIe P2P only) and
no RDMA fabric, and sm120 is outside the stated Hopper+ line as written.
Even setting binaries aside: 2 GPUs means EP=2, node-limited routing and
IB/NVLink overlap have nothing to overlap. Local P2P bandwidth itself:
UNKNOWN (not measured in `research/TWO-GPU-DDP.md`).

### 7. EPLB redundant experts

WHAT: duplicate heavy experts, heuristically pack replicas to GPUs
(hierarchical by expert group for prefill, global for decode); weights
refreshed periodically from online load stats.
SOURCE: VERIFIED, V3 §3.4.1 (prefill: 32 redundant, 1 extra per GPU,
repacked every ~10 min) and §3.4.2 (decode: EP320, 64 GPUs hold replicas);
EPLB `README.md` (`eplb.rebalance_experts`, two policies; load prediction
explicitly out of scope).
GAIN: load balance only; no isolated % in fetched text: UNKNOWN.
FIT: planner assumes an EP fleet and a load estimator. At 1 GPU there is
no placement problem. The pure packing heuristic is the only portable
piece, and it buys nothing until EP>1 exists here. COST: N/A now.

### 8. PD disaggregation + KV transfer

WHAT: separate prefill and decode fleets (units in snapshot table);
prefill overlaps two micro-batches (attention/MoE of one with
dispatch/combine of another); decode overlaps attention of one with
dispatch+MoE+combine of another; decode batch/expert usually ≤256 tokens,
memory-bound, so few SMs for comm.
SOURCE: VERIFIED, V3 §3.4.1-3.4.2. KV-transfer mechanism/bandwidth on their
fabric: UNKNOWN in fetched sections (no transfer protocol stated).
FIT: rationale is fleet SLO/throughput (prefill compute-bound vs decode
latency-bound fleets sized 32 vs 320 GPUs). At 2 GPUs the transfer is the
wrong shape: our full bf16 KV is 512 B/token/layer x 4 GQA layers
= 2 KB/token (`research/CONTEXT-CSA-HCA.md` §3), i.e. 256 MB at 128K and
7.63 GiB at 4M; handing that across PCIe between phases, then recapturing
two graph shapes, pays a bubble single-GPU co-location does not have.
Revisit only if serve load forces phase-specialized cards. (vLLM PD
disaggregation specifics beyond the 2023 PagedAttention paper: UNKNOWN,
only abstract fetched.)

### 9. Speculative decoding in production

WHAT: MTP module drafts token t+2, main model verifies; acceptance
85-90%, 1.8x TPS (their eval). SOURCE: VERIFIED, V3 §5.4.3.
Eagle/MTP production numbers from other deployments: ABSENT in fetched
primaries. FIT: gated entirely by local acceptance (see #3); our last
measurement was 10.84%/2.87% at 17.8M, far under our 40% gate.

### 10. CUDA graphs in their inference code

WHAT (fetched code): `inference/generate.py` is a plain per-position
Python loop (`model.forward(tokens[:, prev_pos:cur_pos], prev_pos)` per
step, host `finished.all()` check); `inference/model.py` MoE forward loops
experts in Python with `torch.where` per expert + `dist.all_reduce`.
No `CUDAGraph`, no `torch.compile` anywhere in the fetched files.
SOURCE: VERIFIED by reading both files (raw `main` branch).
Adjacent VERIFIED mentions: DeepEP README ("CUDA Graph capture for
copy-engine collectives", `BucketBuffer`); DeepGEMM README (masked grouped
GEMM "when CUDA graph is enabled" for decode). Production fleet graph use:
UNKNOWN. FIT: we already capture the whole training step and the decode
step (`research/ENGINE-PRO.md` §1-2); the demo is a correctness reference,
not a serving template. Steal nothing here; keep ours.

### Adjacent: SGLang RadixAttention, vLLM PagedAttention

VERIFIED (abstracts fetched): SGLang = RadixAttention (KV reuse across
shared prefixes via a radix tree) + compressed-FSM structured decoding,
"up to 6.4x higher throughput" vs prior systems on agent/RAG/multi-turn
style workloads (arXiv:2312.07104 abstract). vLLM = PagedAttention
(virtual-memory-style KV paging, near-zero KV waste, block sharing),
"2-4x throughput at same latency" vs FasterTransformer/Orca (arXiv:2309.06180
abstract). Chunked prefill, continuous batching schedules, PD
disaggregation in current vLLM/SGLang: UNKNOWN (not fetched as primary
docs/code). FIT: RadixAttention fits our `serve/` directly (one consumer,
agentic prompts with long shared system/few-shot prefixes); PagedAttention
fits less well because ENGINE-PRO serve design preallocates persistent
state pools per session and bans mid-session reallocation.
DeepSeek's own README §6.2 notes SGLang supports V3 with FP8 KV cache +
Torch Compile (VERIFIED, DeepSeek-V3 `README.md` §6.2) — i.e. the stack
they recommend for serving is not their demo loop.

## R1 post-training: what transfers

VERIFIED pipeline (R1 paper §3, Fig. 2): thousands of human-aligned
cold-start long-CoT examples -> RL stage 1 (GRPO + language-consistency
reward) -> rejection sampling + SFT on 800K supervised (reasoning +
non-reasoning) -> RL stage 2 (rule rewards for reasoning + model-based
helpful/safety rewards for general data, temperature 0.7, preference
rewards only in final 400 of 1700 steps; more steps -> reward hacking).
GRPO details that matter: advantage = group-normalized reward, no value
net; lr 3e-6, KL beta 0.001, clip epsilon **10** (not 0.2 — flagged as
load-bearing, §3.2.1), 16 samples/question, ref model refreshed every 400
steps, 8192 rollouts split into 16 minibatches, 1 inner epoch. Stage table
(Table 3): e.g. IF-Eval 46.6 (Zero) -> 83.3 (R1), AlpacaEval 24.7 -> 87.6,
AIME 77.9 -> 79.8, MMLU-Pro 68.9 -> 84.0.
Rewards: rule-only for reasoning (answer match / compiler tests) +
format; neural RM explicitly rejected for reasoning ("susceptible to
reward hacking", §2.2); helpful RM = 66K pairs, Δ>1 filtered,
length-matched; safety RM = 106K pointwise.
ABSENT in fetched sections: any tool-use RL stage, and any designed
length reward (length growth is reported as emergent, §2.3/App. C;
language-consistency is the only auxiliary reward term stated).
Transfer to our posttrain, in order of cost: (a) rejection-sampling SFT
(generate-and-verify against rule checkers we already have: exact answer,
unit tests) needs no RL infra and reuses our SFT path — 2-4 c for the
loop at 191M scale; (b) GRPO-lite only after (a) shows headroom, with
epsilon=10 and ref-refresh cadence copied literally; (c) model-based
rewards last (hack risk documented in-source). Small-model specifics
(distillation vs RL at our scale): UNKNOWN from fetched sections —
Appendix F exists but its numbers were not extracted here.

## Synthesis

### Steal list ranked (top 5)

1. **FP8 fine-grained scaling design in our GEMM path** (V3 §3.3 +
   DeepGEMM layout discipline; kernel module `kernel/lowbit_mm.py`,
   budget 1,300 LOC total). Gain basis: <0.25% rel. loss err vs BF16 at
   16B/230B scales (VERIFIED) vs our nvfp4's measured wrong-function
   failure (LOCAL). Prerequisite honesty: backward GEMM is 31.5% of step
   and non-GEMM 55% (LOCAL profile), so ceiling here is ~1.5x even if GEMM
   were free. Cost 3-5 c. Gate: fixed-checkpoint CE parity vs bf16
   (the `NVFP4-WAS-WRONG` protocol: eval never in lowbit) + same-window
   `scaled_mm` tok/s vs current nvfp4 arm, bracketed controls
   (`SPEED-100K.md` method).
2. **Sequential depth-1 MTP, DeepSeek-exact form** (model module
   `model/mtp.py` FLAG -> engine, ~200 LOC delta). Gain basis: Table 4 /
   85-90% acceptance / 1.8x TPS at 15.7B+ scales (VERIFIED); local prior
   form failed at 17.8M (LOCAL). Cost 2-3 c + run. Gate: acceptance on our
   191M ckpt ≥40% (our standing gate) AND BPB@800 vs control at equal
   tokens; fail either = discard, per `research/MTP-DEAD.md` rule.
3. **MLA latent KV (trained from scratch)** (`model/` attention protocol
   + `serve/` state, 5-8 c). Gain basis: their comparable-to-MHA claim +
   KV-bytes arithmetic; local plug-in HCA rejection bounds what is NOT
   being claimed. Gate: short from-scratch run, BPB vs GQA control at
   equal params/tokens + KV bytes/token/layer vs CSA/HCA ledger
   (`research/CONTEXT-CSA-HCA.md` §3: GQA 512 B/token/layer bf16; HCA
   15.3 MiB/layer at 4M; full KV 7.63 GiB at 4M).
4. **RadixAttention prefix cache** (`serve/`, ~250 LOC). Gain basis:
   SGLang abstract claim up to 6.4x on shared-prefix workloads
   (VERIFIED abstract; conditions = their agent/RAG/multi-turn set).
   Cost 3-4 c. Gate: TTFT/prefill tokens on repeated system-prompt +
   few-shot workload vs cold serve, same ckpt, greedy-sha parity.
5. **R1 rejection-sampling SFT for posttrain** (`posttrain/` + rollout
   script). Gain basis: R1 stage table (VERIFIED) for the full pipeline;
   our slice is only the rejection-SFT step. Cost 2-4 c. Gate: held-out
   rule-verifiable set (math/code) pass@1 before/after, same ckpt, equal
   SFT tokens vs non-rejection SFT control.
Conditional #6 (cheapest, dormant): aux-loss-free bias discipline in
`model/moe.py` (0.5-1 c) — only if a real MoE>1 arm is ever queued.

### Do-not-steal list

- DualPipe at 1-2 GPUs: PP bubble does not exist at PP=1; needs PP16-class
  staging + a comm:compute ratio we do not have.
- DeepEP/EP fleet (incl. EPLB replication): VERIFIED requirements need
  NVLink + RDMA + Hopper+; we have PCIe P2P consumer cards, EP=2 at most.
- PD disaggregation on PCIe: fleet SLO rationale (32 vs 320 GPU units);
  at 2 GPUs KV transfer + dual graph shapes cost more than co-location.
- DeepSeek demo inference loop as a serve template: per-token/per-expert
  Python loop, no graph/compile — strictly behind our captured decode.
- FlashMLA/DeepGEMM binaries as drop-ins: VERIFIED SM90/SM100 (DeepGEMM)
  and SM100/SM103-only current FlashMLA (its README dropped Hopper/V3 in
  the 2026.09.30 line; Hopper support lives at pinned commit ba89a34) —
  neither targets our consumer sm120 cards; steal designs, not wheels.

### Contradictions resolved

- **MoE works (theirs) vs dense wins (ours).** Theirs: 671B total / 37B
  active, 256 routed experts, 14.8T tokens; ablations at 15.7B/1.33T and
  228.7B (VERIFIED). Ours: 191M params, 800 steps x 8,192 tok = 6.55M
  tokens/arm; widened dense BPB@800 3.1078 beats MoE-1+1 3.6053 by 0.4975
  and delta-experts 3.5774 (LOCAL, `research/MOE-VS-DELTA.md` §6-7), and
  our MoE arm was experts=1 with an inert router — it never tested routing
  at all. Threshold statement: expert specialization is a
  data-and-scale effect (their own ablation floor is 15.7B params /
  1.33T tokens); below it, dense is the measured winner. Both numbers
  stand; no contradiction.
- **MTP helps (theirs) vs MTP dead (ours).** Their form: sequential
  causal chain, shared embedding+head, D=1, λ 0.3->0.1, measured at
  15.7B+/540B+ tokens, acceptance 85-90%. Ours: shared/separate parallel
  heads at 17.8M params / 10-12M tokens, acceptance 10.84%/2.87%
  (LOCAL). Form and scale both differ; the local verdict kills our form
  at our scale, not theirs at theirs. Retest is steal #2 under our gate.
- **FP8 trains fine (theirs) vs nvfp4 computed the wrong function (ours).**
  Theirs keeps attn/norm/embed/head/gating at BF16/FP32, FP32 masters,
  online 1x128/128x128 scales, FP32 promotion every 128. Ours failed on a
  per-row E2M1 quantiser with no eval guard (LOCAL). The lesson is
  granularity + precision islands, not "low precision bad" — and not
  "their recipe runs on our cards" (SM90/SM100 gate above).
- **Compression works (theirs, V4 CSA/HCA per local docs) vs plug-in HCA
  fails (ours).** Ours tested untrained mean-pooling on a dense-trained
  checkpoint (relerr 0.69-0.92 vs 0.05 gate, LOCAL
  `research/CONTEXT-CSA-HCA.md` §5); theirs trains compressor + latent
  from scratch. §5.3 of that doc lists the four load-bearing differences.
  No contradiction; also no evidence for our untrained variant.

### Unverified / absent items

- vLLM chunked prefill, continuous-batching schedule details, PD
  disaggregation protocol: UNKNOWN (abstract-only fetch).
- Tool-use reward and designed length reward in R1: ABSENT from fetched
  R1 sections (§2.2, §3.1-3.2, App. B.3 read).
- Eagle/speculative production numbers beyond V3 §5.4.3: ABSENT.
- DeepSeek fleet-serving CUDA-graph use: UNKNOWN (demo ABSENT; only
  DeepEP/DeepGEMM README mentions).
- Isolated MLA tok/s gain and isolated EPLB/PD gains: UNKNOWN (no such
  numbers in fetched V3 sections).
- MTP training wallclock delta: UNKNOWN (not stated).
- Table 4/Table 5 benchmark row labels: lost in ar5iv HTML rendering —
  numbers VERIFIED as sequences, label mapping UNKNOWN.
- GPU-hour split: paper total 2.788M H800 hours (abstract + §6, VERIFIED;
  = 278.8万); README splits pretrain 2.664M + post ~0.1M (VERIFIED as
  README text; sums to ~2.764M — rounding/derivation gap noted, not
  resolved). Cluster: 2048 H800, §3.1; 180K H800-hours per trillion
  tokens, §4.4.2.
- Our local PCIe P2P bandwidth: UNKNOWN (never measured).

## Limits of this file

arXiv HTML tables dropped row labels (noted where used). FlashMLA/DeepEP
READMEs describe current (2026) releases, not the V3-era kernels; V3-era
claims above rest on the paper, current-repo claims rest on the READMEs,
and the two are labelled separately. All our-engine numbers are prior
local journals/docs, not re-measured here.
