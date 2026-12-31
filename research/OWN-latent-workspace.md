# OWN-latent-workspace: Latent Working-Memory Register File (LWM-RF)

2026-12-18. Read-only design note for the OWN-TECH wave. No code changed, no git, no GPU run. Tags: **MEASURED** = local measured number supplied/recorded in `train/research/PHASE0-VERDICT.md` or cited local report; **PAPER** = literature claim, metadata checked but not reproduced; **ESTIMATE** = arithmetic/probability derived here; **DESIGN** = proposal, unmeasured. Websearch returned HTTP 403 today; literature below was checked against arXiv/Crossref abstract metadata only (see §2).

**Bottom line:** LWM-RF is a testable and stricter memory proposal than the closed tapes, and it directly attacks their measured failure modes (soft content-addressing, no cross-token channel, norm growth, bypass). The closest prior art is NTM/DNC, so the novelty is the hard-ported, bounded, isolated register-file form plus an external verifier, not "latent memory" in general. My prior for a >2x generic LM BPB win over P1+AttnRes is low (<10%, DESIGN judgment); a bounded-state / length-generalization win is more plausible but unproven. Spend at most the 4 GPU-h screen below; kill the form if it misses the pre-registered gate.

## 1. Thesis

**Claim (DESIGN):** A small per-document bank of K full-width latent slots, read and written in place by a shared small ternary core across loop iterations, provides serial working memory that attention and one-pass depth do not. It should improve sample efficiency on tasks whose solution needs bounded intermediate state, and give length generalization because slot labels and core parameters are independent of sequence length. The bet is that prior failures came from *how* memory was addressed and updated (token-space banks, per-position banks, soft content lookups, absolute positions, unconstrained norms), not from the absence of value in a separate working state.

Formal shape: per document, Z in R^{K x d}, K=16, d=1280, shared TernCore, R=8 inner iterations per 256-token segment. Segment recurrence is necessary for causality: a global bank injected into every token in the same parallel pass would leak future tokens during teacher-forced training. Fixed K, d and bf16 precision are a finite-state machine; "Turing-capable scratchpad" here means a register-machine-like mutable latent state with conditional hard addressing and loop count growing by segments, **not** a theorem of Turing completeness (DESIGN).

The CODI-latent kill (MEASURED, supplied) is a warning that iterative latent computation can be ungrounded; LWM-RF is not a latent CoT chain. It has no auto-regressive latent thought sequence and no generated scratchpad tokens: it is an explicit small register file with atomic updates and knock-out-testable use.

## 2. Closed lines and closest literature

| line / source | what is measured or claimed | difference from LWM-RF |
|---|---|---|
| CODI latent (MEASURED, supplied: Kill1) | continuous latent CoT compressed/learned; killed | no latent thought chain; fixed K slots, one output readout, memory not a reasoning trace |
| tape exact 0 (MEASURED, 5 attempts; `TAPE-REVERSE.md`, `TAPE-PROD.md`, `RESEARCH50-tape-extrapolation.md`) | stock tape is per-position (`apply_tape` gives each position its own bank); shared content tape lives at 16/32, exact 0 at 64/128; zero-read no-op on copy (attention shortcuts); wall tracks train max | bank is per document and updates across segments; K is independent of sequence length; no softmax over cells; hard one-hot ports; zero-read/zero-write are explicit gates |
| RTI pointer (MEASURED; `RTI.md`) | content locate of START/END is learned; walk-vs-locate gate lambda -> 0.04-0.14; reverse walk never learned; head error grows ~n/4; exact 0 at all lengths | no content-address term and no lambda gate; addresses are hard top-1 over K fixed IDs; cannot locate by similarity, so address learning must work or the arm fails visibly |
| DEQ / LOOP-H / P2-P3 loops (MEASURED; `LOOP-DEQ.md`, `LOOP-CLOSED.md`, `PHASE0-VERDICT.md`) | damped/looped full layers reach fixed point or are iso-layer-app worse: P2+AttnRes 3.7286, P3+AttnRes 3.9937 vs P1+AttnRes 3.4683 | does not repeat the 15L backbone; iterates a ~4.06M-param core on slots at <0.01% training FLOPs; state changes by explicit slot writes, not another full pass |
| exit@1 collapse (MEASURED, supplied) | learned halting exits at pass 1 100% | fixed R=8, no learned halting / adaptive exit |
| NTM (PAPER: Graves, Wayne, Danihelka 2014, arXiv:1410.5401) | external memory matrix, differentiable content + location addressing, read/write heads; copy/sort/recall demos | hard forward one-hot ports, K fixed slot IDs, in-place bounded registers, segment-recurrent transformer; drops soft content reads and location shifts |
| DNC (PAPER: Graves et al. 2016, Nature 538:471-476, DOI 10.1038/nature20101) | dynamic memory allocation + temporal links + content/location addressing | deliberately no allocation, no links, no content addressing; risk: losing DNC's relational binding |
| Neural Random-Access Machines (PAPER: Kurach et al. 2015, arXiv:1511.06392) | pointer manipulation over variable-size random-access memory | closest "register machine" analogue; ours uses fixed K full-width latents updated by a shared ternary core inside a transformer LM |
| Memorizing Transformers (PAPER: Wu et al. 2022, arXiv:2203.08913, ICLR 2022) | non-differentiable kNN lookup into past (key, value) memory; memory up to 262K tokens | bounded K slots overwritten in place, no growing retrieval store |
| Recurrent Memory Transformer (PAPER: Bulatov et al. 2022, arXiv:2207.06881, NeurIPS 2022) | memory tokens carried between segments through ordinary attention | slots are outside the token sequence and accessed by hard ports, not attention tokens |
| Compressive Transformer (PAPER: Rae et al. 2019, arXiv:1911.05507) | compresses past activations into multi-scale memories | no compression hierarchy or token-level memory; fixed registers in latent space |
| Linear Transformers / Fast Weight Programmers (PAPER: Schlag et al. 2021, arXiv:2102.11174; Katharopoulos et al. 2020, arXiv:2006.16236) | linear attention = fast-weight matrix updated by outer products/delta rule | sparse discrete slot writes and isolated norms, not a dense matrix modified at every token |
| Titans (PAPER: Behrouz et al. 2025, arXiv:2501.00663) | neural long-term memory learned at test time alongside attention | train-time in-forward register scratchpad; no test-time learning; explicit per-slot invariants |
| 2026 latent-memory systems (PAPER: FlashMem arXiv:2601.05505; MemDefrag arXiv:2607.05969) | cross-call/agent latent memory stores, consolidation, forgetting | long-term retrieval/adaptation store, not an iteration-level K-register working memory |

Uncertainty: abstracts/metadata only; no full-text replication. The closest work by function is NTM/DNC and Neural Random-Access Machines; LWM-RF's publishable delta is the invariant-enforced register form and its measurement, not the idea of external memory.

## 3. Arithmetic (v3 geometry MEASURED: L=15, d=1280, d_ffn=5120, 8192 tok/step, 4000 steps = 32.768M tokens = 491.52M layer-applications; a2 1.323 s/step, 1.47 GPU-h ESTIMATE from 5291 s)

All LWM-RF sizes below are ESTIMATE arithmetic for DESIGN choices: K=16, d=1280, segment C=256 (8 segments per 2048-token doc), batch docs=4, inner R=8.

| quantity | arithmetic | value |
|---|---:|---:|
| slot bytes, bf16 / fp32 | d x 2 / d x 4 | 2,560 B / 5,120 B per slot |
| bank K=16 bf16 / fp32 | 16 x above | 40,960 B / 81,920 B per doc |
| bank for 4 docs, bf16 | 4 x above | 163,840 B (0.16 MB; negligible vs 9.97 GiB peak, MEASURED) |
| core params | 2x(2560x512) gate/up + 512x2560 down = 3,932,160; + address heads 40,960 + gate 1,281 + rank-32 adapter 81,920 | 4,056,321 (+0.62% over 649.64M, MEASURED total) |
| core FLOPs / inner iteration / doc | 12*d*m (m=512) = 7.864 MFLOP + ~0.084 MFLOP heads/gate | ~7.95 MFLOP |
| all core calls per training step | R=8 x 8 segments x 4 docs = 256 | 2.035 GFLOP/step (0.0045% of 44.98 TFLOP/step, MEASURED ledger) |
| adapter read broadcast per token | 2*(2*d*32) = 163,840 FLOP | 1.342 GFLOP/step (0.0030%) |
| read port | hard gather, 0 arithmetic FLOPs, 2,560 B read | 2.56 kB |
| write port | 3d blend + ~3d norm/clip FLOPs (~7.7 kFLOP), 2,560 B read + 2,560 B write | ~5.1 kB writes, ~7.7 kFLOP |
| all slot traffic per step | 256 x ~7.7 kB | ~1.97 MB/step (~7.9 GB per 4000 steps, <3 us/step at 729 GB/s, ESTIMATE) |
| total LRF FLOP overhead | core + adapter + update | ~0.008% training FLOPs; +0.62% params |
| wall overhead | 8 sequential segment forwards with KDA state + GQA KV carried vs 1 parallel 8192-token forward | ESTIMATE 1.2-1.6x; must measure in 20-step smoke; screen cap is 1.6x |

**Task classes where it could matter (DESIGN/ESTIMATE):**
- Long-document bounded state: entity bindings, counters, dialogue slots, code/JSON state that fit in <=K latent registers. If attention must re-derive state across segments, a register file can save samples and extend length without new slot positions. Plausible but untested.
- Algorithmic register tasks with small working set: copy/reverse bounded windows, list/stack/queue ops, small arithmetic programs; hard slot IDs + shared core could let iterations scale with segments. Prior CPU reverse/sort failures imply address learning is the main risk.
- Generic heldout BPB at 650M: >2x over P1+AttnRes is a high bar (AttnRes itself buys 0.401 BPB, MEASURED). My ESTIMATE is a 0.00-0.05 BPB generic effect if the core learns anything; <10% chance of the >2x gate. Do not assume it.
- Not suited: unbounded copy/recall, hash-like associative lookup over long context, tasks dominated by parametric knowledge. Fixed K is a hard bottleneck and soft content retrieval is deliberately absent.

## 4. New mechanism, formal invariants, external verifier

### Mechanism (DESIGN)
Name: **LWM-RF (Latent Working-Memory Register File)**. Per document: bank Z = {z_1..z_K} in R^d, K=16, bf16 storage with fp32 norm/write math; controller vector q in R^d; shared core TernCore.

1. **Segment loop (causal).** Split each 2048-token doc into C=256-token segments. Run v3 P1+AttnRes one segment at a time, carrying KDA recurrent state and GQA past KV cache across segments so bank-off chunking is mathematically the same causal model (verify parity before training). Bank Z starts at 0.
2. **Segment read.** At the start of segment s, take the read address from the previous controller state (or 0 for s=0): r_s = top1(W_r q_prev). Gather z_{r_s}. Inject into every token of segment s at the embedding input: `x_t <- x_t + W_up(W_down z_{r_s})`, rank 32, W_up zero-initialised so init is baseline-exact; gradient reaches W_up once z is nonzero. No position, segment index or length enters this read.
3. **Segment summary.** After the 15 layers finish segment s, pool final hidden states `m_s = mean_t h_t` (all within segment s; used only for later segments). Set controller q_0 = m_s.
4. **Latent write loop.** For t=1..R=8:
   - hard addresses: `r_t = top1(W_r q_{t-1})`, `w_t = top1(W_w q_{t-1})` over K slots; forward/eval exactly one-hot, backward straight-through Gumbel-softmax/softmax surrogate (tau 1 -> 0.5); W_r/W_w small random init to break ties; no content/position term;
   - read pre-state `u_t = z_{r_t}^{(t-1)}`;
   - shared ternary SwiGLU core: `[c_t; dq_t] = TernCore([u_t; q_{t-1}])`, input 2d=2560, bottleneck 512, output 2d=2560; `q_t = q_{t-1} + dq_t`;
   - gate `alpha_t = sigmoid(W_alpha q_t + b_alpha)`, b_alpha = logit(0.3) so writes are live at init;
   - atomic write to `w_t` only: `z~ = (1-alpha_t) z_{w_t}^{(t-1)} + alpha_t c_t`; `z_{w_t}^{(t)} = Pi_B(z~)`; all other slots unchanged. Store q_R for next segment's read address.
5. **Shared core.** Same TernCore, address heads, gate and adapter at every segment and every inner iteration; no per-segment or per-position parameters. BPTT through 8 segments and R iterations (or checkpoint per segment if memory requires). Normalization/clip B = sqrt(d) = 35.78 (unit RMS).

### Formal invariants (DESIGN; inductive proof structure, checked on traces)
Let `Pi_B(z) = z * min(1, B/||z||_2)` (0 maps to 0), and let t index inner updates; Z^{(0)}=0.
- **I1 Address stability / vocabulary invariance.** Every forward address r_t, w_t is one-hot on the fixed label set {1..K}; it is computed from q and fixed weights only, with no token index, segment index, RoPE or length input. Address vocabulary and semantics cannot grow or drift with sequence length/slot position.
- **I2 Read-before-write isolation.** The read at step t is exactly the pre-update slot: `u_t = Z^{(t-1)}_{r_t}`. Only slot w_t changes: `Z^{(t)}_j = Z^{(t-1)}_j` bitwise for all j != w_t. If r_t = w_t, the read is still the pre-write value. No cross-slot mixing, decay or leakage in the memory path.
- **I3 Slot norm bound.** `||Z^{(t)}_k||_2 <= B` for all k,t by induction from Z^{(0)}=0 and `Pi_B`; with bf16 storage the verifier allows relative rounding tolerance 2^-7. Optional health (not invariant): average gate and number of live slots must be nonzero.
- **I4 Causality across segments.** Bank state at the start of segment s is a function only of segments <s; prefix-truncated traces equal the corresponding prefix of full traces. This follows from read-before-write order and segment-end summaries; the verifier checks it bitwise.
- **I5 Bounded state / shared work.** Per document bank storage is K*d independent of length; core parameters are shared across all segments and iterations; inner work per segment is fixed R calls. This is bounded register-machine form, not a claim of unbounded storage or Turing completeness.

### External verifier (`verify/lwm_rf/`, proposed; stdlib + numpy only, MUST NOT import `dormouse_train`)
Inputs: `lwm_trace.jsonl` / raw trace bundle exported from eval batches, plus baseline/ablation eval NLL files. Each trace record carries doc_id, segment, iteration, hard indices r_t,w_t, alpha_t, candidate c_t, read vector u_t, pre/post slot byte hashes, per-slot norms, and raw slot bytes for a small subset. Checks:
1. **V1 addresses:** indices are integers in [0,K-1], forward one-hot counts exact; report read/write histograms, entropy and used slots per doc; FAIL if a single slot owns >95% of reads or writes, or <2 slots are used for either port.
2. **V2 isolation/order:** SHA-256 of pre-state slots; check `hash(u_t) == hash(pre[r_t])`; check `hash(post[j]) == hash(pre[j])` for every j != w_t; if r_t==w_t check read is pre-write. For raw-vector subsets, independently recompute the blend and projection in numpy and compare to post bytes within bf16 tolerance.
3. **V3 norm bound:** recompute all slot L2 norms from exported bytes for every exported step; FAIL if any norm > B*(1+2^-7), any NaN/Inf, or zero-live-slot collapse after segment 1.
4. **V4 causality:** run the same doc truncated at segment s and full-length; require matching traces/addresses for segments <=s bitwise (or exact within exporter dtype convention).
5. **V5 mechanism use:** imported ablation outputs (zero-read: adapter input 0; zero-write: skip slot updates; slot-shuffle: swap two slot contents at a segment boundary). Paired per-doc bootstrap 95% CI of NLL increase must have lower bound >= 0.01 nats/doc for at least zero-read or zero-write, and shuffling must change output; otherwise FAIL (bypass/no-op, as tape zero-read was on copy).
6. Verifier prints per-check PASS/FAIL and invariant violation counts; it never runs model code. CPU-only runtime ESTIMATE <5 min for 32 docs.

## 5. Decisive experiment (650M v3, seed 7 unless stated; budget: <=4 GPU-h screen, <=15 GPU-h full)

**CPU-only pre-check (<15 min, not decisive):** unit-test the four invariants on synthetic traces, confirm verifier rejects deliberately corrupted writes/addresses, and run a one-batch parity check: chunked bank-off forward vs unchunked P1+AttnRes logits max absolute difference <0.01 (bf16 tolerance). Also time a 20-step GPU smoke for wall overhead before spending screen budget; stop and fix if parity or timing fails. CPU-only tiny-scale training cannot decide the thesis (prior CPU tape runs failed to reproduce full-scale in-distribution behavior, MEASURED `TAPE-REVERSE.md`).

**GPU screen (<=4 GPU-h total, target 1.5-2.0 GPU-h):** use the exact Phase 0 config: 650M v3 (15L d1280, KDA:GQA 2:1, ternary_native + block0 4-bit + nvfp4), 8192 tokens/step (4 docs x 2048), seed 7, same heldout 16-window eval every 250 steps (eval SE ~0.072 BPB, MEASURED). Two 1000-step arms (8.192M tokens each):
- **C (control):** P1+AttnRes with chunked segment forward (bank off), same causal state carry and same segment boundaries; verifies no chunking confound.
- **L (LWM-RF):** P1+AttnRes + LWM-RF K=16, R=8, C=256.

Also record actual FLOPs from counters; if average per-step FLOPs differ >10% from C, use matched-FLOP points from the C/a2 curve, not step labels. Cost: a2 1.323 s/step gives 0.368 GPU-h per 1000 steps; at assumed 1.6x chunking/core overhead L <=0.59 h, C ~0.45-0.6 h, evals/traces/ablations ~0.2 h; total ~1.3-1.5 GPU-h (under 4 h).

**Pre-registered screen gates (all must pass; no threshold moves after launch):**
- **S0 invariants/health:** external verifier PASS on all exported eval traces; address used-slots >=2 and no >95% single-slot read/write collapse.
- **S1 mechanism use:** zero-read or zero-write ablation NLL increase >=0.01 nats/doc with 95% CI lower bound >0 (slot shuffle must also change output); else bypass kill.
- **S2 quality / 2x target:** at 1000 steps L BPB <= **3.793** (a2 at 1999 steps, MEASURED; this is the >2x target at half budget) and within 0.10 BPB of C at the same FLOPs (`BPB_L <= BPB_C - 0.10`). At matched ~1000-step FLOPs the baselines are AttnRes 3.991 (a2@999) and plain P1 4.176 (a@999), both MEASURED; passing 3.793 beats both same-FLOP baselines by ~0.38-0.20 BPB and plain P1 at 2x FLOPs (3.869 @4000) as well. If C differs from historical a2 by >0.10 BPB, the C-relative gate and reported historical comparison are both shown; no silent baseline substitution.
- **S3 wall:** median L step_s <=1.6x a2 (1.323 s/step, MEASURED), i.e. <=2.12 s/step; above this, fail adoption even if quality nominally passes (unservable on the screen card).

**Screen kill criterion:** any S0-S3 failure kills this LWM-RF form and the hard-ported latent-register thesis for this project; record the failing number and do not reopen with threshold changes. One retry max only for a proven implementation bug (trace corruption, parity break, unfused tiny-kernel overhead), with the same gates and fix pre-stated; no hyperparameter/LR retune.

**Full run (<=15 GPU-h, only if screen passes):** 4000 steps, seeds 7 and 8, plus controls/ablations. Budget table (ESTIMATE at <=1.6x LRF wall; if smoke timing is worse, drop lowest-priority ablations in this order: no-isolation 2000, chunked control 2000, no-norm 2000, never weaken gates):

| arm | steps | seed | est. GPU-h |
|---|---:|---:|---:|
| LWM-RF main | 4000 | 7 | 2.35 |
| LWM-RF main | 4000 | 8 | 2.35 |
| soft content-addressed control (same params) | 4000 | 7 | 2.35 |
| params-matched P1+AttnRes (+4.06M in MLP) | 4000 | 7 | 1.50 |
| no-norm-clip ablation | 2000 | 7 | 1.18 |
| no-isolation soft-scatter write ablation | 2000 | 7 | 1.18 |
| chunked P1+AttnRes control | 2000 | 7 | 0.90 |
| screen + evals/traces | - | - | ~1.5 |
| **total** | | | **~13.3 (<=15)** |

**Full gates:**
- **G-A 2x sample efficiency:** at half full FLOPs (~2000 steps for L, exact from counters), BPB <= **3.4683** (a2 at 4000 steps, MEASURED) in both seeds; equivalently >=2x FLOP efficiency at the 3.468 target.
- **G-B iso-FLOP dominance:** at 4000-step budget BPB <= **3.396** (a2 3.4683 minus 1 eval SE 0.072), and <= param-matched control minus 0.072, both seeds. This beats plain P1 at iso-FLOPs (3.8689 @4000, MEASURED) by >0.47 BPB and AttnRes P1 by >=1 SE.
- **G-C mechanism robustness:** verifier PASS both seeds; zero-read and zero-write knockouts each cost >=0.01 nats/doc with 95% CI >0; hard-port arm beats soft content-addressed arm by >=0.072 BPB (else hard-address thesis fails); no address collapse.
- **Secondary length probe (optional, cheap):** evaluate 16 heldout long docs (4096 tokens) vs 2048; claim length generalization only if L's BPB degradation from 2048 to 4096 is <=0.5x P1+AttnRes's degradation and absolute long BPB is no worse. Exploratory; not part of adoption gate.
- **Kill:** any seed fails G-A or G-B, or G-C fails -> kill LWM-RF; if soft addressing matches L, kill the hard-port novelty claim and report negative; fixed R=8 is not tuned after seeing results.

## 6. Publishable claim and ablations

**Conditional claim (if full gates pass; DESIGN):** "At 650M on one 16 GB card, a hard-ported in-place latent register file (K=16,d=1280, atomic read-before-write, slot norm bound sqrt(d), shared 4.06M-param ternary core, 256-token segment recurrence) reaches the heldout BPB attained by P1+AttnRes with 2x the training FLOPs (<=3.4683 at half budget) and beats it by >=1 eval SE at iso-FLOPs (<=3.396 at full budget), with external trace verification of address stability, isolation and norm bound and with zero-read/zero-write ablation collapse." Secondary claim only if length probe passes: fixed-K latent registers cut cross-length BPB degradation by >=2x vs AttnRes.

**Fallback publishable result (if gates fail):** a precise negative with an external invariant verifier: "Hard-ported latent registers either bypass/address-collapse or do not buy >2x sample efficiency at 650M; soft content-addressed memory and repeated full-layer loops remain closed." This is less exciting but more useful than another unverified tape.

**Ablations (all pre-registered):** (1) hard top-1 ports vs soft content-addressed K read/write (same params/FLOPs) tests address stability; (2) atomic single-slot write vs soft-scatter multi-slot write and read-after-write tests isolation; (3) norm bound vs unclipped tests stability; (4) zero-read, zero-write, slot-shuffle at eval tests use; (5) params-matched and FLOP-matched plain/AttnRes controls; (6) chunked bank-off control isolates segmenting; (7) if budget remains, K in {4,8,16}, R in {4,8,16}, C in {256,512} scaling and address histograms. No claim of novelty over NTM/DNC/random-access machines, and no Turing-completeness claim.

## 7. Honest verdict

- **What is genuinely new here (DESIGN):** not "latent memory" (NTM/DNC, RMT, fast weights, Memorizing Transformers, 2026 latent stores all exist) but a deliberately minimal hard-ported register-file configuration with explicit inductive invariants (fixed-ID address invariance, atomic isolation, norm bound), a segment-causal placement in a ternary hybrid, and a standalone verifier with pre-registered bypass/address-collapse checks. That makes the thesis falsifiable in a way the closed tapes were not.
- **Why it could work:** fixes every measured local defect of tape/RTI: per-document not per-position bank, full d=1280 latents not token-space lookups, hard ports with no lambda/content bypass, single-slot writes, norm clipping, bounded K, and fixed R with no exit gate. It also avoids the P2/P3 iso-layer-app penalty by iterating a 4M-param core instead of 15 layers.
- **Why it probably does not win the headline claim:** generic text BPB is unlikely to reward a 4M-param sidecar enough to double sample efficiency over AttnRes P1; attention/KDA already carries context at 2048 tokens, and segment recurrence must learn to use hard addresses from scratch. Address heads can collapse to one slot or be ignored (slots get zero gradient until writes are useful); straight-through address estimates are noisy; chunking into 8 segments may cost wall time and complicates KDA/GQA cache carry. Fixed R=8 per segment is weak for arbitrary algorithms, and fixed K limits storage. All are real failure modes; my pass probability for the screen's >2x target is <10% (ESTIMATE/judgment).
- **Where I would fund it:** only the <=4 GPU-h screen, because the screen is cheap, directly comparable to measured curves, and kills the form on clear evidence. If it fails, close latent working memory without reopening; if it passes, the full <=15 GPU-h run is justified and the verifier plus ablations make a publishable positive or negative. Do not spend the full budget before the screen, and do not call it a Turing machine.

*Skipped now: implementation, code edits, GPU runs, multi-seed screen, and long-context eval; add them in that order only after this design is accepted.*
