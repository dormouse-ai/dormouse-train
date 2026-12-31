# RESEARCH50 — Hybrids beyond KDA: what replaces fixed-state memory at 4M context

Date: 2026-12-13. Researcher R05. Design-only (no code, no runs). Local evidence:
`train/research/TTT-LINEAR.md`, `train/research/TECHNOLOGIES.md`.

## Bold thesis

**No fixed-state recurrence — Mamba-2, GLA, Gated DeltaNet/KDA, or
TTT-Linear — can hold exact recall at 4M context, because the binding
constraint is state bits, not the write rule. Our KDA layer carries
12 heads × 64×64 fp32 = 192 KiB (`TTT-LINEAR.md:178-182`), i.e. 1.57 Mbit
per layer for 4M tokens (0.39 bit/token/layer; 2.4 bit/token over 6 KDA
layers). Exact recall from that state is information-theoretically
impossible for arbitrary content; what survives is lossy gist. The
write-rule choice (accumulation vs delta-erase vs TTT gradient) only
decides *which* lossy regime you fail in: delta/TT writes win when a
key's value is remapped to a new target, plain accumulation wins when
writes are consistent — measured head-to-head on our own prototype
(`TTT-LINEAR.md:106-144`). For 4M context the fixed-state layer must
therefore be demoted to a gist/local-mixing layer and paired with a
memory whose size grows with context: interleaved attention over a
compressed or exact KV store (the `csa`/`hca` slots already in our
period-4 pattern) or an explicit tape/retrieval bank. Replacing KDA
with Mamba-2, GLA, or GDN inside the same fixed state is an increment,
not a fix.**

## Our KDA ceiling, in numbers

- State: `S ∈ R^{64×64}` per head, 12 heads, 192 KiB/layer fp32;
  1.12 MiB over 6 KDA layers (`TTT-LINEAR.md:178-182`).
- Rank: each head's state has rank ≤ 64. Associative recall of more
  than ~64 near-orthogonal key→value pairs per head must interfere;
  at 32k tokens the interference is the measured result, not a
  metaphor: simplified gated delta recall@1 falls 0.72 → 0.62 from
  4k to 32k tokens while its least-squares oracle bound is 0.71
  (`TTT-LINEAR.md:108-110`, gaps 0.086–0.131 unrealised).
- Erosion signature (measured): associations not refreshed for
  >512 pairs collapse to 0.065 (gated) / 0.079 (TTT) vs 0.715 for
  plain decayed accumulation at 32k (`TTT-LINEAR.md:113-114`).
  Error-correcting writes perturb every other association
  (`k_j·k_i ≠ 0`); pure accumulation does not erase.
- Length slope (measured): accumulation *improves* with length
  (0.932 → 0.956, SNR ∝ √count under consistent rewrites) while
  delta/TT decline (0.726 → 0.614 / 0.722 → 0.620)
  (`TTT-LINEAR.md:137-139`). Caveat recorded there: the task has no
  remapping (σ fixed per sequence), "precisely the regime favouring
  accumulation"; delta/TT should win when values change
  (`TTT-LINEAR.md:139-144`). Any 4M claim must test both regimes.
- TTT-Linear vs gated delta: Δ < 1 pt at 16k/32k, gate G1 failed by
  >10 pts (`TTT-LINEAR.md:116-126`); dual-vs-sequential equivalence
  exact (rel err 5e-07, G2 pass). TTT is kin to DeltaNet/Mamba-2/GDN
  matrix-state RNNs, not a different family (`TTT-LINEAR.md:71-74`,
  VERIFIED §1 of Sun et al.). Our stack-level verdict stands:
  REJECT TTT as KDA replacement, no complement slot
  (`TTT-LINEAR.md:156-160`).

## The candidates, from primaries

**Mamba-2** (Gu & Dao, arXiv:2405.21060). Scalar × identity state
matrix (`A = a·I`), driven by the SSD duality to masked attention;
chunkwise matmul form, hardware-efficient, no per-channel gating.
Write is pure accumulation `h ← a·h + b·x` (Hebbian outer product,
decay only). Strength: throughput and clean chunkwise parallelism.
Weakness for recall: no erase, no data-dependent per-dimension
forgetting beyond the scalar gate; interference grows with context.
At 4M: cheapest gist mixer of the four; exact recall must come from
elsewhere. Jamba-style hybrids (Lieber et al., arXiv:2403.19887,
1 attention : 7 SSM layers) exist precisely because pure SSM stacks
lose associative recall.

**GLA** (Yang et al., arXiv:2312.06635). Data-dependent per-dimension
gates `G_t = sigmoid(...)` applied to keys/queries, matrix state,
chunkwise-parallel (WY/ intra-chunk matmuls). Strictly more
expressive than Mamba-2's scalar gate; still accumulation-style
write (gated outer products, no error correction). Best regime:
consistent writes, long gist, matching our measured `lin` winner.
Weakness: stale associations are only decayed, never overwritten
cleanly; remapping a key leaves residue of the old value.

**Gated DeltaNet / KDA family** (Yang et al., DeltaNet
arXiv:2406.06484; Gated Delta Networks arXiv:2412.06464; Kimi
Linear tech report, Moonshot AI 2025). Delta-rule erase
`S ← S(I − βkkᵀ) + βvkᵀ` plus GLA-style gating. This *is* our KDA
family: gated delta with per-head decay, short conv, output
gate/norm, chunkwise WY in production (none modelled in the proto,
`TTT-LINEAR.md:80-82`). GDN's published claim — beating Mamba-2/GLA
on recall-intensive and long-context tasks — is credible in the
remapping/update-heavy regime and unproven in the consistent regime,
where our measurement puts gated delta 34 pts behind accumulation
at 32k. "Beyond KDA" inside this family (better gates, larger head
dim, more heads) buys capacity linearly in state bytes and does not
change the 0.39 bit/token arithmetic.

**TTT-Linear / TTT-MLP** (Sun et al., arXiv:2407.04620, VERIFIED
facts in `TTT-LINEAR.md:17-74`). State = fast weights of an inner
model updated by gradient descent on a reconstruction loss;
mini-batch dual form makes training parallel (chunk `b=16`), decode
sequential. Paper: keeps reducing perplexity to 32k where Mamba
stalls after 16k (§3.2, VERIFIED). Our measured lesson narrows that
claim: in the consistent-overwrite synthetic, TTT ≈ gated delta
(<1 pt) and both trail accumulation; the paper's domain is LM
perplexity with natural remapping, which our proto is "silent on"
(`TTT-LINEAR.md:140-144`). TTT-MLP's nonlinear inner model is the
only member here whose state is not a plain outer-product sum, but
it pays in kernel complexity ("still faces challenges in memory
I/O", abstract) and its production d×d form costs 12× KDA state
bytes/layer unless multi-head (`TTT-LINEAR.md:178-183`).

**The augment that scales: attention / tape over a growing store.**
TECHNOLOGIES.md already contains the pattern: scan carries KDA state
across slices at O(1) memory with BPB parity (`TECHNOLOGIES.md:65-73`),
but the tape "holds what the state cannot" for long-doc recall
(`TECHNOLOGIES.md:181-186`), and a standalone tape copies to 4×
trained length (100% @32, 82.4% @64; reverse 0%)
(`TECHNOLOGIES.md:158-160`). Our period-4 `["kda","kda","csa","hca"]`
pattern (`TTT-LINEAR.md:156-157`) is the in-stack version: fixed-state
layers for gist, attention layers whose KV grows with context for
exact recall. At 4M, full KV is infeasible; the open design choice is
compression (CSA/HCA-style latent KV) vs sparse/block retrieval vs
explicit tape — all three scale memory with context, which no
fixed-state recurrence can do.

## TTT remapping lessons, stated as design rules

1. **Match the write rule to the regime.** Consistent (append-only,
   corroborating) writes → accumulation (GLA/lin-like). Remapping
   (key→new value) writes → delta/TT erase. A 4M system mixes both
   (documents append; facts get superseded), so the state needs
   gated erase *and* an accumulation path, or two layer types.
2. **Erosion is the failure mode to guard.** Delta/TT writes leave
   9–13 pts unrealised vs their own LS-oracle bound and collapse
   >512-pair-old associations (`TTT-LINEAR.md:132-139`). Guard:
   per-head learned β/η with a floor near 0 for gist heads, oracle-gap
   diagnostic reported per arm (as in the proto), never recall alone.
3. **Chunk-frozen semantics are load-bearing.** Online-vs-minibatch
   divergence rel err 0.162 (`TTT-LINEAR.md:123-124`): sequential
   decode must replicate the trained chunked update exactly, or the
   dual-form/sequential equivalence (G2, 5e-07) is void.
4. **Stability is not the bottleneck.** ‖W‖ flat 14.8→15.1, η̄≈0.42,
   inner loss falling (`TTT-LINEAR.md:121-122`). Do not spend budget
   on inner-loop stabilisers; spend it on state size / growing store.
5. **Dual form is graph-capturable, primal is not**
   (`TTT-LINEAR.md:164-177`): fixed-shape chunked training yes,
   variable-length decode loop no. Same constraint applies to any
   chunkwise SSM candidate under `--graph`.

## Decisive experiment: recall@32k, two regimes

Extend the existing proto (`tools/ttt_proto.py` pattern,
`TTT-LINEAR.md:86-98`) rather than building a new harness.

- **Arms** (matched state 128×128 fp32 = 64 KiB/head-set, matched
  views where applicable): `lin` (fixed decay α=0.999), `mamba2`
  (scalar gate), `gla` (per-dim gates), `gdn` (simplified gated
  delta, today's `gated`), `ttt` (dual b=16), `hybrid` (best
  fixed-state arm + exact-KV read over chunk summaries, state
  budget of KV reported separately).
- **Regimes**: (A) consistent σ fixed per sequence (today's task);
  (B) remapping: σ redrawn at 50% of stream (every key gets a new
  value). Regime B is the paper's claimed domain and the proto's
  declared gap (`TTT-LINEAR.md:140-144`).
- **Lengths**: 4k / 16k / 32k tokens; 96 eval seqs; gap buckets
  ≤512, 512–2048, >2048 pairs; n≈18.4k queries/length, chance 0.005.
- **Diagnostics (mandatory, from proto)**: within-arm LS-oracle gap,
  gap buckets, length slope, dual-vs-sequential rel err ≤1e-3 (G2),
  ms/token @32k batch-1 (G3), ‖S‖/η̄ traces.
- **Pre-declared gates**: G1′ `gdn − lin ≥ +0.10 @32k in regime B`
  and `lin − gdn ≥ +0.10 @32k in regime A` (regime-flip test of the
  thesis); G2 dual/sequential ≤1e-3; G3 `hybrid − best-fixed ≥ +0.20
  @32k` in both regimes (growing-store test). Seeds 0 and 1; a Δ<1pt
  is noise (`TTT-LINEAR.md:125-126` precedent — verdicts need ≥10pts).
- **Decision rule**: regime flip confirmed → KDA/GDN stays as the
  remapping layer, GLA/lin-like accumulation added as gist layer,
  hybrid store as the recall path for 4M. No flip (one arm wins
  both) → single write rule, hybrid store still required by the
  bit arithmetic. Either way, pure fixed-state replacement of KDA
  is rejected unless `hybrid` fails G3.

## Spec sheet

| mechanism | state / write | erase? | parallel train | state @d768, 12h×64 | best regime | 4M role |
|---|---|---|---|---|---|---|
| Mamba-2 (2405.21060) | scalar-gated accumulation, SSD chunkwise | no | yes (matmul) | 192 KiB/layer | throughput gist | local mixer only |
| GLA (2312.06635) | per-dim gated accumulation | decay only | yes (chunkwise) | 192 KiB/layer | consistent writes (measured lin-like winner) | gist layer, no remap |
| Gated DeltaNet/KDA (2412.06464; 2406.06484) | gated delta erase β | yes | yes (WY chunkwise) | 192 KiB/layer | remapping/update-heavy (claimed; proto silent) | remap layer, gist at 32k measured 0.62 |
| TTT-Linear (2407.04620) | inner-GD fast weights, dual b=16 | via GD | yes (dual); decode sequential | 192 KiB/layer multi-head (2.25 MiB single-head) | LM ppl to 32k (paper) | measured ≈ gated delta, G1 fail; revisit only on regime-B/LM test |
| Hybrid: fixed-state + growing KV/tape | state + KV(store ∝ ctx) | n/a (exact read) | yes | 192 KiB + KV budget | exact recall at length | **the 4M recall path**; csa/hca slots already in stack |

## Risks / unknowns

- arXiv lookup timed out this session (50s, API overloaded); IDs
  above are from memory + the VERIFIED TTT inventory in
  `TTT-LINEAR.md:10-13` — GDN/GLA/Mamba-2 numbers must be re-read
  from primary HTML before any external claim.
- Proto arms are simplifications (scalar gates, no conv/norm/WY,
  `TTT-LINEAR.md:76-82`); production KDA/GDN may close part of the
  34-pt consistent-regime gap. Regime-B run decides.
- 4M extrapolation of the 32k slopes is SUMMARY, not measured:
  accumulation's √count SNR argument assumes consistent rewrites
  continue; natural 4M text remaps constantly.

## Primaries

1. Gu, Dao. Mamba-2: Transformers are State Space Models.
   arXiv:2405.21060, ICML 2024.
2. Yang, Kautz, Hatamizadeh et al. Gated Linear Attention
   Transformers with Hardware-Efficient Parallel Algorithms.
   arXiv:2312.06635, ICML 2024.
3. Yang et al. Parallelizing Linear Transformers with the Delta
   Rule over the Rocky Path. arXiv:2406.06484, NeurIPS 2024.
4. Yang, Kautz, Hatamizadeh. Gated Delta Networks: Improving
   Mamba2 with the Delta Rule. arXiv:2412.06464, 2024.
5. Sun et al. Learning to (Learn at Test Time): NNs as Fast
   Weight Programmers. arXiv:2407.04620 (v4 2025); local VERIFIED
   inventory `TTT-LINEAR.md:10-74`.
6. Lieber et al. Jamba: A Hybrid Transformer-Mamba Language Model.
   arXiv:2403.19887, 2024 (1:7 attention:SSM hybrid precedent).
7. Moonshot AI. Kimi Linear technical report, 2025 (KDA:
   production gated-delta variant; tech-report grade evidence).
8. Local measured: `train/research/TTT-LINEAR.md` (proto §3–4),
   `train/research/TECHNOLOGIES.md` §§4, 11 (scan, tape).
