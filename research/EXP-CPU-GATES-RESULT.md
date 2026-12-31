# EXP-CPU-GATES-RESULT — ENA + ECRD step 0 (CPU only, 0 GPU-h)

Date: 2026-12-21. No GPU touched, no git commits, no large disk dumps.

## Data and protocol

- `train/data-pretrain-bound/train.bin`: 639,551,356 B = 319,775,678 uint16 tokens;
  sha256 `0d0037a6b0022153c3f9fec3e550479a363bf50ec89ead75c0c6f65b8edabc4b`
  (matches manifest; `max_id` 32770).
- `train/data-eval-contract/heldout.bin`: 131,136 tokens = 64 windows x 2049
  (`64 x 2048 = 131,072` scored tokens); sha256
  `a1b26ecc9ad549b3c0cf5dcbad4df6361033fe0fa61e926e98439cdd80dae0b0`.
  Raw byte-level token lengths (`tokenizer32k_special.json`, GPT-2 byte map) give exactly
  601,572 scored bytes = 4.589630127 B/token (matches manifest; whole 601,884 B).
- Code: `wt-v3/tools/exponent_cpu_gates.cpp` (compiled
  `g++ -O3 -march=native -fopenmp -o /tmp/opencode/exponent_cpu_gates wt-v3/tools/exponent_cpu_gates.cpp`).
- Machine-readable results: `wt-v3/research/EXP-CPU-GATES-ena.json`,
  `wt-v3/research/EXP-CPU-GATES-ecrd.json`.
- CPU wall: ECRD 37 s; ENA 185 s (SA-IS 181 s, query resolve 2.3 s, eval <0.1 s).
  Peak RAM ~5.5 GB. Host was loaded (~50 runnable threads), so wall times are not clean benchmarks.
- PPM math self-test: independent Python brute force on a 20k-token synthetic train /
  64x2049 heldout matched C++ to 6 decimals for orders 4/8/16
  (BPB 0.749607 / 0.668290 / 0.651941).

## ENA — exact suffix prior q (PPM)

Method: exact SA-IS suffix array over all 319,775,678 `train.bin` tokens. Full PPM with
interpolated Witten-Bell backoff over all orders `1..max_order`:
`P_l(y|c) = (N_c(y) + V_c * P_{l-1}(y)) / (n_c + V_c)`, where `n_c` = train occurrences
of context `c` followed by a token, `N_c(y)` = occurrences of `c` followed by `y`
(obtained as the suffix-array interval size of `c+y`), `V_c` = distinct followers of `c`.
Base `P_0(y) = (train_count(y) + 0.5) / (N + 0.5*32773)`.
All 2,005,818 distinct eval-window substrings (lengths <=17 ending at window positions)
were resolved against the train suffix array. Index built ONLY from `train.bin`; heldout
is never added; each 2049-token window is evaluated causally and independently
(no cross-window context).

| model | BPB | nats/token | window mean BPB | SE across 64 windows |
|---|---:|---:|---:|---:|
| uniform (32773) | 3.268285 | 14.543 | — | — |
| train unigram | 2.527192 | 8.039729 | 2.537893 | 0.023115 |
| PPM max order 4 | **1.807907** | 5.751474 | 1.815899 | 0.019527 |
| PPM max order 8 | 1.830056 | 5.821938 | 1.838147 | 0.019476 |
| PPM max order 16 | 1.830712 | 5.824024 | 1.838806 | 0.019475 |

Eval-context coverage in train (fraction of eval positions whose context occurs in train):
- k=4: seen 0.300856, n_c>=2 0.228767, n_c>=3 0.194239, mean n_c 32.840197.
- k=8: seen 0.005466, n_c>=2 0.002733, n_c>=3 0.001807, mean n_c 0.079258.
- k=16: seen 0.000138, n_c>=2 0.000092, mean n_c 0.006164.

Higher token orders are sparser on eval-contract than in train (eval-contract is the
archived 8-source mix, train.bin is pretrain-bound), so PPM-8/16 do not beat PPM-4;
all PPM gain over unigram comes from orders 1..4. Formal work was small (185 s), so
no sampling/order restriction was needed.

Gate (EXPONENT-IDEAS-2.md): KILL if `BPB(q) >= baseline - 0.05`; GO if
`BPB(q) <= baseline - 0.5` (and GO criterion `BPB(q) <= 2.5`).
- vs 650M agentic-special baseline 3.2109 (different eval sample): GO threshold 2.7109;
  `1.807907 <= 2.7109` PASS; absolute `<= 2.5` PASS.
- vs old P1 agentic baseline 3.8689: GO threshold 3.3689; PASS.
- **Verdict ENA: GO** (BPB(q)=1.8079, 0 GPU-h spent).
- Caveat: EXPONENT-IDEAS-2.md does not actually contain a 650M BPB measured on
  `data-eval-contract`; both 3.2109 and 3.8689 are agentic-special (other sample).
  The contract baseline is unmeasured here (no GPU run). The comparison is therefore
  against a different-sample baseline; the absolute + PPM-vs-unigram margin
  (2.527 -> 1.808, -0.719 BPB) is on-contract.

## ECRD — repeated k-suffix statistics

Method: rolling 64-bit hash (splitmix of polynomial hash) of every k-gram, exact parallel
sort over all positions; `m_k = sum_c n_c^2 / N`, `r_k = P(n_c >= 2)`.
64-bit hash collision expectation among 320M items ~0.003 pairs (negligible).
Full train and first 32,768,000 tokens (4000 steps x 8192 tok) reported:

| set | k | positions | distinct | m_k | r_k | r(n>=3) | max n_c |
|---|---:|---:|---:|---:|---:|---:|---:|
| full train | 4 | 319,775,675 | 146,485,642 | 970.6823 | 0.624850 | 0.542087 | 173,505 |
| full train | 8 | 319,775,671 | 255,733,972 | 71.8209 | 0.259737 | 0.187353 | 40,129 |
| full train | 16 | 319,775,663 | 293,711,337 | 16.4652 | 0.116197 | 0.067371 | 34,159 |
| prefix 32.768M | 4 | 32,767,997 | 18,955,232 | 151.3689 | 0.505154 | 0.417592 | 18,327 |
| prefix 32.768M | 8 | 32,767,993 | 27,565,225 | 18.2630 | 0.212185 | 0.145896 | 10,641 |
| prefix 32.768M | 16 | 32,767,985 | 30,552,582 | 5.4453 | 0.096477 | 0.056153 | 9,081 |

Gate: KILL if `m_8 < 2`; GO if `m_8 >= 3`.
- Full train `m_8 = 71.82 >= 3`; prefix `m_8 = 18.26 >= 3`; also `m_16 >= 3`.
- **Verdict ECRD: GO**.

Potential gain (honest bound): exact soft target `q_c` leaves the expected CE unchanged
(same optimum); it removes label-sampling variance on repeated contexts, so the
upper-bound effective-data multiplier is `m_k`. Heavy tail: for prefix k=8, 78.8% of
positions have singleton contexts (`n_c=1`), `r_8=21.2%` are repeated, and 0.35% sit in
n_c>1024 contexts; `m_k` is dominated by that repeated tail, not a uniform 18x on all tokens.
Using the local measured small-model scaling slope `-0.3437 BPB / ln D`
(1.6811 -> 1.1247 BPB over 21M -> 106M tokens, different byte model), upper-bound
`dBPB = slope * ln(m_k)`:
- prefix k=8: `-1.00 BPB` = `-3.18 nats/tok` at eval 4.58963 B/tok (`-2.58` at train 3.726 B/tok); full k=8 `-1.47 BPB` = `-4.67 nats/tok`.
- prefix k=16: `-0.58 BPB` = `-1.85 nats/tok`; full k=16 `-0.96 BPB` = `-3.06 nats/tok`.
- prefix k=4: `-1.73 BPB` = `-5.49 nats/tok`; full k=4 `-2.36 BPB` = `-7.52 nats/tok`.
Relative to 3.2109 BPB (~10.21 nats/tok at eval BPT), these are 9-54% upper bounds, not
predictions. Actual gain requires the GPU arm.

## Not done / risks

- No GPU: no 650M contract baseline forward, no q_c + network log-linear gate arm,
  no ECRD soft-target training, no paired same-window delta BPB. Contract baseline
  for 650M is missing from `EXPONENT-IDEAS-2.md` (only agentic-special 3.2109 / old
  3.8689); a same-sample baseline is needed before trusting delta-BPB thresholds.
- Domain mismatch: eval-contract vs train.bin overlap is low for k>=8 (seen 0.55% at
  k=8, 0.014% at k=16), so ENA results on contract do not directly predict behavior on
  agentic or in-domain data; ECRD's train-domain repeat rates are high but on eval-like
  texts only the low-order/repeated-template part transfers.
- PPM variants not tried: Kneser-Ney / PPM-C/D exclusion, escape tuning, add-alpha grid,
  sparse top-M realization, RAM/FLOP accounting for serving q_c.
- ECRD variants not tried: causal/online prefix counts beyond the static prefix,
  alpha grid, target-entropy logging, n_c threshold `n_min`, shuffled-q control.
- All PPM results use exact full-train counts (no sampling); ECRD uses exact full-train
  and 32.768M prefix stats. No files committed.
