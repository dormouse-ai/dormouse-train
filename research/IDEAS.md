# Ideas ledger

Every mechanism and idea raised so far, with its status. Status is one of: **measured**
(a number exists), **implemented** (code and tests, no result yet), **proposed** (design
only), **refuted** (tried, did not work).

## Depth and computation

| idea | status | evidence |
|---|---|---|
| Skip-free loop window | measured | norm of the pass map 1.135 -> 1.001; monotone CE at 1,2,4,8 passes |
| Per-pass supervision | measured | each pass gets its own gradient; used in the monotone run |
| Lipschitz calibration of the map | implemented | trainer measures and rescales the block output |
| Pass attention (our AttnRes) | implemented | reads the trajectory; zero at init |
| Loop self-distillation | implemented | settled pass is the teacher, same weights |
| Residual stop at inference | implemented | stops a pass when the state stops moving |
| Equal-FLOPs vs dense depth | refuted | 1.507 vs 1.487 BPB: parameters win at equal compute |
| Loop as a scan over chunks | proposed | each pass reads new data, so no pass is wasted |
| Self-speculative decoding from passes | proposed | pass 1 drafts, pass 4 verifies; quality of 8 at the speed of 2 |
| Random depth during pretraining | proposed | trains the model to be good at any pass count |
| Reversible blocks | proposed | no activation memory, 2x backward compute |

## Capacity and knowledge

| idea | status | evidence |
|---|---|---|
| Ternary beats FP4 at equal file | measured | 1.3423 vs 1.4648 BPB at 32 MB |
| Dense FFN beats factorised at equal file | measured | factorisation kept 55.6% of FFN capacity |
| 2-bit damage is concentrated | measured | 74% of the damage in the top fifth; block 0 = 48% |
| Sensitivity-based bit allocation | proposed | 2.2 bits average, quality near 4-bit |
| Delta experts | implemented | rank-32, 32 experts = 5.6% extra bytes |
| Experts born from error | proposed | capacity where loss is high, merged when similar |
| Merge experts into the base | proposed | zero routing at inference; 1.0x MFU |
| Sparse export for big models | proposed | keep experts only when total/active > 1.2 |
| Knowledge as a produced file | proposed | 1M QA, $120-800, 64 MB index |
| Retrieval-SFT with citation | proposed | the model reads and cites instead of memorising |
| Tape (unbounded state) | measured | 1-layer controller: 100% at length 8, 39.5% at 16 |
| Multi-timescale state | proposed | four decays = horizons 10/100/1k/10k at zero FLOPs |
| Surprise-gated writes | proposed | write only what the model could not predict |
| Tiny tape as a notebook | proposed | passes write intermediate results to cells |

## Pretraining speed

| idea | status | evidence |
|---|---|---|
| Batch 2-4 | proposed | 1.3x, memory allows after the checkpoint fix |
| Fused elementwise | implemented in kernels, unwired | 30% of the step is elementwise; 1.15x |
| Wider/shallower shape | proposed | better GEMM efficiency, 1.2x |
| Vocabulary 32k -> 16k | proposed | the head is 17.8% of FLOPs; saves 9% |
| Sequence curriculum (2k then 8k) | proposed | 1.5x |
| SuperBPE | proposed | 30% fewer tokens, needs a corpus rebuild |
| Model growth during training | proposed | start small, add layers at plateaus |

## Data and post-training

| idea | status | evidence |
|---|---|---|
| Depth-aware curriculum | proposed | sort the corpus by passes-to-convergence |
| Memorisation-aware training | proposed | resample facts the model has forgotten |
| Weakness-targeted distillation | proposed | generate data where the model fails |
| DPO on self-scored pairs | proposed | rules: correct, format, no repetition |
| Verifier + best-of-N | proposed | needs a verifier first |
| Self-consistency distillation | proposed | agreement as a label |
| Retrieval index over the corpus | proposed | 1.3 GB for 2B tokens |
| Entity tokens in the vocabulary | proposed | +4.7 MB, each saves 2-4 text tokens |

## Refuted

| idea | why |
|---|---|
| Learned gate as a contraction knob | the optimiser absorbs the multiplier (1.135 -> 1.102) |
| Per-weight spectral cap alone | bounds weights, not the map (1.106) |
| Pure outer write alone | the blocks still carry identity (1.099) |
| FP8 dense matmuls | +1.5% interleaved, BPB unchanged |
| LoopCD decoding | corrected 9.9% but broke 23.9% of correct traces |
| ADana | diverged with the paper recipe; -0.39 BPB with adapted decay |
| MTP | slower and worse at 0.3B |
| Token dropping (Random-LTD) | <1.1x at 100M |
| Attention Residuals at 100M | 0.005-0.008 BPB, below our noise |
| mHC at 100M | 6.7% cost, validated only from 1B |
