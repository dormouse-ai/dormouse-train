# Configs: shipped vs archive

`configs/*.toml` is the shipped surface: 19 files, each loaded by a live entry point
(`Makefile`, `deploy/`, a CLI default in `src/`, or a run script). Everything else lives in
`configs/archive/` and is kept for its research note and its `runs/` journal only.

Nothing in `configs/archive/` is production. If a config here is not on this list, it is not
shipped.

## Shipped

| config | what it trains | what it is for | last recorded run |
|---|---|---|---|
| `production.toml` | 3-block loop, d_model 768, every mechanism at its measured value | the CLI default (`config_load.py`) and the parity reference | `runs/defaults`, step 499, loss 6.94, 2026-12-07 |
| `masterpiece.toml` | 18L x 576, 14 KDA + 4 GQA, two passes over the middle half, ternary body | the released model described in `README.md` and `docs/ARCHITECTURE.md` | `runs/masterpiece_hard15b`, step 48117, loss 10.67, 2026-12-06 |
| `train138m.toml` | 191M measured (the name keeps the old 138M hand formula), ternary body | the 138M/191M pretrain declaration; source of the 90 MB file budget | `runs/train138m`, step 146486, loss 4.34, 2026-12-10 |
| `cont_v1.toml` | continuation of `runs/train138m` at pretraining lr, 5% chat format | the 1.2B -> 1.9B token continuation | `runs/cont_v1_stopped429`, step 429, stopped by SIGTERM, 2026-12-10 |
| `train_100m_gqa.toml` | 18L x 576 dense GQA baseline, 8k context, 2B tokens | `make smoke` and the `dormouse-gqa-2b.service` unit | `runs/gqa_100m`, step 651, loss 6.14, 2026-12-07 |
| `train_100m_loop2.toml` | flagship 100M loop model, two passes over the middle half, 8k context | the `dormouse-flagship-loop2.service` unit | no journal in this checkout |
| `train_100m_sft_v2.toml` | SFT of the loop2 flagship on the v2 mix, held-out slice per source | default SFT stage of `deploy/quality_chain.sh` | no journal in this checkout |
| `sft_format.toml` | last block + final norm + tied table (10.4% trainable), 8M tokens | the format pass that keeps the language while teaching the dialect | `runs/sft_format`, step 599, loss 8.03, 2026-12-10 |
| `sft_agent.toml` | 399M dense2, agentic distillation corpus, masked assistant turns | default config of `tools/agentic/evaluate.py` | `runs/sft_agent`, step 186, loss 2.10, 2026-12-09 |
| `sft_agent_clean.toml` | same base, teacher paths removed, 40 rename demos, lr 3e-5 | default config of `tools/run_agent_sft.sh` | `runs/sft_agent_clean`, step 276, loss 0.78, 2026-12-09 |
| `sft_agent_v2.toml` | agent format pass on the cont_v2 base, which can emit its stop token | the current agent SFT, `tools/run_agent_sft.sh` and `probe_turn2.py` | no journal in this checkout |
| `sft_agent_v2_full.toml` | whole body at continuation lr, 10% replay, gate armed | escape hatch when the small slices cannot install the call protocol | no journal in this checkout |
| `sft_agent_v2_lastblock.toml` | 10,223,639 params in 47 tensors, tied table and norms frozen | more capacity than the format slice, less than full | no journal in this checkout |
| `sft_chat.toml` | cont_v2 model block plus the correction head, format_frozen | the demo chat format pass, `tools/run_chat_sft.sh` | no journal in this checkout |
| `sft_merged.toml` | 399M dense2 on 65% chat + 35% agentic, 735,693 tokens | default config of `tools/chat_eval.py` | `runs/sft_merged`, step 2155, loss 2.41, 2026-12-09 |
| `chat_v3.toml` | 15%-web hard mix v3, flagship 100M loop stack | the chat model the decode tools load (`decode_bench.py`, `readbill.py`) | `runs/chat_v3`, step 75438, loss 5.99, 2026-12-06 |
| `train_fp4_rank256.toml` | TSCT product phase from a dense start, FFN factorised to rank 256 | the fp4/rank-256 pretrain shape, test fixture for `test_config.py` | no journal in this checkout |
| `keystore_k0.toml` | d=384, 3 blocks, 3000 steps, no store | control arm of the KeyStore A/B | `runs/keystore/k0`, step 2999, loss 5.90, 2026-12-09 |
| `keystore_k1.toml` | same stack plus a 4-bit causal 4-gram store before the last block | treatment arm of the KeyStore A/B (`research/KEYSTORE-PRETRAIN-WINS.md`) | `runs/keystore/k1`, step 2999, loss 5.89, 2026-12-09 |

Seven shipped configs have no journal in this checkout. That is recorded, not hidden: they are
named by a live script or unit, and the run either happened on another card or has not started.

## Archive

`configs/archive/` holds 183 configs: 74 cited by a research note or a `runs/` directory, and
109 with no reference anywhere in the tracked tree. The note's path was updated to the archive
path in the same commit, so every citation still resolves. A config can be moved back by
`git mv configs/archive/<name>.toml configs/`.
