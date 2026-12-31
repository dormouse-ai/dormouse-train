# Configs: shipped vs archive

`configs/*.toml` is the shipped surface (24 files). Everything else lives in
`configs/archive/` (183 configs) and is kept for research notes and run journals only.

## Key configs

| config | what it trains |
|---|---|
| `650m_moe_latent_msa2.toml` | 650M-class reference: 15L, 10 KDA + 5 MSA2-lite, LatentMoE E64 l192, SG-Top1, AttnRes P1, ternary/nvfp4, AdamW8Bit |
| `650m_moe_latent_gqa.toml` | same recipe with 10 KDA + 5 GQA (control arm) |
| `train600m_msa2.toml` | 600M dense/FFN run with KDA/KDA/MSA2 x5, 500M tokens |
| `train600m_run.toml` | 600M dense/FFN run with KDA/KDA/GQA x5, 500M tokens |
| `train600m_smoke.toml` | 600M smoke variant of `train600m_run.toml` |
| `train138m.toml` | 191M measured pretrain declaration |
| `cont_v1.toml` | continuation of `runs/train138m` at pretraining lr |
| `production.toml` | 3-block loop, `d_model=768`, every mechanism at its measured value; CLI default |
| `masterpiece.toml` | older released 3-block x12 loop model (documented in `CHANGELOG.md`) |
| `train_100m_gqa.toml`, `train_100m_loop2.toml`, `train_100m_sft_v2.toml` | 100M hybrid baselines and SFT reference |
| `train_fp4_rank256.toml` | TSCT product phase, FFN rank 256 |
| `keystore_k0.toml`, `keystore_k1.toml` | KeyStore pre-train control/treatment pair |
| `sft_*.toml`, `chat_v3.toml` | SFT, agent, chat, and format continuation runs |

Shipped configs point `[data]` at local token bins; replace paths before a run.
`configs/archive/` is not production.
