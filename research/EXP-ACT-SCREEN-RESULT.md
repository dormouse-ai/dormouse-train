# EXP-ACT-SCREEN-RESULT: FFN activation screen

Дата 2026-12-22. Скрипт: `research/act_screen.py` (selftest OK).
Конфиг: 8L, d=512, 8H, ff=2048, 4000 шагов, batch 32, seed 0/1, heldout 601,600 токенов.
Все армы param- и FFN-MAC-matched: 33,834,496 параметров, 25,165,824 FFN MACs/токен.

| arm | seed | params | BPB | Δ vs swiglu | train_s | verdict |
|---|---|---|---|---|---|---|
| swiglu | 0 | 33,834,496 | 1.7144 | 0 | 304.1 | baseline |
| swiglu | 1 | 33,834,496 | 1.7087 | 0 | 324.0 | baseline |
| situ | 0 | 33,834,496 | 1.7067 | −0.0077 | 404.7 | kill |
| situ | 1 | 33,834,496 | 1.7067 | −0.0020 | 403.7 | kill |
| parglu | 0 | 33,834,496 | 1.7493 | +0.0349 | 374.5 | kill |
| parglu | 1 | 33,834,496 | 1.7312 | +0.0225 | 361.3 | kill |
| softcap | 0 | 33,834,496 | 1.7205 | +0.0061 | 344.8 | kill |
| softcap | 1 | 33,834,496 | 1.7050 | −0.0038 | 335.7 | kill |

Средние по 2 сидам и Δ средних vs swiglu (1.7116):

| arm | mean BPB | Δ mean | разброс сидов |
|---|---|---|---|
| swiglu | 1.7116 | 0 | 0.0057 |
| situ | 1.7067 | −0.0048 | 0.0000 |
| parglu | 1.7402 | +0.0287 | 0.0181 |
| softcap | 1.7127 | +0.0012 | 0.0155 |

## Verdict

**KILL** всех трёх кандидатов. Ни один арм не лучше swiglu на ≥0.02 BPB:
- situ: −0.0048 в среднем (лучше на обоих сидах, но эффект в 4 раза меньше порога).
- parglu: +0.0287 (хуже; S=1024, R=1536, alpha=0.5).
- softcap: +0.0012 (паритет, знак меняется между сидами).

Adopt candidate отсутствует. Все JSON: `research/EXP-ACT-{swiglu,situ,parglu,softcap}.json` (seed 0) и `research/EXP-ACT-{arm}-s1.json` (seed 1). Не закоммичено.
