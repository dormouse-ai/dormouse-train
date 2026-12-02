# dormouse-train

Clean training engine for dormouse models. PyTorch, Python 3.13, uv.

Старый `app/` остаётся reference до parity. Этот репозиторий пишет model, data, trainer, optim и eval заново, с чистыми границами и тестами. Ядра `dormouse-kernels` и `dormouse-core` переиспользуются как зависимости.

## Статус

S1: data + dense GQA + trainer + eval. Дальше S2 KDA, S3 CSA/HCA, S4 loop+LPT, S5 Muon/TSCT/FP8, S6 2B.

План: `../docs/NEW_TRAIN_REPO.md`. Синтез архитектуры: `../research/eff-arch/SYNTHESIS.md`.

## Модель

`dormouse-100m-v2`: 18L × 640, 14 KDA + 2 CSA + 2 HCA, loop 2 + LPT shared KV, BPE 32k, 8k, ~108M.

## Команды

```
make check      # ruff, format, mypy, pytest
make test       # pytest
make smoke      # один батч и план конфига
```

CLI:

```
PYTHONPATH=src ../app/.venv/bin/python -m dormouse_train.cli plan --config configs/train_100m_gqa.toml
PYTHONPATH=src ../app/.venv/bin/python -m dormouse_train.cli smoke --config configs/train_100m_gqa.toml
```

## Данные

`TokenBin` читает `uint16` memmap и режет детерминированные окна `(x, y)` по `(seed, step)`; `Tokenizer.from_json` грузит тот же JSON, которым токенизирован корпус. Конфиг — один TOML с таблицами `[model]`, `[data]`, `[train]`, валидация при загрузке.

## Границы

`data` → `model` → `train` → `eval`. `core` и `kernels` только как зависимости. Один публичный класс на модуль, счётчик на каждый механизм.
