PYTHON ?= ../app/.venv/bin/python
GPU ?= ../app/.venv-cuda/bin/python
export PYTHONPATH := src:../core/src:../dormouse-kernels/src

.PHONY: check test smoke

check:
	bash tools/file-size.sh
	$(PYTHON) tools/anti_slop.py
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m mypy src
	$(PYTHON) -m pytest -q --cov=dormouse_train --cov-report=term-missing

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) -m dormouse_train.cli smoke --config configs/train_100m_gqa.toml

repro:
	$(PYTHON) tools/repro.py --out /tmp/dormouse-repro
