PYTHON ?= .venv/bin/python
export PYTHONPATH := src:../core/src:../dormouse-kernels/src

.PHONY: install install-kernels check test smoke repro

install:
	uv sync --frozen --extra dev

#: The fused Triton path lives in dormouse-kernels, a separate repository.
install-kernels:
	uv sync --frozen --extra dev --extra kernels

check:
	bash tools/file-size.sh
	$(PYTHON) tools/anti_slop.py
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m mypy src
	$(PYTHON) -m pytest -q --cov=dormouse_train --cov-report=term-missing
	$(PYTHON) tools/repro.py --out /tmp/dormouse-repro

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) -m dormouse_train.cli smoke --config configs/train_100m_gqa.toml

repro:
	$(PYTHON) tools/repro.py --out /tmp/dormouse-repro
