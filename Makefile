PYTHON ?= python3
.PHONY: setup demo witness build check train
setup: .venv/.ready
.venv/.ready: risk/requirements.txt
	$(PYTHON) -m venv .venv
	.venv/bin/python -m pip install -r risk/requirements.txt
	touch $@
demo: setup
	.venv/bin/python scripts/run.py
witness: setup
	.venv/bin/python scripts/run.py --witness-only
build:
	bash scripts/build.sh
check: setup
	.venv/bin/python formal/gate.py
	.venv/bin/python tests/acceptance.py
	.venv/bin/python tests/recovery.py
train: setup
	mkdir -p experiments/retrained
	OPENBLAS_NUM_THREADS=1 .venv/bin/python risk/train.py --output experiments/retrained/weights.json

