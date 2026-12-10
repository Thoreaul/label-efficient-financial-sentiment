# Common tasks. CFG is the private config holding the dataset's column names (git-ignored).
CFG ?= configs/local.yaml
STAGES := diagnose baselines weak tune_a tune_b tune_budgets final controls ablations oracle

.PHONY: install test lint format smoke prepare targets protocol report status

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts && ruff format --check src tests scripts

format:
	ruff format src tests scripts && ruff check --fix src tests scripts

# whole protocol on synthetic data with the real checkpoints and a reduced design (GPU recommended)
smoke:
	finsent synthetic --out data/synthetic/posts.csv --n 3000
	finsent prepare --config configs/synthetic.yaml
	finsent targets --config configs/synthetic.yaml
	for s in $(STAGES) report; do finsent protocol --config configs/synthetic.yaml $$s || exit 1; done

prepare:
	finsent prepare --config $(CFG)

targets:
	finsent targets --config $(CFG)

# every stage before the report; resumable, so rerun after an interruption
protocol:
	for s in $(STAGES); do finsent protocol --config $(CFG) $$s || exit 1; done

# scores the test split; refuses to run while planned runs are missing
report:
	finsent protocol --config $(CFG) report

status:
	finsent protocol --config $(CFG) status
