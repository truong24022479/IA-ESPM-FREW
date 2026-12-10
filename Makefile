PY ?= python
OUT ?= research/outputs
CODE = app research/iaesp research/tests

.PHONY: install data run quick smoke serve test lint format docker clean

install:          ## editable install with dev tools
	$(PY) -m pip install -e ".[dev]"

data:             ## download + clean the public US bankruptcy panel -> research/data/us_firms.csv
	iaesp data us

run:              ## full experiment on the US data (W/rho/top_k selection, ablation, 500 bootstrap draws)
	iaesp run --dataset us --out $(OUT)

quick:            ## faster run on the US data (150 bootstrap draws, no ablation)
	iaesp run --dataset us --quick --no-ablation --out $(OUT)

smoke:            ## 1,200-firm sample of the US data, ~1 min; what CI runs
	iaesp run --data research/tests/fixtures/us_sample.csv --quick --no-ablation --no-selection --out ci_outputs

serve:            ## web app on http://127.0.0.1:8000
	iaesp serve --out $(OUT)

test:
	$(PY) -m pytest

lint:
	ruff check $(CODE)
	ruff format --check $(CODE)

format:
	ruff format $(CODE)
	ruff check --fix $(CODE)

docker:
	docker build -t iaesp . && docker run --rm -p 8000:8000 iaesp

clean:
	rm -rf ci_outputs .pytest_cache .ruff_cache build dist *.egg-info research/*.egg-info app/*.egg-info
