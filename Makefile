# One-command entry points. Inside Docker: `docker build -t bondpricer . && docker run --rm bondpricer`
# runs `make run`. Locally: Python 3.12 with requirements.txt installed, then `make run`.

PYTHON   ?= python
SEED     ?= 42
N_RANDOM ?= 5000
SIZES    ?= 1000,10000,100000,1000000
ENGINE   ?= batch

export PYTHONPATH := src
export PYTHONHASHSEED := 0
# Hermetic test runs: ignore pytest plugins installed elsewhere on the machine.
export PYTEST_DISABLE_PLUGIN_AUTOLOAD := 1
PYTEST := $(PYTHON) -m pytest -p no:cacheprovider

.PHONY: run data smoke test price bench serve docker-build docker-run docker-bench docker-serve clean

## run: seeded sample data -> smoke tests (< 10 s) -> price the sample book -> summary table
run: data smoke price

## data: write data/bonds.csv (~50 named + N_RANDOM random bonds), data/market.csv, data/holidays.csv
data:
	$(PYTHON) -m bondpricer generate --out-dir data --seed $(SEED) --random $(N_RANDOM)

## smoke: fast subset of the suite (marker assigned in tests/conftest.py)
smoke:
	$(PYTEST) -m smoke

## test: full pytest suite (unit, edge-case, invariant, 10k parity, adversarial, CLI)
test:
	$(PYTEST)

## price: price data/bonds.csv against data/market.csv -> out/results.csv (+ summary table)
price:
	$(PYTHON) -m bondpricer price --bonds data/bonds.csv --market data/market.csv \
		--holidays data/holidays.csv --out out/results.csv --engine $(ENGINE) --strict

## bench: scalar vs batch throughput / p50 / p95 / p99 at SIZES -> out/benchmarks.json
bench:
	$(PYTHON) -m bondpricer bench --sizes $(SIZES) --out out/benchmarks.json

## serve: local web UI on http://127.0.0.1:$(PORT)/ (upload CSVs or load the sample, price, download)
PORT ?= 8000
serve:
	$(PYTHON) -m bondpricer serve --port $(PORT)

docker-build:
	docker build -t bondpricer .

docker-run: docker-build
	docker run --rm bondpricer

docker-bench: docker-build
	docker run --rm -v "$(CURDIR)/out:/app/out" bondpricer make bench

docker-serve: docker-build
	docker run --rm -p $(PORT):8000 bondpricer python -m bondpricer serve --host 0.0.0.0

clean:
	rm -rf out data/*.csv .pytest_cache
