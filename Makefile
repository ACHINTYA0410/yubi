# One-command entry points. Inside Docker: `docker build -t bondpricer . && docker run --rm bondpricer`
# runs `make run`. Locally: Python 3.12 with requirements.txt installed, then `make run`.

PYTHON   ?= python
SEED     ?= 42
N_RANDOM ?= 10000
SIZES    ?= 1000,10000,100000,1000000

export PYTHONPATH := src
export PYTHONHASHSEED := 0

.PHONY: run data test price bench docker-build docker-run docker-bench clean

## run: generate seeded sample data, run the test suite, price the sample book, print a summary
run: data test price

## data: write data/bonds.csv (~50 named + N_RANDOM random bonds), data/market.csv, data/holidays.csv
data:
	$(PYTHON) -m bondpricer generate --out-dir data --seed $(SEED) --random $(N_RANDOM)

## test: full pytest suite (unit, edge-case, invariant, parity, adversarial, CLI)
test:
	$(PYTHON) -m pytest -p no:asyncio -p no:cacheprovider

## price: price data/bonds.csv against data/market.csv -> out/results.csv (+ summary table)
price:
	$(PYTHON) -m bondpricer price --bonds data/bonds.csv --market data/market.csv \
		--holidays data/holidays.csv --out out/results.csv --strict

## bench: scalar vs batch throughput / p50 / p95 / p99 at SIZES -> out/benchmarks.json
bench:
	$(PYTHON) -m bondpricer bench --sizes $(SIZES) --out out/benchmarks.json

docker-build:
	docker build -t bondpricer .

docker-run: docker-build
	docker run --rm bondpricer

docker-bench: docker-build
	docker run --rm -v "$(CURDIR)/out:/app/out" bondpricer make bench

clean:
	rm -rf out data .pytest_cache
