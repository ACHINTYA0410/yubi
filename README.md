# bondpricer: a deterministic, high-precision bond pricing engine

`bondpricer` prices fixed-rate bonds under Indian market conventions. Every convention can be changed per bond. For each bond it reports:

- yield to maturity
- clean price, dirty price and accrued interest
- Macaulay and modified duration
- convexity
- DV01, both analytic and finite-difference
- elasticity
- the price implied by a zero curve
- the Z-spread over that curve

There are two engines:

- **Scalar reference engine.** Plain Python, `math.fsum` summation. It is the definition of correct.
- **Vectorised numpy batch engine.** It must agree with the scalar engine to within 1e-10 on every number. Its output is bit-identical from run to run.

Dependencies: Python 3.12, numpy, scipy (one root-finder) and pytest. Every package version is pinned exactly.

```text
src/bondpricer/   29 modules, ~5.1k lines, type-hinted, docstrings on every public function
tests/            28 test modules, 748 tests (unit, edge case, invariant, parity, adversarial, CLI, web, external reference)
```

## Quick start

One command, end to end on seeded sample data:

```bash
docker build -t bondpricer . && docker run --rm bondpricer
```

The container runs `make run`, which:

1. generates the sample data;
2. runs the smoke tests;
3. prices the book;
4. prints a summary table.

CI checks that a cold `docker build` plus `docker run` finishes in under 180 s ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

Without Docker (Python 3.12 and GNU make):

```bash
pip install --only-binary=:all: -r requirements.txt
make run      # data -> smoke tests (~600 tests, < 10 s) -> price 5,050 bonds -> summary
make test     # the full suite (748 tests, ~50 s)
make serve    # web UI on http://127.0.0.1:8000/
make bench    # scalar vs batch throughput and latency -> out/benchmarks.json
```

Without make:

```bash
export PYTHONPATH=src
python -m bondpricer generate --out-dir data --seed 42 --random 5000
python -m bondpricer price --bonds data/bonds.csv --market data/market.csv \
                           --holidays data/holidays.csv --out out/results.csv
python -m bondpricer bench --sizes 1000,10000,100000,1000000 --out out/benchmarks.json
python -m pytest
```

Useful options:

- `price --engine scalar` runs the reference engine instead of the batch engine.
- `price --strict` exits with code 1 if any bond failed.
- `make run N_RANDOM=20000` prices a larger book.
- Exit codes: 0 success; 1 for `--strict` with failed rows; 2 for an unusable input file or bad arguments.

A small seeded sample is committed in [data/sample/](data/sample/). Run `make data` to regenerate the full sample.

### Web UI

```bash
python -m bondpricer serve            # or: make serve   -> open http://127.0.0.1:8000/
docker run --rm -p 8000:8000 bondpricer python -m bondpricer serve --host 0.0.0.0
```

A single local page ([web.py](src/bondpricer/web.py), standard library only, no extra dependencies):

1. Choose `bonds.csv`, `market.csv` and optionally `holidays.csv`, or press **Load sample data** (seeded, 250 bonds).
2. Pick the engine and press **Price**.
3. Read the summary tiles (bonds, priced, errors, mean YTM, mean modified duration, total DV01, engine time).
4. Browse the results table. You can sort by any column, filter by bond id or error text, or show only failed rows. Hover over a number to see its full precision.
5. **Download results.csv**. It is byte-identical to `bondpricer price --out` for the same inputs (tested).

File-level problems, such as a bad header or bad market data, appear as the same line-numbered messages the CLI prints. Bad bond rows are flagged per row.

The server binds to 127.0.0.1 and has no authentication. It reads no file named by the browser, caps uploads at 50 MB, and the page writes every value as text, never as HTML.

## Example output (`make run`, excerpt)

```text
valuation date 2026-12-04 | calendar HOLIDAYS | 5,050 bonds: 5,050 priced, 0 errors

bond_id       settle      method  quote         ytm %     clean     dirty  accrued  mod dur  convex     DV01  z bp
GS-2033-7.18  2026-12-07  STREET  clean_price  7.0790  100.5158  102.7695   2.2537    5.131   33.03  0.05273   3.0
GS-2053-7.25  2026-12-07  STREET  curve        7.3348   99.0110  102.3943   3.3833   11.258  207.28  0.11527   0.0
GS-2073-7.09  2026-12-07  STREET  clean_price  7.4272   95.5789   98.6709   3.0920   12.673  304.32  0.12505   3.0

By yield method and quote source:
method  quote        bonds  avg ytm %  avg mod dur  sum DV01  avg z bp
SIMPLE  curve            3      6.657        0.309     0.009       0.0
STREET  clean_price   1177      7.418        9.005   105.257      19.1
XIRR    clean_price   1820      9.408        7.386   136.345     193.2
```

How to read it:

- **G-secs:** the generator quotes them at the curve plus 3 bp, and the engine recovers exactly 3.0 bp.
- **Bonds priced off the curve** come back at 0.0 bp.
- **Corporate bonds** carry credit spreads of roughly 1–3%.

## Conventions

| | Supported | Default |
|---|---|---|
| Day count | 30/360 (ISDA bond basis), 30/360-US, 30E/360, ACT/360, ACT/365F, ACT/ACT-ISDA, ACT/ACT-ICMA | none (required) |
| Frequency | 1, 2, 4, 12 | none (required) |
| Yield method | `STREET`, `XIRR`, `SIMPLE` (described below) | `STREET` |
| Business day | UNADJUSTED, FOLLOWING, MODIFIED_FOLLOWING, PRECEDING; weekends plus an optional holiday file | `FOLLOWING` |
| Schedule | rolled back from maturity; end-of-month rule; short or long front stub; explicit first coupon date | EOM on, short front |
| Settlement | trade date + `settlement_days` business days; the trade date is the curve's valuation date | T+1 |
| Ex-coupon | `ex_coupon_days` before each coupon date (record date); accrued goes negative inside the window | 0 |

The three yield methods:

- **`STREET`:** compounds at the coupon frequency. The fractional first period is measured in the bond's own day count. This is the G-sec convention.
- **`XIRR`:** annual compounding on actual payment dates with ACT/365 exponents. This is SEBI's convention for corporate bonds.
- **`SIMPLE`:** `P = A / (1 + y·d/365)`, which is RBI's T-bill (money-market) yield. It needs exactly one remaining cash flow.

Indian market styles:

| Instrument | Typical setup |
|---|---|
| G-sec or SDL | semi-annual, 30/360, STREET |
| Corporate bond or NCD | annual (or quarterly/monthly), ACT/365F, XIRR, often 15 ex-coupon days |
| T-bill | zero coupon, ACT/365F, SIMPLE |

## Input and output formats

All files are UTF-8 CSV with a header row:

- rates are decimals (`0.0718` = 7.18%);
- prices are per 100 face value;
- dates are `YYYY-MM-DD`.

### `bonds.csv`: term sheets with an optional quote

Header names are case-insensitive. An empty optional cell means "use the default".

| Column | Required | Meaning |
|---|---|---|
| `bond_id` | yes | unique id |
| `issue_date`, `maturity_date` | yes | accrual start and unadjusted maturity |
| `coupon_rate` | yes | decimal in [0, 1); `7.18` is rejected as a percent typo |
| `frequency` | yes | `1`/`2`/`4`/`12` (or `A`, `S`, `Q`, `M`) |
| `day_count` | yes | e.g. `30/360`, `ACT/365F`, `ACT/ACT-ICMA` (aliases such as `ACT/365` are accepted) |
| `face_value` | no (100) | notional, for reporting only |
| `redemption_pct` | no (100) | redemption per 100 face (e.g. 102 for a premium redemption) |
| `yield_method` | no (`STREET`) | `STREET`, `XIRR`, `SIMPLE` |
| `business_day` | no (`FOLLOWING`) | `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING` (`MF`), `PRECEDING` |
| `end_of_month` | no (`true`) | end-of-month roll; applies only when maturity is a month-end |
| `settlement_days` | no (1) | T+n business days |
| `ex_coupon_days` | no (0) | calendar days before each coupon date that are ex-coupon |
| `first_coupon_date` | no | explicit first coupon; must lie on the grid rolled back from maturity |
| `stub` | no (`SHORT_FRONT`) | `SHORT_FRONT` or `LONG_FRONT` |
| `clean_price` | no | market quote; the engine solves for the yield |
| `ytm` | no | market quote in the bond's yield method; the engine computes the price |

Each row carries at most one quote: `clean_price` or `ytm`.

- **No quote:** the bond is priced off the curve.
- **Header problem** (a required column missing, or an unknown or duplicate column): the whole file is rejected with exit code 2.
- **Bad data row:** that row's `error` cell says what is wrong, and every other row still prices.

### `market.csv`: curve snapshot

```text
valuation_date,tenor,rate_type,rate
2026-12-04,3M,PAR,0.0655
2026-12-04,1Y,PAR,0.0681
```

- Tenors are `<n>D/W/M/Y`, sorted, with no duplicate maturities.
- `rate_type` is `PAR` or `ZERO`, the same on every row.
- **PAR rates** are yields of spot-starting semi-annual 30/360 par bonds. The engine bootstraps them exactly into a zero curve.
- **ZERO rates** are annually compounded.

Interpolation is linear in ln(discount factor), which means piecewise-flat forward rates. Extrapolation beyond either end holds the zero rate flat. [curve.py](src/bondpricer/curve.py) explains these choices.

If the file has several problems, they are all reported together, each with its line number.

### `holidays.csv`

Header `date[,name]`, one holiday per row. Weekends (Saturday and Sunday) are always non-business days.

### `results.csv`: one row per input bond, in input order

| Column | Meaning |
|---|---|
| `bond_id`, `settlement_date`, `yield_method` | identification |
| `quote_source` | `clean_price`, `ytm` or `curve`: which input fixed the yield |
| `ytm` | yield in the bond's own convention (decimal) |
| `clean_price`, `dirty_price`, `accrued` | per 100 face; `dirty − accrued == clean` exactly |
| `macaulay_duration`, `modified_duration` | years |
| `convexity` | years² |
| `dv01` | analytic: price change per 100 face for a 1 bp fall in yield (positive) |
| `dv01_fd` | central difference `(P(y−1bp) − P(y+1bp))/2`, as a cross-check |
| `elasticity` | `−D_mod·y`: % price change per 1% *relative* change in yield |
| `curve_clean_price` | clean price discounted on the zero curve (Z-spread 0) |
| `z_spread` | continuously compounded parallel spread over the curve that reproduces `clean_price` (decimal) |
| `error` | empty, or why the row failed. A Z-spread-only failure leaves the row priced and starts with `z_spread:` |

Floats are written with `repr`, the shortest string that round-trips exactly. Lines always end in `\n`, and a failed number is an empty cell, never `nan`. The same input therefore always gives a byte-identical file.

## How it works

```text
bonds.csv ──► csvio ──► FixedRateBond (validated) ──► schedule (cached) ──► remaining cash flows at settlement
market.csv ─► marketdata ─► curve (bootstrap)                                   │
                                                                                 ├─► CashFlowProfile (a_j, t_j, m, accrued)
                                                                                 └─► SpreadProfile  (a_j·DF_j/DF_s, τ_j)
                       engine="batch" (default)                    engine="scalar" (reference)
yield solve     batch.solve_yields_rows    (vectorised Newton)    solver.solve_yield (Newton + Brent)
risk            batch.risk_rows            (one pass, all bonds)  risk.risk_from_profile
Z-spread        batch_spread.z_spreads_rows                        curve_pricing.z_spread_from_profile
```

Every bond is reduced to one form, `P(y) = Σ a_j (1 + y/m)^(−t_j)`. Under each yield method:

| Yield method | m | t_j |
|---|---|---|
| STREET | coupon frequency | fractional periods |
| XIRR | 1 | ACT/365 years |
| SIMPLE | 365/d | 1 |

Duration, convexity and DV01 come from closed-form moments of that sum. The batch engine evaluates the same formula on padded `(bonds × flows)` numpy blocks.

- **Rows grouped by width:** rows are grouped by a power-of-two width, so padding wastes less than half of each row. Each block is at most 512 KiB.
- **Per-row convergence:** Newton runs with a mask that drops each row as it converges.
- **Scalar fallback:** a row the vectorised code can't finish is recomputed by the scalar engine, which handles non-convergence, out-of-domain yields and overflow. That row's result or error comes from the scalar engine.

One bad bond therefore never aborts or slows the batch, and both engines produce identical error messages. [batch.py](src/bondpricer/batch.py) documents the memory layout and the time and space complexity.

## Precision and determinism

| Check | Result |
|---|---|
| Solver tolerance | `max(1e-12, 16·eps·P)` on the dirty price; a bracket and Brent's method back up Newton |
| Batch vs scalar engine (10,000 random bonds, every convention) | prices within 1e-13, yields within 1e-14, convexity within 3e-13 |
| `price` command, batch vs scalar (sample book plus adversarial rows) | identical text cells, numbers within 1e-10 (typically 1e-12) |
| price → yield → price round trip (5,000 bonds, yields −1% to 25%) | < 1e-9 |
| `dirty − accrued == clean` | bit-exact; `clean + accrued` is within 1 ulp of dirty (see the note in [test_invariants.py](tests/test_invariants.py)) |
| Same input, second run | bit-identical arrays and byte-identical CSV files |

What makes it deterministic:

- **Fixed summation order:**
  - The scalar engine sums with `math.fsum`.
  - The batch engine uses only element-wise ufuncs and `ndarray.sum(axis=1)`. That sum's reduction order depends only on the row width, which depends only on the bond itself, so batch composition, ordering and chunking can't change a result.
  - No BLAS and no threads are used.
- **Seeded randomness:** the sample-data generator and all randomised tests use `numpy.random.default_rng(seed)`.
- **Fixed environment:** `PYTHONHASHSEED=0` is set, and the Docker image pins Python, the base image digest and every package version.

Results are bit-identical on the same platform and numpy build. Across CPUs, numpy's SIMD `exp`/`log1p` can differ in the last bit, far below 1e-10.

## Requirements compliance

| Requirement | How it is met | Evidence |
|---|---|---|
| Python 3.12, exact pins | `python:3.12.8-slim-bookworm`, pinned by digest; every package `==`-pinned, including the test tool's dependencies. pip installs wheels only, then runs `pip check`. Every pin was confirmed to have a cp312 manylinux x86_64 wheel or a pure-Python wheel. CI runs the full suite inside the same pinned image. | [Dockerfile](Dockerfile), [requirements.txt](requirements.txt), [pyproject.toml](pyproject.toml), [ci.yml](.github/workflows/ci.yml) |
| README, SUBMISSION, Dockerfile, Makefile, `src/`, `tests/` | all present | repo root |
| One command, end to end, < 3 min | `docker run` runs `make run`. On GitHub Actions a cold build plus run takes 43 s (build 31 s, run 12 s); CI fails above 180 s. | [Makefile](Makefile), [ci.yml](.github/workflows/ci.yml) |
| Unit, edge-case and invariant tests | 748 tests: unit tests for every module; 8 invariants over 5,000 seeded bonds; 10,000-bond batch/scalar parity; adversarial inputs; spreadsheet cross-check | [tests/](tests/), [test_invariants.py](tests/test_invariants.py), [test_adversarial.py](tests/test_adversarial.py), [test_external_reference.py](tests/test_external_reference.py) |
| No hardcoded outputs | Sample data is generated from a seed. Expected test values come from closed forms, an independent reference engine, identities, or an external spreadsheet. The program stores no answers. | [sampledata.py](src/bondpricer/sampledata.py) |
| Deterministic, bit-identical | Fixed summation order (`math.fsum`; numpy row sums whose order depends only on the bond); no threads or BLAS; seeded randomness; `repr` floats and `\n` line endings. The tests rerun everything and compare bytes. | [batch.py](src/bondpricer/batch.py) docstring; determinism tests in `test_batch`, `test_engine`, `test_cli` and `test_invariants` |

## Testing

`make test` runs the full suite: 748 tests, about 50 s; 51 external-reference checks are skipped until spreadsheet values are pasted. `make smoke` runs 693 of them in under 10 s; `make run` uses the smoke subset.

| Area | Examples |
|---|---|
| Unit | every day count against hand-computed values, schedules (stubs, EOM, first coupon), accrued and ex-coupon, curve bootstrap, CSV parsing |
| Invariants, 5,000 seeded bonds ([test_invariants.py](tests/test_invariants.py)) | round trip; price strictly decreasing in yield; convexity > 0; `dirty = clean + accrued`; analytic vs finite-difference DV01; batch == scalar; bit-identical rerun; Σ discounted cash flows == dirty price |
| Parity ([test_batch.py](tests/test_batch.py), [test_batch_spread.py](tests/test_batch_spread.py), [test_engine.py](tests/test_engine.py)) | 10,000-bond batch vs scalar; Z-spread batch vs scalar; the whole pipeline in both engines |
| Adversarial ([test_adversarial.py](tests/test_adversarial.py)) | malformed CSV rows, coupon > 100%, maturity before issue, 50-year and monthly bonds, a price with no valid yield, 1 day to maturity, overflow near y = −m |
| External reference ([test_external_reference.py](tests/test_external_reference.py)) | 10 bonds (30/360 US, ACT/ACT, ACT/365) against spreadsheet PRICE, YIELD, ACCRINT, DURATION, MDURATION; the file gives the formulas and the cases where conventions legitimately differ |

Expected values come from closed forms, the independent reference engine, identities, or (for the external reference) values typed into a spreadsheet by a person. Nothing in the suite comes from this engine's own output.

## Performance

Measured with `make bench` on an AMD Ryzen 5 7530U (12 logical cores, one thread used), Windows, Python 3.11.4, numpy 2.4.4. The full report, including p95, is in `out/benchmarks.json`.

| N bonds | scalar (bonds/s) | batch, incl. packing (bonds/s) | batch, pre-packed (bonds/s) | batch speed-up |
|---:|---:|---:|---:|---:|
| 1,000 | 2,327 | 23,849 | 39,543 | 10.3× |
| 10,000 | 2,506 | 34,755 | 51,068 | 13.9× |
| 100,000 | 2,479¹ | 34,757 | 58,940 | 14.0× |
| 1,000,000 | 2,451¹ | 34,650 | 40,210 | 14.1× |

Latency:

- **Scalar, per bond:** p50 247 µs, p95 1.4 ms, p99 2.7 ms.
- **Batch, per call of 10,000 bonds:** p50 284 ms, p99 314–378 ms, about 29 µs per bond.
- **Building profiles (setup, not included above):** 1,711 bonds/s, p50 368 µs.

¹ At 100k and 1M bonds, scalar timing is measured on a 20,000-bond sample. Bonds above 10k cycle through a pool of 10,000 distinct bonds, streamed so memory stays constant. The pre-packed rate varies by roughly ±20% between runs on this laptop.

What is timed:

- **Prebuilt profiles:** the engines run on prebuilt cash-flow profiles. Building those profiles is pure-Python date work and is reported separately.
- **Batch latency:** per call of 10,000 bonds, including packing the arrays.
- **Pre-packed:** for books whose term sheets are cached and only quotes change.

End to end, `price` on 10,050 bonds takes about 8 s. The profile building is about 7 s of that, and all yield, risk and Z-spread maths about 0.65 s; the scalar engine needs 5.2 s for the same maths.

## Assumptions

Each one is also stated in a code comment where it applies.

- **Settlement and accrued:**
  - Settlement exactly on a coupon date belongs to the next period: accrued is 0, and the coupon goes to the seller.
  - The record date is `coupon_date − ex_coupon_days`. Settlement *after* it is ex-coupon, and accrued is negative.
- **Coupons:**
  - Every coupon is `rate × year_fraction`, so a 30/360 or ICMA coupon is exactly `rate/frequency`.
  - An ACT/365F coupon varies with the actual number of days in the period.
- **Day counts:**
  - `30/360` means ISDA 2006 Bond Basis.
  - `ACT/365` means ACT/365 **Fixed**; use ACT/ACT-ISDA for a leap-year-aware basis.
- **Schedule dates:**
  - Accrual uses unadjusted dates; only payment dates are business-day adjusted.
  - XIRR and SIMPLE times use the adjusted payment dates.
- **Schedule shape:**
  - The end-of-month roll applies only when maturity itself is a month-end.
  - An explicit first coupon date must lie on the maturity grid; anything else is an error, not a second irregular period.
- **Curve:**
  - Curve time is ACT/365F from the valuation date.
  - The Z-spread is a continuously compounded parallel shift of the zero curve, applied to exactly the cash flows the buyer receives.
- **Trade date and quotes:**
  - The valuation date in `market.csv` is the trade date.
  - Quotes (`clean_price`/`ytm`) live in `bonds.csv`.
- **SIMPLE yield:** counts actual days to the adjusted payment date over a 365-day year (the RBI formula). It is allowed only with a single remaining cash flow: T-bills, CPs, or a coupon bond in its final period.
- **Sample data:** illustrative only.
  - Bond IDs are descriptive, not real ISINs.
  - The holidays are fixed-date national holidays, not a full exchange calendar.
  - The curve is indicative, not live data.

## Known limitations

- Fixed-rate, option-free bullet bonds only: no floaters, callables, amortisers or inflation-linked bonds.
- No leap-year (366-day) variant of the SEBI XIRR denominator; it is always 365.
- One curve per run. No per-bond settlement-date override beyond `settlement_days`.
- Profile building (dates and schedules) is single-threaded Python and dominates cold-run time.

## Project layout

```text
src/bondpricer/
  enums, validation, errors, models, dates, daycount,   conventions, input checking, value types
  calendar
  schedule, bond, cashflows, accrued                     term sheet -> dated cash flows -> settlement state
  pricing, solver, risk                                  scalar reference engine
  curve, marketdata, curve_pricing                       snapshot -> zero curve -> curve price, Z-spread
  batch_pack, batch, batch_spread                        vectorised engine
  csvio, engine, report, sampledata, bench, cli, web     I/O, pipeline, CLI, web UI
tests/                                                   one test module per source module, plus invariants/adversarial
```
