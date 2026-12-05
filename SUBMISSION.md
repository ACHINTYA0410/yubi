# Submission: Problem 1, High-Precision Bond Pricing Engine

## Run it

```bash
docker build -t bondpricer . && docker run --rm bondpricer
```

The container generates seeded sample data (5,050 bonds), runs the smoke test subset, prices the book, and prints a summary table. CI times a cold build plus run on every push and fails if it exceeds 180 s ([ci.yml](.github/workflows/ci.yml)). The same flow runs locally with `make run`, and the full suite with `make test`. [README.md](README.md) has every command, the file formats, the conventions and the design.

## Requirements checklist

| Requirement | How it is met | Evidence |
|---|---|---|
| Python 3.12, exact pins | `python:3.12.8-slim-bookworm`, pinned by digest; every package `==`-pinned, including the test tool's dependencies. pip installs wheels only, then runs `pip check`. Every pin was confirmed to have a cp312 manylinux x86_64 wheel or a pure-Python wheel. | [Dockerfile](Dockerfile), [requirements.txt](requirements.txt), [pyproject.toml](pyproject.toml) |
| README, SUBMISSION, Dockerfile, Makefile, `src/`, `tests/` | all present | repo root |
| One command, end to end, < 3 min | `docker run` runs `make run`. It took 23 s locally on a laptop, excluding the image build. CI enforces the 180 s budget on a cold build plus run. | [Makefile](Makefile), [ci.yml](.github/workflows/ci.yml) |
| Unit, edge-case and invariant tests | 660 tests: unit tests for every module; 8 invariants over 5,000 seeded bonds; 10,000-bond batch/scalar parity; adversarial inputs | [tests/](tests/), [test_invariants.py](tests/test_invariants.py), [test_adversarial.py](tests/test_adversarial.py) |
| No hardcoded outputs | Sample data is generated from a seed. Each test's expected values come from closed forms, an independent reference engine, or identities. No answers are stored anywhere. | [sampledata.py](src/bondpricer/sampledata.py) |
| Deterministic, bit-identical | Fixed summation order (`math.fsum`; numpy row sums whose order depends only on the bond); no threads or BLAS; seeded randomness; `repr` floats and `\n` line endings. The tests rerun everything and compare bytes. | [batch.py](src/bondpricer/batch.py) docstring; determinism tests in `test_batch`, `test_engine`, `test_cli` and `test_invariants` |

## Results

- **Batch vs scalar parity:** on 10,000 random bonds covering every convention, prices agree within 1e-13, yields within 1e-14 and convexity within 3e-13. That is roughly 1,000× inside the required 1e-10.
- **Pricing pipeline:** with the batch engine and the scalar engine on the same book, every text cell (ids, dates, error messages) is identical, and every number agrees within 1e-10.
- **Speed:** pricing 10,050 bonds end to end takes about 8 s. The yield, risk and Z-spread maths takes 0.65 s of that in the batch engine, against 5.2 s in the scalar engine.
- **Robustness:** bad rows never stop a run. Each failing row reports its own error, and the output never contains NaN.

Benchmark (`make bench`, one thread, AMD Ryzen 5 7530U, Windows, Python 3.11.4, numpy 2.4.4):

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

## Design decisions

1. **Scalar reference engine first, batch engine second.** The scalar engine is plain Python with `math.fsum`, so it is easy to check. The vectorised engine is then held to it by parity tests on every result.
2. **One pricing form for every convention:** `P(y) = Σ a_j (1 + y/m)^(−t_j)`. STREET, SEBI XIRR and RBI T-bill simple yield differ only in `m` and `t_j`. The solver, risk measures and batch kernels are therefore written once.
3. **Width-bucketed padded arrays.** Each bond's row width depends only on its own number of cash flows. That keeps padding below 2× and makes each result independent of which other bonds share the batch.
4. **Bad rows are isolated.**
   - The batch engine hands only the rows it cannot finish to the scalar engine, which produces the error message.
   - Input files are validated strictly. All problems in a file are reported at once, and percent-for-decimal typos like `7.18` are rejected.
5. **Curve: log-linear interpolation of discount factors, with exact bootstrapping of par yields.** Every bootstrap instrument reprices exactly, discount factors always stay positive, and the Z-spread is solved on the same cash flows as the yield.

## Assumptions and limitations

The conventions are Indian by default:

- G-secs: semi-annual, 30/360, street yield.
- Corporate bonds: ACT/365F, SEBI XIRR.
- T-bills: RBI simple yield.
- Settlement: T+1 on a weekends-plus-holidays calendar.

Every convention can be changed per bond. Each assumption is stated in a code comment where it applies, and all of them are listed in [README.md#assumptions](README.md#assumptions). Main limitations:

- fixed-rate, option-free bullet bonds only;
- the XIRR year is always 365 days;
- one curve per run;
- the sample holiday calendar is illustrative.
