# Submission Header: Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Achintya Mendiratta 

**Institution & Roll Identifier:** VIT Vellore - 23BCE2054

**GitHub Repository Link:** https://github.com/ACHINTYA0410/yubi

**Target Commit Hash:** 933a42dbc987e03f8822ddc20ad5dd19916c0cb2

## 1. Problem Definition

Price fixed-rate bonds to 1e-10 under Indian conventions (G-sec street yield, SEBI XIRR, RBI T-bill simple yield): yield, prices, accrued interest, duration, convexity, DV01, curve price and Z-spread. Output must be bit-identical and fast at 10,000+ bonds.

## 2. Solution Approach with Use Case

1. The user supplies CSVs of term sheets (with optional quotes), the curve and holidays.
2. `price` validates every row and reports all errors together. Percent typos (`7.18`) are rejected.
3. Each bond gets a schedule, T+1 settlement, accrued interest and remaining flows, then its yield (Newton, Brent fallback) or price.
4. It writes `results.csv`. A failing bond records its own error and never stops the run.

Trade-offs: strict parsing (a silent unit error is worse than a rejection); one formula for all conventions; correctness before speed.

## 3. User Interface Design

- **CLI:** `price` (`--engine batch|scalar`, `--strict`), `generate`, `bench`, `serve`.
- **Web UI** (`serve`): upload CSVs, price, sort, filter, download results.
- **Exit codes:** 0 OK, 1 failed bonds, 2 bad input.

`results.csv` has one row per bond, in input order: ytm, prices, accrued interest, durations, convexity, analytic and finite-difference DV01, curve price, Z-spread, error. Floats round-trip exactly (`repr`).

## 4. System Architecture & Technical Approach

All conventions use P(y) = Σ a_j (1+y/m)^(−t_j):
- **STREET:** m = frequency, t in coupon periods.
- **XIRR:** m = 1, t in ACT/365 years.
- **SIMPLE:** m = 365/d, t = 1.

Duration and convexity come from the moments Σ a t v^t and Σ a t(t+1) v^t. The curve uses exactly bootstrapped log-linear discount factors. Profiles are frozen, validated dataclasses, packed into padded structure-of-arrays blocks bucketed by flow count.

The scalar engine (Python, `math.fsum`) is auditable and defines correctness. The numpy engine is 14× faster and must match it within 1e-10 (measured: 3e-12). Failing rows are redone by the scalar engine.

## 5. Invariants, Concurrency & Edge Conditions

Invariants checked over 5,000 seeded bonds:
- yield↔price round trip;
- price decreasing and convex in yield;
- `dirty − accrued == clean` bit-exactly, and clean + accrued within 1 ulp of dirty;
- analytic DV01 equals the finite difference plus the predicted h³ term;
- discounted flows sum to dirty;
- batch equals scalar;
- reruns are bit-identical.

Concurrency: single-threaded with BLAS pinned, so summation order is fixed. Rows are independent, so sharding stays deterministic.

Edge cases: settlement on a coupon date or leap day, ex-coupon, stubs, month-end rolls, zero coupons, final period, unsolvable prices, ytm near −m or 1e300 (row error, never NaN), malformed CSV.

## 6. Empirical Benchmarks & Performance Metrics

**Local** (`make bench`, `out/benchmarks.json`): AMD Ryzen 5 7530U, one thread, Windows 11, Python 3.11.4, numpy 2.4.4.
- **Throughput:** scalar 2,327–2,506 bonds/s. Batch: 23,849 (1k), 34,755 (10k), 34,650 (1M).
- **Latency:** scalar p50 247 µs and p99 2.7 ms per bond; batch p50 284 ms per 10k-bond call.
- **End to end:** `price` on 10,050 bonds takes 8.0 s, including 0.65 s of maths.

**CI** (GitHub Actions, python:3.12.8 image): cold docker build 31 s + run 12 s = 43 s (budget 180 s). The full suite passes there.

## 7. Trade-Off Analysis & Scalability Limits

At 10× (100k bonds) the maths takes about 7 s. The bottleneck is schedule building: pure-Python date work at ~0.7 ms per bond, ~70 s (90% of the run). Memory is bounded by 10k-bond chunks; the CSV is loaded whole.

Remedies:
1. Cache schedules and packed arrays by term sheet. Only quotes change daily; the pre-packed path reaches 40–59k bonds/s.
2. Shard bonds across processes and reassemble them in input order.
3. Columnar input, so schedule generation can be vectorised.

## 8. AI Assistance Audit Log

**Tools:** Claude Code (Anthropic, Claude Opus 5.5): code, tests, documentation.

**a) Exact float equality.** The AI-written spec required `dirty == clean + accrued` exactly, which IEEE-754 cannot guarantee (dirty 102.125198, accrued 1.047936: the sum is 1 ulp low). Fix: a bit-exact `dirty − accrued == clean` invariant plus a 1-ulp bound.

**b) DV01 tolerance.** The spec's 1e-6 tolerance was below the 1bp finite-difference truncation error. Measuring the gap showed it equals h³P‴/6 (≈1.4e-6). Fix: assert that predicted term.

**c) Underscores in numbers.** The CSV parser accepted `0.0_7` as 0.07 because Python's `float()` allows underscores. Fix: a strict decimal parser.

**d) Missing Python build.** CI assumed setup-python had 3.12.8 for `ubuntu-latest`; that runner is now Ubuntu 26.04 and has none. Fix: tests run inside the digest-pinned image.

**e) Extreme yields.** A ytm near −m raised `OverflowError`, and ytm=1e300 gave NaN durations in batch. Fix: a shared representability check that fails only that row.
