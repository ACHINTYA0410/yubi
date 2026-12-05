"""Property-style invariants over 5,000 seeded random bonds (numpy default_rng, no hypothesis).

Every frequency, day count, business-day rule, roll rule, stub type, yield method, explicit
first-coupon dates, ex-coupon windows, maturities up to 50 years and yields in [-1%, 25%].
Nothing here compares against stored answers: each test checks a relationship that must hold
for ANY valid bond.
"""

import math
from dataclasses import dataclass, fields, replace
from datetime import date, timedelta

import numpy as np
import pytest

from bondpricer.batch import risk_batch, solve_yields
from bondpricer.batch_pack import BatchBook
from bondpricer.bond import FixedRateBond
from bondpricer.calendar import WEEKENDS_ONLY
from bondpricer.dates import is_end_of_month
from bondpricer.daycount import year_fraction
from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, StubType, YieldMethod
from bondpricer.pricing import CashFlowProfile, build_profile, clean_price_from_yield, dirty_price
from bondpricer.risk import ONE_BP, RiskMetrics, risk_from_profile
from bondpricer.schedule import grid_date
from bondpricer.solver import solve_yield

N_BONDS = 5_000
SEED = 20261206
YIELD_LO, YIELD_HI = -0.01, 0.25


# --- generator --------------------------------------------------------------------------------

def _pick(rng: np.random.Generator, options: list) -> object:
    return options[int(rng.integers(0, len(options)))]


def _first_coupon(rng: np.random.Generator, issue: date, mat: date, freq: Frequency, eom: bool) -> date | None:
    """Sometimes an explicit first coupon on the maturity grid: the first grid date after
    issue (short front stub) or the one after that (long front stub)."""
    if rng.random() < 0.7:
        return None
    eom_eff = eom and is_end_of_month(mat)
    if grid_date(mat, freq, 1, eom_eff) <= issue:
        return None
    k = 1                                   # k = earliest grid date strictly after issue
    while grid_date(mat, freq, k + 1, eom_eff) > issue:
        k += 1
    if k > 1:
        k -= int(rng.integers(0, 2))        # sometimes skip it: long first period
    return grid_date(mat, freq, k, eom_eff)


def random_bond(rng: np.random.Generator, i: int) -> FixedRateBond:
    issue = date(1995, 1, 1) + timedelta(days=int(rng.integers(0, 365 * 30)))
    mat = issue + timedelta(days=int(rng.integers(30, 365 * 50 + 13)))
    freq = _pick(rng, list(Frequency))
    eom = bool(rng.integers(0, 2))
    return FixedRateBond(
        bond_id=f"INV-{i}",
        issue_date=issue,
        maturity_date=mat,
        coupon_rate=0.0 if rng.random() < 0.1 else float(rng.uniform(0.0, 0.20)),
        frequency=freq,
        day_count=_pick(rng, list(DayCount)),
        business_day=_pick(rng, list(BusinessDayConvention)),
        end_of_month=eom,
        stub=_pick(rng, list(StubType)),
        yield_method=_pick(rng, [YieldMethod.STREET, YieldMethod.XIRR]),   # SIMPLE: see money_market
        settlement_days=int(rng.integers(0, 4)),
        ex_coupon_days=int(_pick(rng, [0, int(rng.integers(1, 16))])),
        redemption_pct=float(_pick(rng, [100.0, 100.0, 100.0, 102.0])),
        first_coupon_date=_first_coupon(rng, issue, mat, freq, eom),
    )


def money_market(rng: np.random.Generator, i: int) -> FixedRateBond:
    """A single-cash-flow instrument on the SIMPLE (RBI T-bill) yield: 7-364 days, usually
    zero coupon (T-bill / CP), sometimes coupon-bearing (a bond in its final period)."""
    issue = date(1995, 1, 1) + timedelta(days=int(rng.integers(0, 365 * 30)))
    return FixedRateBond(
        bond_id=f"INV-MM-{i}",
        issue_date=issue,
        maturity_date=issue + timedelta(days=int(rng.integers(7, 365))),
        coupon_rate=0.0 if rng.random() < 0.7 else float(rng.uniform(0.0, 0.20)),
        frequency=Frequency.ANNUAL,
        day_count=DayCount.ACT_365F,
        business_day=_pick(rng, list(BusinessDayConvention)),
        yield_method=YieldMethod.SIMPLE,
        settlement_days=int(rng.integers(0, 4)),
        redemption_pct=float(_pick(rng, [100.0, 100.0, 100.0, 102.0])),
    )


def random_settlement(rng: np.random.Generator, bond: FixedRateBond) -> date | None:
    """A business day in [issue, maturity - 5d], or None for very short bonds."""
    span = (bond.maturity_date - bond.issue_date).days - 5
    if span <= 0:
        return None
    s = WEEKENDS_ONLY.adjust(bond.issue_date + timedelta(days=int(rng.integers(0, span))),
                             BusinessDayConvention.FOLLOWING)
    return s if s <= bond.maturity_date - timedelta(days=5) else None


@dataclass(frozen=True)
class Case:
    bond: FixedRateBond
    settlement: date
    ytm: float
    profile: CashFlowProfile


def generate(n: int, seed: int) -> list[tuple[FixedRateBond, date, float]]:
    """``n`` deterministic (bond, settlement, ytm) triples."""
    rng = np.random.default_rng(seed)
    out: list[tuple[FixedRateBond, date, float]] = []
    i = 0
    while len(out) < n:
        bond = money_market(rng, i) if i % 10 == 9 else random_bond(rng, i)
        s = random_settlement(rng, bond)
        y = float(rng.uniform(YIELD_LO, YIELD_HI))
        i += 1
        if s is not None:
            out.append((bond, s, y))
    return out


@pytest.fixture(scope="module")
def cases() -> list[Case]:
    return [Case(b, s, y, build_profile(b, s)) for b, s, y in generate(N_BONDS, SEED)]


@pytest.fixture(scope="module")
def risks(cases: list[Case]) -> list[RiskMetrics]:
    return [risk_from_profile(c.profile, c.ytm) for c in cases]


def test_generator_covers_every_convention(cases: list[Case]) -> None:
    bonds = [c.bond for c in cases]
    for attr, enum_cls in (("frequency", Frequency), ("day_count", DayCount), ("stub", StubType),
                           ("business_day", BusinessDayConvention), ("yield_method", YieldMethod)):
        assert {getattr(b, attr) for b in bonds} == set(enum_cls), attr
    assert sum(b.first_coupon_date is not None for b in bonds) > 500
    assert sum(c.profile.ex_coupon for c in cases) > 50
    assert sum(b.coupon_rate == 0.0 for b in bonds) > 50
    assert max((b.maturity_date - b.issue_date).days for b in bonds) > 365 * 49
    ys = [c.ytm for c in cases]
    assert min(ys) < -0.009
    assert max(ys) > 0.249


# --- 1. price -> yield -> price round trip ------------------------------------------------------

def test_price_yield_price_round_trip(cases: list[Case], risks: list[RiskMetrics]) -> None:
    worst = 0.0
    for c, r in zip(cases, risks):
        y = solve_yield(c.profile, r.clean_price + r.accrued).ytm
        err = abs(dirty_price(c.profile, y) - r.dirty_price)
        assert err < 1e-9, f"{c.bond.bond_id}: round-trip error {err:.3e}"
        assert abs(y - c.ytm) < 1e-9, f"{c.bond.bond_id}: yield {y!r} vs {c.ytm!r}"
        worst = max(worst, err)
    assert worst < 1e-11                    # in practice the solver is far tighter than 1e-9


# --- 2. price strictly decreasing in yield ------------------------------------------------------

def test_price_strictly_decreasing_in_yield(cases: list[Case]) -> None:
    grid = np.linspace(YIELD_LO, YIELD_HI, 11)
    for c in cases:
        ys = sorted({*grid.tolist(), c.ytm - ONE_BP, c.ytm, c.ytm + ONE_BP})
        ps = [dirty_price(c.profile, y) for y in ys]
        assert all(b < a for a, b in zip(ps, ps[1:])), c.bond.bond_id


# --- 3. convexity > 0 ---------------------------------------------------------------------------

def test_convexity_positive_for_option_free_bonds(risks: list[RiskMetrics]) -> None:
    assert all(r.convexity > 0.0 for r in risks)
    assert all(r.modified_duration > 0.0 for r in risks)
    assert all(r.dv01 > 0.0 for r in risks)


# --- 4. dirty == clean + accrued ----------------------------------------------------------------

def test_dirty_equals_clean_plus_accrued(cases: list[Case], risks: list[RiskMetrics]) -> None:
    """Why two assertions instead of a literal `dirty == clean + accrued`:

    The engine computes dirty from the cash flows and DEFINES clean = fl(dirty - accrued),
    so `dirty - accrued == clean` reproduces the engine's own operation and holds bit-exactly.

    `clean + accrued` is a *second*, independently rounded IEEE-754 operation, and floating-point
    subtraction followed by addition is not an exact inverse. Example with ordinary-looking
    prices:   dirty = 102.125198, accrued = 1.047936
              clean = dirty - accrued      = 101.07726199999999
              clean + accrued              = 102.12519799999998   (1 ulp below dirty)
    No choice of formula can make both directions exact for every input, so the strongest
    true statement is: subtraction exact, addition within 1 ulp of dirty (|err| <= ~1.4e-14
    at a price of 100). On this 5,000-bond set the addition is bit-exact for ~99% of bonds.
    Making it exact everywhere would need decimal arithmetic or storing a rounded clean that
    no longer equals dirty - accrued, both worse trade-offs for a pricing engine."""
    for c, r in zip(cases, risks):
        assert r.dirty_price - r.accrued == r.clean_price
        assert abs((r.clean_price + r.accrued) - r.dirty_price) <= math.ulp(r.dirty_price)
        assert r.accrued == c.profile.accrued
    for c, r in zip(cases[:300], risks[:300]):          # public API agrees bit-for-bit
        assert clean_price_from_yield(c.bond, c.settlement, c.ytm) == r.clean_price


# --- 5. analytic vs finite-difference DV01 ------------------------------------------------------

def _third_moment(profile: CashFlowProfile, y: float) -> float:
    """S3 = sum a t (t+1) (t+2) v^t, so that d3P/dy3 = -S3 / (m (1 + y/m))^3."""
    lg = math.log1p(y / profile.periods_per_year)
    return math.fsum(a * t * (t + 1) * (t + 2) * math.exp(-t * lg) for a, t in zip(profile.amounts, profile.times))


def test_dv01_analytic_matches_finite_difference(cases: list[Case], risks: list[RiskMetrics]) -> None:
    """A central difference with step h has error -h^3 P'''/6. With a 0.1bp step that is
    < 1e-6 relative for every bond. The engine's own ``dv01_fd`` uses the market-standard 1bp
    bump, whose truncation reaches ~1.4e-6 on long, low-yield bonds: there we check that the
    gap is exactly the predicted h^3 term, which proves the analytic DV01 right."""
    h = ONE_BP / 10
    for c, r in zip(cases, risks):
        fd = (dirty_price(c.profile, c.ytm - h) - dirty_price(c.profile, c.ytm + h)) / (2 * h) * ONE_BP
        assert abs(fd - r.dv01) / r.dv01 < 1e-6, c.bond.bond_id
        mg = c.profile.periods_per_year + c.ytm
        predicted = ONE_BP ** 3 * _third_moment(c.profile, c.ytm) / (6 * mg ** 3)
        gap = (r.dv01_fd - r.dv01) - predicted
        assert abs(gap) <= 1e-12 + 1e-8 * r.dv01, f"{c.bond.bond_id}: unexplained gap {gap:.3e}"


# --- 6. batch == scalar -------------------------------------------------------------------------

def test_batch_engine_matches_scalar(cases: list[Case], risks: list[RiskMetrics]) -> None:
    book = BatchBook.from_profiles([c.profile for c in cases], [c.bond.bond_id for c in cases])
    batch = risk_batch(book, [c.ytm for c in cases])
    for f in fields(RiskMetrics):
        scalar = np.array([getattr(r, f.name) for r in risks])
        assert np.max(np.abs(getattr(batch, f.name) - scalar)) <= 1e-10, f.name
    solved = solve_yields(book, batch.dirty_price)
    assert np.max(np.abs(solved.ytm - np.array([c.ytm for c in cases]))) <= 1e-10


# --- 7. determinism -----------------------------------------------------------------------------

def _hex(r: RiskMetrics) -> tuple[str, ...]:
    return tuple(float(getattr(r, f.name)).hex() for f in fields(r))


def test_bit_identical_reruns(cases: list[Case], risks: list[RiskMetrics]) -> None:
    again = generate(N_BONDS, SEED)
    assert [(c.bond, c.settlement, c.ytm) for c in cases] == again
    for (b, s, y), r in zip(again[:1000], risks[:1000]):         # fresh schedules + profiles
        assert _hex(risk_from_profile(build_profile(b, s), y)) == _hex(r)
    book = BatchBook.from_profiles([c.profile for c in cases])
    ys = [c.ytm for c in cases]
    first, second = risk_batch(book, ys), risk_batch(book, ys)
    for f in fields(first):
        assert getattr(first, f.name).tobytes() == getattr(second, f.name).tobytes()


# --- 8. sum of discounted cash flows == dirty price ---------------------------------------------

def _independent_flows(bond: FixedRateBond, s: date) -> tuple[list[float], list[float], float]:
    """Amounts, discount exponents and m rebuilt from ``bond.cashflows()`` and the conventions'
    definitions, without the pricing module (STREET exponents only for a regular current period)."""
    flows = bond.cashflows()
    i = next(k for k, cf in enumerate(flows) if cf.accrual_start <= s < cf.accrual_end)
    ex = bond.ex_coupon_days > 0 and s > flows[i].accrual_end - timedelta(days=bond.ex_coupon_days)
    owed = [(k, (0.0 if (k == i and ex) else cf.coupon) + cf.principal, cf) for k, cf in enumerate(flows[i:], i)]
    owed = [(k, a, cf) for k, a, cf in owed if a > 0.0]
    if bond.yield_method is YieldMethod.SIMPLE:                    # P = A / (1 + y d/365)
        [(_, a, cf)] = owed
        return [a], [1.0], 365 / (cf.pay_date - s).days
    if bond.yield_method is YieldMethod.XIRR:
        return [a for _, a, _ in owed], [(cf.pay_date - s).days / 365 for _, _, cf in owed], 1
    start, end = flows[i].accrual_start, flows[i].accrual_end
    dc = DayCount.ACT_365F if bond.day_count is DayCount.ACT_ACT_ICMA else bond.day_count
    w = year_fraction(dc, s, end) / year_fraction(dc, start, end)
    return [a for _, a, _ in owed], [w + (k - i) for k, _, _ in owed], int(bond.frequency)


def test_sum_of_discounted_cash_flows_equals_dirty(cases: list[Case], risks: list[RiskMetrics]) -> None:
    checked = 0
    for c, r in zip(cases, risks):
        sched = c.bond.schedule()
        i = next(k for k in range(sched.n_periods) if sched.period(k)[0] <= c.settlement < sched.period(k)[1])
        if c.bond.yield_method is YieldMethod.STREET and not sched.is_regular(i):
            continue          # odd stub: w needs the notional-period split (covered in test_pricing)
        amounts, times, m = _independent_flows(c.bond, c.settlement)
        assert amounts == pytest.approx(list(c.profile.amounts), rel=1e-15)
        pv = math.fsum(a * (1.0 + c.ytm / m) ** -t for a, t in zip(amounts, times))
        assert pv == pytest.approx(r.dirty_price, rel=1e-12), c.bond.bond_id
        checked += 1
    assert checked > 0.8 * len(cases)
