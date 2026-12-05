"""Tests for the zero curve: interpolation, extrapolation, conversions, bootstrap."""

import math
from datetime import date

import numpy as np
import pytest

from bondpricer.curve import (
    ZeroCurve,
    bootstrap_par,
    build_curve,
    from_continuous,
    par_bond,
    to_continuous,
)
from bondpricer.curve_pricing import price_from_curve
from bondpricer.enums import DayCount, Frequency, RateType
from bondpricer.errors import DataError, ValidationError
from bondpricer.marketdata import CurveQuote, MarketSnapshot, Tenor, parse_snapshot

VAL = date(2024, 5, 3)
TENORS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"]
# Indicative INR G-Sec par curve shape (hump around 5Y, slightly inverted 7-10Y, up at long end).
PAR_RATES = [0.0685, 0.0698, 0.0705, 0.0712, 0.0716, 0.0718, 0.0716, 0.0712, 0.0722, 0.0728, 0.0735]


def _snapshot(rate_type: RateType, tenors: list[str], rates: list[float]) -> MarketSnapshot:
    rows = [f"{VAL.isoformat()},{t},{rate_type.value},{r!r}" for t, r in zip(tenors, rates)]
    return parse_snapshot(["valuation_date,tenor,rate_type,rate", *rows])


# --- conversions -----------------------------------------------------------------------------

@pytest.mark.parametrize("comp", [None, *Frequency])
@pytest.mark.parametrize("r", [-0.01, 0.0, 0.0718, 0.25])
def test_rate_conversion_round_trip(comp: Frequency | None, r: float) -> None:
    assert from_continuous(to_continuous(r, comp), comp) == pytest.approx(r, rel=1e-14, abs=1e-17)


def test_annual_to_continuous() -> None:
    assert to_continuous(0.07, Frequency.ANNUAL) == pytest.approx(math.log(1.07), rel=1e-15)
    with pytest.raises(ValidationError):
        to_continuous(-1.0, Frequency.ANNUAL)


# --- interpolation & extrapolation ------------------------------------------------------------

def test_nodes_are_exact_and_df0_is_one() -> None:
    c = ZeroCurve(VAL, (0.5, 1.0, 5.0), (-0.03, -0.065, -0.36))
    assert c.df(0.0) == 1.0
    for t, ldf in zip(c.times, c.log_dfs):
        assert c.log_df(t) == ldf


def test_linear_in_log_df_between_nodes() -> None:
    c = ZeroCurve(VAL, (1.0, 3.0), (-0.07, -0.24))
    assert c.log_df(2.0) == pytest.approx(-0.155, rel=1e-15)
    assert c.log_df(1.5) == pytest.approx(-0.07 + 0.25 * (-0.17), rel=1e-15)
    # Piecewise-constant forwards: forward on (1, 3] is (0.24 - 0.07) / 2.
    assert c.forward_rates() == pytest.approx((0.07, 0.085), rel=1e-15)


def test_flat_zero_extrapolation_both_ends() -> None:
    c = ZeroCurve(VAL, (1.0, 3.0), (-0.07, -0.24))
    for t in (1e-6, 0.25, 0.999):
        assert c.zero_rate(t) == pytest.approx(0.07, rel=1e-12)
    for t in (3.0, 10.0, 100.0):
        assert c.zero_rate(t) == pytest.approx(0.08, rel=1e-12)
    assert c.zero_rate(0.0) == pytest.approx(0.07, rel=1e-15)


def test_flat_curve_is_flat_everywhere() -> None:
    c = ZeroCurve.flat(VAL, 0.0718, Frequency.ANNUAL)
    for t in (0.01, 0.5, 1.0, 7.3, 40.0):
        assert c.zero_rate(t, Frequency.ANNUAL) == pytest.approx(0.0718, rel=1e-13)
        assert c.df(t) == pytest.approx(1.0718 ** -t, rel=1e-13)


def test_df_at_dates() -> None:
    c = ZeroCurve.flat(VAL, 0.07)
    assert c.df_at(VAL) == 1.0
    assert c.df_at(date(2025, 5, 3)) == pytest.approx(1.07 ** -1, rel=1e-14)
    with pytest.raises(ValidationError, match="before the curve valuation date"):
        c.df_at(date(2024, 5, 2))


@pytest.mark.parametrize(
    "times, ldfs",
    [((), ()), ((1.0,), ()), ((0.0,), (-0.01,)), ((2.0, 1.0), (-0.1, -0.05)),
     ((1.0, 1.0), (-0.05, -0.1)), ((1.0,), (float("nan"),)), ((float("inf"),), (-0.1,))],
)
def test_curve_validation(times: tuple, ldfs: tuple) -> None:
    with pytest.raises(ValidationError):
        ZeroCurve(VAL, times, ldfs)


def test_negative_time_rejected() -> None:
    c = ZeroCurve.flat(VAL, 0.07)
    with pytest.raises(ValidationError, match=">= 0"):
        c.df(-0.1)


# --- monotonicity ------------------------------------------------------------------------------

def test_discount_factors_strictly_decrease_for_positive_rates() -> None:
    """Positive zero rates with positive forwards (r_i t_i increasing) -> DF strictly decreasing
    everywhere, including both extrapolated regions."""
    rng = np.random.default_rng(31)
    grid = np.linspace(0.0, 60.0, 3001)
    for _ in range(200):
        times = np.sort(rng.choice(np.arange(1, 400), size=8, replace=False)) / 12.0
        rates = rng.uniform(0.005, 0.15, size=8)
        if not np.all(np.diff(rates * times) > 0):    # skip curves with a negative forward
            continue
        c = ZeroCurve.from_zero_rates(VAL, tuple(times), tuple(rates), None)
        dfs = [c.df(float(t)) for t in grid]
        assert all(b < a for a, b in zip(dfs, dfs[1:]))
        assert all(0.0 < d <= 1.0 for d in dfs)


def test_positive_zero_rates_alone_do_not_guarantee_monotone_dfs() -> None:
    """Documented limitation: a steep inversion implies a negative forward, so DF rises.
    Linear-log-DF reproduces that faithfully instead of hiding it."""
    c = ZeroCurve.from_zero_rates(VAL, (1.0, 2.0), (0.10, 0.01), None)
    assert c.forward_rates()[1] < 0.0
    assert c.df(2.0) > c.df(1.0)


# --- curve construction from snapshots -------------------------------------------------------

def test_zero_snapshot_builds_nodes_at_tenor_dates() -> None:
    snap = _snapshot(RateType.ZERO, ["6M", "1Y", "5Y"], [0.068, 0.07, 0.072])
    c = build_curve(snap, zero_compounding=Frequency.ANNUAL)
    for q in snap.quotes:
        t = (q.maturity - VAL).days / 365
        assert c.df_at(q.maturity) == pytest.approx((1 + q.rate) ** -t, rel=1e-14)


@pytest.mark.parametrize("freq, dc", [(Frequency.SEMI_ANNUAL, DayCount.THIRTY_360),
                                      (Frequency.ANNUAL, DayCount.ACT_365F),
                                      (Frequency.QUARTERLY, DayCount.ACT_ACT_ICMA)])
def test_bootstrap_reprices_par_bonds_to_100(freq: Frequency, dc: DayCount) -> None:
    snap = _snapshot(RateType.PAR, TENORS, PAR_RATES)
    curve = bootstrap_par(snap, frequency=freq, day_count=dc)
    assert len(curve.times) == len(TENORS)
    for q in snap.quotes:
        bond = par_bond(VAL, q, freq, dc)
        p = price_from_curve(bond, curve, settlement=VAL)
        assert p.accrued == 0.0
        assert p.dirty_price == pytest.approx(100.0, abs=1e-9)


def test_bootstrap_reprices_random_par_curves() -> None:
    """Random-walk par curves (start 1-12%, steps of up to +/-50bp per tenor)."""
    rng = np.random.default_rng(8)
    for _ in range(40):
        walk = rng.uniform(0.01, 0.12) + np.cumsum(rng.uniform(-0.005, 0.005, size=len(TENORS)))
        rates = [float(r) for r in np.round(np.clip(walk, 0.0, 0.2), 6)]
        snap = _snapshot(RateType.PAR, TENORS, rates)
        curve = build_curve(snap)
        for q in snap.quotes:
            p = price_from_curve(par_bond(VAL, q), curve, settlement=VAL).dirty_price
            assert abs(p - 100.0) <= 1e-9


def test_flat_par_curve_bootstraps_to_flat_zero_curve() -> None:
    # Annual-pay ACT/365F par bonds at 7% on exact year tenors with no stubs: zero = 7% annual
    # only if every coupon period is 1.0 years, so use tenors where ACT/365 periods are 365 days.
    snap = _snapshot(RateType.PAR, ["1Y", "2Y"], [0.07, 0.07])
    curve = bootstrap_par(snap, frequency=Frequency.ANNUAL, day_count=DayCount.ACT_365F)
    # 3-May-2024 .. 3-May-2025 .. 3-May-2026 are both 365-day years.
    assert curve.zero_rate(1.0, Frequency.ANNUAL) == pytest.approx(0.07, rel=1e-12)
    assert curve.zero_rate(2.0, Frequency.ANNUAL) == pytest.approx(0.07, rel=1e-12)


def test_bootstrap_rejects_arbitrage_inconsistent_par_curve() -> None:
    # 0% for 15y then 14% at 20y: the 20y bond's coupons up to 15y are already worth > 100 on
    # the ~0% curve, so no positive discount factor at 20y can reprice it to par.
    snap = _snapshot(RateType.PAR, ["1Y", "15Y", "20Y"], [0.001, 0.001, 0.14])
    with pytest.raises(DataError, match=r"no discount factor at t=20\.0"):
        build_curve(snap)


def test_bootstrap_rejects_zero_snapshot_and_negative_par() -> None:
    zero_snap = _snapshot(RateType.ZERO, ["1Y"], [0.07])
    with pytest.raises(DataError, match="PAR snapshot"):
        bootstrap_par(zero_snap)
    snap = MarketSnapshot(VAL, RateType.PAR, (CurveQuote(Tenor(1, "Y"), date(2025, 5, 3), -0.001),))
    with pytest.raises(DataError, match="negative"):
        build_curve(snap)


def test_bootstrap_is_deterministic() -> None:
    snap = _snapshot(RateType.PAR, TENORS, PAR_RATES)
    a, b = build_curve(snap), build_curve(snap)
    assert [x.hex() for x in a.log_dfs] == [x.hex() for x in b.log_dfs]
