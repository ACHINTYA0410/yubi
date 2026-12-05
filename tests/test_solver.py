"""Tests for the yield solver: round trips, Brent fallback, closed forms, no-solution cases."""

from datetime import date

import pytest

from bondpricer.bond import FixedRateBond
from bondpricer.enums import DayCount, Frequency, YieldMethod
from bondpricer.errors import ConvergenceError, ValidationError
from bondpricer.pricing import build_profile, clean_price_from_yield, dirty_price
from bondpricer.solver import find_bracket, solve_yield, yield_from_price
from factories import random_cases

GSEC = FixedRateBond("G", date(2023, 8, 14), date(2033, 8, 14), 0.0718, Frequency.SEMI_ANNUAL,
                     DayCount.THIRTY_360)
SETTLE = date(2024, 5, 3)


def test_round_trip_simple() -> None:
    clean = clean_price_from_yield(GSEC, SETTLE, 0.0731)
    assert yield_from_price(GSEC, SETTLE, clean) == pytest.approx(0.0731, abs=1e-14)


def test_par_on_coupon_date_yields_coupon() -> None:
    assert yield_from_price(GSEC, date(2024, 2, 14), 100.0) == pytest.approx(0.0718, abs=1e-13)


@pytest.mark.parametrize("y", [0.0, -0.005, -0.5, 0.45])
def test_zero_and_negative_yields_round_trip(y: float) -> None:
    clean = clean_price_from_yield(GSEC, SETTLE, y)
    assert yield_from_price(GSEC, SETTLE, clean) == pytest.approx(y, abs=1e-12)


def test_zero_coupon_inverse_closed_form() -> None:
    z = FixedRateBond("Z", date(2024, 2, 14), date(2034, 2, 14), 0.0, Frequency.SEMI_ANNUAL,
                      DayCount.THIRTY_360)
    price = 50.0
    n = 101 / 180 + 19
    expected = 2 * ((100 / price) ** (1 / n) - 1)
    assert yield_from_price(z, SETTLE, price) == pytest.approx(expected, rel=1e-13)
    zx = FixedRateBond("ZX", date(2024, 2, 14), date(2034, 2, 14), 0.0, Frequency.ANNUAL,
                       DayCount.ACT_365F, yield_method=YieldMethod.XIRR)
    t = (date(2034, 2, 14) - SETTLE).days / 365
    assert yield_from_price(zx, SETTLE, price) == pytest.approx((100 / price) ** (1 / t) - 1, rel=1e-13)


def test_newton_is_fast_and_brent_fallback_agrees() -> None:
    p = build_profile(GSEC, SETTLE)
    target = dirty_price(p, 0.0731)
    newton = solve_yield(p, target)
    brent = solve_yield(p, target, max_newton_iter=0)
    assert newton.method == "newton" and newton.iterations <= 8
    assert brent.method == "brent"
    assert brent.ytm == pytest.approx(newton.ytm, abs=1e-14)
    assert abs(newton.residual) <= 1e-12 and abs(brent.residual) <= 1e-12


def test_bracket_brackets() -> None:
    p = build_profile(GSEC, SETTLE)
    for target in (1.0, 50.0, 100.0, 250.0):
        lo, hi = find_bracket(p, target)
        assert dirty_price(p, lo) >= target >= dirty_price(p, hi)


# --- no-solution and bad-input cases ---------------------------------------------------------

def test_non_positive_dirty_price_has_no_yield() -> None:
    p = build_profile(GSEC, SETTLE)
    for bad in (0.0, -1.0):
        with pytest.raises(ValidationError, match="dirty price must be > 0"):
            solve_yield(p, bad)
    # Ex-coupon with tiny clean price: clean + (negative) accrued <= 0.
    ex = FixedRateBond("E", date(2024, 3, 15), date(2029, 3, 15), 0.0885, Frequency.ANNUAL,
                       DayCount.ACT_365F, ex_coupon_days=15)
    with pytest.raises(ValidationError, match="dirty price must be > 0"):
        yield_from_price(ex, date(2025, 3, 3), 0.1)


def test_price_too_low_for_any_yield() -> None:
    p = build_profile(GSEC, date(2024, 8, 13))   # first flow one day away
    with pytest.raises(ConvergenceError, match="no yield solution"):
        solve_yield(p, 1e-6)


def test_price_too_high_for_any_representable_yield() -> None:
    p = build_profile(GSEC, SETTLE)
    with pytest.raises(ConvergenceError):
        solve_yield(p, 1e300)


@pytest.mark.parametrize("kwargs", [{"tol": 0.0}, {"tol": float("nan")}, {"max_newton_iter": -1},
                                    {"max_newton_iter": 1.5}])
def test_bad_solver_settings(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        solve_yield(build_profile(GSEC, SETTLE), 99.0, **kwargs)


def test_bad_clean_price() -> None:
    for bad in (float("nan"), "99", None):
        with pytest.raises(ValidationError):
            yield_from_price(GSEC, SETTLE, bad)  # type: ignore[arg-type]


# --- invariants on seeded random bonds -------------------------------------------------------

CASES = random_cases(1500, seed=4242)


def test_round_trip_invariant_random_bonds() -> None:
    """price(y) -> solve -> y' must give |y' - y| tiny and |P(y') - P(y)| <= 1e-12."""
    methods = set()
    for b, s, y in CASES:
        p = build_profile(b, s)
        target = dirty_price(p, y)
        res = solve_yield(p, target)
        methods.add(b.yield_method)
        assert abs(res.residual) <= max(1e-12, 16 * 2.220446049250313e-16 * target)
        assert res.ytm == pytest.approx(y, abs=1e-9)
    assert methods == {YieldMethod.STREET, YieldMethod.XIRR}   # SIMPLE (single flow): test_invariants, test_pricing


def test_solver_is_deterministic() -> None:
    a = [solve_yield(build_profile(b, s), dirty_price(build_profile(b, s), y)).ytm.hex() for b, s, y in CASES[:200]]
    b_ = [solve_yield(build_profile(b, s), dirty_price(build_profile(b, s), y)).ytm.hex() for b, s, y in CASES[:200]]
    assert a == b_
