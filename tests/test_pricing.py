"""Tests for price-from-yield under STREET and XIRR conventions."""

import math
from datetime import date

import pytest

from bondpricer.bond import FixedRateBond
from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, StubType, YieldMethod
from bondpricer.errors import ValidationError
from bondpricer.pricing import (
    profile_from_flows,
    remaining_flows,
    CashFlowProfile,
    build_profile,
    clean_price_from_yield,
    dirty_price,
    dirty_price_from_yield,
)
from factories import random_cases

PAR_DAY_COUNTS = [DayCount.THIRTY_360, DayCount.THIRTY_360_US, DayCount.THIRTY_E_360,
                  DayCount.ACT_ACT_ICMA]
# Float note: "exactly 100" is asserted to 1e-12. The cash flows themselves are rounded
# (e.g. 100 * 0.0718 / 2 is not representable), so the sum lands within an ulp or two of 100.
PAR_TOL = 1e-12


def _bond(**kw: object) -> FixedRateBond:
    base: dict = dict(bond_id="B", issue_date=date(2023, 8, 14), maturity_date=date(2033, 8, 14),
                      coupon_rate=0.0718, frequency=Frequency.SEMI_ANNUAL, day_count=DayCount.THIRTY_360)
    base.update(kw)
    return FixedRateBond(**base)  # type: ignore[arg-type]


# --- par bond --------------------------------------------------------------------------

@pytest.mark.parametrize("dc", PAR_DAY_COUNTS)
@pytest.mark.parametrize("freq", list(Frequency))
@pytest.mark.parametrize("settle", [date(2023, 8, 14), date(2028, 8, 14)])   # issue / coupon date
def test_par_bond_on_coupon_date_prices_at_100(dc: DayCount, freq: Frequency, settle: date) -> None:
    b = _bond(day_count=dc, frequency=freq)
    dirty = dirty_price_from_yield(b, settle, b.coupon_rate)
    clean = clean_price_from_yield(b, settle, b.coupon_rate)
    assert dirty == pytest.approx(100.0, abs=PAR_TOL)
    assert clean == dirty      # accrued is exactly 0 on a coupon date


def test_act_365f_is_not_par_by_construction() -> None:
    # Documented consequence of ACT/365F coupons varying with actual days (cashflows.py).
    b = _bond(day_count=DayCount.ACT_365F)
    assert abs(dirty_price_from_yield(b, date(2024, 2, 14), 0.0718) - 100.0) > 1e-4


# --- zero-coupon closed forms -------------------------------------------------------------

@pytest.mark.parametrize("y", [0.0, 0.065, -0.004, 0.25])
def test_zero_coupon_street_closed_form(y: float) -> None:
    z = _bond(coupon_rate=0.0, issue_date=date(2024, 2, 14), maturity_date=date(2034, 2, 14))
    # On a coupon date (14-Aug-2024): 19 whole semi-annual periods remain.
    assert dirty_price_from_yield(z, date(2024, 8, 14), y) == pytest.approx(100 * (1 + y / 2) ** -19,
                                                                            rel=1e-14)
    # Off a coupon date: w = 30/360 days(3-May-2024, 14-Aug-2024) / 180 = 101/180, then 19 more.
    expected = 100 * (1 + y / 2) ** -(101 / 180 + 19)
    assert dirty_price_from_yield(z, date(2024, 5, 3), y) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("y", [0.0, 0.0885, -0.004])
def test_zero_coupon_xirr_closed_form(y: float) -> None:
    z = _bond(coupon_rate=0.0, issue_date=date(2024, 2, 14), maturity_date=date(2034, 2, 14),
              day_count=DayCount.ACT_365F, yield_method=YieldMethod.XIRR)   # 14-Feb-2034 is a Tuesday
    s = date(2024, 5, 3)
    days = (date(2034, 2, 14) - s).days
    assert dirty_price_from_yield(z, s, y) == pytest.approx(100 * (1 + y) ** -(days / 365), rel=1e-14)


# --- zero and negative yields --------------------------------------------------------------

def test_zero_yield_is_undiscounted_sum() -> None:
    p = build_profile(_bond(), date(2024, 5, 3))
    assert dirty_price(p, 0.0) == math.fsum(p.amounts)


def test_negative_yields_price_above_undiscounted_sum() -> None:
    p = build_profile(_bond(), date(2024, 5, 3))
    assert dirty_price(p, -0.005) > math.fsum(p.amounts) > dirty_price(p, 0.005)
    assert dirty_price(p, -1.5) > 0.0       # valid for semi-annual: 1 + y/2 = 0.25 > 0


@pytest.mark.parametrize("y", [-2.0, -2.5, float("nan"), float("inf"), True])
def test_street_yield_below_minus_frequency_rejected(y: object) -> None:
    b, s = _bond(), date(2024, 5, 3)
    with pytest.raises(ValidationError, match="ytm"):
        dirty_price_from_yield(b, s, y)  # type: ignore[arg-type]


def test_xirr_yield_at_or_below_minus_one_rejected() -> None:
    b = _bond(yield_method=YieldMethod.XIRR)
    dirty_price_from_yield(b, date(2024, 5, 3), -0.99)
    with pytest.raises(ValidationError, match="must be > -1"):
        dirty_price_from_yield(b, date(2024, 5, 3), -1.0)


# --- settlement edge cases -----------------------------------------------------------------

def test_settlement_after_or_on_maturity_raises() -> None:
    b = _bond()
    for s in (date(2033, 8, 14), date(2033, 8, 15), date(2040, 1, 1)):
        with pytest.raises(ValidationError, match="on or after maturity"):
            dirty_price_from_yield(b, s, 0.07)


def test_settlement_on_coupon_date_excludes_that_coupon() -> None:
    p = build_profile(_bond(), date(2024, 2, 14))
    assert len(p.amounts) == 19                       # Aug-2024 .. Aug-2033
    assert p.times[0] == 1.0 and p.times[-1] == 19.0  # whole periods, no fractional stub
    assert p.accrued == 0.0


def test_ex_coupon_dirty_equals_cum_dirty_minus_pv_of_next_coupon() -> None:
    cum = _bond(day_count=DayCount.ACT_365F, frequency=Frequency.ANNUAL, issue_date=date(2024, 3, 15),
                maturity_date=date(2029, 3, 15), coupon_rate=0.0885)
    ex = FixedRateBond(**{**{f: getattr(cum, f) for f in cum.__dataclass_fields__}, "ex_coupon_days": 15})
    s, y = date(2025, 3, 3), 0.09
    p_cum, p_ex = build_profile(cum, s), build_profile(ex, s)
    assert p_ex.ex_coupon and not p_cum.ex_coupon
    assert len(p_ex.amounts) == len(p_cum.amounts) - 1
    next_coupon_pv = p_cum.amounts[0] * (1 + y) ** -p_cum.times[0]
    assert dirty_price(p_ex, y) == pytest.approx(dirty_price(p_cum, y) - next_coupon_pv, rel=1e-14)
    # Clean prices are continuous across the record date up to the change in accrued convention.
    assert p_ex.accrued < 0.0 < p_cum.accrued


def test_ex_coupon_on_final_period_keeps_principal() -> None:
    b = _bond(ex_coupon_days=15)
    p = build_profile(b, date(2033, 8, 5))
    assert p.ex_coupon
    assert p.amounts == (100.0,)


def test_xirr_discounts_to_adjusted_payment_dates() -> None:
    # 15-Mar-2026 is a Sunday: XIRR uses Monday 16-Mar; STREET ignores the adjustment.
    b = _bond(day_count=DayCount.ACT_365F, frequency=Frequency.ANNUAL, issue_date=date(2024, 3, 15),
              maturity_date=date(2029, 3, 15), yield_method=YieldMethod.XIRR,
              business_day=BusinessDayConvention.FOLLOWING)
    p = build_profile(b, date(2025, 3, 17))
    assert p.periods_per_year == 1
    assert p.times[0] == (date(2026, 3, 16) - date(2025, 3, 17)).days / 365


def test_long_first_period_has_more_than_one_period_to_go() -> None:
    b = _bond(issue_date=date(2024, 1, 10), maturity_date=date(2026, 6, 15), stub=StubType.LONG_FRONT,
              day_count=DayCount.ACT_ACT_ICMA)
    p = build_profile(b, date(2024, 1, 10))
    # Notional periods 15-Dec-23..15-Jun-24 (183 days, 157 after issue) and 15-Jun..15-Dec-24 (183).
    assert p.times[0] == pytest.approx(157 / 183 + 1.0, rel=1e-15)
    assert p.times[1] == pytest.approx(p.times[0] + 1.0, rel=1e-15)


def test_profile_validation() -> None:
    with pytest.raises(ValidationError):
        CashFlowProfile((), (), 2, 0.0, date(2024, 1, 1), False)
    with pytest.raises(ValidationError):
        CashFlowProfile((1.0,), (-0.5,), 2, 0.0, date(2024, 1, 1), False)
    with pytest.raises(ValidationError):
        CashFlowProfile((0.0,), (0.5,), 2, 0.0, date(2024, 1, 1), False)


# --- invariants -----------------------------------------------------------------------------

CASES = random_cases(1500, seed=777)


def test_price_strictly_decreasing_in_yield() -> None:
    for b, s, y in CASES:
        p = build_profile(b, s)
        assert dirty_price(p, y - 0.001) > dirty_price(p, y) > dirty_price(p, y + 0.001)


def test_clean_plus_accrued_equals_dirty() -> None:
    for b, s, y in CASES[:300]:
        p = build_profile(b, s)
        assert clean_price_from_yield(b, s, y) + p.accrued == pytest.approx(dirty_price(p, y), rel=1e-15,
                                                                            abs=1e-13)


def test_pricing_is_bit_identical_on_repeat() -> None:
    first = [dirty_price_from_yield(b, s, y).hex() for b, s, y in CASES[:300]]
    second = [dirty_price_from_yield(b, s, y).hex() for b, s, y in CASES[:300]]
    assert first == second


def test_profile_from_flows_equals_build_profile() -> None:
    for bond, s, _ in random_cases(300, seed=12):
        sched = bond.schedule()
        state, flows = remaining_flows(bond, sched, s)
        assert profile_from_flows(bond, sched, state, flows) == build_profile(bond, s)


# --- SIMPLE (RBI T-bill / money-market) yield ---------------------------------------------------

def _tbill(days: int, issue: date = date(2026, 9, 10), **kw: object) -> FixedRateBond:
    from datetime import timedelta
    return FixedRateBond(f"TB-{days}", issue, issue + timedelta(days=days), 0.0, Frequency.ANNUAL,
                         DayCount.ACT_365F, yield_method=YieldMethod.SIMPLE, **kw)  # type: ignore[arg-type]


def test_simple_yield_matches_rbi_formula() -> None:
    """RBI: y = (100 - P) / P * 365 / d, with d = days from settlement to maturity."""
    from bondpricer.risk import risk_from_profile
    from bondpricer.solver import yield_from_price

    bill = _tbill(182)                                    # matures Thu 11-Mar-2027
    s = date(2026, 12, 7)
    d = (bill.maturity_date - s).days
    assert d == 94
    for price in (98.25, 99.9, 100.0, 100.4):            # 100.4: a (rare) negative yield
        y = yield_from_price(bill, s, price)
        assert y == pytest.approx((100.0 - price) / price * 365.0 / d, rel=1e-13, abs=1e-15)
        assert clean_price_from_yield(bill, s, y) == pytest.approx(price, abs=1e-12)
    y = 0.0655
    prof = build_profile(bill, s)
    assert (prof.amounts, prof.times, prof.periods_per_year) == ((100.0,), (1.0,), 365.0 / d)
    assert dirty_price(prof, y) == pytest.approx(100.0 / (1.0 + y * d / 365.0), rel=1e-15)
    r = risk_from_profile(prof, y)                        # closed forms for one flow at d/365 years
    t = d / 365.0
    assert r.macaulay_duration == pytest.approx(t, rel=1e-15)
    assert r.modified_duration == pytest.approx(t / (1.0 + y * t), rel=1e-14)
    assert r.convexity == pytest.approx(2.0 * t * t / (1.0 + y * t) ** 2, rel=1e-14)
    assert r.dv01 == pytest.approx(r.dirty_price * t / (1.0 + y * t) * 1e-4, rel=1e-14)


def test_simple_yield_uses_adjusted_payment_date_and_coupon_bond_final_period() -> None:
    # Maturity Sun 13-Dec-2026 pays Mon 14-Dec under FOLLOWING: 7 days from Mon 7-Dec, not 6.
    bill = _tbill(94, issue=date(2026, 9, 10))
    assert bill.maturity_date == date(2026, 12, 13)
    assert build_profile(bill, date(2026, 12, 7)).periods_per_year == 365.0 / 7
    # A coupon bond in its last period has one flow (coupon + principal): SIMPLE applies.
    last = FixedRateBond("LAST", date(2016, 3, 1), date(2027, 3, 1), 0.08, Frequency.SEMI_ANNUAL,
                         DayCount.THIRTY_360, yield_method=YieldMethod.SIMPLE)
    prof = build_profile(last, date(2026, 12, 7))
    assert prof.amounts == (104.0,) and prof.times == (1.0,)


def test_simple_yield_rejects_multiple_flows_and_bad_profiles() -> None:
    two_flows = FixedRateBond("TWO", date(2024, 3, 1), date(2027, 3, 1), 0.08, Frequency.SEMI_ANNUAL,
                              DayCount.THIRTY_360, yield_method=YieldMethod.SIMPLE)
    with pytest.raises(ValidationError, match="exactly one remaining cash flow.*got 2"):
        build_profile(two_flows, date(2026, 6, 1))
    for m in (0, -1.0, float("inf"), float("nan"), True, "2"):
        with pytest.raises(ValidationError, match="periods_per_year"):
            CashFlowProfile((100.0,), (1.0,), m, 0.0, date(2026, 1, 1), False)  # type: ignore[arg-type]
