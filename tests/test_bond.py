"""Tests for FixedRateBond validation and its cash-flow generation."""

import dataclasses
from datetime import date, datetime
from typing import Any, Callable

import pytest

from bondpricer.bond import FixedRateBond
from bondpricer.calendar import HolidayCalendar
from bondpricer.cashflows import build_cashflows, period_flows
from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, StubType, YieldMethod
from bondpricer.errors import ScheduleError, ValidationError
from factories import random_bonds

MakeBond = Callable[..., FixedRateBond]


# --- construction & validation -------------------------------------------------------

def test_defaults(make_bond: MakeBond) -> None:
    b = make_bond()
    assert b.face_value == 100.0
    assert b.redemption_pct == 100.0
    assert b.yield_method is YieldMethod.STREET
    assert b.business_day is BusinessDayConvention.FOLLOWING
    assert b.stub is StubType.SHORT_FRONT
    assert b.end_of_month is True
    assert b.ex_coupon_days == 0
    assert b.settlement_days == 1
    assert b.first_coupon_date is None


def test_immutable_and_hashable(make_bond: MakeBond) -> None:
    b = make_bond()
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.coupon_rate = 0.05  # type: ignore[misc]
    assert hash(b) == hash(make_bond())
    assert b == make_bond()


def test_normalises_int_numerics_to_float(make_bond: MakeBond) -> None:
    b = make_bond(coupon_rate=0, face_value=1_000_000, redemption_pct=100)
    assert type(b.coupon_rate) is float
    assert type(b.face_value) is float
    assert type(b.redemption_pct) is float


def test_indian_corporate_shape_is_valid(make_bond: MakeBond) -> None:
    make_bond(day_count=DayCount.ACT_365F, frequency=Frequency.ANNUAL,
              yield_method=YieldMethod.XIRR, ex_coupon_days=15, face_value=100_000.0)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"bond_id": ""}, "bond_id"),
        ({"bond_id": "  "}, "bond_id"),
        ({"maturity_date": date(2023, 8, 14)}, "must be after issue_date"),
        ({"maturity_date": date(2020, 1, 1)}, "must be after issue_date"),
        ({"issue_date": datetime(2023, 8, 14)}, "issue_date must be a datetime.date"),
        ({"issue_date": "2023-08-14"}, "issue_date"),
        ({"coupon_rate": 7.18}, "coupon_rate"),        # percent typo
        ({"coupon_rate": 1.0}, "coupon_rate"),
        ({"coupon_rate": -0.01}, "coupon_rate"),
        ({"coupon_rate": float("nan")}, "coupon_rate must be finite"),
        ({"coupon_rate": "0.07"}, "coupon_rate"),
        ({"frequency": 2}, "Frequency member"),
        ({"day_count": "30/360"}, "DayCount member"),
        ({"yield_method": "XIRR"}, "YieldMethod member"),
        ({"business_day": None}, "BusinessDayConvention member"),
        ({"stub": "SHORT"}, "StubType member"),
        ({"face_value": 0}, "face_value"),
        ({"face_value": float("inf")}, "face_value"),
        ({"redemption_pct": -100.0}, "redemption_pct"),
        ({"end_of_month": 1}, "end_of_month must be bool"),
        ({"settlement_days": 31}, "settlement_days"),
        ({"settlement_days": -1}, "settlement_days"),
        ({"ex_coupon_days": -1}, "ex_coupon_days"),
        ({"ex_coupon_days": 15.0}, "ex_coupon_days must be an int"),
        ({"ex_coupon_days": True}, "ex_coupon_days must be an int"),
        ({"ex_coupon_days": 168}, "ex_coupon_days"),   # >= shortest semi-annual period
        ({"first_coupon_date": date(2023, 8, 14)}, "first_coupon_date"),
        ({"first_coupon_date": date(2029, 1, 1)}, "first_coupon_date"),
    ],
)
def test_rejects_invalid(make_bond: MakeBond, overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        make_bond(**overrides)


def test_ex_coupon_limit_scales_with_frequency(make_bond: MakeBond) -> None:
    make_bond(frequency=Frequency.MONTHLY, ex_coupon_days=27)
    with pytest.raises(ValidationError, match="ex_coupon_days"):
        make_bond(frequency=Frequency.MONTHLY, ex_coupon_days=28)


def test_first_coupon_off_grid_rejected_at_construction(make_bond: MakeBond) -> None:
    make_bond(first_coupon_date=date(2024, 2, 14))   # on grid: OK
    make_bond(first_coupon_date=date(2028, 8, 14))   # == maturity: OK
    with pytest.raises(ScheduleError, match="not on the SEMI_ANNUAL grid"):
        make_bond(first_coupon_date=date(2024, 2, 15))


def test_error_names_the_bond(make_bond: MakeBond) -> None:
    with pytest.raises(ValidationError, match="IN0020230001"):
        make_bond(coupon_rate=-1.0)


# --- cash flows --------------------------------------------------------------------

def test_regular_30_360_cashflows(make_bond: MakeBond) -> None:
    flows = make_bond().cashflows()
    assert len(flows) == 10
    for cf in flows:
        assert cf.accrual_fraction == 0.5
        assert cf.coupon == pytest.approx(3.59, rel=1e-15)
    assert [cf.principal for cf in flows[:-1]] == [0.0] * 9
    assert flows[-1].principal == 100.0
    assert flows[-1].amount == pytest.approx(103.59, rel=1e-15)
    assert flows[0].accrual_start == date(2023, 8, 14)
    assert flows[-1].accrual_end == date(2028, 8, 14)


def test_zero_coupon_bond_pays_only_principal(make_bond: MakeBond) -> None:
    flows = make_bond(coupon_rate=0.0, redemption_pct=101.5).cashflows()
    assert sum(cf.coupon for cf in flows) == 0.0
    assert [cf.amount for cf in flows] == [0.0] * (len(flows) - 1) + [101.5]


def test_act_365f_coupons_follow_actual_days(make_bond: MakeBond) -> None:
    # Indian corporate shape: annual ACT/365F. 14-Aug-2023 .. 14-Aug-2024 spans 29-Feb: 366 days.
    flows = make_bond(day_count=DayCount.ACT_365F, frequency=Frequency.ANNUAL).cashflows()
    assert flows[0].coupon == pytest.approx(7.18 * 366 / 365, rel=1e-14)
    assert flows[1].coupon == pytest.approx(7.18 * 365 / 365, rel=1e-14)


def test_icma_long_first_coupon_matches_isda_example(make_bond: MakeBond) -> None:
    # Reuses [ISDA-1998] example (c): long first period 15-Aug-1999 .. 15-Jul-2000, semi-annual,
    # ICMA fraction 0.91576086957 (see test_daycount.py for the citation).
    b = make_bond(issue_date=date(1999, 8, 15), maturity_date=date(2002, 7, 15),
                  day_count=DayCount.ACT_ACT_ICMA, coupon_rate=0.06, stub=StubType.LONG_FRONT)
    flows = b.cashflows()
    assert (flows[0].accrual_start, flows[0].accrual_end) == (date(1999, 8, 15), date(2000, 7, 15))
    assert flows[0].accrual_fraction == pytest.approx(0.91576086957, abs=1e-11)
    assert flows[0].coupon == pytest.approx(6.0 * 0.91576086957, abs=1e-9)
    assert all(cf.accrual_fraction == 0.5 for cf in flows[1:])


def test_payment_dates_use_calendar(make_bond: MakeBond) -> None:
    # Coupon 14-Feb-2024 is a Wednesday; make it a holiday -> paid Thursday 15-Feb.
    cal = HolidayCalendar.from_dates([date(2024, 2, 14)], name="T")
    flows = make_bond().cashflows(cal)
    assert flows[0].accrual_end == date(2024, 2, 14)     # accrual stays unadjusted
    assert flows[0].pay_date == date(2024, 2, 15)


def test_build_cashflows_from_start_index_is_the_tail() -> None:
    for bond in random_bonds(200, seed=41):
        sched = bond.schedule()
        full = build_cashflows(bond, sched)
        for start in {0, sched.n_periods // 2, sched.n_periods - 1}:
            assert build_cashflows(bond, sched, start=start) == full[start:]
    with pytest.raises(ValidationError, match="start"):
        build_cashflows(bond, sched, start=sched.n_periods)
    with pytest.raises(ValidationError, match="start"):
        build_cashflows(bond, sched, start=-1)


def test_schedule_is_memoised_and_keyed_on_date_terms_and_calendar() -> None:
    bond = random_bonds(1, seed=8)[0]
    assert bond.schedule() is bond.schedule()
    other_coupon = dataclasses.replace(bond, bond_id="OTHER", coupon_rate=0.01)
    assert other_coupon.schedule() is bond.schedule()            # same dates -> same schedule
    hol = HolidayCalendar.from_dates([bond.maturity_date])
    assert bond.schedule(hol) is not bond.schedule()
    assert bond.schedule(hol) == bond.schedule(hol)


def test_period_flows_match_build_cashflows() -> None:
    """``period_flows`` (the unvalidated hot path used by pricing) yields exactly the numbers in
    the validated ``CashFlow`` objects, for every convention."""
    for bond in random_bonds(300, seed=808):
        sched = bond.schedule()
        for start in {0, sched.n_periods // 2, sched.n_periods - 1}:
            fast = list(period_flows(bond, sched, start))
            full = build_cashflows(bond, sched, start)
            assert fast == [(c.accrual_start, c.accrual_end, c.pay_date, c.accrual_fraction, c.coupon, c.principal)
                            for c in full]
    with pytest.raises(ValidationError, match="start"):
        list(period_flows(bond, sched, start=-1))
