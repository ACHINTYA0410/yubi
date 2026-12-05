"""Tests for settlement location, ex-coupon logic and accrued interest."""

from datetime import date
from typing import Callable

import numpy as np
import pytest

from bondpricer.accrued import (
    accrued_interest,
    locate_period,
    record_date,
    settlement_from_trade,
    settlement_state,
)
from bondpricer.bond import FixedRateBond
from bondpricer.calendar import HolidayCalendar
from bondpricer.enums import DayCount, Frequency, YieldMethod
from bondpricer.errors import ValidationError
from factories import random_bonds, random_settlement

MakeBond = Callable[..., FixedRateBond]
G_ISSUE, G_MAT = date(2023, 8, 14), date(2033, 8, 14)   # coupons 14-Feb / 14-Aug, 7.18% 30/360


def _gsec(make_bond: MakeBond, **kw: object) -> FixedRateBond:
    return make_bond(issue_date=G_ISSUE, maturity_date=G_MAT, **kw)


def _corp(ex_days: int = 15) -> FixedRateBond:
    """Indian corporate shape: 8.85% annual ACT/365F, XIRR, 15-day record period, coupons 15-Mar."""
    return FixedRateBond("CORP", date(2024, 3, 15), date(2029, 3, 15), 0.0885, Frequency.ANNUAL,
                         DayCount.ACT_365F, yield_method=YieldMethod.XIRR, ex_coupon_days=ex_days)


# --- cum-coupon accrued ------------------------------------------------------------------

def test_accrued_30_360_mid_period(make_bond: MakeBond) -> None:
    # 14-Feb-2024 .. 3-May-2024 under 30/360 = 2*30 + (3 - 14) + 30 = 79 days.
    assert accrued_interest(_gsec(make_bond), date(2024, 5, 3)) == pytest.approx(7.18 * 79 / 360, rel=1e-15)


def test_accrued_day_before_coupon(make_bond: MakeBond) -> None:
    assert accrued_interest(_gsec(make_bond), date(2024, 2, 13)) == pytest.approx(7.18 * 179 / 360, rel=1e-15)


def test_accrued_zero_on_issue_and_on_coupon_date(make_bond: MakeBond) -> None:
    b = _gsec(make_bond)
    assert accrued_interest(b, G_ISSUE) == 0.0
    st = settlement_state(b, b.schedule(), date(2024, 2, 14))
    assert st.accrued == 0.0
    assert st.period_index == 1          # coupon date belongs to the NEXT period
    assert not st.ex_coupon


def test_accrued_act_365f_and_zero_coupon(make_bond: MakeBond) -> None:
    c = _corp(ex_days=0)
    assert accrued_interest(c, date(2024, 9, 15)) == pytest.approx(8.85 * 184 / 365, rel=1e-15)
    z = _gsec(make_bond, coupon_rate=0.0)
    assert accrued_interest(z, date(2024, 5, 3)) == 0.0


# --- ex-coupon (record date) ----------------------------------------------------------------

def test_record_date_is_calendar_days_before_coupon() -> None:
    assert record_date(_corp(), date(2025, 3, 15)) == date(2025, 2, 28)


def test_settlement_on_record_date_is_cum() -> None:
    st = settlement_state(_corp(), _corp().schedule(), date(2025, 2, 28))
    assert not st.ex_coupon
    assert st.accrued == pytest.approx(8.85 * 350 / 365, rel=1e-15)


def test_settlement_after_record_date_is_ex_with_negative_accrued() -> None:
    st = settlement_state(_corp(), _corp().schedule(), date(2025, 3, 3))
    assert st.ex_coupon
    assert st.accrued == pytest.approx(-8.85 * 12 / 365, rel=1e-15)
    assert st.accrued < 0.0


def test_ex_window_does_not_spill_into_next_period() -> None:
    # Settling ON the coupon date (15-Mar-2025) starts the next period: cum, accrued 0.
    st = settlement_state(_corp(), _corp().schedule(), date(2025, 3, 15))
    assert not st.ex_coupon
    assert st.accrued == 0.0
    assert st.period_index == 1


def test_no_ex_period_by_default() -> None:
    st = settlement_state(_corp(0), _corp(0).schedule(), date(2025, 3, 14))
    assert not st.ex_coupon
    assert st.accrued > 0.0


def test_cum_minus_ex_accrued_equals_full_coupon_invariant() -> None:
    """For additive day counts, cum accrued - ex accrued == the period's coupon."""
    rng = np.random.default_rng(5)
    checked = 0
    for b in random_bonds(600, seed=41):
        if b.day_count not in (DayCount.ACT_365F, DayCount.ACT_360, DayCount.ACT_ACT_ISDA,
                               DayCount.ACT_ACT_ICMA) or b.coupon_rate == 0.0:
            continue
        s = random_settlement(b, rng)
        if s is None:
            continue
        sched = b.schedule()
        i = locate_period(sched, s)
        cum = settlement_state(b, sched, s).accrued
        ex_bond = FixedRateBond(**{**{f: getattr(b, f) for f in b.__dataclass_fields__},
                                   "ex_coupon_days": 27})
        ex_state = settlement_state(ex_bond, sched, s)
        if ex_state.ex_coupon:
            coupon = b.cashflows()[i].coupon
            assert cum - ex_state.accrued == pytest.approx(coupon, rel=1e-12, abs=1e-13)
            checked += 1
    assert checked > 20


# --- settlement validation ------------------------------------------------------------------

@pytest.mark.parametrize("settle", [date(2023, 8, 13), G_MAT, date(2034, 1, 1)])
def test_settlement_outside_life_raises(make_bond: MakeBond, settle: date) -> None:
    with pytest.raises(ValidationError, match="settlement"):
        accrued_interest(_gsec(make_bond), settle)


def test_settlement_must_be_a_date(make_bond: MakeBond) -> None:
    with pytest.raises(ValidationError):
        accrued_interest(_gsec(make_bond), "2024-05-03")  # type: ignore[arg-type]


def test_settlement_from_trade_t_plus_1() -> None:
    b = _corp()
    assert settlement_from_trade(b, date(2025, 2, 28)) == date(2025, 3, 3)    # Fri -> Mon
    hol = HolidayCalendar.from_dates([date(2025, 3, 3)], name="H")
    assert settlement_from_trade(b, date(2025, 2, 28), hol) == date(2025, 3, 4)
