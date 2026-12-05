"""Tests for backward schedule generation: EOM rule, stubs, weekends, single coupon, invariants."""

import math
from datetime import date, timedelta
from typing import Any

import pytest

from bondpricer.bond import FixedRateBond
from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.dates import is_end_of_month
from bondpricer.enums import BusinessDayConvention as BDC
from bondpricer.enums import DayCount, Frequency, StubType
from bondpricer.errors import ScheduleError, ValidationError
from bondpricer.schedule import Schedule, generate_schedule, grid_date, grid_dates
from factories import random_bonds

SA, Q, A, M = Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.ANNUAL, Frequency.MONTHLY


def _coupons(s: Schedule) -> list[date]:
    return list(s.accrual_dates[1:])


# --- regular schedule ------------------------------------------------------------------

def test_regular_semiannual() -> None:
    s = generate_schedule(date(2023, 8, 14), date(2028, 8, 14), SA)
    assert s.n_periods == 10
    assert s.accrual_dates[0] == date(2023, 8, 14)
    assert _coupons(s)[:3] == [date(2024, 2, 14), date(2024, 8, 14), date(2025, 2, 14)]
    assert s.is_regular(0)
    assert s.reference_periods(0) == ((date(2023, 8, 14), date(2024, 2, 14)),)


@pytest.mark.parametrize("freq, n", [(A, 5), (SA, 10), (Q, 20), (M, 60)])
def test_period_count_by_frequency(freq: Frequency, n: int) -> None:
    assert generate_schedule(date(2020, 3, 15), date(2025, 3, 15), freq).n_periods == n


# --- end-of-month rule -------------------------------------------------------------------

def test_eom_maturity_feb_29_leap() -> None:
    issue, mat = date(2026, 11, 30), date(2028, 2, 29)
    on = generate_schedule(issue, mat, Q, end_of_month=True)
    off = generate_schedule(issue, mat, Q, end_of_month=False)
    assert _coupons(on) == [date(2027, 2, 28), date(2027, 5, 31), date(2027, 8, 31),
                            date(2027, 11, 30), mat]
    assert on.is_regular(0)
    # Without EOM the 29th is kept (clamped to 28 only in a non-leap February); 30-Nov issue
    # is then off-grid (grid has 29-Nov), so the first period is a 1-day-short stub.
    assert _coupons(off) == [date(2027, 2, 28), date(2027, 5, 29), date(2027, 8, 29),
                             date(2027, 11, 29), mat]
    assert not off.is_regular(0)


def test_eom_maturity_feb_28_non_leap() -> None:
    issue, mat = date(2025, 2, 28), date(2027, 2, 28)
    on = _coupons(generate_schedule(issue, mat, SA, end_of_month=True))
    off = _coupons(generate_schedule(issue, mat, SA, end_of_month=False))
    assert on == [date(2025, 8, 31), date(2026, 2, 28), date(2026, 8, 31), mat]
    assert off == [date(2025, 8, 28), date(2026, 2, 28), date(2026, 8, 28), mat]


def test_eom_maturity_on_30th_that_is_month_end() -> None:
    # 30-Jun is a month-end, so EOM pushes December coupons to the 31st.
    issue, mat = date(2026, 6, 30), date(2028, 6, 30)
    on = _coupons(generate_schedule(issue, mat, SA, end_of_month=True))
    off = _coupons(generate_schedule(issue, mat, SA, end_of_month=False))
    assert on == [date(2026, 12, 31), date(2027, 6, 30), date(2027, 12, 31), mat]
    assert off == [date(2026, 12, 30), date(2027, 6, 30), date(2027, 12, 30), mat]


def test_eom_maturity_on_30th_that_is_not_month_end() -> None:
    # 30-Mar is not a month-end: the EOM flag has no effect.
    issue, mat = date(2026, 9, 30), date(2028, 3, 30)
    on = _coupons(generate_schedule(issue, mat, SA, end_of_month=True))
    off = _coupons(generate_schedule(issue, mat, SA, end_of_month=False))
    assert on == off == [date(2027, 3, 30), date(2027, 9, 30), date(2028, 3, 30)]


def test_maturity_on_31st_does_not_drift() -> None:
    # Each date is rolled from maturity directly, so a 30-Sep clamp never becomes 30-Mar.
    issue, mat = date(2025, 3, 31), date(2028, 3, 31)
    off = _coupons(generate_schedule(issue, mat, SA, end_of_month=False))
    assert off == [date(2025, 9, 30), date(2026, 3, 31), date(2026, 9, 30), date(2027, 3, 31),
                   date(2027, 9, 30), mat]
    s = generate_schedule(issue, mat, Q, end_of_month=False)
    assert date(2027, 3, 31) in s.accrual_dates and date(2027, 6, 30) in s.accrual_dates
    assert s.eom is False


def test_eom_all_month_ends_invariant() -> None:
    for mat in (date(2030, 2, 28), date(2032, 2, 29), date(2030, 4, 30), date(2030, 1, 31)):
        for freq in Frequency:
            s = generate_schedule(date(2025, 1, 1), mat, freq, end_of_month=True)
            assert s.eom
            assert all(is_end_of_month(d) for d in _coupons(s))


# --- odd first coupon ----------------------------------------------------------------------

def test_short_front_stub() -> None:
    s = generate_schedule(date(2024, 1, 10), date(2026, 6, 15), SA, stub=StubType.SHORT_FRONT)
    assert s.period(0) == (date(2024, 1, 10), date(2024, 6, 15))
    assert not s.is_regular(0)
    assert s.reference_periods(0) == ((date(2023, 12, 15), date(2024, 6, 15)),)
    assert s.n_periods == 5


def test_long_front_stub() -> None:
    s = generate_schedule(date(2024, 1, 10), date(2026, 6, 15), SA, stub=StubType.LONG_FRONT)
    assert s.period(0) == (date(2024, 1, 10), date(2024, 12, 15))
    assert not s.is_regular(0)
    assert s.reference_periods(0) == (
        (date(2023, 12, 15), date(2024, 6, 15)),
        (date(2024, 6, 15), date(2024, 12, 15)),
    )
    assert s.n_periods == 4


def test_explicit_first_coupon_date_long() -> None:
    s = generate_schedule(date(2024, 1, 10), date(2026, 6, 15), SA,
                          first_coupon_date=date(2024, 12, 15), stub=StubType.SHORT_FRONT)
    assert s.period(0) == (date(2024, 1, 10), date(2024, 12, 15))   # stub arg ignored


def test_explicit_first_coupon_date_off_grid_raises() -> None:
    with pytest.raises(ScheduleError, match="not on the SEMI_ANNUAL grid"):
        generate_schedule(date(2024, 1, 10), date(2026, 6, 15), SA, first_coupon_date=date(2024, 7, 1))


def test_issue_on_grid_has_no_stub_even_if_long_requested() -> None:
    a = generate_schedule(date(2023, 8, 14), date(2028, 8, 14), SA, stub=StubType.LONG_FRONT)
    b = generate_schedule(date(2023, 8, 14), date(2028, 8, 14), SA, stub=StubType.SHORT_FRONT)
    assert a == b
    assert a.is_regular(0)


# --- maturity on a weekend ----------------------------------------------------------------

@pytest.mark.parametrize(
    "bdc, expected",
    [
        (BDC.UNADJUSTED, date(2026, 8, 15)),
        (BDC.FOLLOWING, date(2026, 8, 17)),
        (BDC.MODIFIED_FOLLOWING, date(2026, 8, 17)),
        (BDC.PRECEDING, date(2026, 8, 14)),
    ],
)
def test_maturity_on_saturday(bdc: BDC, expected: date) -> None:
    # 15-Aug-2026 is a Saturday; 15-Feb-2026 is a Sunday; 15-Aug-2025 is a Friday.
    s = generate_schedule(date(2024, 8, 15), date(2026, 8, 15), SA, business_day=bdc)
    assert s.maturity_date == date(2026, 8, 15)          # accrual end unchanged
    assert s.payment_dates[-1] == expected
    assert s.payment_dates[1] == date(2025, 8, 15)


def test_month_end_maturity_on_saturday_modified_following() -> None:
    # 31-Aug-2024 is a Saturday: Following crosses into September, MF stays in August.
    mf = generate_schedule(date(2022, 8, 31), date(2024, 8, 31), SA, business_day=BDC.MODIFIED_FOLLOWING)
    f = generate_schedule(date(2022, 8, 31), date(2024, 8, 31), SA, business_day=BDC.FOLLOWING)
    assert mf.payment_dates[-1] == date(2024, 8, 30)
    assert f.payment_dates[-1] == date(2024, 9, 2)
    assert mf.accrual_dates == f.accrual_dates


# --- single coupon ------------------------------------------------------------------------

def test_single_regular_coupon() -> None:
    s = generate_schedule(date(2024, 3, 1), date(2024, 9, 1), SA)
    assert s.accrual_dates == (date(2024, 3, 1), date(2024, 9, 1))
    assert s.payment_dates == (date(2024, 9, 2),)   # 1-Sep-2024 is a Sunday
    assert s.is_regular(0)


@pytest.mark.parametrize("stub", list(StubType))
def test_single_short_coupon_cannot_be_lengthened(stub: StubType) -> None:
    s = generate_schedule(date(2024, 5, 1), date(2024, 9, 1), SA, stub=stub)
    assert s.n_periods == 1
    assert not s.is_regular(0)
    assert s.reference_periods(0) == ((date(2024, 3, 1), date(2024, 9, 1)),)


def test_single_coupon_bond_cashflow() -> None:
    b = FixedRateBond("ONE", date(2024, 3, 1), date(2024, 9, 1), 0.08, SA, DayCount.THIRTY_360)
    (cf,) = b.cashflows()
    assert cf.coupon == pytest.approx(4.0, rel=1e-15)
    assert cf.principal == 100.0


# --- validation -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"maturity_date": date(2024, 1, 1)}, "must be after issue_date"),
        ({"frequency": 2}, "Frequency member"),
        ({"stub": "LONG"}, "StubType member"),
        ({"business_day": "F"}, "BusinessDayConvention member"),
        ({"end_of_month": "yes"}, "end_of_month must be bool"),
        ({"calendar": None}, "HolidayCalendar"),
        ({"first_coupon_date": date(2024, 1, 1)}, "first_coupon_date"),
    ],
)
def test_generate_schedule_rejects(kwargs: dict[str, Any], match: str) -> None:
    args: dict[str, Any] = dict(issue_date=date(2024, 1, 1), maturity_date=date(2026, 1, 1),
                                frequency=SA)
    args.update(kwargs)
    with pytest.raises(ValidationError, match=match):
        generate_schedule(**args)


def test_period_index_bounds() -> None:
    s = generate_schedule(date(2024, 1, 1), date(2025, 1, 1), SA)
    for bad in (-1, 2, True):
        with pytest.raises(ValidationError, match="period index"):
            s.period(bad)


def test_schedule_post_init_rejects_inconsistent() -> None:
    with pytest.raises(ScheduleError):
        Schedule((date(2024, 1, 1),), (), SA, False, 0)
    with pytest.raises(ScheduleError):
        Schedule((date(2024, 1, 1), date(2024, 1, 1)), (date(2024, 1, 1),), SA, False, 0)


def test_payment_collision_raises() -> None:
    # Monthly coupons on the 1st with every day from 1st to 28th of February a holiday:
    # Following pushes 1-Feb onto 1-Mar's payment date.
    feb = [date(2024, 2, 1) + timedelta(days=i) for i in range(29)]
    cal = HolidayCalendar.from_dates(feb, name="BLOCKED_FEB")
    with pytest.raises(ScheduleError, match="not strictly increasing"):
        generate_schedule(date(2024, 1, 1), date(2024, 6, 1), M, calendar=cal)


# --- invariants on seeded random term sheets ------------------------------------------------

RANDOM_BONDS = random_bonds(1500, seed=20241205)


def test_accrual_periods_are_contiguous_and_cover_issue_to_maturity() -> None:
    for b in RANDOM_BONDS:
        flows = b.cashflows()
        assert flows[0].accrual_start == b.issue_date
        assert flows[-1].accrual_end == b.maturity_date
        for prev, nxt in zip(flows, flows[1:]):
            assert prev.accrual_end == nxt.accrual_start
        assert all(cf.accrual_end > cf.accrual_start for cf in flows)
        assert sum((cf.accrual_end - cf.accrual_start).days for cf in flows) == \
            (b.maturity_date - b.issue_date).days


def test_structure_invariants() -> None:
    for b in RANDOM_BONDS:
        s = b.schedule()
        n, k0 = s.n_periods, s.first_grid_index
        assert k0 == n - 1
        # Every coupon date after the first period is on the maturity grid.
        for j in range(1, n + 1):
            assert s.accrual_dates[j] == s.grid(k0 - j + 1)
        # First period: regular or short stub starts on/after grid(k0+1); a long stub starts
        # strictly between grid(k0+2) and grid(k0+1).
        is_long = s.grid(k0 + 1) > b.issue_date
        if is_long:
            assert b.stub is StubType.LONG_FRONT
            assert s.grid(k0 + 2) < b.issue_date
        elif b.stub is StubType.LONG_FRONT and s.grid(k0 + 1) != b.issue_date:
            # A short stub under LONG_FRONT only happens when maturity is the sole coupon date.
            assert n == 1
        # Reference periods tile the grid and cover the first period.
        refs = s.reference_periods(0)
        assert refs[0][0] <= b.issue_date and refs[-1][1] == s.accrual_dates[1]
        for (a0, a1), (b0, _) in zip(refs, refs[1:]):
            assert a1 == b0
        # Payment dates: business days (unless unadjusted), within a week of accrual, increasing.
        for acc, pay in zip(s.accrual_dates[1:], s.payment_dates):
            assert abs((pay - acc).days) <= 7
            if b.business_day is not BDC.UNADJUSTED:
                assert WEEKENDS_ONLY.is_business_day(pay)


def test_act_fractions_sum_to_whole_life() -> None:
    for b in RANDOM_BONDS:
        if b.day_count in (DayCount.ACT_365F, DayCount.ACT_360):
            total = math.fsum(cf.accrual_fraction for cf in b.cashflows())
            denom = 365.0 if b.day_count is DayCount.ACT_365F else 360.0
            assert total == pytest.approx((b.maturity_date - b.issue_date).days / denom, rel=1e-13)


def test_icma_regular_periods_are_exactly_one_over_frequency() -> None:
    for b in RANDOM_BONDS:
        if b.day_count is DayCount.ACT_ACT_ICMA:
            s = b.schedule()
            flows = b.cashflows()
            for i, cf in enumerate(flows):
                if s.is_regular(i):
                    assert cf.accrual_fraction == 1.0 / int(b.frequency)
            # A first stub is less than 1 period if short, between 1 and 2 periods if long.
            f0 = flows[0].accrual_fraction * int(b.frequency)
            assert 0.0 < f0 < 2.0


def test_schedule_is_deterministic() -> None:
    for b in RANDOM_BONDS[:200]:
        assert b.schedule() == b.schedule()
        assert b.cashflows() == b.cashflows()


def test_grid_dates_generator_equals_grid_date() -> None:
    """The fast generator used by schedule generation must give exactly ``grid_date``'s dates,
    including day-of-month clamping and the end-of-month roll (which needs a month-end maturity)."""
    maturities = [date(2034, 3, 31), date(2030, 2, 28), date(2032, 2, 29), date(2029, 8, 30),
                  date(2031, 1, 31), date(2027, 6, 15), date(2040, 11, 30)]
    for mat in maturities:
        for freq in (Frequency.MONTHLY, Frequency.QUARTERLY, Frequency.SEMI_ANNUAL, Frequency.ANNUAL):
            for eom in (True, False):
                gen = grid_dates(mat, freq, eom)
                for k in range(130):
                    assert next(gen) == grid_date(mat, freq, k, eom and is_end_of_month(mat)), (mat, freq, eom, k)


def test_grid_dates_stops_with_validation_error_before_year_one() -> None:
    gen = grid_dates(date(1, 12, 31), Frequency.SEMI_ANNUAL, True)
    assert [next(gen), next(gen)] == [date(1, 12, 31), date(1, 6, 30)]
    with pytest.raises(ValidationError, match="outside the supported date range"):
        next(gen)
