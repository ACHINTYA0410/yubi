"""Tests for business-day calendar and rolling conventions."""

from datetime import date, datetime, timedelta

import numpy as np
import pytest

from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.enums import BusinessDayConvention as BDC
from bondpricer.errors import ConventionError, ValidationError

# Weekdays verified: 2024-03-29 Fri, 2024-08-31 Sat, 2024-06-29 Sat, 2025-11-01 Sat.
GOOD_FRIDAY_2024 = date(2024, 3, 29)
XMAS_2024 = date(2024, 12, 25)
CAL = HolidayCalendar.from_dates([GOOD_FRIDAY_2024, XMAS_2024], name="TEST")


def test_weekend_detection() -> None:
    assert WEEKENDS_ONLY.is_weekend(date(2024, 8, 31))       # Saturday
    assert WEEKENDS_ONLY.is_weekend(date(2024, 9, 1))        # Sunday
    assert not WEEKENDS_ONLY.is_weekend(date(2024, 9, 2))    # Monday
    assert WEEKENDS_ONLY.is_business_day(GOOD_FRIDAY_2024)   # no holidays in default
    assert CAL.is_holiday(GOOD_FRIDAY_2024)
    assert not CAL.is_weekend(GOOD_FRIDAY_2024)
    assert not CAL.is_business_day(GOOD_FRIDAY_2024)
    assert not CAL.is_holiday(date(2024, 8, 31))             # weekends are not "holidays"


def test_custom_weekend() -> None:
    fri_sat = HolidayCalendar.from_dates(weekend={4, 5}, name="FRI_SAT")
    assert not fri_sat.is_business_day(date(2024, 3, 29))    # Friday
    assert fri_sat.is_business_day(date(2024, 3, 31))        # Sunday


@pytest.mark.parametrize(
    "d, conv, expected",
    [
        # Business day: every convention leaves it alone.
        (date(2024, 9, 2), BDC.FOLLOWING, date(2024, 9, 2)),
        (date(2024, 9, 2), BDC.MODIFIED_FOLLOWING, date(2024, 9, 2)),
        (date(2024, 9, 2), BDC.PRECEDING, date(2024, 9, 2)),
        # Unadjusted keeps even a Saturday.
        (date(2024, 8, 31), BDC.UNADJUSTED, date(2024, 8, 31)),
        # Saturday 31-Aug: Following crosses into Sept, so Modified Following goes back.
        (date(2024, 8, 31), BDC.FOLLOWING, date(2024, 9, 2)),
        (date(2024, 8, 31), BDC.MODIFIED_FOLLOWING, date(2024, 8, 30)),
        (date(2024, 8, 31), BDC.PRECEDING, date(2024, 8, 30)),
        # Saturday 29-Jun: Following lands on 1-Jul, MF rolls back to Fri 28-Jun.
        (date(2024, 6, 29), BDC.FOLLOWING, date(2024, 7, 1)),
        (date(2024, 6, 29), BDC.MODIFIED_FOLLOWING, date(2024, 6, 28)),
        # Saturday 1-Nov: Preceding crosses into October; MF stays in month (Mon 3-Nov).
        (date(2025, 11, 1), BDC.PRECEDING, date(2025, 10, 31)),
        (date(2025, 11, 1), BDC.MODIFIED_FOLLOWING, date(2025, 11, 3)),
    ],
)
def test_adjust_weekends(d: date, conv: BDC, expected: date) -> None:
    assert WEEKENDS_ONLY.adjust(d, conv) == expected


def test_adjust_holiday_followed_by_weekend() -> None:
    # Good Friday 29-Mar-2024 + weekend: next business day is Mon 1-Apr (new month).
    assert CAL.adjust(GOOD_FRIDAY_2024, BDC.FOLLOWING) == date(2024, 4, 1)
    assert CAL.adjust(GOOD_FRIDAY_2024, BDC.MODIFIED_FOLLOWING) == date(2024, 3, 28)
    assert CAL.adjust(date(2024, 3, 31), BDC.PRECEDING) == date(2024, 3, 28)
    assert CAL.adjust(XMAS_2024, BDC.FOLLOWING) == date(2024, 12, 26)


def test_add_business_days() -> None:
    assert CAL.add_business_days(date(2024, 3, 28), 0) == date(2024, 3, 28)
    assert CAL.add_business_days(date(2024, 3, 28), 1) == date(2024, 4, 1)   # skips GF + weekend
    assert CAL.add_business_days(date(2024, 12, 24), 1) == date(2024, 12, 26)
    assert CAL.add_business_days(date(2024, 12, 24), 3) == date(2024, 12, 30)
    assert WEEKENDS_ONLY.add_business_days(date(2024, 8, 30), 1) == date(2024, 9, 2)
    # From a weekend day, T+1 is the first business day after it.
    assert WEEKENDS_ONLY.add_business_days(date(2024, 8, 31), 1) == date(2024, 9, 2)


@pytest.mark.parametrize("bad", [-1, True, 1.0, "1"])
def test_add_business_days_rejects(bad: object) -> None:
    with pytest.raises(ValidationError, match="non-negative int"):
        WEEKENDS_ONLY.add_business_days(date(2024, 1, 1), bad)  # type: ignore[arg-type]


def test_invalid_calendar_construction() -> None:
    with pytest.raises(ValidationError, match="holiday"):
        HolidayCalendar.from_dates([datetime(2024, 1, 1)])
    with pytest.raises(ValidationError, match="holiday"):
        HolidayCalendar.from_dates(["2024-01-01"])  # type: ignore[list-item]
    with pytest.raises(ValidationError, match=r"\[0, 6\]"):
        HolidayCalendar.from_dates(weekend={7})
    with pytest.raises(ValidationError, match="all seven"):
        HolidayCalendar.from_dates(weekend=range(7))
    with pytest.raises(ValidationError, match="frozenset"):
        HolidayCalendar(holidays=[date(2024, 1, 1)])  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="name"):
        HolidayCalendar.from_dates(name="")


def test_invalid_adjust_inputs() -> None:
    with pytest.raises(ConventionError, match="BusinessDayConvention"):
        WEEKENDS_ONLY.adjust(date(2024, 1, 1), "FOLLOWING")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        WEEKENDS_ONLY.adjust(datetime(2024, 1, 1), BDC.FOLLOWING)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        WEEKENDS_ONLY.is_business_day("2024-01-01")  # type: ignore[arg-type]


def test_adjust_invariants_on_random_dates() -> None:
    """For any date: results are business days, direction is respected, MF stays in month."""
    rng = np.random.default_rng(20241205)
    holidays = [date(2020, 1, 1) + timedelta(days=int(x)) for x in rng.integers(0, 3650, 300)]
    cal = HolidayCalendar.from_dates(holidays, name="RANDOM")
    for off in rng.integers(0, 3650, 3000):
        d = date(2020, 1, 1) + timedelta(days=int(off))
        f = cal.adjust(d, BDC.FOLLOWING)
        p = cal.adjust(d, BDC.PRECEDING)
        mf = cal.adjust(d, BDC.MODIFIED_FOLLOWING)
        assert cal.is_business_day(f) and f >= d
        assert cal.is_business_day(p) and p <= d
        assert cal.is_business_day(mf) and mf.month == d.month and mf in (f, p)
        assert cal.adjust(d, BDC.UNADJUSTED) == d
        if cal.is_business_day(d):
            assert f == p == mf == d
        # Idempotence: adjusting an adjusted date changes nothing.
        assert cal.adjust(f, BDC.FOLLOWING) == f


def test_from_dates_dedupes_and_is_order_independent() -> None:
    a = HolidayCalendar.from_dates([XMAS_2024, GOOD_FRIDAY_2024, XMAS_2024], name="X")
    b = HolidayCalendar.from_dates([GOOD_FRIDAY_2024, XMAS_2024], name="X")
    assert a == b and len(a.holidays) == 2


def test_adjust_many_equals_adjust_for_every_convention() -> None:
    rng = np.random.default_rng(11)
    base = date(2024, 1, 1)
    holidays = [base + timedelta(days=int(d)) for d in rng.integers(0, 3 * 365, size=120)]
    cal = HolidayCalendar.from_dates(holidays, name="T")
    days = [base + timedelta(days=int(d)) for d in rng.integers(0, 3 * 365, size=600)]
    days += [date(2024, 3, 30), date(2024, 3, 31), date(2024, 6, 1)]      # month-end MF cases
    for conv in BDC:
        assert cal.adjust_many(days, conv) == tuple(cal.adjust(d, conv) for d in days), conv
        assert cal.adjust_many([], conv) == ()


def test_adjust_many_validates() -> None:
    with pytest.raises(ConventionError):
        WEEKENDS_ONLY.adjust_many([date(2024, 1, 1)], "FOLLOWING")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        WEEKENDS_ONLY.adjust_many([datetime(2024, 1, 1)], BDC.FOLLOWING)
