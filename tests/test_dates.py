"""Tests for calendar-date arithmetic."""

from datetime import date, timedelta

import numpy as np
import pytest

from bondpricer.dates import (
    add_months,
    days_between,
    days_in_month,
    end_of_month,
    is_end_of_month,
    is_leap_year,
    parse_iso_date,
)
from bondpricer.errors import ValidationError


@pytest.mark.parametrize("year, leap", [(2024, True), (2023, False), (1900, False), (2000, True)])
def test_is_leap_year(year: int, leap: bool) -> None:
    assert is_leap_year(year) is leap


def test_days_in_month_and_eom() -> None:
    assert days_in_month(2024, 2) == 29
    assert days_in_month(2023, 2) == 28
    assert days_in_month(2023, 4) == 30
    assert end_of_month(date(2024, 2, 10)) == date(2024, 2, 29)
    assert is_end_of_month(date(2023, 2, 28))
    assert not is_end_of_month(date(2024, 2, 28))
    with pytest.raises(ValidationError):
        days_in_month(2024, 13)


@pytest.mark.parametrize(
    "start, months, eom, expected",
    [
        (date(2024, 1, 15), 6, False, date(2024, 7, 15)),
        (date(2024, 11, 15), 3, False, date(2025, 2, 15)),
        (date(2024, 1, 31), 1, False, date(2024, 2, 29)),   # clamp, leap
        (date(2023, 1, 31), 1, False, date(2023, 2, 28)),   # clamp, non-leap
        (date(2024, 3, 31), -1, False, date(2024, 2, 29)),  # negative shift
        (date(2025, 2, 15), -14, False, date(2023, 12, 15)),
        (date(2023, 2, 28), 1, False, date(2023, 3, 28)),   # no EOM rule
        (date(2023, 2, 28), 1, True, date(2023, 3, 31)),    # EOM rule
        (date(2024, 2, 28), 1, True, date(2024, 3, 28)),    # 28-Feb-2024 is NOT month-end
        (date(2024, 8, 31), -6, True, date(2024, 2, 29)),
        (date(2024, 1, 15), 0, True, date(2024, 1, 15)),
    ],
)
def test_add_months(start: date, months: int, eom: bool, expected: date) -> None:
    assert add_months(start, months, eom=eom) == expected


def test_add_months_rejects_bad_inputs() -> None:
    with pytest.raises(ValidationError):
        add_months(date(2024, 1, 1), True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        add_months(date(2024, 1, 1), 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="outside the supported date range"):
        add_months(date(9999, 12, 1), 1)
    with pytest.raises(ValidationError):
        add_months("2024-01-01", 1)  # type: ignore[arg-type]


def test_add_months_round_trip_invariant() -> None:
    """For day-of-month <= 28 no clamping occurs, so +n then -n is the identity."""
    rng = np.random.default_rng(20241205)
    base = date(2000, 1, 1)
    for _ in range(2000):
        d = base + timedelta(days=int(rng.integers(0, 365 * 40)))
        d = d.replace(day=min(d.day, 28))
        n = int(rng.integers(-240, 241))
        assert add_months(add_months(d, n), -n) == d


def test_add_months_eom_invariant() -> None:
    """With eom=True, a month-end input always yields a month-end output."""
    for year in (2023, 2024):
        for month in range(1, 13):
            d = end_of_month(date(year, month, 1))
            for n in (-12, -6, -3, -1, 1, 3, 6, 12):
                assert is_end_of_month(add_months(d, n, eom=True))


def test_days_between() -> None:
    assert days_between(date(2024, 1, 1), date(2025, 1, 1)) == 366
    assert days_between(date(2025, 1, 1), date(2024, 1, 1)) == -366


def test_parse_iso_date() -> None:
    assert parse_iso_date(" 2024-02-29 ") == date(2024, 2, 29)
    for bad in ("2023-02-29", "20240101", "2024/01/01", "01-02-2024", "", "2024-1-01"):
        with pytest.raises(ValidationError, match="maturity"):
            parse_iso_date(bad, "maturity")
    with pytest.raises(ValidationError):
        parse_iso_date(20240101)  # type: ignore[arg-type]
