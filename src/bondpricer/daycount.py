"""Day-count fractions.

All functions take ``start <= end`` and return a non-negative ``float`` year fraction.
Integer day counts are computed exactly and divided once, so results are correctly
rounded and deterministic.
"""

from datetime import date, timedelta
from typing import Callable

from bondpricer.dates import is_leap_year
from bondpricer.enums import DayCount, Frequency
from bondpricer.errors import ConventionError, ValidationError
from bondpricer.validation import require_date


def _check_order(start: date, end: date) -> None:
    """Validate that both are dates and ``start <= end``."""
    require_date(start, "start")
    require_date(end, "end")
    if start > end:
        raise ValidationError(f"day count requires start <= end, got {start} > {end}")


def thirty_360_days(start: date, end: date) -> int:
    """Day count under 30/360 Bond Basis (ISDA 2006 4.16(f)).

    D1 = 31 -> 30; D2 = 31 -> 30 only if (adjusted) D1 is 30.
    No special February rule (that is the SIA/US-municipal variant, not used here).
    """
    _check_order(start, end)
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if (end.day == 31 and d1 == 30) else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _is_last_day_of_february(d: date) -> bool:
    return d.month == 2 and (d + timedelta(days=1)).month == 3


def thirty_360_us_days(start: date, end: date) -> int:
    """Day count under 30/360 US (SIA/SIFMA "Standard Securities Calculation Methods").

    Rules, applied in order:
      1. D1 and D2 both last day of February -> D2 = 30.
      2. D1 last day of February -> D1 = 30.
      3. D2 = 31 and D1 in (30, 31) -> D2 = 30.
      4. D1 = 31 -> D1 = 30.

    ASSUMPTION: SIA applies rules 1-2 only to end-of-month securities. We apply them
    unconditionally, which matches every regular schedule where a February coupon date
    is a month-end (i.e. the bond rolls on month-ends).
    """
    _check_order(start, end)
    d1, d2 = start.day, end.day
    if _is_last_day_of_february(start) and _is_last_day_of_february(end):
        d2 = 30
    if _is_last_day_of_february(start):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def thirty_e_360_days(start: date, end: date) -> int:
    """Day count under 30E/360 Eurobond Basis (ISDA 2006 4.16(g)): any 31st becomes 30."""
    _check_order(start, end)
    d1 = min(start.day, 30)
    d2 = min(end.day, 30)
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _thirty_360(start: date, end: date) -> float:
    return thirty_360_days(start, end) / 360.0


def _thirty_360_us(start: date, end: date) -> float:
    return thirty_360_us_days(start, end) / 360.0


def _thirty_e_360(start: date, end: date) -> float:
    return thirty_e_360_days(start, end) / 360.0


def _act_360(start: date, end: date) -> float:
    _check_order(start, end)
    return (end - start).days / 360.0


def _act_365f(start: date, end: date) -> float:
    _check_order(start, end)
    return (end - start).days / 365.0


def _act_act_isda(start: date, end: date) -> float:
    """ACT/ACT ISDA: days in each calendar year divided by that year's length (365/366)."""
    _check_order(start, end)
    if start.year == end.year:
        return (end - start).days / (366.0 if is_leap_year(start.year) else 365.0)
    first = (date(start.year + 1, 1, 1) - start).days / (366.0 if is_leap_year(start.year) else 365.0)
    last = (end - date(end.year, 1, 1)).days / (366.0 if is_leap_year(end.year) else 365.0)
    return first + float(end.year - start.year - 1) + last


def act_act_icma(
    start: date, end: date, ref_start: date, ref_end: date, frequency: Frequency
) -> float:
    """ACT/ACT ICMA (ICMA Rule 251) for a sub-period of ONE reference coupon period.

    fraction = days(start, end) / (frequency * days(ref_start, ref_end))

    The caller must split long stubs into their notional regular periods; this function
    requires ``ref_start <= start <= end <= ref_end``.

    Raises:
        ConventionError: if the reference period is missing, empty, or does not contain
            ``[start, end]``.
    """
    _check_order(start, end)
    require_date(ref_start, "ref_start")
    require_date(ref_end, "ref_end")
    if not isinstance(frequency, Frequency):
        raise ConventionError(f"ACT/ACT-ICMA needs a Frequency, got {frequency!r}")
    if ref_end <= ref_start:
        raise ConventionError(f"ACT/ACT-ICMA reference period is empty: {ref_start}..{ref_end}")
    if start < ref_start or end > ref_end:
        raise ConventionError(
            f"ACT/ACT-ICMA period {start}..{end} lies outside reference period "
            f"{ref_start}..{ref_end}; split long stubs before calling"
        )
    return (end - start).days / (int(frequency) * (ref_end - ref_start).days)


_SIMPLE: dict[DayCount, Callable[[date, date], float]] = {
    DayCount.THIRTY_360: _thirty_360,
    DayCount.THIRTY_360_US: _thirty_360_us,
    DayCount.THIRTY_E_360: _thirty_e_360,
    DayCount.ACT_360: _act_360,
    DayCount.ACT_365F: _act_365f,
    DayCount.ACT_ACT_ISDA: _act_act_isda,
}


def year_fraction(
    day_count: DayCount,
    start: date,
    end: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: Frequency | None = None,
) -> float:
    """Return the year fraction from ``start`` to ``end`` under ``day_count``.

    ``ref_start``, ``ref_end`` and ``frequency`` are required for ACT/ACT-ICMA and
    ignored by every other convention.

    Raises:
        ConventionError: unknown convention, or ICMA without a reference period.
        ValidationError: non-date inputs or ``start > end``.
    """
    if not isinstance(day_count, DayCount):
        raise ConventionError(
            f"day_count must be a DayCount member (use DayCount.parse for strings), got {day_count!r}"
        )
    if day_count is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or frequency is None:
            raise ConventionError("ACT/ACT-ICMA requires ref_start, ref_end and frequency")
        return act_act_icma(start, end, ref_start, ref_end, frequency)
    return _SIMPLE[day_count](start, end)
