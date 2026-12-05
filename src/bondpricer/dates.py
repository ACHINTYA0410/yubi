"""Calendar-date arithmetic used by schedules and day counts (no business-day logic)."""

import calendar
from datetime import date

from bondpricer.errors import ValidationError
from bondpricer.validation import require_date


def is_leap_year(year: int) -> bool:
    """Return True if ``year`` is a Gregorian leap year."""
    return calendar.isleap(year)


def days_in_month(year: int, month: int) -> int:
    """Return the number of days in ``month`` of ``year``."""
    if not 1 <= month <= 12:
        raise ValidationError(f"month must be in [1, 12], got {month}")
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if ``d`` is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def end_of_month(d: date) -> date:
    """Return the last calendar day of ``d``'s month."""
    return date(d.year, d.month, days_in_month(d.year, d.month))


def add_months(d: date, months: int, *, eom: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months (negative allowed).

    The day-of-month is kept, clamped to the target month's length
    (e.g. 31-Jan + 1M -> 28/29-Feb). If ``eom`` is True and ``d`` is a month-end,
    the result is forced to the target month-end (e.g. 28-Feb-2023 + 1M -> 31-Mar-2023);
    this is the standard end-of-month roll rule for bond schedules.

    Raises:
        ValidationError: if ``d`` is not a date, ``months`` is not an int, or the result
            falls outside ``date``'s supported range.
    """
    require_date(d, "d")
    if isinstance(months, bool) or not isinstance(months, int):
        raise ValidationError(f"months must be an int, got {type(months).__name__}")
    total = d.year * 12 + (d.month - 1) + months
    year, month0 = divmod(total, 12)
    if not 1 <= year <= 9999:
        raise ValidationError(f"add_months({d}, {months}) is outside the supported date range")
    month = month0 + 1
    last = days_in_month(year, month)
    day = last if (eom and is_end_of_month(d)) else min(d.day, last)
    return date(year, month, day)


def days_between(start: date, end: date) -> int:
    """Return the actual number of calendar days from ``start`` to ``end`` (may be negative)."""
    require_date(start, "start")
    require_date(end, "end")
    return (end - start).days


def parse_iso_date(text: str, field: str = "date") -> date:
    """Parse a strict ``YYYY-MM-DD`` string.

    Raises:
        ValidationError: if ``text`` is not a string in exactly that format or is not a real date.
    """
    if not isinstance(text, str):
        raise ValidationError(f"{field} must be a YYYY-MM-DD string, got {type(text).__name__}")
    s = text.strip()
    if len(s) != 10 or s[4] != "-" or s[7] != "-":
        raise ValidationError(f"{field} must be YYYY-MM-DD, got {text!r}")
    try:
        return date.fromisoformat(s)
    except ValueError as exc:
        raise ValidationError(f"{field} is not a valid date: {text!r} ({exc})") from None
