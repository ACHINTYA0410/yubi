"""Coupon schedule generation by rolling backward from maturity.

Regular coupon dates sit on a grid anchored at maturity:
    grid(k) = maturity - k * (12 / frequency) months,   k = 0, 1, 2, ...
Every grid date is computed directly from maturity (never from the previous grid date),
so day-of-month clamping in short months cannot drift (31-Mar maturity gives 30-Sep and
31-Mar, never 30-Mar). The irregular period, if any, is always the FIRST one.

ASSUMPTIONS (flagged to the user):
  * The end-of-month rule applies only when maturity itself is a month-end; then every
    grid date is a month-end.
  * An explicit first coupon date must lie on the maturity grid; otherwise we raise
    ``ScheduleError`` rather than invent a second irregular period.
  * Accrual uses unadjusted dates; only payment dates are business-day adjusted, and the
    same convention is applied to the maturity payment.
"""

from calendar import monthrange
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date

from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.dates import add_months, is_end_of_month
from bondpricer.enums import BusinessDayConvention, Frequency, StubType
from bondpricer.errors import ScheduleError, ValidationError
from bondpricer.validation import require_date, require_enum


def grid_date(maturity: date, frequency: Frequency, k: int, eom: bool) -> date:
    """Return the k-th regular coupon date counting backward from ``maturity`` (k=0 is maturity)."""
    return add_months(maturity, -k * frequency.months, eom=eom)


def grid_dates(maturity: date, frequency: Frequency, eom: bool) -> Iterator[date]:
    """Yield ``grid_date(maturity, frequency, k, eom)`` for k = 0, 1, 2, ... (identical dates).

    Schedule generation walks hundreds of grid dates per bond; this does the same month
    arithmetic as ``add_months`` without re-validating the (already validated) inputs per date.

    Raises:
        ValidationError: when the walk passes year 1 (as ``add_months`` would).
    """
    eom = eom and is_end_of_month(maturity)          # add_months applies eom only to a month-end
    total = maturity.year * 12 + (maturity.month - 1)
    step, day = frequency.months, maturity.day
    months_back = 0
    while True:
        year, month0 = divmod(total - months_back, 12)
        if year < 1:
            raise ValidationError(f"add_months({maturity}, {-months_back}) is outside the supported date range")
        last = monthrange(year, month0 + 1)[1]
        yield date(year, month0 + 1, last if eom else min(day, last))
        months_back += step


@dataclass(frozen=True, slots=True)
class Schedule:
    """A generated coupon schedule.

    Attributes:
        accrual_dates: Unadjusted dates ``(issue, c1, c2, ..., maturity)``; period ``i`` runs
            from ``accrual_dates[i]`` to ``accrual_dates[i + 1]``.
        payment_dates: Business-day-adjusted payment dates for ``c1 .. maturity``
            (one per period).
        frequency: Coupon frequency used to build the grid.
        eom: Whether the end-of-month roll is active (rule requested AND maturity is month-end).
        first_grid_index: ``accrual_dates[1] == grid_date(maturity, frequency, first_grid_index, eom)``.
    """

    accrual_dates: tuple[date, ...]
    payment_dates: tuple[date, ...]
    frequency: Frequency
    eom: bool
    first_grid_index: int

    def __post_init__(self) -> None:
        """Check structural consistency (dates ordered, one payment per period)."""
        if len(self.accrual_dates) < 2 or len(self.payment_dates) != len(self.accrual_dates) - 1:
            raise ScheduleError("schedule needs >= 2 accrual dates and exactly one payment per period")
        for a, b in zip(self.accrual_dates, self.accrual_dates[1:]):
            if b <= a:
                raise ScheduleError(f"accrual dates must be strictly increasing ({a} then {b})")

    @property
    def issue_date(self) -> date:
        """Start of the first accrual period."""
        return self.accrual_dates[0]

    @property
    def maturity_date(self) -> date:
        """Unadjusted final coupon/redemption date."""
        return self.accrual_dates[-1]

    @property
    def n_periods(self) -> int:
        """Number of coupon periods."""
        return len(self.payment_dates)

    def period(self, i: int) -> tuple[date, date]:
        """Return the unadjusted ``(start, end)`` of period ``i``."""
        if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < self.n_periods:
            raise ValidationError(f"period index must be an int in [0, {self.n_periods - 1}], got {i!r}")
        return self.accrual_dates[i], self.accrual_dates[i + 1]

    def grid(self, k: int) -> date:
        """Return the k-th regular date counting backward from maturity."""
        return grid_date(self.maturity_date, self.frequency, k, self.eom)

    def is_regular(self, i: int) -> bool:
        """True if period ``i`` is exactly one regular coupon period on the grid."""
        start, _ = self.period(i)
        if i > 0:
            return True
        return self.grid(self.first_grid_index + 1) == start

    def reference_periods(self, i: int) -> tuple[tuple[date, date], ...]:
        """Return the regular grid periods that together cover period ``i``, in date order.

        A regular period returns itself. A short first stub returns the one notional period
        that contains it; a long first stub returns every notional period it overlaps. This
        is what ACT/ACT-ICMA needs to measure an irregular period.
        """
        start, end = self.period(i)
        if i > 0:
            return ((start, end),)
        out: list[tuple[date, date]] = []
        k = self.first_grid_index
        while True:
            ref_end, ref_start = self.grid(k), self.grid(k + 1)
            out.append((ref_start, ref_end))
            if ref_start <= start:
                break
            k += 1
        out.reverse()
        return tuple(out)


def _rolled_to_first_coupon(
    maturity: date, frequency: Frequency, eom: bool, first_coupon: date
) -> tuple[list[date], int]:
    """Grid dates from maturity back to ``first_coupon`` (descending) and its grid index."""
    coupons: list[date] = []
    for k, d in enumerate(grid_dates(maturity, frequency, eom)):
        if d <= first_coupon:
            break
        coupons.append(d)
    if d != first_coupon:
        raise ScheduleError(
            f"first_coupon_date {first_coupon} is not on the {frequency.name} grid rolled back "
            f"from maturity {maturity} (eom={eom}); nearest grid dates are {d} and "
            f"{coupons[-1] if coupons else maturity}"
        )
    coupons.append(d)
    return coupons, k


def check_first_coupon_on_grid(
    maturity: date, frequency: Frequency, end_of_month: bool, first_coupon: date
) -> None:
    """Raise ``ScheduleError`` unless ``first_coupon`` is a grid date rolled back from maturity."""
    eom = end_of_month and is_end_of_month(maturity)
    _rolled_to_first_coupon(maturity, frequency, eom, first_coupon)


def _rolled_to_issue(
    issue: date, maturity: date, frequency: Frequency, eom: bool, stub: StubType
) -> tuple[list[date], int]:
    """Grid dates after ``issue`` (descending) and the grid index of the first coupon."""
    coupons: list[date] = []
    for k, d in enumerate(grid_dates(maturity, frequency, eom)):
        if d <= issue:
            break
        coupons.append(d)
    first_k = k - 1
    if d != issue and stub is StubType.LONG_FRONT and len(coupons) >= 2:
        coupons.pop()
        first_k -= 1
    return coupons, first_k


def _check_increasing(payments: tuple[date, ...], calendar: HolidayCalendar,
                      business_day: BusinessDayConvention) -> None:
    """Raise ScheduleError if adjustment made two payment dates collide or cross."""
    for prev, nxt in zip(payments, payments[1:]):
        if nxt <= prev:
            raise ScheduleError(
                f"adjusted payment dates are not strictly increasing ({prev} then {nxt}); "
                f"check calendar {calendar.name!r} and convention {business_day.value}"
            )


def generate_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: Frequency,
    *,
    first_coupon_date: date | None = None,
    end_of_month: bool = True,
    stub: StubType = StubType.SHORT_FRONT,
    business_day: BusinessDayConvention = BusinessDayConvention.FOLLOWING,
    calendar: HolidayCalendar = WEEKENDS_ONLY,
) -> Schedule:
    """Build the coupon schedule rolling backward from maturity.

    Without ``first_coupon_date``: grid dates after ``issue_date`` become coupon dates. If
    issue is not on the grid, the first period is a stub: SHORT_FRONT keeps it short;
    LONG_FRONT merges it into the next period (unless maturity is the only coupon date,
    in which case the single period stays short).

    With ``first_coupon_date``: it must be a grid date; the first period runs from issue to
    it (short or long as the dates dictate) and ``stub`` is ignored.

    Raises:
        ValidationError: bad argument types or ``issue_date >= maturity_date``.
        ScheduleError: first coupon date off the grid, or adjusted payment dates collapse.
    """
    require_date(issue_date, "issue_date")
    require_date(maturity_date, "maturity_date")
    if maturity_date <= issue_date:
        raise ValidationError(f"maturity_date {maturity_date} must be after issue_date {issue_date}")
    require_enum(frequency, Frequency, "frequency")
    require_enum(stub, StubType, "stub")
    require_enum(business_day, BusinessDayConvention, "business_day")
    if not isinstance(end_of_month, bool):
        raise ValidationError(f"end_of_month must be bool, got {end_of_month!r}")
    if not isinstance(calendar, HolidayCalendar):
        raise ValidationError(f"calendar must be a HolidayCalendar, got {type(calendar).__name__}")

    eom = end_of_month and is_end_of_month(maturity_date)
    if first_coupon_date is None:
        coupons, first_k = _rolled_to_issue(issue_date, maturity_date, frequency, eom, stub)
    else:
        require_date(first_coupon_date, "first_coupon_date")
        if not issue_date < first_coupon_date <= maturity_date:
            raise ValidationError(
                f"first_coupon_date {first_coupon_date} must satisfy issue_date < it <= maturity_date"
            )
        coupons, first_k = _rolled_to_first_coupon(maturity_date, frequency, eom, first_coupon_date)

    coupons.reverse()
    payments = calendar.adjust_many(coupons, business_day)
    _check_increasing(payments, calendar, business_day)
    return Schedule(
        accrual_dates=(issue_date, *coupons),
        payment_dates=payments,
        frequency=frequency,
        eom=eom,
        first_grid_index=first_k,
    )
