"""Business-day calendar: weekends, an optional holiday list, and date-rolling rules.

Note: this module shares its name with the stdlib ``calendar``. Inside the package that
is harmless (absolute imports resolve to the stdlib), but never run files from inside
``src/bondpricer/`` directly; use ``python -m bondpricer``.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable

from bondpricer.enums import BusinessDayConvention
from bondpricer.errors import ConventionError, ValidationError
from bondpricer.validation import require_date, require_non_empty_str

SATURDAY, SUNDAY = 5, 6
DEFAULT_WEEKEND: frozenset[int] = frozenset({SATURDAY, SUNDAY})
_ONE_DAY = timedelta(days=1)


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    """Set of non-business days: weekend weekdays plus explicit holiday dates.

    Attributes:
        holidays: Dates that are not business days (in addition to weekends).
        weekend: Weekday numbers (Mon=0 .. Sun=6) that are never business days.
        name: Label used in error messages and output metadata.
    """

    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = DEFAULT_WEEKEND
    name: str = "WEEKENDS_ONLY"

    def __post_init__(self) -> None:
        """Validate holiday dates and weekend weekday numbers."""
        require_non_empty_str(self.name, "calendar name")
        if not isinstance(self.holidays, frozenset):
            raise ValidationError("holidays must be a frozenset of dates; use HolidayCalendar.from_dates")
        for d in self.holidays:
            require_date(d, f"calendar {self.name!r} holiday")
        if not isinstance(self.weekend, frozenset):
            raise ValidationError("weekend must be a frozenset of weekday ints (Mon=0 .. Sun=6)")
        for wd in self.weekend:
            if isinstance(wd, bool) or not isinstance(wd, int) or not 0 <= wd <= 6:
                raise ValidationError(f"weekend weekday must be an int in [0, 6], got {wd!r}")
        if len(self.weekend) == 7:
            raise ValidationError("weekend cannot contain all seven weekdays")

    @classmethod
    def from_dates(
        cls,
        holidays: Iterable[date] = (),
        *,
        weekend: Iterable[int] = DEFAULT_WEEKEND,
        name: str = "CUSTOM",
    ) -> "HolidayCalendar":
        """Build a calendar from any iterable of holiday dates (duplicates are fine)."""
        return cls(holidays=frozenset(holidays), weekend=frozenset(weekend), name=name)

    def is_weekend(self, d: date) -> bool:
        """Return True if ``d`` falls on a weekend weekday."""
        require_date(d, "d")
        return d.weekday() in self.weekend

    def is_holiday(self, d: date) -> bool:
        """Return True if ``d`` is an explicit holiday (weekends not included)."""
        require_date(d, "d")
        return d in self.holidays

    def is_business_day(self, d: date) -> bool:
        """Return True if ``d`` is neither a weekend nor a holiday."""
        require_date(d, "d")
        return d.weekday() not in self.weekend and d not in self.holidays

    def _following(self, d: date) -> date:
        while not self.is_business_day(d):
            d += _ONE_DAY
        return d

    def _preceding(self, d: date) -> date:
        while not self.is_business_day(d):
            d -= _ONE_DAY
        return d

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Roll ``d`` to a business day under ``convention``.

        UNADJUSTED: return ``d`` unchanged, even if it is not a business day.
        FOLLOWING: first business day on or after ``d``.
        MODIFIED_FOLLOWING: FOLLOWING, unless that crosses into the next month,
            in which case PRECEDING.
        PRECEDING: last business day on or before ``d``.

        Raises:
            ConventionError: if ``convention`` is not a ``BusinessDayConvention``.
        """
        require_date(d, "d")
        if not isinstance(convention, BusinessDayConvention):
            raise ConventionError(
                f"convention must be a BusinessDayConvention (use .parse for strings), got {convention!r}"
            )
        if convention is BusinessDayConvention.UNADJUSTED:
            return d
        if convention is BusinessDayConvention.FOLLOWING:
            return self._following(d)
        if convention is BusinessDayConvention.PRECEDING:
            return self._preceding(d)
        rolled = self._following(d)
        return rolled if rolled.month == d.month else self._preceding(d)

    def adjust_many(self, dates: Iterable[date], convention: BusinessDayConvention) -> tuple[date, ...]:
        """``adjust`` applied to every date, with the convention validated once (schedule
        generation rolls hundreds of dates per bond; this is its hot loop).

        Raises:
            ConventionError: if ``convention`` is not a ``BusinessDayConvention``.
            ValidationError: if any element is not a ``date``.
        """
        if not isinstance(convention, BusinessDayConvention):
            raise ConventionError(
                f"convention must be a BusinessDayConvention (use .parse for strings), got {convention!r}"
            )
        dates = tuple(require_date(d, "d") for d in dates)
        if convention is BusinessDayConvention.UNADJUSTED:
            return dates
        weekend, holidays = self.weekend, self.holidays

        def roll(d: date, step: timedelta) -> date:
            while d.weekday() in weekend or d in holidays:
                d += step
            return d

        out = []
        for d in dates:
            if convention is BusinessDayConvention.PRECEDING:
                out.append(roll(d, -_ONE_DAY))
                continue
            rolled = roll(d, _ONE_DAY)
            if convention is BusinessDayConvention.MODIFIED_FOLLOWING and rolled.month != d.month:
                rolled = roll(d, -_ONE_DAY)
            out.append(rolled)
        return tuple(out)

    def add_business_days(self, d: date, n: int) -> date:
        """Return the date ``n`` business days after ``d`` (``n >= 0``).

        ``n == 0`` returns ``d`` unchanged. ``d`` itself need not be a business day;
        each step moves to the next business day strictly after the current date.
        This is how T+n settlement is computed.
        """
        require_date(d, "d")
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValidationError(f"n must be a non-negative int, got {n!r}")
        for _ in range(n):
            d = self._following(d + _ONE_DAY)
        return d


WEEKENDS_ONLY = HolidayCalendar()
"""Default calendar: Saturday/Sunday weekends, no holidays."""
