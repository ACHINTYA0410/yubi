"""Settlement-date logic: which coupon period we are in, ex-coupon status, accrued interest.

ASSUMPTIONS (flagged to the user):
  * Settlement exactly ON a coupon date belongs to the NEXT period: accrued is 0 and the
    coupon paid that day goes to the seller.
  * Settlement must satisfy ``issue_date <= settlement < maturity_date``.
  * Ex-coupon: the record date is ``coupon_date - ex_coupon_days`` calendar days. Settlement
    strictly AFTER the record date is ex-coupon: the buyer does not receive the next coupon
    and accrued is negative, ``-rate * yf(settlement, coupon_date)``. Settlement on the record
    date itself is still cum-coupon.
"""

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, timedelta

from bondpricer.bond import FixedRateBond
from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.cashflows import period_fraction
from bondpricer.errors import ValidationError
from bondpricer.schedule import Schedule
from bondpricer.validation import require_date


@dataclass(frozen=True, slots=True)
class SettlementState:
    """Where a settlement date sits in a bond's schedule.

    Attributes:
        settlement: The settlement date.
        period_index: Index ``i`` of the coupon period with ``start_i <= settlement < end_i``.
        ex_coupon: True if the buyer will NOT receive the coupon ending period ``i``.
        accrued: Accrued interest per 100 face (negative when ``ex_coupon``).
    """

    settlement: date
    period_index: int
    ex_coupon: bool
    accrued: float


def locate_period(schedule: Schedule, settlement: date) -> int:
    """Return ``i`` such that ``start_i <= settlement < end_i``.

    Raises:
        ValidationError: if settlement is before issue or on/after maturity.
    """
    require_date(settlement, "settlement")
    if settlement < schedule.issue_date:
        raise ValidationError(f"settlement {settlement} is before issue date {schedule.issue_date}")
    if settlement >= schedule.maturity_date:
        raise ValidationError(
            f"settlement {settlement} is on or after maturity {schedule.maturity_date}; "
            "no cash flows remain"
        )
    return bisect_right(schedule.accrual_dates, settlement) - 1


def record_date(bond: FixedRateBond, coupon_date: date) -> date:
    """Last settlement date that still receives the coupon paid on ``coupon_date``."""
    return coupon_date - timedelta(days=bond.ex_coupon_days)


def settlement_state(bond: FixedRateBond, schedule: Schedule, settlement: date) -> SettlementState:
    """Locate ``settlement`` in ``schedule`` and compute ex-coupon status and accrued interest."""
    i = locate_period(schedule, settlement)
    start, end = schedule.period(i)
    coupon_per_year = 100.0 * bond.coupon_rate
    ex = bond.ex_coupon_days > 0 and settlement > record_date(bond, end)
    if ex:
        accrued = -coupon_per_year * period_fraction(bond.day_count, schedule, i, settlement, end)
    else:
        accrued = coupon_per_year * period_fraction(bond.day_count, schedule, i, start, settlement)
    return SettlementState(settlement, i, ex, accrued + 0.0)  # + 0.0 turns -0.0 into 0.0


def accrued_interest(
    bond: FixedRateBond, settlement: date, calendar: HolidayCalendar = WEEKENDS_ONLY
) -> float:
    """Accrued interest per 100 face at ``settlement`` (negative inside the ex-coupon window)."""
    return settlement_state(bond, bond.schedule(calendar), settlement).accrued


def settlement_from_trade(
    bond: FixedRateBond, trade_date: date, calendar: HolidayCalendar = WEEKENDS_ONLY
) -> date:
    """Settlement date = trade date + ``bond.settlement_days`` business days."""
    return calendar.add_business_days(trade_date, bond.settlement_days)
