"""Turn a term sheet plus its schedule into dated cash flows per 100 face.

ASSUMPTION (flagged to the user): every coupon is ``rate * year_fraction(day count)``,
for regular and irregular periods alike. Under 30/360 and ACT/ACT-ICMA a regular coupon is
therefore exactly ``rate / frequency``; under ACT/365F (Indian corporate bonds) it varies
with the actual number of days in the period, matching interest-on-actual-days practice.
"""

from __future__ import annotations

import math
from datetime import date
from typing import TYPE_CHECKING

from bondpricer.daycount import act_act_icma, year_fraction
from bondpricer.enums import DayCount
from bondpricer.errors import ValidationError
from bondpricer.models import CashFlow
from bondpricer.schedule import Schedule
from bondpricer.validation import require_int_in_range

if TYPE_CHECKING:  # avoid an import cycle: bond.py imports this module
    from bondpricer.bond import FixedRateBond


def period_fraction(day_count: DayCount, schedule: Schedule, i: int, start: date, end: date) -> float:
    """Year fraction of ``[start, end]``, a sub-interval of schedule period ``i``.

    For ACT/ACT-ICMA the interval is split across the period's notional reference periods
    (needed for stubs); other conventions measure ``[start, end]`` directly. Used both for
    full coupon periods and, later, for accrued interest up to settlement.

    Raises:
        ValidationError: if ``[start, end]`` is not inside period ``i``.
    """
    p_start, p_end = schedule.period(i)
    if not p_start <= start <= end <= p_end:
        raise ValidationError(f"[{start}, {end}] is not inside period {i} [{p_start}, {p_end}]")
    if day_count is not DayCount.ACT_ACT_ICMA:
        return year_fraction(day_count, start, end)
    parts = []
    for ref_start, ref_end in schedule.reference_periods(i):
        s, e = max(start, ref_start), min(end, ref_end)
        if s < e:
            parts.append(act_act_icma(s, e, ref_start, ref_end, schedule.frequency))
    return math.fsum(parts)


def build_cashflows(bond: FixedRateBond, schedule: Schedule, start: int = 0) -> list[CashFlow]:
    """Return one CashFlow per coupon period from period ``start`` on; the last also carries
    the redemption amount. ``start`` lets pricing skip periods already paid before settlement.

    Raises:
        ValidationError: if ``schedule`` does not span the bond's issue..maturity, or ``start``
            is not a period index.
    """
    require_int_in_range(start, "start", 0, schedule.n_periods - 1)
    if schedule.issue_date != bond.issue_date or schedule.maturity_date != bond.maturity_date:
        raise ValidationError(
            f"bond {bond.bond_id!r}: schedule {schedule.issue_date}..{schedule.maturity_date} does "
            f"not match term sheet {bond.issue_date}..{bond.maturity_date}"
        )
    coupon_per_year = 100.0 * bond.coupon_rate
    last = schedule.n_periods - 1
    flows: list[CashFlow] = []
    for i in range(start, schedule.n_periods):
        a_start, end = schedule.period(i)
        frac = period_fraction(bond.day_count, schedule, i, a_start, end)
        flows.append(
            CashFlow(
                accrual_start=a_start,
                accrual_end=end,
                pay_date=schedule.payment_dates[i],
                accrual_fraction=frac,
                coupon=coupon_per_year * frac,
                principal=bond.redemption_pct if i == last else 0.0,
            )
        )
    return flows
