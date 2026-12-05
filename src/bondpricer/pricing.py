"""Scalar reference pricer: dirty/clean price from yield under STREET or XIRR conventions.

Both conventions reduce to one form over the cash flows remaining after settlement:

    P_dirty(y) = sum_j  a_j * (1 + y/m) ** (-t_j)

STREET (ICMA street convention): m = coupon frequency, t_j in coupon periods,
    t_j = w + (j - i), where w is the fraction of the current period left from settlement
    to the next coupon, measured in the bond's own day count. For an odd first period, w
    is measured against the notional regular period(s) it overlaps, so a long first
    period can have w > 1. Dates are unadjusted (street convention ignores holidays).
XIRR (SEBI convention for Indian corporate bonds): m = 1, t_j = ACT/365 years from settlement
    to the ACTUAL (business-day-adjusted) payment date.

``CashFlowProfile`` holds the (a_j, t_j, m) triplet once, so the solver and risk code can
re-price many times without rebuilding schedules. Sums use ``math.fsum`` (exactly rounded,
order-independent) and powers use ``exp(-t * log1p(y/m))`` for accuracy near y = 0.
"""

import math
from dataclasses import dataclass
from datetime import date

from bondpricer.accrued import SettlementState, settlement_state
from bondpricer.bond import FixedRateBond
from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.cashflows import period_flows
from bondpricer.daycount import year_fraction
from bondpricer.enums import DayCount, YieldMethod
from bondpricer.errors import ValidationError
from bondpricer.schedule import Schedule
from bondpricer.validation import require_finite

XIRR_DAYS_PER_YEAR = 365.0


@dataclass(frozen=True, slots=True)
class CashFlowProfile:
    """Remaining cash flows seen from settlement, ready for discounting.

    Attributes:
        amounts: Cash amounts per 100 face (all > 0; zero flows are dropped).
        times: Discount exponents ``t_j`` (periods for STREET, years for XIRR, 1 for SIMPLE), all >= 0.
        periods_per_year: Compounding frequency ``m`` (> 0): the coupon frequency for STREET,
            1 for XIRR, and ``365 / days`` for SIMPLE (not an integer in general).
        accrued: Accrued interest per 100 face at settlement.
        settlement: Settlement date.
        ex_coupon: Whether the next coupon was excluded (ex-coupon settlement).
    """

    amounts: tuple[float, ...]
    times: tuple[float, ...]
    periods_per_year: float
    accrued: float
    settlement: date
    ex_coupon: bool

    def __post_init__(self) -> None:
        """Validate the profile is non-empty, aligned, and finite."""
        if not self.amounts or len(self.amounts) != len(self.times):
            raise ValidationError("profile needs at least one cash flow and one time per amount")
        if any(not math.isfinite(a) or a <= 0.0 for a in self.amounts):
            raise ValidationError("profile amounts must be finite and > 0")
        if any(not math.isfinite(t) or t < 0.0 for t in self.times):
            raise ValidationError("profile times must be finite and >= 0")
        m = self.periods_per_year
        if isinstance(m, bool) or not isinstance(m, (int, float)) or not (math.isfinite(m) and m > 0):
            raise ValidationError(f"periods_per_year must be a finite number > 0, got {m!r}")

    @property
    def min_yield(self) -> float:
        """Exclusive lower bound on the yield: ``1 + y/m`` must stay positive."""
        return -float(self.periods_per_year)


def _period_units_to_end(day_count: DayCount, schedule: Schedule, i: int, settlement: date) -> float:
    """Fraction of regular coupon periods from ``settlement`` to the end of period ``i``.

    Sums, over the notional regular periods covering period ``i``, the share of each that lies
    after settlement, each share measured in the bond's day count (ACT/ACT-ICMA uses actual
    days, which is what its year fraction reduces to within one reference period).
    """
    _, end = schedule.period(i)
    dc = DayCount.ACT_365F if day_count is DayCount.ACT_ACT_ICMA else day_count
    parts = []
    for ref_start, ref_end in schedule.reference_periods(i):
        a, b = max(settlement, ref_start), min(end, ref_end)
        if a < b:
            parts.append(year_fraction(dc, a, b) / year_fraction(dc, ref_start, ref_end))
    return math.fsum(parts)


@dataclass(frozen=True, slots=True)
class RemainingFlow:
    """A cash flow the buyer at settlement will receive.

    Attributes:
        offset: Index of the flow counted from the settlement period (0 = next coupon date).
        pay_date: Business-day-adjusted payment date.
        amount: Cash per 100 face (> 0); the next coupon is excluded when ex-coupon.
    """

    offset: int
    pay_date: date
    amount: float


def remaining_flows(
    bond: FixedRateBond, schedule: Schedule, settlement: date
) -> tuple[SettlementState, list[RemainingFlow]]:
    """Return the settlement state and the positive cash flows still owed to a buyer.

    Raises:
        ValidationError: settlement outside ``[issue, maturity)``.
    """
    state = settlement_state(bond, schedule, settlement)
    out: list[RemainingFlow] = []
    for offset, (_, _, pay_date, _, coupon, principal) in enumerate(
        period_flows(bond, schedule, start=state.period_index)          # periods i, i+1, ...
    ):
        amount = (0.0 if (offset == 0 and state.ex_coupon) else coupon) + principal
        if amount > 0.0:
            out.append(RemainingFlow(offset, pay_date, amount))
    return state, out


def check_paid_after(bond: FixedRateBond, flows: list[RemainingFlow], settlement: date) -> None:
    """Raise if business-day adjustment moved an owed cash flow before settlement."""
    for f in flows:
        if f.pay_date < settlement:
            raise ValidationError(
                f"bond {bond.bond_id!r}: cash flow paid on {f.pay_date} (after business-day "
                f"adjustment) is before settlement {settlement}"
            )


def build_profile(
    bond: FixedRateBond,
    settlement: date,
    calendar: HolidayCalendar = WEEKENDS_ONLY,
) -> CashFlowProfile:
    """Build the discounting profile of ``bond`` at ``settlement`` under its ``yield_method``.

    Raises:
        ValidationError: settlement outside ``[issue, maturity)``, or (XIRR) an included cash
            flow is paid before settlement because of business-day adjustment.
    """
    schedule = bond.schedule(calendar)
    state, flows = remaining_flows(bond, schedule, settlement)
    return profile_from_flows(bond, schedule, state, flows)


def profile_from_flows(
    bond: FixedRateBond, schedule: Schedule, state: SettlementState, flows: list[RemainingFlow]
) -> CashFlowProfile:
    """Build the discounting profile from ``remaining_flows`` output (lets callers that also
    price off a curve compute the flows once).

    Raises:
        ValidationError: (XIRR, SIMPLE) an included cash flow is paid before settlement;
            (SIMPLE) more than one remaining cash flow, or payment on the settlement date.
    """
    settlement = state.settlement
    amounts = tuple(f.amount for f in flows)
    m: float
    if bond.yield_method is YieldMethod.STREET:
        m = int(bond.frequency)
        w = _period_units_to_end(bond.day_count, schedule, state.period_index, settlement)
        times = tuple(w + f.offset for f in flows)
    elif bond.yield_method is YieldMethod.XIRR:
        m = 1
        check_paid_after(bond, flows, settlement)
        times = tuple((f.pay_date - settlement).days / XIRR_DAYS_PER_YEAR for f in flows)
    else:
        # SIMPLE (RBI T-bill / money-market): P = A / (1 + y d / 365), d = actual days from
        # settlement to the business-day-adjusted payment date. That is the general form
        # A (1 + y/m)^-t with t = 1 and m = 365 / d, so the solver, risk and batch engines apply
        # unchanged (Macaulay duration = 1/m = d/365 years, as it should be).
        # ASSUMPTION (flagged to the user): days run to the actual (adjusted) payment date and
        # the year is 365 days, leap or not, as in the RBI formula.
        check_paid_after(bond, flows, settlement)
        if len(flows) != 1:
            raise ValidationError(
                f"bond {bond.bond_id!r}: SIMPLE (money-market) yield needs exactly one remaining cash "
                f"flow at settlement {settlement}, got {len(flows)}; use STREET or XIRR"
            )
        days = (flows[0].pay_date - settlement).days
        if days < 1:
            raise ValidationError(f"bond {bond.bond_id!r}: SIMPLE yield needs the payment after settlement")
        m = XIRR_DAYS_PER_YEAR / days
        times = (1.0,)
    return CashFlowProfile(amounts, times, m, state.accrued, settlement, state.ex_coupon)


def _log_growth(profile: CashFlowProfile, ytm: float) -> float:
    """Return ``log(1 + y/m)`` after validating ``y``."""
    y = require_finite(ytm, "ytm")
    if y <= profile.min_yield:
        raise ValidationError(
            f"ytm {y!r} must be > {profile.min_yield} (1 + y/{profile.periods_per_year} must be positive)"
        )
    return math.log1p(y / profile.periods_per_year)


def price_moments(profile: CashFlowProfile, ytm: float) -> tuple[float, float, float]:
    """Return ``(P, S1, S2)`` with ``v = 1/(1+y/m)``:

        P  = sum a_j v^t_j                 (dirty price)
        S1 = sum a_j t_j v^t_j
        S2 = sum a_j t_j (t_j + 1) v^t_j

    so that dP/dy = -S1 / (m (1+y/m)) and d2P/dy2 = S2 / (m (1+y/m))^2.

    Raises:
        ValidationError: invalid ytm. OverflowError: ytm so close to -m that v^t overflows.
    """
    lg = _log_growth(profile, ytm)
    pv = [a * math.exp(-t * lg) for a, t in zip(profile.amounts, profile.times)]
    s1 = [p * t for p, t in zip(pv, profile.times)]
    s2 = [p * t * (t + 1.0) for p, t in zip(pv, profile.times)]
    return math.fsum(pv), math.fsum(s1), math.fsum(s2)


def dirty_price(profile: CashFlowProfile, ytm: float) -> float:
    """Dirty price per 100 face of ``profile`` at yield ``ytm``."""
    lg = _log_growth(profile, ytm)
    return math.fsum(a * math.exp(-t * lg) for a, t in zip(profile.amounts, profile.times))


def dirty_price_from_yield(
    bond: FixedRateBond, settlement: date, ytm: float, calendar: HolidayCalendar = WEEKENDS_ONLY
) -> float:
    """Dirty (full) price per 100 face at ``settlement`` for yield ``ytm`` (bond's yield method)."""
    return dirty_price(build_profile(bond, settlement, calendar), ytm)


def clean_price_from_yield(
    bond: FixedRateBond, settlement: date, ytm: float, calendar: HolidayCalendar = WEEKENDS_ONLY
) -> float:
    """Clean price per 100 face: dirty price minus accrued interest."""
    profile = build_profile(bond, settlement, calendar)
    return dirty_price(profile, ytm) - profile.accrued
