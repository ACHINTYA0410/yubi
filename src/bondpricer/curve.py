"""Zero curve: interpolation, rate conversion, and construction from a snapshot.

Representation: node times ``t_i`` (ACT/365F years from the valuation date) and ``ln DF(t_i)``,
with an implicit node ``ln DF(0) = 0``.

Interpolation is linear in ln DF, which is the same as piecewise-constant instantaneous
forward rates between nodes. Why this choice:
  * Discount factors are always positive. Monotone curves stay monotone, and there is none
    of the oscillation that spline interpolation produces.
  * It is local: moving one quote changes only the two adjacent segments. That keeps
    bootstrapping sequential and exact, and keeps risk attribution clean.
  * Every bootstrap instrument is repriced exactly, and a flat zero curve stays exactly flat.
  * It is a closed-form, branch-light computation that vectorises easily and is
    bit-deterministic.
  The cost is forward rates that jump at the nodes. That is acceptable for pricing and
  spread work, but not for products that are sensitive to the shape of forward rates.

Extrapolation is a FLAT ZERO RATE at both ends. Before the first node the zero rate equals
the first node's (this falls out of interpolating from ln DF(0) = 0). Beyond the last node
it equals the last node's. Discount factors therefore stay positive and finite at any
horizon, and no trend from the last segment is projected into a region with no data.

ASSUMPTIONS (flagged to the user):
  * Curve time is ACT/365F from the valuation date, to the actual (adjusted) payment date.
  * ZERO snapshot rates are compounded at ``zero_compounding`` (default ANNUAL, which matches
    the SEBI XIRR yield convention); ``None`` means continuous compounding.
  * PAR snapshot rates are yields of spot-starting bullet bonds priced at 100, issued on the
    valuation date, with ``par_frequency`` coupons (default semi-annual) and ``par_day_count``
    (default 30/360, i.e. G-Sec style), and unadjusted payment dates. Par yields must be >= 0
    because a negative coupon is not a valid term sheet.
"""

import math
from bisect import bisect_left
from dataclasses import dataclass
from datetime import date

from scipy.optimize import brentq

from bondpricer.bond import FixedRateBond
from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, RateType
from bondpricer.errors import DataError, ValidationError
from bondpricer.marketdata import CurveQuote, MarketSnapshot
from bondpricer.validation import require_date, require_finite

DAYS_PER_YEAR = 365.0
PAR_PRICE = 100.0


def year_offset(valuation: date, d: date) -> float:
    """ACT/365F years from ``valuation`` to ``d`` (``d >= valuation``)."""
    require_date(d, "date")
    days = (d - valuation).days
    if days < 0:
        raise ValidationError(f"date {d} is before the curve valuation date {valuation}")
    return days / DAYS_PER_YEAR


def to_continuous(rate: float, compounding: Frequency | None) -> float:
    """Convert a rate compounded ``compounding`` times a year (None = continuous) to continuous."""
    r = require_finite(rate, "rate")
    if compounding is None:
        return r
    m = int(compounding)
    if 1.0 + r / m <= 0.0:
        raise ValidationError(f"rate {r!r} with {compounding.name} compounding needs 1 + r/{m} > 0")
    return m * math.log1p(r / m)


def from_continuous(rate: float, compounding: Frequency | None) -> float:
    """Inverse of ``to_continuous``."""
    r = require_finite(rate, "rate")
    if compounding is None:
        return r
    m = int(compounding)
    return m * math.expm1(r / m)


@dataclass(frozen=True, slots=True)
class ZeroCurve:
    """Discount curve with linear-in-ln DF interpolation and flat-zero extrapolation.

    Attributes:
        valuation_date: Date with DF = 1.
        times: Node times in ACT/365F years, strictly increasing, > 0.
        log_dfs: ``ln DF`` at each node (finite).
    """

    valuation_date: date
    times: tuple[float, ...]
    log_dfs: tuple[float, ...]

    def __post_init__(self) -> None:
        """Validate the node arrays."""
        require_date(self.valuation_date, "valuation_date")
        if not self.times or len(self.times) != len(self.log_dfs):
            raise ValidationError("curve needs >= 1 node and one ln DF per node time")
        prev = 0.0
        for t, ldf in zip(self.times, self.log_dfs):
            if not (math.isfinite(t) and math.isfinite(ldf)):
                raise ValidationError(f"curve node ({t!r}, {ldf!r}) is not finite")
            if t <= prev:
                raise ValidationError(f"curve node times must be > 0 and strictly increasing, got {t!r} after {prev!r}")
            prev = t

    @classmethod
    def flat(cls, valuation_date: date, rate: float, compounding: Frequency | None = Frequency.ANNUAL) -> "ZeroCurve":
        """A curve with the same zero ``rate`` at every horizon."""
        return cls(valuation_date, (1.0,), (-to_continuous(rate, compounding),))

    @classmethod
    def from_zero_rates(
        cls,
        valuation_date: date,
        times: tuple[float, ...],
        rates: tuple[float, ...],
        compounding: Frequency | None = Frequency.ANNUAL,
    ) -> "ZeroCurve":
        """Build from zero rates (compounded ``compounding``) at node times."""
        if len(times) != len(rates):
            raise ValidationError("times and rates must have the same length")
        return cls(valuation_date, tuple(times),
                   tuple(-to_continuous(r, compounding) * t for t, r in zip(times, rates)))

    def log_df(self, t: float) -> float:
        """``ln DF(t)`` for ``t >= 0`` years."""
        t = require_finite(t, "t")
        if t < 0.0:
            raise ValidationError(f"curve time must be >= 0, got {t!r}")
        times, ldfs = self.times, self.log_dfs
        if t <= times[0]:
            return ldfs[0] * (t / times[0])          # flat zero = first node's rate
        if t >= times[-1]:
            return ldfs[-1] * (t / times[-1])        # flat zero = last node's rate
        j = bisect_left(times, t)                    # times[j-1] < t <= times[j]
        t0, t1 = times[j - 1], times[j]
        w = (t - t0) / (t1 - t0)
        return ldfs[j - 1] + w * (ldfs[j] - ldfs[j - 1])

    def df(self, t: float) -> float:
        """Discount factor at ``t`` years."""
        return math.exp(self.log_df(t))

    def df_at(self, d: date) -> float:
        """Discount factor at date ``d`` (on or after valuation)."""
        return self.df(year_offset(self.valuation_date, d))

    def zero_rate(self, t: float, compounding: Frequency | None = None) -> float:
        """Zero rate at ``t`` years (continuous by default). At ``t = 0`` returns the short rate."""
        t = require_finite(t, "t")
        cont = -self.log_dfs[0] / self.times[0] if t == 0.0 else -self.log_df(t) / t
        return from_continuous(cont, compounding)

    def forward_rates(self) -> tuple[float, ...]:
        """Continuously compounded forward rate on each segment ``(t_{i-1}, t_i]`` (t_{-1} = 0)."""
        out, t_prev, l_prev = [], 0.0, 0.0
        for t, ldf in zip(self.times, self.log_dfs):
            out.append(-(ldf - l_prev) / (t - t_prev))
            t_prev, l_prev = t, ldf
        return tuple(out)


def par_bond(
    valuation_date: date,
    quote: CurveQuote,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
    day_count: DayCount = DayCount.THIRTY_360,
) -> FixedRateBond:
    """The spot-starting par bond a PAR quote represents."""
    if quote.rate < 0.0:
        raise DataError(f"par yield for {quote.tenor} is negative ({quote.rate!r}); cannot bootstrap")
    return FixedRateBond(
        bond_id=f"PAR-{quote.tenor}",
        issue_date=valuation_date,
        maturity_date=quote.maturity,
        coupon_rate=quote.rate,
        frequency=frequency,
        day_count=day_count,
        business_day=BusinessDayConvention.UNADJUSTED,
    )


def _bootstrap_node(
    valuation: date, times: list[float], ldfs: list[float], flows: list[tuple[float, float]], t_node: float
) -> float:
    """Solve ln DF at ``t_node`` so that the flows ``(t, amount)`` are worth exactly 100."""
    def pv_minus_par(x: float) -> float:
        curve = ZeroCurve(valuation, (*times, t_node), (*ldfs, x))
        return math.fsum(a * curve.df(t) for t, a in flows) - PAR_PRICE

    lo, hi = -2.0 * t_node, 0.5 * t_node          # zero rates from +200% to -50%
    if pv_minus_par(lo) > 0.0 or pv_minus_par(hi) < 0.0:
        raise DataError(f"no discount factor at t={t_node:.6f}y reprices the par bond to 100")
    return float(brentq(pv_minus_par, lo, hi, xtol=1e-15, rtol=4.0 * 2.220446049250313e-16, maxiter=500))


def bootstrap_par(
    snapshot: MarketSnapshot,
    *,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
    day_count: DayCount = DayCount.THIRTY_360,
) -> ZeroCurve:
    """Bootstrap a zero curve so each PAR quote's bond prices at exactly 100.

    Nodes are added in maturity order. Each new ln DF is solved with Brent; earlier nodes stay
    fixed, which is exact because interpolation is local.
    """
    if snapshot.rate_type is not RateType.PAR:
        raise DataError(f"bootstrap_par needs a PAR snapshot, got {snapshot.rate_type.value}")
    val = snapshot.valuation_date
    times: list[float] = []
    ldfs: list[float] = []
    for q in snapshot.quotes:
        bond = par_bond(val, q, frequency, day_count)
        flows = [(year_offset(val, cf.pay_date), cf.amount) for cf in bond.cashflows()]
        t_node = year_offset(val, q.maturity)
        ldfs.append(_bootstrap_node(val, times, ldfs, flows, t_node))
        times.append(t_node)
    return ZeroCurve(val, tuple(times), tuple(ldfs))


def build_curve(
    snapshot: MarketSnapshot,
    *,
    zero_compounding: Frequency | None = Frequency.ANNUAL,
    par_frequency: Frequency = Frequency.SEMI_ANNUAL,
    par_day_count: DayCount = DayCount.THIRTY_360,
) -> ZeroCurve:
    """Build a zero curve from a ZERO snapshot (direct) or a PAR snapshot (bootstrap)."""
    if snapshot.rate_type is RateType.PAR:
        return bootstrap_par(snapshot, frequency=par_frequency, day_count=par_day_count)
    val = snapshot.valuation_date
    times = tuple(year_offset(val, q.maturity) for q in snapshot.quotes)
    return ZeroCurve.from_zero_rates(val, times, tuple(q.rate for q in snapshot.quotes), zero_compounding)
