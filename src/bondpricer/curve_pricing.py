"""Price a bond off a zero curve, and solve for its Z-spread.

Dirty price at settlement ``s`` (forward-valued from the curve date to settlement):

    P_dirty(z) = sum_j CF_j * DF(t_j) / DF(t_s) * exp(-z * (t_j - t_s))

where ``t`` is ACT/365F years from the curve valuation date to the ACTUAL (adjusted) payment
date, and ``z`` is the Z-spread.

ASSUMPTIONS (flagged to the user):
  * The Z-spread is a continuously compounded parallel shift of the zero curve.
  * The cash flows are exactly the ones a buyer at settlement receives, with the ex-coupon
    rule applied, consistent with yield pricing.
  * Settlement defaults to curve date + ``bond.settlement_days`` business days.
  * ``market_price`` is a CLEAN price per 100 face, as in quotes.
"""

import math
import sys
from dataclasses import dataclass
from datetime import date

from scipy.optimize import brentq

from bondpricer.accrued import settlement_from_trade
from bondpricer.bond import FixedRateBond
from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.curve import ZeroCurve, year_offset
from bondpricer.errors import ConvergenceError, ValidationError
from bondpricer.accrued import SettlementState
from bondpricer.pricing import RemainingFlow, check_paid_after, remaining_flows
from bondpricer.validation import require_finite

MAX_ABS_SPREAD = 10.0     # +/-1000%: beyond this we declare "no solution"
_EPS = sys.float_info.epsilon


@dataclass(frozen=True, slots=True)
class CurvePrice:
    """Curve-implied price per 100 face."""

    settlement: date
    dirty_price: float
    clean_price: float
    accrued: float
    z_spread: float


@dataclass(frozen=True, slots=True)
class SpreadProfile:
    """Flows pre-discounted on the curve: ``P(z) = sum a_j exp(-z tau_j)`` (dirty, per 100).

    Build once per bond with ``spread_profile`` and reuse it for the curve price
    (``price(0) - accrued``) and any number of Z-spread solves.
    """

    amounts: tuple[float, ...]   # CF_j * DF(t_j) / DF(t_s)
    taus: tuple[float, ...]      # t_j - t_s >= 0
    accrued: float
    settlement: date

    def price(self, z: float) -> float:
        return math.fsum(a * math.exp(-z * t) for a, t in zip(self.amounts, self.taus))

    def slope(self, z: float) -> float:
        return -math.fsum(a * t * math.exp(-z * t) for a, t in zip(self.amounts, self.taus))


def spread_profile(
    bond: FixedRateBond, curve: ZeroCurve, settlement: date | None = None, calendar: HolidayCalendar = WEEKENDS_ONLY
) -> SpreadProfile:
    """Discount ``bond``'s remaining flows on ``curve`` to settlement (default: curve date + T+n).

    Raises:
        ValidationError: not a ZeroCurve, settlement before the curve date or outside the bond's life.
    """
    if not isinstance(curve, ZeroCurve):
        raise ValidationError(f"curve must be a ZeroCurve, got {type(curve).__name__}")
    s = settlement_from_trade(bond, curve.valuation_date, calendar) if settlement is None else settlement
    year_offset(curve.valuation_date, s)              # raises if s < valuation date
    state, flows = remaining_flows(bond, bond.schedule(calendar), s)
    return spread_profile_from_flows(bond, curve, state, flows)


def spread_profile_from_flows(
    bond: FixedRateBond, curve: ZeroCurve, state: SettlementState, flows: list[RemainingFlow]
) -> SpreadProfile:
    """Curve-discount ``remaining_flows`` output (shared with yield pricing by the engine).

    Raises:
        ValidationError: not a ZeroCurve, settlement before the curve date, or a flow paid
            (after business-day adjustment) before settlement.
    """
    if not isinstance(curve, ZeroCurve):
        raise ValidationError(f"curve must be a ZeroCurve, got {type(curve).__name__}")
    s = state.settlement
    t_s = year_offset(curve.valuation_date, s)        # raises if s < valuation date
    check_paid_after(bond, flows, s)
    ldf_s = curve.log_df(t_s)
    amounts, taus = [], []
    for f in flows:
        t = year_offset(curve.valuation_date, f.pay_date)
        amounts.append(f.amount * math.exp(curve.log_df(t) - ldf_s))
        taus.append(t - t_s)
    return SpreadProfile(tuple(amounts), tuple(taus), state.accrued, s)


def price_from_curve(
    bond: FixedRateBond,
    curve: ZeroCurve,
    settlement: date | None = None,
    calendar: HolidayCalendar = WEEKENDS_ONLY,
    *,
    z_spread: float = 0.0,
) -> CurvePrice:
    """Dirty/clean price of ``bond`` discounted on ``curve`` plus a constant ``z_spread``.

    Raises:
        ValidationError: settlement before the curve date, outside the bond's life, or bad spread.
    """
    z = require_finite(z_spread, "z_spread")
    prof = spread_profile(bond, curve, settlement, calendar)
    dirty = prof.price(z)
    return CurvePrice(prof.settlement, dirty, dirty - prof.accrued, prof.accrued, z)


def _bracket(prof: SpreadProfile, target: float) -> tuple[float, float]:
    """Return ``(lo, hi)`` with ``P(lo) >= target >= P(hi)``, both finite."""
    lo, hi = -0.01, 0.01
    while prof.price(hi) > target:
        hi *= 2.0
        if hi > MAX_ABS_SPREAD:
            raise ConvergenceError(f"no Z-spread solution: dirty price {target!r} needs a spread above "
                                   f"{MAX_ABS_SPREAD:.0%}")
    while prof.price(lo) < target:
        lo *= 2.0
        if lo < -MAX_ABS_SPREAD:
            raise ConvergenceError(f"no Z-spread solution: dirty price {target!r} needs a spread below "
                                   f"{-MAX_ABS_SPREAD:.0%}")
    return lo, hi


def z_spread(
    bond: FixedRateBond,
    curve: ZeroCurve,
    market_price: float,
    settlement: date | None = None,
    calendar: HolidayCalendar = WEEKENDS_ONLY,
    *,
    tol: float = 1e-12,
    max_newton_iter: int = 50,
) -> float:
    """Continuously compounded spread ``z`` such that the curve price + z matches ``market_price``.

    ``market_price`` is a clean price per 100 face. See ``z_spread_from_profile``.
    """
    prof = spread_profile(bond, curve, settlement, calendar)
    return z_spread_from_profile(prof, market_price, tol=tol, max_newton_iter=max_newton_iter)


def z_spread_from_profile(
    prof: SpreadProfile, market_price: float, *, tol: float = 1e-12, max_newton_iter: int = 50
) -> float:
    """Z-spread for a clean ``market_price`` on a prepared ``SpreadProfile``.

    Bracketed Newton with a Brent fallback (as for yields); the price tolerance is
    ``max(tol, 16 * eps * dirty)``.

    Raises:
        ValidationError: non-positive implied dirty price or bad inputs.
        ConvergenceError: no spread within +/-1000% reproduces the price.
    """
    clean = require_finite(market_price, "market_price")
    target = clean + prof.accrued
    if target <= 0.0:
        raise ValidationError(f"dirty price must be > 0 for a Z-spread, got {target!r}")
    tol_eff = max(require_finite(tol, "tol"), 16.0 * _EPS * target)
    lo, hi = _bracket(prof, target)
    z = 0.0 if lo <= 0.0 <= hi else 0.5 * (lo + hi)
    for _ in range(max_newton_iter):
        r = prof.price(z) - target
        if abs(r) <= tol_eff:
            return z
        if r > 0.0:
            lo = max(lo, z)
        else:
            hi = min(hi, z)
        slope = prof.slope(z)
        if not slope < 0.0:
            break
        z_next = z - r / slope
        if not lo <= z_next <= hi or z_next == z:
            break
        z = z_next
    z = float(brentq(lambda x: prof.price(x) - target, lo, hi, xtol=1e-15, rtol=4.0 * _EPS, maxiter=500))
    if abs(prof.price(z) - target) > tol_eff:
        raise ConvergenceError(f"Z-spread solve did not reach tolerance {tol_eff!r}")
    return z
