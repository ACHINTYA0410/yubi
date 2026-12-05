"""Yield from price: bracketed Newton-Raphson with a Brent fallback.

Dirty price is strictly decreasing in yield (all remaining cash flows are positive and paid
at or after settlement), tends to +inf as y -> -m and to 0 as y -> +inf, so any positive
dirty price has exactly one yield. The solver:

1. Finds a bracket ``[lo, hi]`` with ``P(lo) >= target >= P(hi)``; failure means no solution.
2. Runs Newton from a closed-form guess, shrinking the bracket after every evaluation. If an
   iterate leaves the bracket, the derivative is unusable, or Newton stalls or runs out of
   iterations, it falls back to ``scipy.optimize.brentq`` on the current bracket.

Price tolerance: ``max(tol, 16 * eps * target)``. The second term (3.6e-13 at a price of 100)
only matters for very high prices, where 1e-12 is below the float rounding of a price
near 100-300 and could never be met.
"""

import math
import sys
from dataclasses import dataclass
from datetime import date

from scipy.optimize import brentq

from bondpricer.bond import FixedRateBond
from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.errors import ConvergenceError, ValidationError
from bondpricer.pricing import CashFlowProfile, build_profile, dirty_price, price_moments
from bondpricer.validation import require_finite, require_int_in_range

DEFAULT_PRICE_TOL = 1e-12
DEFAULT_MAX_NEWTON_ITER = 50
MAX_YIELD = 1e6           # 100,000,000%: beyond this we declare "no solution"
_EPS = sys.float_info.epsilon


@dataclass(frozen=True, slots=True)
class SolveResult:
    """Outcome of a yield solve.

    Attributes:
        ytm: Solved yield (decimal, bond's yield convention).
        iterations: Newton iterations used (Brent's iterations are added if it ran).
        method: ``"newton"`` or ``"brent"``.
        residual: ``P(ytm) - target`` at the returned yield.
    """

    ytm: float
    iterations: int
    method: str
    residual: float


def _safe_price(profile: CashFlowProfile, y: float) -> float:
    """Dirty price, mapping float overflow (y very close to -m) to +inf."""
    try:
        return dirty_price(profile, y)
    except OverflowError:
        return math.inf


def find_bracket(profile: CashFlowProfile, target: float) -> tuple[float, float]:
    """Return ``(lo, hi)`` with ``P(lo) >= target >= P(hi)``, both prices finite.

    Raises:
        ConvergenceError: if no yield in ``(-m, MAX_YIELD]`` reproduces ``target``.
    """
    hi = 1.0
    while _safe_price(profile, hi) > target:
        hi *= 2.0
        if hi > MAX_YIELD:
            raise ConvergenceError(
                f"no yield solution: dirty price {target!r} is below the price at a "
                f"{MAX_YIELD:.0e} yield"
            )
    m = profile.periods_per_year
    for k in range(0, 52):
        lo = -m * (1.0 - 2.0 ** -k)          # 0, -m/2, -3m/4, ... approaching -m
        p = _safe_price(profile, lo)
        if p >= target:
            if math.isinf(p):
                raise ConvergenceError(
                    f"no representable yield: dirty price {target!r} implies a yield within "
                    f"float precision of {-m}"
                )
            return lo, hi
    raise ConvergenceError(f"no yield solution: dirty price {target!r} is above every attainable price")


def _initial_guess(profile: CashFlowProfile, target: float) -> float:
    """Yield that would reproduce ``target`` if all cash were paid at the last date."""
    m = profile.periods_per_year
    t_last = profile.times[-1]
    if t_last <= 0.0:
        return 0.0
    try:
        return m * ((math.fsum(profile.amounts) / target) ** (1.0 / t_last) - 1.0)
    except OverflowError:
        return 0.0


def solve_yield(
    profile: CashFlowProfile,
    target_dirty: float,
    *,
    tol: float = DEFAULT_PRICE_TOL,
    max_newton_iter: int = DEFAULT_MAX_NEWTON_ITER,
) -> SolveResult:
    """Find ``y`` with ``P_dirty(y) == target_dirty`` to within the price tolerance.

    Raises:
        ValidationError: non-positive or non-finite target, bad tolerance/iteration count.
        ConvergenceError: no solution exists, or neither method meets the tolerance.
    """
    target = require_finite(target_dirty, "target dirty price")
    if target <= 0.0:
        raise ValidationError(
            f"dirty price must be > 0 to have a yield, got {target!r} "
            "(clean price + accrued; accrued is negative ex-coupon)"
        )
    tol = require_finite(tol, "tol")
    if tol <= 0.0:
        raise ValidationError(f"tol must be > 0, got {tol!r}")
    require_int_in_range(max_newton_iter, "max_newton_iter", 0, 10_000)
    tol_eff = max(tol, 16.0 * _EPS * target)
    lo, hi = find_bracket(profile, target)
    m = profile.periods_per_year

    y = min(max(_initial_guess(profile, target), lo), hi)
    for it in range(1, max_newton_iter + 1):
        p, s1, _ = price_moments(profile, y)
        r = p - target
        if abs(r) <= tol_eff:
            return SolveResult(y, it, "newton", r)
        if r > 0.0:
            lo = max(lo, y)      # price too high -> yield must be higher
        else:
            hi = min(hi, y)
        slope = -s1 / (m * (1.0 + y / m))
        if not slope < 0.0:      # also catches NaN
            break
        y_next = y - r / slope
        if not lo <= y_next <= hi or y_next == y:
            break
        y = y_next
    else:
        it = max_newton_iter

    y, info = brentq(
        lambda x: dirty_price(profile, x) - target, lo, hi,
        xtol=1e-15, rtol=4.0 * _EPS, maxiter=500, full_output=True, disp=False,
    )
    r = dirty_price(profile, y) - target
    if not info.converged or abs(r) > tol_eff:
        raise ConvergenceError(
            f"yield solve failed: residual {r!r} exceeds tolerance {tol_eff!r} "
            f"after Newton ({it} it) and Brent ({info.iterations} it, flag={info.flag!r})"
        )
    return SolveResult(float(y), it + info.iterations, "brent", r)


def yield_from_price(
    bond: FixedRateBond,
    settlement: date,
    clean_price: float,
    calendar: HolidayCalendar = WEEKENDS_ONLY,
    *,
    tol: float = DEFAULT_PRICE_TOL,
    max_newton_iter: int = DEFAULT_MAX_NEWTON_ITER,
) -> float:
    """Yield (bond's yield convention) implied by a clean price per 100 face at ``settlement``."""
    clean = require_finite(clean_price, "clean_price")
    profile = build_profile(bond, settlement, calendar)
    return solve_yield(profile, clean + profile.accrued, tol=tol, max_newton_iter=max_newton_iter).ytm
