"""Price sensitivities with respect to the bond's own yield (yield convention of the bond).

All measures are on the DIRTY price P (what changes when yield moves; accrued does not),
per 100 face, with m = compounding frequency (coupon frequency for STREET, 1 for XIRR):

    Macaulay duration D_mac = sum (t_j / m) a_j v^t_j / P          [years]
    Modified duration D_mod = -(1/P) dP/dy = D_mac / (1 + y/m)       [years]
    Convexity         C     =  (1/P) d2P/dy2                         [years^2]
    DV01                    = -dP/dy * 0.0001                        [price per 100 face per 1bp; > 0]
    DV01 (finite diff.)     = (P(y - 1bp) - P(y + 1bp)) / 2          [cross-check of the analytic DV01]
    Elasticity        E     = (dP/P) / (dy/y) = dP/dy * y / P = -D_mod * y   [dimensionless]

Elasticity interpretation: the percentage change in (dirty) price per 1% RELATIVE change in
the yield level (e.g. y moving from 7.00% to 7.07%), not per 1 percentage point. It is 0 at
y = 0 and changes sign for negative yields.
"""

import math
from dataclasses import dataclass, fields
from datetime import date

from bondpricer.bond import FixedRateBond
from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.errors import ValidationError
from bondpricer.pricing import CashFlowProfile, build_profile, dirty_price, price_moments

ONE_BP = 1e-4


@dataclass(frozen=True, slots=True)
class RiskMetrics:
    """Price and sensitivities at one yield. Prices and DV01 are per 100 face."""

    ytm: float
    dirty_price: float
    clean_price: float
    accrued: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    dv01_fd: float
    elasticity: float


def not_representable(ytm: float) -> ValidationError:
    """The error for a yield whose price or risk measures do not fit in a float (shared with
    the batch engine so both report identical messages)."""
    why = "too close to -m" if ytm < 0.0 else "too large"
    return ValidationError(f"price/risk at ytm {ytm!r} is not representable as a float: yield is {why}")


def _risk(profile: CashFlowProfile, ytm: float) -> RiskMetrics:
    p, s1, s2 = price_moments(profile, ytm)
    p_dn, p_up = dirty_price(profile, ytm - ONE_BP), dirty_price(profile, ytm + ONE_BP)
    m = float(profile.periods_per_year)
    growth = 1.0 + ytm / m
    convexity_den = (m * growth) ** 2 * p
    if not math.isfinite(convexity_den):                # Python's float * overflows to inf silently
        raise OverflowError
    dp_dy = -s1 / (m * growth)
    modified = -dp_dy / p
    return RiskMetrics(
        ytm=ytm,
        dirty_price=p,
        clean_price=p - profile.accrued,
        accrued=profile.accrued,
        macaulay_duration=s1 / (m * p),
        modified_duration=modified,
        convexity=s2 / convexity_den,
        dv01=-dp_dy * ONE_BP,
        dv01_fd=(p_dn - p_up) / 2.0,
        elasticity=-modified * ytm,
    )


def risk_from_profile(profile: CashFlowProfile, ytm: float) -> RiskMetrics:
    """Compute price and analytic sensitivities from a prepared profile.

    Raises:
        ValidationError: invalid ytm, ``ytm - 1bp <= -m``, or a yield so close to -m or so
            large that a price, moment or risk measure is not a finite float with P > 0. These
            are ``ValidationError`` (not ``OverflowError``/``ZeroDivisionError``) so a portfolio
            run fails only that bond, and no inf/NaN is ever returned.
    """
    try:
        r = _risk(profile, ytm)
    except (OverflowError, ZeroDivisionError):
        raise not_representable(ytm) from None
    if not (r.dirty_price > 0.0 and all(math.isfinite(getattr(r, f.name)) for f in fields(r))):
        raise not_representable(ytm)
    return r


def risk_metrics(
    bond: FixedRateBond, settlement: date, ytm: float, calendar: HolidayCalendar = WEEKENDS_ONLY
) -> RiskMetrics:
    """Price and sensitivities of ``bond`` at ``settlement`` for yield ``ytm``."""
    return risk_from_profile(build_profile(bond, settlement, calendar), ytm)
