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

from dataclasses import dataclass
from datetime import date

from bondpricer.bond import FixedRateBond
from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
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


def risk_from_profile(profile: CashFlowProfile, ytm: float) -> RiskMetrics:
    """Compute price and analytic sensitivities from a prepared profile."""
    p, s1, s2 = price_moments(profile, ytm)
    m = float(profile.periods_per_year)
    growth = 1.0 + ytm / m
    dp_dy = -s1 / (m * growth)
    macaulay = s1 / (m * p)
    modified = -dp_dy / p
    convexity = s2 / ((m * growth) ** 2 * p)
    dv01_fd = (dirty_price(profile, ytm - ONE_BP) - dirty_price(profile, ytm + ONE_BP)) / 2.0
    return RiskMetrics(
        ytm=ytm,
        dirty_price=p,
        clean_price=p - profile.accrued,
        accrued=profile.accrued,
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=-dp_dy * ONE_BP,
        dv01_fd=dv01_fd,
        elasticity=-modified * ytm,
    )


def risk_metrics(
    bond: FixedRateBond, settlement: date, ytm: float, calendar: HolidayCalendar = WEEKENDS_ONLY
) -> RiskMetrics:
    """Price and sensitivities of ``bond`` at ``settlement`` for yield ``ytm``."""
    return risk_from_profile(build_profile(bond, settlement, calendar), ytm)
