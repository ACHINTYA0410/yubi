"""Seeded random term sheets and pricing cases for invariant tests (no stored answers)."""

from datetime import date, timedelta

import numpy as np

from bondpricer.bond import FixedRateBond
from bondpricer.calendar import WEEKENDS_ONLY
from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, StubType, YieldMethod
from bondpricer.enums import BusinessDayConvention as BDC


def _pick(rng: np.random.Generator, options: list) -> object:
    return options[int(rng.integers(0, len(options)))]


def random_bonds(n: int, seed: int, *, ex_coupon: bool = False) -> list[FixedRateBond]:
    """``n`` valid bonds spanning every frequency, day count, roll rule, stub and yield method."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        issue = date(2000, 1, 1) + timedelta(days=int(rng.integers(0, 365 * 25)))
        mat = issue + timedelta(days=int(rng.integers(20, 365 * 30)))
        out.append(FixedRateBond(
            bond_id=f"R{seed}-{i}",
            issue_date=issue,
            maturity_date=mat,
            coupon_rate=float(rng.uniform(0.0, 0.15)),
            frequency=_pick(rng, list(Frequency)),
            day_count=_pick(rng, list(DayCount)),
            business_day=_pick(rng, list(BusinessDayConvention)),
            end_of_month=bool(rng.integers(0, 2)),
            stub=_pick(rng, list(StubType)),
            yield_method=_pick(rng, [YieldMethod.STREET, YieldMethod.XIRR]),  # SIMPLE: single-flow only
            ex_coupon_days=int(rng.integers(0, 16)) if ex_coupon else 0,
            redemption_pct=float(_pick(rng, [100.0, 100.0, 100.0, 101.5])),
        ))
    return out


def random_settlement(bond: FixedRateBond, rng: np.random.Generator) -> date | None:
    """A business-day settlement in ``[issue, maturity - 7d)``, or None if the bond is too short."""
    span = (bond.maturity_date - bond.issue_date).days - 7
    if span <= 0:
        return None
    s = WEEKENDS_ONLY.adjust(bond.issue_date + timedelta(days=int(rng.integers(0, span))), BDC.FOLLOWING)
    return s if s < bond.maturity_date - timedelta(days=7) else None


def random_cases(n: int, seed: int, *, ex_coupon: bool = True) -> list[tuple[FixedRateBond, date, float]]:
    """``(bond, settlement, ytm)`` triples with ytm in [-1%, 20%]."""
    rng = np.random.default_rng(seed + 1)
    cases = []
    for b in random_bonds(n, seed, ex_coupon=ex_coupon):
        s = random_settlement(b, rng)
        if s is not None:
            cases.append((b, s, float(rng.uniform(-0.01, 0.20))))
    return cases
