"""Tests for pricing off a curve and the Z-spread solver."""

import math
from dataclasses import fields, replace
from datetime import date

import numpy as np
import pytest

from bondpricer.bond import FixedRateBond
from bondpricer.curve import ZeroCurve
from bondpricer.curve_pricing import (
    price_from_curve,
    spread_profile,
    spread_profile_from_flows,
    z_spread,
    z_spread_from_profile,
)
from bondpricer.enums import DayCount, Frequency, YieldMethod
from bondpricer.errors import ConvergenceError, ValidationError
from bondpricer.pricing import dirty_price_from_yield, remaining_flows
from factories import random_cases

VAL = date(2024, 5, 3)
BOND = FixedRateBond("G", date(2023, 8, 14), date(2033, 8, 14), 0.0718, Frequency.SEMI_ANNUAL,
                     DayCount.THIRTY_360)
CURVE = ZeroCurve.from_zero_rates(VAL, (0.25, 1.0, 5.0, 10.0, 30.0), (0.068, 0.070, 0.0718, 0.0712, 0.0735))


def _as_xirr(b: FixedRateBond) -> FixedRateBond:
    return replace(b, yield_method=YieldMethod.XIRR)


# --- flat curve == yield pricing ---------------------------------------------------------------

@pytest.mark.parametrize("y", [0.0, 0.0718, -0.004, 0.18])
def test_flat_curve_equals_yield_pricing(y: float) -> None:
    """A flat ANNUAL-compounded zero curve at y prices exactly like the XIRR yield y: both
    discount actual pay dates at (1+y)^-(ACT/365 years)."""
    b = _as_xirr(BOND)
    s = date(2024, 5, 6)
    curve_px = price_from_curve(b, ZeroCurve.flat(VAL, y, Frequency.ANNUAL), settlement=s)
    assert curve_px.dirty_price == pytest.approx(dirty_price_from_yield(b, s, y), rel=1e-13)


def test_flat_continuous_curve_matches_converted_yield() -> None:
    b = _as_xirr(BOND)
    r = 0.07
    px = price_from_curve(b, ZeroCurve.flat(VAL, r, None), settlement=VAL).dirty_price
    assert px == pytest.approx(dirty_price_from_yield(b, VAL, math.expm1(r)), rel=1e-13)


def test_flat_curve_equals_yield_pricing_random_bonds() -> None:
    n = 0
    for b, s, y in random_cases(600, seed=17):
        if s < VAL:
            continue
        b = _as_xirr(b)
        px = price_from_curve(b, ZeroCurve.flat(VAL, y, Frequency.ANNUAL), settlement=s).dirty_price
        assert px == pytest.approx(dirty_price_from_yield(b, s, y), rel=1e-12)
        n += 1
    assert n > 100


def test_street_bond_differs_only_by_time_measure() -> None:
    """STREET counts periods in the bond's day count on unadjusted dates; the curve uses ACT/365
    to pay dates. They agree closely but not exactly; documented, not a bug."""
    s = date(2024, 5, 6)
    street = dirty_price_from_yield(BOND, s, 0.0718)
    # Semi-annual street yield y equals an annual zero rate of (1 + y/2)^2 - 1.
    curve = price_from_curve(BOND, ZeroCurve.flat(VAL, (1 + 0.0718 / 2) ** 2 - 1), settlement=s)
    # 30/360 vs ACT/365 + payment adjustments shift each flow by ~1-3 days: ~1bp of yield here.
    assert curve.dirty_price == pytest.approx(street, rel=1e-3)
    assert curve.dirty_price != street


# --- curve pricing mechanics ------------------------------------------------------------------

def test_clean_dirty_accrued_and_default_settlement() -> None:
    p = price_from_curve(BOND, CURVE)
    assert p.settlement == date(2024, 5, 6)            # Fri 3-May + T+1 -> Mon 6-May
    assert p.clean_price + p.accrued == pytest.approx(p.dirty_price, rel=1e-15)
    assert p.z_spread == 0.0


def test_forward_valuation_to_settlement() -> None:
    """Price at settlement s = PV at curve date / DF(s)."""
    s = date(2024, 11, 4)
    p_s = price_from_curve(BOND, CURVE, settlement=s).dirty_price
    sched = BOND.schedule()
    pv0 = math.fsum(cf.amount * CURVE.df_at(cf.pay_date) for cf in BOND.cashflows() if cf.accrual_end > s)
    assert sched.n_periods > 0
    assert p_s == pytest.approx(pv0 / CURVE.df_at(s), rel=1e-14)


def test_settlement_validation() -> None:
    with pytest.raises(ValidationError, match="before the curve valuation date"):
        price_from_curve(BOND, CURVE, settlement=date(2024, 5, 2))
    with pytest.raises(ValidationError, match="on or after maturity"):
        price_from_curve(BOND, CURVE, settlement=date(2033, 8, 14))
    with pytest.raises(ValidationError, match="ZeroCurve"):
        price_from_curve(BOND, "curve")  # type: ignore[arg-type]


# --- Z-spread --------------------------------------------------------------------------------

@pytest.mark.parametrize("z", [0.0, 0.0125, -0.003, 0.25])
def test_z_spread_round_trip(z: float) -> None:
    clean = price_from_curve(BOND, CURVE, z_spread=z).clean_price
    assert z_spread(BOND, CURVE, clean) == pytest.approx(z, abs=1e-13)


def test_z_spread_closed_form_on_flat_curve() -> None:
    """Flat continuous curve r, bond priced at XIRR yield y -> z = ln(1+y) - r exactly."""
    b, s, r, y = _as_xirr(BOND), date(2024, 5, 6), 0.065, 0.0815
    clean = dirty_price_from_yield(b, s, y) - price_from_curve(b, ZeroCurve.flat(VAL, r, None), settlement=s).accrued
    assert z_spread(b, ZeroCurve.flat(VAL, r, None), clean, settlement=s) == pytest.approx(math.log1p(y) - r, abs=1e-13)


def test_z_spread_monotone_in_price() -> None:
    zs = [z_spread(BOND, CURVE, p) for p in (90.0, 95.0, 100.0, 105.0)]
    assert all(b < a for a, b in zip(zs, zs[1:]))


def test_z_spread_random_round_trip() -> None:
    rng = np.random.default_rng(3)
    for b, s, _ in random_cases(400, seed=23):
        if s < VAL:
            continue
        z = float(rng.uniform(-0.02, 0.08))
        clean = price_from_curve(b, CURVE, settlement=s, z_spread=z).clean_price
        assert z_spread(b, CURVE, clean, settlement=s) == pytest.approx(z, abs=1e-10)


def test_z_spread_no_solution() -> None:
    with pytest.raises(ValidationError, match="dirty price must be > 0"):
        z_spread(BOND, CURVE, -5.0)
    # Settle on a coupon date (accrued 0) so the dirty target is the tiny/huge clean price itself.
    s = date(2024, 8, 14)
    with pytest.raises(ConvergenceError, match="no Z-spread solution"):
        z_spread(BOND, CURVE, 1e-9, settlement=s)
    with pytest.raises(ConvergenceError, match="no Z-spread solution"):
        z_spread(BOND, CURVE, 1e300, settlement=s)
    with pytest.raises(ValidationError):
        z_spread(BOND, CURVE, float("nan"))


def test_bond_fields_unchanged_by_replace_helper() -> None:
    b = _as_xirr(BOND)
    assert {f.name for f in fields(b)} == {f.name for f in fields(BOND)}
    assert b.yield_method is YieldMethod.XIRR and BOND.yield_method is YieldMethod.STREET


def test_spread_profile_reuse_matches_one_shot_functions() -> None:
    s = date(2024, 5, 6)
    prof = spread_profile(BOND, CURVE, s)
    one_shot = price_from_curve(BOND, CURVE, settlement=s)
    assert prof.price(0.0) == one_shot.dirty_price
    assert prof.accrued == one_shot.accrued
    state, flows = remaining_flows(BOND, BOND.schedule(), s)
    assert spread_profile_from_flows(BOND, CURVE, state, flows) == prof
    for clean in (90.0, 100.0, 110.0):
        assert z_spread_from_profile(prof, clean) == z_spread(BOND, CURVE, clean, settlement=s)
    with pytest.raises(ValidationError, match="ZeroCurve"):
        spread_profile_from_flows(BOND, "curve", state, flows)  # type: ignore[arg-type]
