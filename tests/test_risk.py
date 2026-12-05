"""Tests for duration, convexity, DV01 and elasticity."""

from datetime import date

import pytest

from bondpricer.bond import FixedRateBond
from bondpricer.enums import DayCount, Frequency, YieldMethod
from bondpricer.errors import ValidationError
from bondpricer.pricing import build_profile, dirty_price
from bondpricer.risk import ONE_BP, risk_from_profile, risk_metrics
from factories import random_cases

GSEC = FixedRateBond("G", date(2023, 8, 14), date(2033, 8, 14), 0.0718, Frequency.SEMI_ANNUAL,
                     DayCount.THIRTY_360)
SETTLE = date(2024, 5, 3)


def test_zero_coupon_street_closed_forms() -> None:
    z = FixedRateBond("Z", date(2024, 2, 14), date(2034, 2, 14), 0.0, Frequency.SEMI_ANNUAL,
                      DayCount.THIRTY_360)
    y, n = 0.07, 19                       # settle on a coupon date: 19 whole periods
    r = risk_metrics(z, date(2024, 8, 14), y)
    assert r.macaulay_duration == pytest.approx(n / 2, rel=1e-14)
    assert r.modified_duration == pytest.approx((n / 2) / (1 + y / 2), rel=1e-14)
    assert r.convexity == pytest.approx(n * (n + 1) / (4 * (1 + y / 2) ** 2), rel=1e-14)


def test_zero_coupon_xirr_macaulay_is_time_to_payment() -> None:
    z = FixedRateBond("ZX", date(2024, 2, 14), date(2034, 2, 14), 0.0, Frequency.ANNUAL,
                      DayCount.ACT_365F, yield_method=YieldMethod.XIRR)
    t = (date(2034, 2, 14) - SETTLE).days / 365
    r = risk_metrics(z, SETTLE, 0.09)
    assert r.macaulay_duration == pytest.approx(t, rel=1e-14)
    assert r.modified_duration == pytest.approx(t / 1.09, rel=1e-14)


def test_dv01_analytic_matches_central_difference() -> None:
    y = 0.0731
    r = risk_metrics(GSEC, SETTLE, y)
    assert r.dv01 > 0.0
    assert r.dv01 == pytest.approx(r.dv01_fd, rel=1e-6)
    assert r.dv01 == pytest.approx(r.modified_duration * r.dirty_price * ONE_BP, rel=1e-14)
    # Taylor: dv01_fd = -h P' - (h^3 / 6) P''' exactly up to O(h^5); P''' is analytic here.
    # With that correction the analytic DV01 must agree to ~1e-11 relative.
    p = build_profile(GSEC, SETTLE)
    m = p.periods_per_year
    s3 = sum(a * t * (t + 1) * (t + 2) * (1 + y / m) ** -t for a, t in zip(p.amounts, p.times))
    p3 = -s3 / (m * (1 + y / m)) ** 3
    assert r.dv01_fd == pytest.approx(r.dv01 - ONE_BP**3 / 6 * p3, rel=1e-10)


def test_convexity_matches_second_difference() -> None:
    p = build_profile(GSEC, SETTLE)
    y, h = 0.0731, 1e-4
    r = risk_from_profile(p, y)
    fd = (dirty_price(p, y + h) + dirty_price(p, y - h) - 2 * dirty_price(p, y)) / (h * h * r.dirty_price)
    assert r.convexity == pytest.approx(fd, rel=1e-5)


def test_elasticity_definition() -> None:
    r = risk_metrics(GSEC, SETTLE, 0.0731)
    assert r.elasticity == pytest.approx(-r.modified_duration * 0.0731, rel=1e-15)
    assert r.elasticity < 0.0
    # Check against its meaning: % price change for a 1% relative move in y.
    p = build_profile(GSEC, SETTLE)
    y = 0.0731
    pct_price = (dirty_price(p, y * 1.0001) - dirty_price(p, y * 0.9999)) / (2 * r.dirty_price)
    assert pct_price / 0.0001 == pytest.approx(r.elasticity, rel=1e-6)


def test_elasticity_at_zero_and_negative_yield() -> None:
    assert risk_metrics(GSEC, SETTLE, 0.0).elasticity == 0.0
    assert risk_metrics(GSEC, SETTLE, -0.005).elasticity > 0.0


def test_risk_prices_are_consistent() -> None:
    r = risk_metrics(GSEC, SETTLE, 0.0731)
    assert r.clean_price + r.accrued == pytest.approx(r.dirty_price, rel=1e-15)
    assert r.macaulay_duration > r.modified_duration > 0.0
    assert r.ytm == 0.0731


def test_overflow_is_a_validation_error_not_a_crash() -> None:
    """A yield a hair above -m makes v^t overflow; that must be a BondPricerError (one bad
    portfolio row), never a raw OverflowError or an inf/NaN result."""
    long = FixedRateBond("L", date(2023, 8, 14), date(2073, 8, 14), 0.07, Frequency.SEMI_ANNUAL,
                         DayCount.THIRTY_360)
    prof = build_profile(long, SETTLE)
    with pytest.raises(ValidationError, match="too close to -m"):
        risk_from_profile(prof, -1.99999999)              # math.exp raises OverflowError inside
    with pytest.raises(ValidationError, match="too close to -m"):
        risk_from_profile(prof, -1.999)                   # fsum's intermediate overflow
    with pytest.raises(ValidationError, match="too close to -m"):
        risk_from_profile(prof, -1.99839063416329)        # P ~ 1e307 finite, S1/S2 silently inf
    with pytest.raises(ValidationError, match="must be >"):
        risk_from_profile(build_profile(GSEC, SETTLE), -2.0 + 0.5 * ONE_BP)  # P finite; y - 1bp < -m
    with pytest.raises(ValidationError, match="too large"):
        risk_from_profile(prof, 1e300)                    # (m (1 + y/m))^2 overflows
    tiny = risk_from_profile(prof, 1e100)                # absurd but representable: no false alarm
    assert 0.0 < tiny.dirty_price < 1e-50 and tiny.convexity > 0.0


# --- invariants on seeded random bonds -------------------------------------------------------

def test_risk_invariants_random_bonds() -> None:
    for b, s, y in random_cases(1000, seed=99):
        p = build_profile(b, s)
        r = risk_from_profile(p, y)
        m = p.periods_per_year
        last_t_years = p.times[-1] / m
        assert 0.0 <= r.macaulay_duration <= last_t_years * (1 + 1e-12)
        assert r.modified_duration == pytest.approx(r.macaulay_duration / (1 + y / m), rel=1e-12)
        assert r.convexity > 0.0
        assert r.dv01 > 0.0
        # Central-difference truncation error grows with t^3; 1e-4 relative is ample.
        assert r.dv01 == pytest.approx(r.dv01_fd, rel=1e-4)
        assert r.elasticity == pytest.approx(-r.modified_duration * y, rel=1e-12, abs=1e-300)
