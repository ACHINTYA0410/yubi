"""Tests for the seeded sample-data generator (inputs only, never answers)."""

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bondpricer.csvio import load_bonds, load_holidays
from bondpricer.curve import build_curve
from bondpricer.curve_pricing import z_spread
from bondpricer.enums import DayCount, Frequency, YieldMethod
from bondpricer.marketdata import load_snapshot
from bondpricer.sampledata import VALUATION_DATE, generate, holiday_dates, named_bonds, random_bond


def test_named_bonds_cover_every_convention() -> None:
    bonds = [n.bond for n in named_bonds()]
    assert 45 <= len(bonds) <= 60
    assert len({b.bond_id for b in bonds}) == len(bonds)
    assert {b.frequency for b in bonds} == set(Frequency)
    assert {b.day_count for b in bonds} == set(DayCount)
    assert {b.yield_method for b in bonds} == set(YieldMethod)
    gsecs = [b for b in bonds if b.bond_id.startswith("GS-")]
    assert all(b.frequency is Frequency.SEMI_ANNUAL and b.day_count is DayCount.THIRTY_360 for b in gsecs)
    corps = [b for b in bonds if b.bond_id.startswith("CORP-") and b.yield_method is YieldMethod.XIRR]
    assert sum(b.frequency is Frequency.ANNUAL and b.day_count is DayCount.ACT_365F for b in corps) >= 10
    assert any(b.first_coupon_date for b in bonds)
    assert any(b.ex_coupon_days for b in bonds)
    assert any(b.redemption_pct != 100.0 for b in bonds)
    assert max(b.maturity_date.year - b.issue_date.year for b in bonds) >= 50


def test_random_bonds_are_alive_at_valuation() -> None:
    rng = np.random.default_rng(0)
    for i in range(500):
        b, spread, quote = random_bond(rng, i, VALUATION_DATE)
        assert b.issue_date < VALUATION_DATE < b.maturity_date
        assert 0.0 < spread < 0.05
        assert quote in {"clean", "ytm", "none"}


def test_quotes_reproduce_generator_spread(tmp_path: Path) -> None:
    """Quotes are curve price + segment spread, rounded like market quotes; the engine's
    Z-spread recovers the spread to within the rounding (0.5e-4 of price -> well under 1bp)."""
    paths = generate(tmp_path, seed=3, n_random=0)
    curve = build_curve(load_snapshot(paths["market"]))
    cal = load_holidays(paths["holidays"])
    by_id = {n.bond.bond_id: n for n in named_bonds()}
    checked = 0
    for row in load_bonds(paths["bonds"]):
        assert row.error is None
        named = by_id[row.bond_id]
        assert row.bond == named.bond
        if row.clean_price is not None:
            z = z_spread(row.bond, curve, row.clean_price, calendar=cal)
            assert z == pytest.approx(named.spread, abs=1e-4)
            checked += 1
    assert checked >= 15


def test_market_and_holiday_files(tmp_path: Path) -> None:
    paths = generate(tmp_path, n_random=5)
    snap = load_snapshot(paths["market"])
    assert snap.valuation_date == VALUATION_DATE
    assert len(snap.quotes) >= 10
    cal = load_holidays(paths["holidays"])
    assert cal.is_holiday(date(2027, 1, 26))
    assert date(2080, 12, 25) in holiday_dates(2026)
    assert len(load_bonds(paths["bonds"])) == len(named_bonds()) + 5


def test_tbills_use_rbi_simple_yield() -> None:
    bills = [n.bond for n in named_bonds() if n.bond.bond_id.startswith("TB-")]
    assert len(bills) == 3
    assert all(b.yield_method is YieldMethod.SIMPLE and b.coupon_rate == 0.0 for b in bills)
