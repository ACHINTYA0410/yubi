"""Batch curve prices and Z-spreads vs the scalar reference (``curve_pricing``)."""

import math

import numpy as np
import pytest

from bondpricer.batch_spread import SpreadBook, curve_dirty_prices, z_spreads_rows
from bondpricer.curve import ZeroCurve
from bondpricer.curve_pricing import SpreadProfile, spread_profile, z_spread_from_profile
from bondpricer.errors import ConvergenceError, ValidationError
from factories import random_cases

PARITY_TOL = 1e-10


@pytest.fixture(scope="module")
def spread_cases() -> tuple[list[SpreadProfile], np.ndarray, np.ndarray]:
    """~2,000 random bonds (every convention) on a curve dated at each bond's settlement, with
    clean prices implied by a known spread in [-2%, +8%]."""
    rng = np.random.default_rng(77)
    profiles, z_true = [], []
    for bond, settle, _ in random_cases(2_100, seed=515)[:2_000]:
        curve = ZeroCurve.from_zero_rates(settle, (0.25, 2.0, 10.0, 60.0), (0.06, 0.065, 0.071, 0.074))
        profiles.append(spread_profile(bond, curve, settle))
        z_true.append(float(rng.uniform(-0.02, 0.08)))
    z = np.array(z_true)
    clean = np.array([p.price(zi) - p.accrued for p, zi in zip(profiles, z)])
    return profiles, z, clean


def test_z_spread_parity_with_scalar(spread_cases: tuple) -> None:
    profiles, z_true, clean = spread_cases
    batch = z_spreads_rows(SpreadBook.from_profiles(profiles), clean)
    worst = 0.0
    for prof, zb, c, zt in zip(profiles, batch, clean, z_true):
        assert isinstance(zb, float)
        zs = z_spread_from_profile(prof, float(c))
        worst = max(worst, abs(zb - zs))
        assert abs(zb - zs) <= PARITY_TOL
        assert zb == pytest.approx(zt, abs=1e-9)                  # recovers the generating spread
    assert worst < 1e-12


def test_curve_dirty_prices_parity(spread_cases: tuple) -> None:
    profiles, z_true, _ = spread_cases
    book = SpreadBook.from_profiles(profiles)
    at0, atz = curve_dirty_prices(book), curve_dirty_prices(book, z_true)
    for i, p in enumerate(profiles):
        assert at0[i] == pytest.approx(p.price(0.0), abs=1e-11)
        assert atz[i] == pytest.approx(p.price(float(z_true[i])), abs=1e-11)


def test_deterministic_and_independent_of_batch_composition(spread_cases: tuple) -> None:
    profiles, _, clean = spread_cases
    base = z_spreads_rows(SpreadBook.from_profiles(profiles), clean)
    assert z_spreads_rows(SpreadBook.from_profiles(profiles), clean) == base
    perm = np.random.default_rng(3).permutation(len(profiles))
    shuffled = z_spreads_rows(SpreadBook.from_profiles([profiles[i] for i in perm], chunk_elems=4096), clean[perm])
    assert [base[i] for i in perm] == shuffled                         # bit-identical per bond


def test_bad_rows_are_isolated_with_scalar_messages() -> None:
    # P(z) = 3.5 e^{-0.1 z} + 103.5 e^{-0.6 z}: P(+10) ~ 1.55 and P(-10) ~ 41,770, so a dirty
    # price of 1e-9 or 1e6 needs a spread outside +/-1000%.
    p = SpreadProfile((3.5, 103.5), (0.1, 0.6), 1.25, None)  # type: ignore[arg-type]
    prices = [99.0, -p.accrued - 1.0, float("nan"), 1e-9 - p.accrued, 1e6]
    out = z_spreads_rows(SpreadBook.from_profiles([p] * len(prices)), prices)
    assert out[0] == pytest.approx(z_spread_from_profile(p, prices[0]), abs=1e-15)
    for row, kind in ((1, ValidationError), (2, ValidationError), (3, ConvergenceError), (4, ConvergenceError)):
        with pytest.raises(kind) as ref:
            z_spread_from_profile(p, prices[row])
        assert isinstance(out[row], kind) and str(out[row]) == str(ref.value), row


def test_input_errors() -> None:
    with pytest.raises(ValidationError, match="expected SpreadProfile"):
        SpreadBook.from_profiles([object()])
    book = SpreadBook.from_profiles([])
    assert len(book) == 0 and z_spreads_rows(book, []) == []
    assert curve_dirty_prices(book).shape == (0,)
    prof = SpreadProfile((101.0,), (1.0,), 0.0, None)  # type: ignore[arg-type]
    one = SpreadBook.from_profiles([prof])
    assert z_spreads_rows(one, [101.0 * math.exp(-0.05)])[0] == pytest.approx(0.05, abs=1e-13)
    with pytest.raises(ValidationError, match=r"shape \(1,\)"):
        z_spreads_rows(one, [1.0, 2.0])
    with pytest.raises(ValidationError, match="tol"):
        z_spreads_rows(one, [100.0], tol=-1.0)
    with pytest.raises(ValidationError, match="finite"):
        curve_dirty_prices(one, float("inf"))
