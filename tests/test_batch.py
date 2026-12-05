"""Batch engine vs the scalar reference: parity, fallback, determinism, and input errors."""

from dataclasses import dataclass, fields, replace
from datetime import date

import numpy as np
import pytest

from bondpricer.batch import (
    BatchRisk,
    dirty_prices,
    risk_batch,
    risk_rows,
    solve_yields,
    solve_yields_rows,
    yields_from_clean,
)
from bondpricer.batch_pack import BatchBook
from bondpricer.bond import FixedRateBond
from bondpricer.enums import DayCount, Frequency
from bondpricer.errors import ConvergenceError, ValidationError
from bondpricer.pricing import CashFlowProfile, build_profile
from bondpricer.risk import RiskMetrics, risk_from_profile
from bondpricer.solver import solve_yield
from factories import random_cases

PARITY_TOL = 1e-10
N_PARITY = 10_000


@dataclass(frozen=True)
class Universe:
    profiles: list[CashFlowProfile]
    ytms: np.ndarray
    book: BatchBook


@pytest.fixture(scope="module")
def universe() -> Universe:
    """10,000 seeded random (bond, settlement, ytm) cases: every frequency, day count, stub,
    roll rule, yield method, ex-coupon window, and yields in [-1%, 20%]."""
    cases = random_cases(10_600, seed=2024)[:N_PARITY]
    assert len(cases) == N_PARITY
    profiles = [build_profile(b, s) for b, s, _ in cases]
    ytms = np.array([y for _, _, y in cases])
    return Universe(profiles, ytms, BatchBook.from_profiles(profiles, [b.bond_id for b, _, _ in cases]))


@pytest.fixture(scope="module")
def scalar_risk(universe: Universe) -> list[RiskMetrics]:
    return [risk_from_profile(p, float(y)) for p, y in zip(universe.profiles, universe.ytms)]


def _bits(*arrays: np.ndarray) -> list[bytes]:
    return [a.tobytes() for a in arrays]


def _risk_bits(r: BatchRisk) -> list[bytes]:
    return _bits(*(getattr(r, f.name) for f in fields(r)))


# --- parity with the scalar reference (10,000 bonds) ------------------------------------------

def test_universe_covers_every_convention(universe: Universe) -> None:
    profiles = universe.profiles
    assert {p.periods_per_year for p in profiles} == {1, 2, 4, 12}
    assert any(p.ex_coupon for p in profiles)
    assert any(p.accrued < 0.0 for p in profiles)
    assert len({blk.width for blk in universe.book.blocks}) >= 4


@pytest.mark.parametrize("field", [f.name for f in fields(RiskMetrics)])
def test_risk_parity_with_scalar(universe: Universe, scalar_risk: list[RiskMetrics], field: str) -> None:
    batch = getattr(risk_batch(universe.book, universe.ytms), field)
    scalar = np.array([getattr(r, field) for r in scalar_risk])
    diff = np.abs(batch - scalar)
    worst = int(np.argmax(diff))
    assert diff[worst] <= PARITY_TOL, f"{field}: {universe.book.label(worst)} differs by {diff[worst]:.3e}"


def test_dirty_prices_match_risk_and_scalar(universe: Universe, scalar_risk: list[RiskMetrics]) -> None:
    p = dirty_prices(universe.book, universe.ytms)
    assert np.array_equal(p, risk_batch(universe.book, universe.ytms).dirty_price)
    assert np.max(np.abs(p - np.array([r.dirty_price for r in scalar_risk]))) <= PARITY_TOL


def test_yield_parity_with_scalar(universe: Universe, scalar_risk: list[RiskMetrics]) -> None:
    targets = np.array([r.dirty_price for r in scalar_risk])
    batch = solve_yields(universe.book, targets)
    scalar = np.array([solve_yield(p, float(t)).ytm for p, t in zip(universe.profiles, targets)])
    assert np.max(np.abs(batch.ytm - scalar)) <= PARITY_TOL
    assert np.max(np.abs(batch.ytm - universe.ytms)) <= PARITY_TOL      # recovers the input yield
    residual = dirty_prices(universe.book, batch.ytm) - targets
    assert np.all(np.abs(residual) <= np.maximum(1e-12, 16 * np.finfo(float).eps * targets))
    assert batch.iterations.min() >= 1
    assert batch.iterations.max() <= 50


def test_clean_price_round_trip_including_ex_coupon(universe: Universe, scalar_risk: list[RiskMetrics]) -> None:
    clean = np.array([r.clean_price for r in scalar_risk])
    solved = yields_from_clean(universe.book, clean)
    assert np.max(np.abs(solved.ytm - universe.ytms)) <= PARITY_TOL


# --- scalar fallback --------------------------------------------------------------------------

def test_forced_fallback_matches_scalar(universe: Universe, scalar_risk: list[RiskMetrics]) -> None:
    """max_newton_iter=0 sends every row to the scalar solver; =1 sends most rows."""
    n = 500
    book = BatchBook.from_profiles(universe.profiles[:n])
    targets = np.array([r.dirty_price for r in scalar_risk[:n]])
    for cap in (0, 1):
        res = solve_yields(book, targets, max_newton_iter=cap)
        scalar = [solve_yield(p, float(t), max_newton_iter=cap).ytm for p, t in zip(universe.profiles[:n], targets)]
        assert res.fallback.sum() >= (n if cap == 0 else n // 2)
        assert np.max(np.abs(res.ytm - np.array(scalar))) <= PARITY_TOL
        assert np.max(np.abs(res.ytm - universe.ytms[:n])) <= PARITY_TOL


def test_no_fallback_on_ordinary_bonds(universe: Universe, scalar_risk: list[RiskMetrics]) -> None:
    res = solve_yields(universe.book, np.array([r.dirty_price for r in scalar_risk]))
    assert res.fallback.mean() < 0.01


# --- determinism ------------------------------------------------------------------------------

def test_bit_identical_across_runs(universe: Universe) -> None:
    a = risk_batch(universe.book, universe.ytms)
    b = risk_batch(universe.book, universe.ytms)
    assert _risk_bits(a) == _risk_bits(b)
    sa = solve_yields(universe.book, a.dirty_price)
    sb = solve_yields(universe.book, a.dirty_price)
    assert _bits(sa.ytm, sa.iterations) == _bits(sb.ytm, sb.iterations)


def test_row_results_independent_of_order_and_chunking(universe: Universe) -> None:
    """A bond's result depends only on that bond: shuffling or re-chunking the batch gives the
    same bits for every row."""
    base = risk_batch(universe.book, universe.ytms)
    perm = np.random.default_rng(5).permutation(N_PARITY)
    shuffled = BatchBook.from_profiles([universe.profiles[i] for i in perm], chunk_elems=1000)
    other = risk_batch(shuffled, universe.ytms[perm])
    for f in fields(base):
        assert getattr(base, f.name)[perm].tobytes() == getattr(other, f.name).tobytes(), f.name
    ys_base = solve_yields(universe.book, base.dirty_price).ytm
    ys_other = solve_yields(shuffled, other.dirty_price).ytm
    assert ys_base[perm].tobytes() == ys_other.tobytes()


# --- small hand-checked cases -----------------------------------------------------------------

GSEC = FixedRateBond("G", date(2023, 8, 14), date(2033, 8, 14), 0.0718, Frequency.SEMI_ANNUAL, DayCount.THIRTY_360)


def _small_book() -> BatchBook:
    bonds = [GSEC, replace(GSEC, bond_id="Z", coupon_rate=0.0), replace(GSEC, bond_id="X", ex_coupon_days=7)]
    setts = [date(2024, 8, 14), date(2024, 5, 6), date(2024, 8, 9)]
    return BatchBook.from_bonds(bonds, setts)


def _assert_risk_close(a: RiskMetrics, b: RiskMetrics) -> None:
    for f in fields(RiskMetrics):
        assert getattr(a, f.name) == pytest.approx(getattr(b, f.name), abs=PARITY_TOL), f.name


def test_par_bond_on_coupon_date_and_row_accessor() -> None:
    book = _small_book()
    r = risk_batch(book, 0.0718)                                  # scalar ytm broadcasts
    assert r.dirty_price[0] == pytest.approx(100.0, abs=1e-12)
    assert len(r) == 3
    assert r.accrued[2] < 0.0                                       # ex-coupon row
    for i, prof in enumerate(book.profiles):
        _assert_risk_close(r.row(i), risk_from_profile(prof, 0.0718))


def test_zero_and_negative_yields() -> None:
    book = _small_book()
    for y in (0.0, -0.005):
        r = risk_batch(book, y)
        for i, prof in enumerate(book.profiles):
            _assert_risk_close(r.row(i), risk_from_profile(prof, y))
    assert dirty_prices(book, 0.0)[1] == pytest.approx(100.0, abs=1e-12)   # zero coupon at y=0


def test_empty_book() -> None:
    book = BatchBook.from_profiles([])
    assert risk_batch(book, []).dirty_price.shape == (0,)
    assert solve_yields(book, []).ytm.shape == (0,)


# --- input errors (clear exceptions, never NaN) ------------------------------------------------

def test_yield_input_errors() -> None:
    book = _small_book()
    with pytest.raises(ValidationError, match=r"shape \(3,\)"):
        risk_batch(book, [0.07, 0.07])
    with pytest.raises(ValidationError, match=r"bond 'Z' \(row 1\): ytm must be finite"):
        dirty_prices(book, [0.07, float("nan"), 0.07])
    with pytest.raises(ValidationError, match=r"bond 'X' \(row 2\): ytm -2.0 must be > -2"):
        dirty_prices(book, [0.07, 0.07, -2.0])
    with pytest.raises(ValidationError, match=r"\+ 1bp"):
        risk_batch(book, [0.07, 0.07, -2.0 + 0.5e-4])
    with pytest.raises(ValidationError, match="numeric"):
        dirty_prices(book, ["a", "b", "c"])


def test_overflow_raises_instead_of_inf() -> None:
    # 30y semi-annual: ~60 periods; (1 + y/2)^-60 overflows once 1 + y/2 < ~7e-6.
    long_bond = replace(GSEC, maturity_date=date(2053, 8, 14))
    book = BatchBook.from_bonds([long_bond], [date(2024, 5, 6)])
    with pytest.raises(ValidationError, match=r"bond 'G' \(row 0\): dirty price overflowed"):
        dirty_prices(book, -2.0 + 1e-6)


def test_solver_input_errors() -> None:
    book = _small_book()
    with pytest.raises(ValidationError, match=r"bond 'G' \(row 0\): dirty price must be > 0"):
        solve_yields(book, [0.0, 90.0, 90.0])
    with pytest.raises(ValidationError, match="tol"):
        solve_yields(book, 90.0, tol=0.0)
    with pytest.raises(ValidationError, match="max_newton_iter"):
        solve_yields(book, 90.0, max_newton_iter=-1)
    with pytest.raises(ValidationError, match="clean price must be finite"):
        yields_from_clean(book, [90.0, float("inf"), 90.0])


def test_unsolvable_row_raises_with_bond_label() -> None:
    book = _small_book()
    with pytest.raises(ConvergenceError, match=r"bond 'Z' \(row 1\): no yield solution"):
        solve_yields(book, [100.0, 1e-300, 100.0])


# --- row-isolating variants used by the portfolio engine --------------------------------------

def test_solve_yields_rows_matches_solve_yields_bit_for_bit(universe: Universe, scalar_risk: list[RiskMetrics]) -> None:
    targets = np.array([r.dirty_price for r in scalar_risk])
    rows = solve_yields_rows(universe.book, targets)
    assert all(isinstance(y, float) for y in rows)
    assert np.array_equal(np.array(rows), solve_yields(universe.book, targets).ytm)


def test_risk_rows_matches_risk_batch_bit_for_bit(universe: Universe) -> None:
    rows = risk_rows(universe.book, universe.ytms)
    ref = risk_batch(universe.book, universe.ytms)
    assert all(isinstance(r, RiskMetrics) for r in rows)
    for f in fields(RiskMetrics):
        assert np.array_equal(np.array([getattr(r, f.name) for r in rows]), getattr(ref, f.name)), f.name


def _scalar_outcome(fn, *args):
    try:
        return fn(*args)
    except (ValidationError, ConvergenceError) as exc:
        return exc


def test_solve_yields_rows_isolates_bad_rows() -> None:
    """Bad rows come back as the scalar solver's own exception; good rows are unaffected."""
    book = _small_book()
    good = [risk_from_profile(p, 0.07).dirty_price for p in book.profiles]
    targets = [good[0], -5.0, float("nan")]
    out = solve_yields_rows(book, targets)
    assert out[0] == solve_yields(BatchBook.from_profiles(book.profiles[:1]), good[:1]).ytm[0]
    for row in (1, 2):
        ref = _scalar_outcome(solve_yield, book.profiles[row], targets[row])
        assert isinstance(out[row], ValidationError) and str(out[row]) == str(ref)
    out = solve_yields_rows(book, [good[0], 1e300, good[2]])           # unsolvable middle row
    assert isinstance(out[1], ConvergenceError) and "above every attainable price" in str(out[1])
    assert out[0] == pytest.approx(0.07, abs=1e-12) and out[2] == pytest.approx(0.07, abs=1e-12)


def test_risk_rows_isolates_bad_rows() -> None:
    long = FixedRateBond("L", date(2023, 8, 14), date(2073, 8, 14), 0.07, Frequency.SEMI_ANNUAL,
                         DayCount.THIRTY_360)
    prof = build_profile(long, date(2024, 5, 3))
    book = BatchBook.from_profiles([prof] * 6)
    ytms = [0.07, -1.99999999, 1e300, -2.0 + 0.5e-4, float("inf"), -1.99839063416329]
    out = risk_rows(book, ytms)
    assert out[0] == risk_batch(BatchBook.from_profiles([prof]), [0.07]).row(0)
    for row in range(1, 6):
        ref = _scalar_outcome(risk_from_profile, prof, ytms[row])
        assert isinstance(out[row], ValidationError), row
        assert str(out[row]) == str(ref)


def test_row_variants_reject_malformed_arrays() -> None:
    book = _small_book()
    with pytest.raises(ValidationError, match=r"shape \(3,\)"):
        risk_rows(book, [0.07, 0.07])
    with pytest.raises(ValidationError, match=r"shape \(3,\)"):
        solve_yields_rows(book, 100.0)                                 # no scalar broadcast here
    with pytest.raises(ValidationError, match="numeric"):
        risk_rows(book, ["a", "b", "c"])
    with pytest.raises(ValidationError, match="tol"):
        solve_yields_rows(book, [100.0] * 3, tol=0.0)
    assert risk_rows(BatchBook.from_profiles([]), []) == []
    assert solve_yields_rows(BatchBook.from_profiles([]), []) == []
