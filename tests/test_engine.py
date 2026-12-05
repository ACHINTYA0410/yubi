"""Tests for the portfolio pipeline: quote handling, per-row errors, consistency, determinism."""

import math
from datetime import date

import pytest

from bondpricer.calendar import HolidayCalendar
from bondpricer.csvio import BondRow, parse_bonds
from bondpricer.curve import ZeroCurve
from bondpricer.curve_pricing import price_from_curve, z_spread
from bondpricer.engine import RESULT_COLUMNS, price_portfolio, summarise
from bondpricer.errors import ValidationError
from bondpricer.pricing import clean_price_from_yield
from bondpricer.risk import risk_metrics
from bondpricer.solver import yield_from_price

VAL = date(2026, 12, 4)                      # Friday -> T+1 settlement Monday 7-Dec
CURVE = ZeroCurve.from_zero_rates(VAL, (0.25, 1.0, 5.0, 10.0, 30.0), (0.065, 0.0675, 0.0698, 0.0712, 0.0735))
HEADER = "bond_id,issue_date,maturity_date,coupon_rate,frequency,day_count,yield_method,ex_coupon_days,clean_price,ytm"


def _rows(*lines: str) -> list[BondRow]:
    return parse_bonds([HEADER, *lines])


def test_three_quote_sources() -> None:
    rows = _rows("CLEAN,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,101.25,",
                 "YTM,2024-01-15,2029-01-15,0.0777,1,ACT/365,XIRR,15,,0.0815",
                 "CURVE,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,,")
    res = price_portfolio(rows, CURVE)
    s = date(2026, 12, 7)
    assert [r.quote_source for r in res] == ["clean_price", "ytm", "curve"]
    assert all(r.settlement_date == s and r.error is None for r in res)
    b0, b1, b2 = (r.bond for r in rows)
    assert res[0].clean_price == pytest.approx(101.25, abs=1e-11)
    assert res[0].ytm == pytest.approx(yield_from_price(b0, s, 101.25), abs=1e-12)
    assert res[1].ytm == 0.0815
    assert res[1].clean_price == pytest.approx(clean_price_from_yield(b1, s, 0.0815), abs=1e-11)
    assert res[2].clean_price == pytest.approx(price_from_curve(b2, CURVE, s).clean_price, abs=1e-11)
    assert res[2].z_spread == pytest.approx(0.0, abs=1e-12)
    assert res[0].z_spread == pytest.approx(z_spread(b0, CURVE, 101.25, s), abs=1e-12)
    for r, b in zip(res, (b0, b1, b2)):
        m = risk_metrics(b, s, r.ytm)
        assert r.dv01 == pytest.approx(m.dv01, rel=1e-12)
        assert r.convexity == pytest.approx(m.convexity, rel=1e-12)
        assert r.curve_clean_price == pytest.approx(price_from_curve(b, CURVE, s).clean_price, abs=1e-11)


def test_bad_rows_do_not_stop_the_run() -> None:
    rows = _rows("OK,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,101.25,",
                 "BADCPN,2023-08-14,2033-08-14,7.18,2,30/360,STREET,0,101.25,",
                 "MATURED,2016-01-01,2026-12-05,0.07,2,30/360,STREET,0,100,",
                 "NOYIELD,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,-150,",
                 "OK2,2023-08-14,2030-08-14,0.07,2,30/360,STREET,0,99,")
    res = price_portfolio(rows, CURVE)
    assert [r.error is None for r in res] == [True, False, False, False, True]
    assert "coupon_rate" in res[1].error
    assert "maturity" in res[2].error
    assert "dirty price must be > 0" in res[3].error
    for r in res[1:4]:
        assert all(getattr(r, c) is None for c in ("ytm", "clean_price", "dv01", "z_spread"))
    assert res[4].ytm is not None
    s = summarise(res)
    assert (s["bonds"], s["priced"], s["errors"]) == (5, 2, 3)
    assert math.isfinite(s["total_dv01_per_100_face"])


def test_unsolvable_yield_isolated_by_scalar_fallback() -> None:
    rows = _rows("A,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,101,",
                 "B,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,1e300,")
    res = price_portfolio(rows, CURVE)        # (1e-300 would still be solvable: dirty = accrued)
    assert res[0].error is None
    assert "yield" in res[1].error
    assert res[1].ytm is None


def test_holiday_calendar_moves_settlement() -> None:
    cal = HolidayCalendar.from_dates([date(2026, 12, 7)])
    [r] = price_portfolio(_rows("A,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,101,"), CURVE, cal)
    assert r.settlement_date == date(2026, 12, 8)


def test_cells_order_and_determinism() -> None:
    rows = _rows("A,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,101,", "B,2024-01-15,2029-01-15,0.0777,1,ACT/365,XIRR,15,,")
    a, b = price_portfolio(rows, CURVE), price_portfolio(rows, CURVE)
    assert [r.cells() for r in a] == [r.cells() for r in b]
    assert len(a[0].cells()) == len(RESULT_COLUMNS)
    assert a[0].cells()[0] == "A"


def test_empty_portfolio() -> None:
    assert price_portfolio([], CURVE) == []
    assert summarise([]) == {"bonds": 0, "priced": 0, "errors": 0}


# --- batch engine vs scalar reference engine ------------------------------------------------

ADVERSARIAL = (
    "BADCPN,2023-08-14,2033-08-14,7.18,2,30/360,STREET,0,101.25,",       # parse error
    "NEG,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,-150,",          # dirty <= 0: no yield
    "UNSOLV,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,1e300,",      # above every price
    "OVF,2023-08-14,2073-08-14,0.07,2,30/360,STREET,0,,-1.99999999",     # risk overflows
    "HUGE,2023-08-14,2073-08-14,0.07,2,30/360,STREET,0,,1e300",          # risk not representable
    "NEARM,2023-08-14,2033-08-14,0.07,2,30/360,STREET,0,,-1.99995",      # y - 1bp <= -m
    "ZFAIL,2023-08-14,2033-08-14,0.0718,2,30/360,STREET,0,,400",         # priced; Z-spread > 1000%
    "ZFAIL2,2024-01-15,2029-01-15,0.0777,1,ACT/365,XIRR,15,,5000",
)


@pytest.fixture(scope="module")
def sample_book(tmp_path_factory: pytest.TempPathFactory) -> tuple[list[BondRow], ZeroCurve, HolidayCalendar]:
    from bondpricer.csvio import load_bonds, load_holidays
    from bondpricer.curve import build_curve
    from bondpricer.marketdata import load_snapshot
    from bondpricer.sampledata import generate

    d = tmp_path_factory.mktemp("engine_parity")
    paths = generate(d, seed=4242, n_random=250)        # 10k-bond parity runs in test_batch.py
    rows = [*load_bonds(paths["bonds"]), *_rows(*ADVERSARIAL)]
    return rows, build_curve(load_snapshot(paths["market"])), load_holidays(paths["holidays"])


def test_batch_engine_matches_scalar_engine(sample_book: tuple) -> None:
    """The default (batch) path must reproduce the scalar reference: identical text cells
    (ids, dates, quote sources, every error message) and every number within 1e-10."""
    rows, curve, cal = sample_book
    batch = price_portfolio(rows, curve, cal)                      # default engine
    scalar = price_portfolio(rows, curve, cal, engine="scalar")
    assert len(batch) == len(scalar) == len(rows)
    worst = 0.0
    for b, s in zip(batch, scalar):
        for col, x, y in zip(RESULT_COLUMNS, b.cells(), s.cells()):
            if isinstance(y, float):
                assert isinstance(x, float) and math.isfinite(x), (b.bond_id, col, x)
                assert abs(x - y) <= 1e-10, (b.bond_id, col, x, y)
                worst = max(worst, abs(x - y))
            else:
                assert x == y, (b.bond_id, col, x, y)
    assert worst < 1e-11                                           # typical gap is ~1e-13
    by_id = {r.bond_id: r for r in batch}
    assert sum(r.error is None for r in batch) == len(rows) - len(ADVERSARIAL)
    for bad in ("BADCPN", "NEG", "UNSOLV", "OVF", "HUGE", "NEARM"):
        assert by_id[bad].ytm is None and by_id[bad].error
    for z in ("ZFAIL", "ZFAIL2"):                                   # priced, only the spread failed
        assert by_id[z].dv01 is not None and by_id[z].z_spread is None
        assert by_id[z].error.startswith("z_spread: no Z-spread solution")


def test_batch_engine_is_deterministic_and_order_independent(sample_book: tuple) -> None:
    rows, curve, cal = sample_book
    base = [r.cells() for r in price_portfolio(rows, curve, cal)]
    assert [r.cells() for r in price_portfolio(rows, curve, cal)] == base
    rev = [r.cells() for r in price_portfolio(rows[::-1], curve, cal)]
    assert rev[::-1] == base                      # a bond's numbers never depend on its neighbours


def test_unknown_engine_rejected() -> None:
    with pytest.raises(ValidationError, match="engine must be one of"):
        price_portfolio([], CURVE, engine="gpu")
