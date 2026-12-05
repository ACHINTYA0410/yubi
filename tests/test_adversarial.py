"""Adversarial inputs: malformed CSV, absurd term sheets, extreme tenors, unsolvable prices."""

from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from bondpricer.accrued import accrued_interest
from bondpricer.batch import risk_batch, solve_yields
from bondpricer.batch_pack import BatchBook
from bondpricer.bond import FixedRateBond
from bondpricer.enums import DayCount, Frequency, YieldMethod
from bondpricer.errors import ConvergenceError, DataError, ValidationError
from bondpricer.marketdata import parse_snapshot
from bondpricer.pricing import build_profile, clean_price_from_yield, dirty_price_from_yield
from bondpricer.risk import risk_metrics
from bondpricer.solver import yield_from_price

HEADER = "valuation_date,tenor,rate_type,rate"
GSEC = FixedRateBond("GS2033", date(2023, 8, 14), date(2033, 8, 14), 0.0718, Frequency.SEMI_ANNUAL,
                     DayCount.THIRTY_360)


# --- malformed CSV rows -------------------------------------------------------------------------

@pytest.mark.parametrize(
    "row, message",
    [
        ("2024-05-03,1Y,ZERO,0.0_7", "is not a number"),           # Python float() would accept
        ("2024-05-03,1Y,ZERO,7%", "is not a number"),
        ("2024-05-03,1Y,ZERO,0x1p-4", "is not a number"),
        ("2024-05-03,1Y,ZERO,0.07\x00", "is not a number"),
        ("2024-05-03,1Y,ZERO,1e999", "not finite"),
        ("2024-05-03,1Y,ZERO,Infinity", "not finite"),
        ("2024-05-03,１Y,ZERO,0.07", "invalid tenor"),             # full-width digit
        ("２０２４-05-03,1Y,ZERO,0.07", "valuation_date"),
        ("2024/05/03,1Y,ZERO,0.07", "valuation_date"),
        ("2024-02-30,1Y,ZERO,0.07", "valuation_date"),
        ("2024-05-03,1Y,ZERO,0.07,extra", "expected 4 columns, got 5"),
        ("2024-05-03;1Y;ZERO;0.07", "expected 4 columns, got 1"),
        ('"2024-05-03,1Y",ZERO,0.07', "expected 4 columns, got 3"),
        pytest.param("x" * 100_000, "expected 4 columns, got 1", id="100k-char-row"),
        ("2024-05-03,,ZERO,0.07", "tenor"),
        ("2024-05-03,1Y,,0.07", "rate_type"),
    ],
)
def test_malformed_snapshot_rows_are_rejected_with_line_numbers(row: str, message: str) -> None:
    with pytest.raises(DataError) as exc:
        parse_snapshot([HEADER, "2024-05-03,6M,ZERO,0.068", row], source="m.csv")
    assert "m.csv:3:" in str(exc.value)
    assert message in str(exc.value)


def test_quoted_cells_and_signs_are_fine() -> None:
    snap = parse_snapshot([HEADER, '"2024-05-03","1Y","ZERO"," +0.07"', "2024-05-03,2Y,ZERO,7.1e-2"])
    assert [q.rate for q in snap.quotes] == [0.07, 0.071]


def test_many_bad_rows_reported_together() -> None:
    rows = [f"2024-05-03,{k}Y,ZERO,bad{k}" for k in range(1, 51)]
    with pytest.raises(DataError, match=r"^50 problem\(s\)"):
        parse_snapshot([HEADER, *rows])


# --- absurd term sheets -------------------------------------------------------------------------

@pytest.mark.parametrize("coupon", [1.0, 1.5, 7.18, 100.0, -0.01, float("nan"), float("inf")])
def test_coupon_of_100_percent_or_more_is_rejected(coupon: float) -> None:
    """Coupons are decimals; 7.18 (meaning 7.18%) or >= 100% is a data error, not a bond."""
    with pytest.raises(ValidationError, match="coupon_rate"):
        replace(GSEC, coupon_rate=coupon)


@pytest.mark.parametrize("maturity", [date(2023, 8, 13), date(2023, 8, 14), date(1999, 1, 1)])
def test_maturity_not_after_issue_is_rejected(maturity: date) -> None:
    with pytest.raises(ValidationError, match="must be after issue_date"):
        replace(GSEC, maturity_date=maturity)


# --- 50-year bonds and monthly coupons -----------------------------------------------------------

LONG_GSEC = FixedRateBond("GS2074", date(2024, 4, 15), date(2074, 4, 15), 0.0734, Frequency.SEMI_ANNUAL,
                          DayCount.THIRTY_360)
LONG_MONTHLY = FixedRateBond("MLD2074", date(2024, 4, 15), date(2074, 4, 15), 0.0899, Frequency.MONTHLY,
                             DayCount.ACT_365F, yield_method=YieldMethod.XIRR)


@pytest.mark.parametrize("bond", [LONG_GSEC, replace(LONG_GSEC, frequency=Frequency.MONTHLY)])
def test_50y_bond_prices_at_par_on_coupon_date(bond: FixedRateBond) -> None:
    s = date(2034, 4, 15)                       # a coupon date, 40 years left
    assert accrued_interest(bond, s) == 0.0
    assert dirty_price_from_yield(bond, s, bond.coupon_rate) == pytest.approx(100.0, abs=1e-11)


@pytest.mark.parametrize("bond", [LONG_GSEC, LONG_MONTHLY])
@pytest.mark.parametrize("ytm", [-0.01, 0.0, 0.0734, 0.25])
def test_50y_and_monthly_round_trip_risk_and_batch(bond: FixedRateBond, ytm: float) -> None:
    s = date(2024, 5, 6)
    profile = build_profile(bond, s)
    assert len(profile.amounts) == (600 if bond.frequency is Frequency.MONTHLY else 100)
    clean = clean_price_from_yield(bond, s, ytm)
    assert yield_from_price(bond, s, clean) == pytest.approx(ytm, abs=1e-12)
    r = risk_metrics(bond, s, ytm)
    assert 0.0 < r.macaulay_duration < 50.0
    assert r.convexity > 0.0
    assert r.dv01 == pytest.approx(r.dv01_fd, rel=1e-5)
    book = BatchBook.from_bonds([bond], [s])
    b = risk_batch(book, ytm)
    assert b.dirty_price[0] == pytest.approx(r.dirty_price, abs=1e-10)
    assert b.convexity[0] == pytest.approx(r.convexity, abs=1e-10)
    assert book.blocks[0].width == (1024 if bond.frequency is Frequency.MONTHLY else 128)


def test_monthly_accrued_and_coupon_amounts() -> None:
    bond = replace(GSEC, frequency=Frequency.MONTHLY)
    flows = bond.cashflows()
    assert len(flows) == 120
    assert all(cf.coupon == pytest.approx(0.0718 / 12 * 100, rel=1e-15) for cf in flows)   # 30/360
    assert accrued_interest(bond, date(2024, 5, 29)) == pytest.approx(0.0718 * 100 * 15 / 360, rel=1e-15)


# --- prices with no valid yield ------------------------------------------------------------------

@pytest.mark.parametrize("clean, error, match", [
    (-5.0, ValidationError, "dirty price must be > 0"),
    (float("nan"), ValidationError, "clean_price"),
    (1e-300, ConvergenceError, "no yield solution"),
    (1e300, ConvergenceError, "no (representable )?yield"),
])
def test_price_with_no_valid_yield(clean: float, error: type, match: str) -> None:
    s = date(2024, 8, 14)                        # coupon date: accrued 0, dirty == clean
    with pytest.raises(error, match=match):
        yield_from_price(GSEC, s, clean)


def test_ex_coupon_clean_price_equal_to_minus_accrued_has_no_yield() -> None:
    bond = replace(GSEC, ex_coupon_days=7)
    s = date(2024, 8, 12)                        # inside the record period
    acc = accrued_interest(bond, s)
    assert acc < 0.0
    with pytest.raises(ValidationError, match="dirty price must be > 0"):
        yield_from_price(bond, s, -acc)


def test_batch_reports_the_unsolvable_bond() -> None:
    book = BatchBook.from_bonds([GSEC, LONG_GSEC], [date(2024, 8, 14), date(2024, 8, 14)])
    with pytest.raises(ConvergenceError, match=r"bond 'GS2074' \(row 1\)"):
        solve_yields(book, [100.0, 1e-300])


# --- one day to maturity -------------------------------------------------------------------------

@pytest.mark.parametrize("method", list(YieldMethod))
def test_one_day_to_maturity(method: YieldMethod) -> None:
    bond = replace(GSEC, yield_method=method)
    s = date(2033, 8, 12)                        # Friday; maturity Sunday 14-Aug, paid Monday 15-Aug
    s = date(2033, 8, 13) if method is YieldMethod.STREET else s
    profile = build_profile(bond, s)
    assert len(profile.amounts) == 1
    assert profile.amounts[0] == pytest.approx(100 + 3.59, rel=1e-15)
    y = 0.0718
    r = risk_metrics(bond, s, y)
    t = profile.times[0]
    m = profile.periods_per_year
    assert r.dirty_price == pytest.approx(103.59 * (1 + y / m) ** -t, rel=1e-14)
    assert r.macaulay_duration == pytest.approx(t / m, rel=1e-14)
    assert 0.0 < r.dv01 < 1e-3
    assert yield_from_price(bond, s, r.clean_price) == pytest.approx(y, abs=1e-10)
    b = risk_batch(BatchBook.from_bonds([bond], [s]), y)
    assert b.dirty_price[0] == pytest.approx(r.dirty_price, abs=1e-12)


def test_one_day_bond_and_settlement_on_maturity() -> None:
    bond = FixedRateBond("ONE", date(2024, 5, 6), date(2024, 5, 7), 0.07, Frequency.ANNUAL, DayCount.ACT_365F)
    p = dirty_price_from_yield(bond, date(2024, 5, 6), 0.07)
    # Coupon: ACT/365F stub = 7% x 1/365. Street exponent: 1 day of the notional annual period
    # 7-May-2023 .. 7-May-2024, which is 366 days long (contains 29-Feb), so t = 1/366.
    assert p == pytest.approx((100 + 7 / 365) / 1.07 ** (1 / 366), rel=1e-13)
    with pytest.raises(ValidationError, match="on or after maturity"):
        dirty_price_from_yield(bond, date(2024, 5, 7), 0.07)
    assert np.isfinite(p)
