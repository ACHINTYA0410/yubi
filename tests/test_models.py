"""Tests for MarketQuote and CashFlow validation."""

from datetime import date
from typing import Any

import pytest

from bondpricer.errors import ValidationError
from bondpricer.models import CashFlow, MarketQuote


# --- MarketQuote -------------------------------------------------------------------

def test_quote_price_or_yield() -> None:
    q = MarketQuote("X", date(2024, 1, 2), clean_price=99)
    assert q.clean_price == 99.0 and type(q.clean_price) is float and q.ytm is None
    q = MarketQuote("X", date(2024, 1, 2), ytm=0.07)
    assert q.ytm == 0.07 and q.clean_price is None
    MarketQuote("X", date(2024, 1, 2), ytm=-0.005)  # negative yields are legitimate


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({}, "exactly one"),
        ({"clean_price": 99.0, "ytm": 0.07}, "exactly one"),
        ({"clean_price": 0.0}, "clean_price"),
        ({"clean_price": -5.0}, "clean_price"),
        ({"clean_price": float("nan")}, "clean_price"),
        ({"ytm": -1.0}, "ytm"),
        ({"ytm": float("inf")}, "ytm"),
        ({"ytm": 0.07, "settlement_date": date(2024, 1, 1)}, "before trade_date"),
    ],
)
def test_quote_rejects_invalid(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        MarketQuote("X", date(2024, 1, 2), **kwargs)


def test_quote_settlement_override_same_day_ok() -> None:
    q = MarketQuote("X", date(2024, 1, 2), ytm=0.07, settlement_date=date(2024, 1, 2))
    assert q.settlement_date == date(2024, 1, 2)


# --- CashFlow ----------------------------------------------------------------------

def test_cashflow_amount() -> None:
    cf = CashFlow(date(2028, 2, 14), date(2028, 8, 14), date(2028, 8, 14), 0.5, 3.59, 100)
    assert cf.amount == pytest.approx(103.59, rel=1e-15)
    assert type(cf.principal) is float


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"accrual_end": date(2028, 2, 14)}, "must be after accrual_start"),
        ({"accrual_fraction": -0.1}, "accrual_fraction must be >= 0"),
        ({"coupon": float("nan")}, "coupon must be finite"),
        ({"principal": -1.0}, "principal must be >= 0"),
        ({"pay_date": "2028-08-14"}, "pay_date"),
    ],
)
def test_cashflow_rejects_invalid(kwargs: dict[str, Any], match: str) -> None:
    fields: dict[str, Any] = dict(accrual_start=date(2028, 2, 14), accrual_end=date(2028, 8, 14),
                                  pay_date=date(2028, 8, 14), accrual_fraction=0.5, coupon=3.59)
    fields.update(kwargs)
    with pytest.raises(ValidationError, match=match):
        CashFlow(**fields)
