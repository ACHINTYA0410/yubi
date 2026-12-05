"""Shared pytest fixtures."""

from datetime import date
from typing import Any, Callable

import pytest

from bondpricer.bond import FixedRateBond
from bondpricer.enums import DayCount, Frequency


def _bond(**overrides: Any) -> FixedRateBond:
    """Build a valid 5y 7.18% semi-annual 30/360 G-Sec-like bond, with field overrides."""
    fields: dict[str, Any] = dict(
        bond_id="IN0020230001",
        issue_date=date(2023, 8, 14),
        maturity_date=date(2028, 8, 14),
        coupon_rate=0.0718,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.THIRTY_360,
    )
    fields.update(overrides)
    return FixedRateBond(**fields)


@pytest.fixture
def make_bond() -> Callable[..., FixedRateBond]:
    """Factory fixture: ``make_bond(coupon_rate=0.05)`` returns a valid FixedRateBond."""
    return _bond
