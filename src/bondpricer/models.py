"""Immutable market-data and cash-flow objects.

The term sheet lives in ``bondpricer.bond.FixedRateBond``.

Units used throughout the package:
    * rates and yields are decimals (0.0718 means 7.18%);
    * prices, accrued interest, cash-flow amounts and DV01 are per 100 of face value;
    * ``FixedRateBond.face_value`` is carried only for notional-level reporting.

All objects validate themselves in ``__post_init__`` and raise ``ValidationError``
on bad input. Numeric fields are normalised to ``float``.
"""

from dataclasses import dataclass
from datetime import date

from bondpricer.errors import ValidationError
from bondpricer.validation import (
    require_date,
    require_finite,
    require_in_range,
    require_non_empty_str,
    require_positive,
)


@dataclass(frozen=True, slots=True)
class MarketQuote:
    """A market observation for one bond: exactly one of clean price or yield.

    Attributes:
        bond_id: Must match a ``FixedRateBond.bond_id``.
        trade_date: Trade date; settlement is derived as T+``settlement_days``
            business days unless ``settlement_date`` is given.
        clean_price: Clean price per 100 face (solve for yield).
        ytm: Yield as a decimal under the bond's ``yield_method`` (solve for price).
        settlement_date: Optional explicit settlement date overriding the T+n rule.
    """

    bond_id: str
    trade_date: date
    clean_price: float | None = None
    ytm: float | None = None
    settlement_date: date | None = None

    def __post_init__(self) -> None:
        """Validate fields and enforce exactly one of ``clean_price`` / ``ytm``."""
        require_non_empty_str(self.bond_id, "bond_id")
        where = f"quote {self.bond_id!r}"
        require_date(self.trade_date, f"{where}: trade_date")
        if (self.clean_price is None) == (self.ytm is None):
            raise ValidationError(f"{where}: provide exactly one of clean_price or ytm")
        if self.clean_price is not None:
            object.__setattr__(
                self, "clean_price", require_positive(self.clean_price, f"{where}: clean_price")
            )
        if self.ytm is not None:
            # (1 + y) must stay positive for XIRR discounting; STREET applies the tighter
            # y > -frequency bound at pricing time, where the frequency is known.
            object.__setattr__(
                self,
                "ytm",
                require_in_range(self.ytm, f"{where}: ytm", -1.0, float("inf"), lo_inclusive=False),
            )
        if self.settlement_date is not None:
            require_date(self.settlement_date, f"{where}: settlement_date")
            if self.settlement_date < self.trade_date:
                raise ValidationError(
                    f"{where}: settlement_date {self.settlement_date} is before trade_date {self.trade_date}"
                )


@dataclass(frozen=True, slots=True)
class CashFlow:
    """One scheduled payment per 100 face.

    Attributes:
        accrual_start: Unadjusted start of the coupon period.
        accrual_end: Unadjusted end of the coupon period (the coupon date).
        pay_date: Business-day-adjusted date the cash is paid.
        accrual_fraction: Year fraction of the period under the bond's day count.
        coupon: Coupon amount per 100 face.
        principal: Principal amount per 100 face (non-zero only at maturity).
    """

    accrual_start: date
    accrual_end: date
    pay_date: date
    accrual_fraction: float
    coupon: float
    principal: float = 0.0

    def __post_init__(self) -> None:
        """Validate dates are ordered and amounts are finite and non-negative."""
        require_date(self.accrual_start, "accrual_start")
        require_date(self.accrual_end, "accrual_end")
        require_date(self.pay_date, "pay_date")
        if self.accrual_end <= self.accrual_start:
            raise ValidationError(
                f"accrual_end {self.accrual_end} must be after accrual_start {self.accrual_start}"
            )
        for name in ("accrual_fraction", "coupon", "principal"):
            value = require_finite(getattr(self, name), name)
            if value < 0.0:
                raise ValidationError(f"{name} must be >= 0, got {value!r}")
            object.__setattr__(self, name, value)

    @property
    def amount(self) -> float:
        """Total cash paid on ``pay_date`` (coupon + principal)."""
        return self.coupon + self.principal
