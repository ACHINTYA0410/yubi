"""Term sheet of a fixed-rate bullet bond, with schedule and cash-flow generation."""

from dataclasses import dataclass
from functools import lru_cache
from datetime import date

from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.cashflows import build_cashflows
from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, StubType, YieldMethod
from bondpricer.errors import ValidationError
from bondpricer.models import CashFlow
from bondpricer.schedule import Schedule, check_first_coupon_on_grid, generate_schedule
from bondpricer.validation import (
    require_date,
    require_enum,
    require_in_range,
    require_int_in_range,
    require_non_empty_str,
    require_positive,
)

MAX_SETTLEMENT_DAYS = 30
SHORTEST_MONTH_DAYS = 28


@dataclass(frozen=True, slots=True)
class FixedRateBond:
    """Term sheet of a fixed-rate bullet bond. All fields are validated on construction.

    Attributes:
        bond_id: Unique identifier (e.g. ISIN).
        issue_date: Interest accrual start date.
        maturity_date: Final (unadjusted) redemption date.
        coupon_rate: Annual coupon as a decimal; 0 for zero-coupon bonds.
        frequency: Coupons per year (1, 2, 4, 12); also STREET-yield compounding frequency.
        day_count: Convention for coupon amounts, accrued interest and the STREET
            first-period fraction.
        face_value: Notional of one bond, for reporting only (prices are per 100).
        redemption_pct: Principal repaid at maturity, as % of face (100 = par).
        yield_method: STREET (default), XIRR (SEBI corporate-bond convention) or SIMPLE
            (RBI T-bill / money-market simple yield; single remaining cash flow only).
        business_day: Roll rule for payment dates. Accrual always uses unadjusted dates.
        end_of_month: If True and maturity is a month-end, all coupon dates are month-ends.
        settlement_days: Business days from trade date to settlement (default T+1).
        ex_coupon_days: Calendar days before a coupon date on which the bond goes
            ex-interest (record date); a buyer settling inside that window does not receive
            that coupon. Default 0 (no ex-period).
        first_coupon_date: Optional explicit first coupon date; must be on the maturity grid.
        stub: Short or long front stub when issue is off the grid and no first coupon is given.
    """

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    frequency: Frequency
    day_count: DayCount
    face_value: float = 100.0
    redemption_pct: float = 100.0
    yield_method: YieldMethod = YieldMethod.STREET
    business_day: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    end_of_month: bool = True
    settlement_days: int = 1
    ex_coupon_days: int = 0
    first_coupon_date: date | None = None
    stub: StubType = StubType.SHORT_FRONT

    def __post_init__(self) -> None:
        """Validate every field; normalise numerics to float."""
        require_non_empty_str(self.bond_id, "bond_id")
        where = f"bond {self.bond_id!r}"
        require_date(self.issue_date, f"{where}: issue_date")
        require_date(self.maturity_date, f"{where}: maturity_date")
        if self.maturity_date <= self.issue_date:
            raise ValidationError(
                f"{where}: maturity_date {self.maturity_date} must be after issue_date {self.issue_date}"
            )
        # Coupons are decimals. A value >= 1 (100%) is almost certainly a percent typo
        # such as 7.18 instead of 0.0718, so we reject it instead of guessing.
        coupon = require_in_range(self.coupon_rate, f"{where}: coupon_rate", 0.0, 1.0, hi_inclusive=False)
        object.__setattr__(self, "coupon_rate", coupon)
        require_enum(self.frequency, Frequency, f"{where}: frequency")
        require_enum(self.day_count, DayCount, f"{where}: day_count")
        require_enum(self.yield_method, YieldMethod, f"{where}: yield_method")
        require_enum(self.business_day, BusinessDayConvention, f"{where}: business_day")
        require_enum(self.stub, StubType, f"{where}: stub")
        object.__setattr__(self, "face_value", require_positive(self.face_value, f"{where}: face_value"))
        object.__setattr__(
            self, "redemption_pct", require_positive(self.redemption_pct, f"{where}: redemption_pct")
        )
        if not isinstance(self.end_of_month, bool):
            raise ValidationError(f"{where}: end_of_month must be bool, got {self.end_of_month!r}")
        require_int_in_range(self.settlement_days, f"{where}: settlement_days", 0, MAX_SETTLEMENT_DAYS)
        # The ex-period must be shorter than the shortest possible regular coupon period.
        max_ex = SHORTEST_MONTH_DAYS * self.frequency.months - 1
        require_int_in_range(self.ex_coupon_days, f"{where}: ex_coupon_days", 0, max_ex)
        if self.first_coupon_date is not None:
            require_date(self.first_coupon_date, f"{where}: first_coupon_date")
            if not self.issue_date < self.first_coupon_date <= self.maturity_date:
                raise ValidationError(
                    f"{where}: first_coupon_date {self.first_coupon_date} must satisfy "
                    f"issue_date < first_coupon_date <= maturity_date"
                )
            check_first_coupon_on_grid(
                self.maturity_date, self.frequency, self.end_of_month, self.first_coupon_date
            )

    def schedule(self, calendar: HolidayCalendar = WEEKENDS_ONLY) -> Schedule:
        """Generate the coupon schedule (unadjusted accrual dates + adjusted payment dates).

        Schedules are immutable and depend only on the date terms and calendar, so they are
        memoised (bounded LRU): pricing, curve pricing and Z-spread share one per bond.
        """
        return _cached_schedule(self.issue_date, self.maturity_date, self.frequency, self.first_coupon_date,
                                self.end_of_month, self.stub, self.business_day, calendar)

    def cashflows(self, calendar: HolidayCalendar = WEEKENDS_ONLY) -> list[CashFlow]:
        """Return the bond's cash flows per 100 face; principal is paid with the last coupon."""
        return build_cashflows(self, self.schedule(calendar))


@lru_cache(maxsize=4096)
def _cached_schedule(
    issue: date, maturity: date, frequency: Frequency, first_coupon: date | None, eom: bool,
    stub: StubType, business_day: BusinessDayConvention, calendar: HolidayCalendar,
) -> Schedule:
    return generate_schedule(issue, maturity, frequency, first_coupon_date=first_coupon, end_of_month=eom,
                             stub=stub, business_day=business_day, calendar=calendar)
