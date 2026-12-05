"""External reference: our engine vs the spreadsheet bond functions PRICE, YIELD, ACCRINT,
DURATION and MDURATION (Microsoft Excel; Google Sheets has the same functions).

SOURCE
    Expected values are typed into a spreadsheet by a person, using the formulas below, and
    pasted into ``EXPECTED``. They are not produced by this code base. Until a value is pasted
    (``None``), its test is skipped, so the suite stays green. Record the application and
    version used in ``SPREADSHEET`` below.

SPREADSHEET LAYOUT (one row per case, row 2 = first case)
    A id | B settlement | C maturity | D rate | E yld | F pr | G redemption | H frequency | I basis
    Enter dates as =DATE(y,m,d) to avoid locale problems. G is always 100.

    PRICE      =PRICE(B2,C2,D2,E2,G2,H2,I2)
    YIELD      =YIELD(B2,C2,D2,F2,G2,H2,I2)
    ACCRINT    =ACCRINT(COUPPCD(B2,C2,H2,I2),COUPNCD(B2,C2,H2,I2),B2,D2,G2,H2,I2)
    DURATION   =DURATION(B2,C2,D2,E2,H2,I2)
    MDURATION  =MDURATION(B2,C2,D2,E2,H2,I2)
    ACCRINT cross-check, valid for every case:
               =D2*G2/H2*COUPDAYBS(B2,C2,H2,I2)/COUPDAYS(B2,C2,H2,I2)

    ACCRINT returns #NUM! when rate = 0 (X03) or when settlement is a coupon date (X05;
    ACCRINT needs issue < settlement). Paste the cross-check value (0) for those two.
    Format every result cell to 12 decimal places before copying (Excel shows at most 15
    significant digits).

    Excel basis codes: 0 = US (NASD) 30/360, 1 = Actual/actual, 3 = Actual/365. They map to our
    DayCount as in ``BASIS_TO_DAYCOUNT``. Every case uses STREET yield, compounded at the coupon
    frequency, which is what the spreadsheet functions assume.

WHERE OUR CONVENTION LEGITIMATELY DIFFERS FROM THE SPREADSHEET (and how the cases avoid it)
    1. No issue date or stubs. The spreadsheet functions assume a regular schedule rolled back
       from maturity. Every case is issued on a coupon date, so its schedule is regular.
    2. Final coupon period. With one coupon left, PRICE and YIELD switch to a simple-interest
       formula, while our STREET yield still compounds. Every case has at least 3 coupons left.
    3. Actual/365 (basis 3) with frequency > 1. The spreadsheet pays flat coupons of rate/f
       and measures the discount exponent as days / (365/f). Our ACT/365F (Indian corporate
       convention) pays rate x days/365 and uses days / (actual days in the period). The two
       coincide only for annual coupons over 365-day periods, so X08 and X09 are annual with
       no 29 February in any remaining period. X10, semi-annual, is compared on ACCRINT only
       (rate x days/365 in both). A separate test pins the price gap, about 0.04 per 100, so a
       silent convention change would be caught.
    4. Basis 1 is ACT/ACT-ICMA (actual days in the coupon period), not ACT/ACT-ISDA.
    5. Basis 0. The spreadsheet takes days-to-next-coupon as E - A rather than counting them,
       and its February month-end handling differs between functions. Every date in the 30/360
       cases is on day 28 or earlier, where counting and subtracting agree.
    6. Business days. The spreadsheet ignores holidays and weekends. STREET time uses
       unadjusted coupon dates in our engine too, and the cases use UNADJUSTED payment dates.

TOLERANCES
    PRICE, ACCRINT, DURATION and MDURATION use 1e-9: per 100 face or in years, far above the
    12-decimal paste rounding and the ~1e-13 summation noise. YIELD uses 1e-8 (0.0001 bp),
    because the spreadsheet's YIELD stops iterating at its own tolerance.
"""

from dataclasses import dataclass
from datetime import date

import pytest

from bondpricer.accrued import accrued_interest, locate_period
from bondpricer.bond import FixedRateBond
from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, YieldMethod
from bondpricer.risk import risk_metrics
from bondpricer.solver import yield_from_price

SPREADSHEET = "<application and version, e.g. Microsoft Excel 365 v2611 or Google Sheets, date>"

BASIS_TO_DAYCOUNT = {0: DayCount.THIRTY_360_US, 1: DayCount.ACT_ACT_ICMA, 3: DayCount.ACT_365F}
METRICS = ("PRICE", "YIELD", "ACCRINT", "DURATION", "MDURATION")
TOL = {"PRICE": 1e-9, "YIELD": 1e-8, "ACCRINT": 1e-9, "DURATION": 1e-9, "MDURATION": 1e-9}


@dataclass(frozen=True, slots=True)
class Case:
    """Spreadsheet inputs for one bond. ``issue`` exists only for our term sheet (note 1)."""

    case_id: str
    issue: date
    settlement: date
    maturity: date
    rate: float
    yld: float          # input to PRICE, DURATION, MDURATION
    pr: float           # clean price, input to YIELD
    frequency: int
    basis: int
    comparable: tuple[str, ...] = METRICS   # metrics whose conventions coincide (see note 3)

    def bond(self) -> FixedRateBond:
        """Our term sheet for this case."""
        return FixedRateBond(
            bond_id=self.case_id, issue_date=self.issue, maturity_date=self.maturity,
            coupon_rate=self.rate, frequency=Frequency(self.frequency),
            day_count=BASIS_TO_DAYCOUNT[self.basis], yield_method=YieldMethod.STREET,
            business_day=BusinessDayConvention.UNADJUSTED,
        )


CASES = (
    # 30/360 US (basis 0)
    Case("X01", date(2026, 11, 15), date(2027, 2, 10), date(2036, 11, 15), 0.0575, 0.0650, 95.25, 2, 0),
    Case("X02", date(2026, 8, 20), date(2027, 1, 27), date(2031, 8, 20), 0.0425, 0.03875, 101.40, 4, 0),
    Case("X03", date(2026, 5, 15), date(2027, 3, 3), date(2033, 5, 15), 0.0, 0.0410, 76.50, 1, 0),   # zero coupon
    # ACT/ACT (basis 1 = ICMA)
    Case("X04", date(2023, 8, 14), date(2027, 5, 20), date(2033, 8, 14), 0.0718, 0.0705, 100.75, 2, 1),
    Case("X05", date(2022, 1, 17), date(2028, 1, 17), date(2032, 1, 17), 0.0654, 0.0690, 98.10, 2, 1),  # on a coupon date
    Case("X06", date(2025, 3, 10), date(2028, 2, 29), date(2035, 3, 10), 0.0800, 0.0925, 93.00, 1, 1),  # leap day, 366-day period
    Case("X07", date(2025, 10, 5), date(2027, 7, 4), date(2030, 10, 5), 0.0510, 0.0460, 101.90, 4, 1),   # day before a coupon
    # ACT/365 (basis 3): annual over 365-day periods, where the conventions coincide
    Case("X08", date(2026, 6, 15), date(2028, 7, 10), date(2031, 6, 15), 0.0765, 0.0790, 99.20, 1, 3),
    Case("X09", date(2025, 9, 25), date(2029, 1, 8), date(2031, 9, 25), 0.0910, 0.0840, 101.60, 1, 3),
    # ACT/365 semi-annual: conventions differ by design (note 3), so only ACCRINT is compared
    Case("X10", date(2024, 4, 12), date(2027, 6, 3), date(2034, 4, 12), 0.0726, 0.0745, 99.10, 2, 3,
         comparable=("ACCRINT",)),
)

# Paste the spreadsheet results here (decimals, 12 places). None = not pasted yet (skipped).
EXPECTED: dict[str, dict[str, float | None]] = {
    "X01": {"PRICE": None, "YIELD": None, "ACCRINT": None, "DURATION": None, "MDURATION": None},
    "X02": {"PRICE": None, "YIELD": None, "ACCRINT": None, "DURATION": None, "MDURATION": None},
    "X03": {"PRICE": None, "YIELD": None, "ACCRINT": None, "DURATION": None, "MDURATION": None},
    "X04": {"PRICE": None, "YIELD": None, "ACCRINT": None, "DURATION": None, "MDURATION": None},
    "X05": {"PRICE": None, "YIELD": None, "ACCRINT": None, "DURATION": None, "MDURATION": None},
    "X06": {"PRICE": None, "YIELD": None, "ACCRINT": None, "DURATION": None, "MDURATION": None},
    "X07": {"PRICE": None, "YIELD": None, "ACCRINT": None, "DURATION": None, "MDURATION": None},
    "X08": {"PRICE": None, "YIELD": None, "ACCRINT": None, "DURATION": None, "MDURATION": None},
    "X09": {"PRICE": None, "YIELD": None, "ACCRINT": None, "DURATION": None, "MDURATION": None},
    "X10": {"PRICE": None, "YIELD": None, "ACCRINT": None, "DURATION": None, "MDURATION": None},
}


def ours(case: Case, metric: str) -> float:
    """Our engine's value for one spreadsheet function."""
    bond = case.bond()
    if metric == "YIELD":
        return yield_from_price(bond, case.settlement, case.pr)
    if metric == "ACCRINT":
        return accrued_interest(bond, case.settlement)
    r = risk_metrics(bond, case.settlement, case.yld)
    return {"PRICE": r.clean_price, "DURATION": r.macaulay_duration, "MDURATION": r.modified_duration}[metric]


def _expected(case: Case, metric: str) -> float:
    value = EXPECTED[case.case_id][metric]
    if value is None:
        pytest.skip(f"{case.case_id} {metric}: spreadsheet value not pasted yet")
    return value


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.case_id)
def test_cases_stay_inside_the_comparable_region(case: Case) -> None:
    """Guards the case design behind the notes in the module docstring. It runs without
    spreadsheet values."""
    bond = case.bond()
    schedule = bond.schedule()
    i = locate_period(schedule, case.settlement)
    remaining = schedule.n_periods - i
    assert remaining >= 3, "note 2: keep out of the final coupon period"
    # note 1: issued on the grid, so every period is a regular one
    assert all(d.day == case.maturity.day for d in schedule.accrual_dates), schedule.accrual_dates
    assert all(
        schedule.accrual_dates[k + 1] == _add_months(schedule.accrual_dates[k], 12 // case.frequency)
        for k in range(schedule.n_periods)
    )
    if case.basis == 0:   # note 5
        assert all(d.day <= 28 for d in (*schedule.accrual_dates, case.settlement))
    if case.basis == 3 and "PRICE" in case.comparable:   # note 3
        assert case.frequency == 1
        days = [(schedule.accrual_dates[k + 1] - schedule.accrual_dates[k]).days
                for k in range(i, schedule.n_periods)]
        assert days == [365] * remaining, days
    assert set(case.comparable) <= set(METRICS)
    assert set(EXPECTED[case.case_id]) == set(METRICS)


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    return date(d.year + y, m + 1, d.day)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.case_id)
def test_matches_spreadsheet(case: Case, metric: str) -> None:
    """Our value equals the pasted spreadsheet value for every metric whose convention coincides."""
    if metric not in case.comparable:
        pytest.skip(f"{case.case_id} {metric}: convention differs by design (module docstring note 3)")
    expected = _expected(case, metric)
    got = ours(case, metric)
    assert abs(got - expected) <= TOL[metric], f"{case.case_id} {metric}: ours {got!r}, spreadsheet {expected!r}"


@pytest.mark.parametrize("case", [c for c in CASES if c.comparable != METRICS], ids=lambda c: c.case_id)
def test_act365_semiannual_price_differs_by_design(case: Case) -> None:
    """Note 3: for semi-annual ACT/365 the spreadsheet pays rate/f coupons and discounts over
    365/f-day periods, while we pay rate x days/365 and discount over actual period days. The gap
    is real (about 0.04 per 100 for X10), not rounding. If it ever falls below 1e-3, someone
    has changed our ACT/365F convention."""
    assert abs(ours(case, "PRICE") - _expected(case, "PRICE")) > 1e-3
