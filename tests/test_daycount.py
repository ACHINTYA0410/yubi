"""Tests for day-count fractions: reference values, February/leap edge cases, invariants.

Sources cited below:
  [ISDA-2006] ISDA 2006 Definitions, Section 4.16 (day count fraction definitions:
              (b) Actual/Actual (ISDA), (c) Actual/Actual (ICMA), (d) Actual/365 (Fixed),
              (e) Actual/360, (f) 30/360 Bond Basis, (g) 30E/360 Eurobond Basis).
  [ISDA-1998] ISDA, "EMU and Market Conventions: Recent Developments" (1998), Section on
              Actual/Actual, worked examples (a)-(d) comparing ISDA and ISMA/ICMA results.
  [SIA]       SIFMA (formerly SIA), "Standard Securities Calculation Methods", 30/360 rules
              incl. the last-day-of-February rule.
For conventions whose definition is a closed-form formula with no published worked
example we know of (30/360 variants, ACT/360, ACT/365F), the expected integers below are
derived by hand from the cited definition and shown in the comment.
"""

from datetime import date, timedelta

import numpy as np
import pytest

from bondpricer.dates import end_of_month
from bondpricer.daycount import (
    act_act_icma,
    thirty_360_days,
    thirty_360_us_days,
    thirty_e_360_days,
    year_fraction,
)
from bondpricer.enums import DayCount, Frequency
from bondpricer.errors import ConventionError, ValidationError

NON_ICMA = [dc for dc in DayCount if dc is not DayCount.ACT_ACT_ICMA]


# --- 30/360 family: textbook values ----------------------------------------------------

@pytest.mark.parametrize(
    "start, end, bond_basis, us, eurobond",
    [
        # [ISDA-2006] 4.16(f)/(g), [SIA]: 360*(Y2-Y1) + 30*(M2-M1) + (D2-D1) after day rules.
        (date(2024, 1, 15), date(2024, 7, 15), 180, 180, 180),  # regular half-year, no rules fire
        (date(2024, 1, 31), date(2024, 3, 31), 60, 60, 60),     # D1=31->30, so D2=31->30 in all
        (date(2024, 1, 15), date(2024, 3, 31), 76, 76, 75),     # only 30E clamps D2 when D1 < 30
        (date(2024, 1, 30), date(2024, 7, 31), 180, 180, 180),  # D1=30 -> D2=31 becomes 30
        (date(2023, 12, 31), date(2024, 1, 1), 1, 1, 1),        # year boundary
    ],
)
def test_thirty_360_textbook(start: date, end: date, bond_basis: int, us: int, eurobond: int) -> None:
    assert thirty_360_days(start, end) == bond_basis
    assert thirty_360_us_days(start, end) == us
    assert thirty_e_360_days(start, end) == eurobond
    assert year_fraction(DayCount.THIRTY_360, start, end) == bond_basis / 360
    assert year_fraction(DayCount.THIRTY_360_US, start, end) == us / 360
    assert year_fraction(DayCount.THIRTY_E_360, start, end) == eurobond / 360


# --- 30/360 family: February end-of-month cases ------------------------------------------

@pytest.mark.parametrize(
    "start, end, bond_basis, us, eurobond",
    [
        # Feb 28 in a NON-leap year is month-end: only 30/360 US lifts it to day 30 [SIA].
        (date(2023, 2, 28), date(2023, 8, 31), 183, 180, 182),
        # Feb 29 in a leap year is month-end: same pattern.
        (date(2024, 2, 29), date(2024, 8, 31), 182, 180, 181),
        # Feb 28 in a LEAP year is NOT month-end: no February rule applies anywhere.
        (date(2024, 2, 28), date(2024, 8, 31), 183, 183, 182),
        (date(2024, 2, 28), date(2024, 8, 28), 180, 180, 180),
        # Period ENDING on the last day of Feb (start not Feb): D2 is left as 28/29.
        (date(2023, 8, 31), date(2024, 2, 29), 179, 179, 179),
        (date(2022, 8, 31), date(2023, 2, 28), 178, 178, 178),
        # Feb-end to Feb-end across a leap year: US rule 1 makes it exactly 360.
        (date(2023, 2, 28), date(2024, 2, 29), 361, 360, 361),
        (date(2024, 2, 29), date(2025, 2, 28), 359, 360, 359),
    ],
)
def test_thirty_360_february_end_of_month(
    start: date, end: date, bond_basis: int, us: int, eurobond: int
) -> None:
    assert thirty_360_days(start, end) == bond_basis
    assert thirty_360_us_days(start, end) == us
    assert thirty_e_360_days(start, end) == eurobond


def test_thirty_360_us_month_end_feb_aug_coupons() -> None:
    """Month-end Feb/Aug bond under 30/360 US [SIA]:
    Feb-end -> Aug-31 is always 180 (D1 lifted to 30, then D2=31 -> 30), but
    Aug-31 -> Feb-end is 178 or 179: rule 1 only lifts D2 when D1 is ALSO Feb-end.
    Bond Basis gives 183/182 for the first half, so the US rule is the one that matters here.
    """
    for year in range(2019, 2031):
        feb_end = end_of_month(date(year, 2, 1))
        aug_end = date(year, 8, 31)
        next_feb_end = end_of_month(date(year + 1, 2, 1))
        assert thirty_360_us_days(feb_end, aug_end) == 180
        assert thirty_360_us_days(aug_end, next_feb_end) == 150 + next_feb_end.day
        assert thirty_360_days(feb_end, aug_end) == 180 + (31 - feb_end.day)


def test_thirty_360_full_year_is_exactly_one() -> None:
    for d in (date(2023, 1, 15), date(2023, 2, 28), date(2024, 8, 31), date(2023, 3, 30)):
        assert year_fraction(DayCount.THIRTY_360, d, d.replace(year=d.year + 1)) == 1.0


# --- ACT/360 and ACT/365F ----------------------------------------------------------------

def test_act_360_and_365f_textbook() -> None:
    # [ISDA-2006] 4.16(d)/(e): actual days / 365 or / 360.
    # 1-Jan-2024 .. 1-Jan-2025 spans the leap year: 366 actual days.
    s, e = date(2024, 1, 1), date(2025, 1, 1)
    assert year_fraction(DayCount.ACT_360, s, e) == 366 / 360
    assert year_fraction(DayCount.ACT_365F, s, e) == 366 / 365
    # 15-Jan-2023 .. 15-Jul-2023: 181 actual days.
    s, e = date(2023, 1, 15), date(2023, 7, 15)
    assert year_fraction(DayCount.ACT_360, s, e) == 181 / 360
    assert year_fraction(DayCount.ACT_365F, s, e) == 181 / 365


# --- ACT/ACT ISDA and ICMA: published worked examples [ISDA-1998] --------------------------

def test_act_act_example_a_regular_period_crossing_into_leap_year() -> None:
    # [ISDA-1998] (a): semi-annual, 1-Nov-2003 .. 1-May-2004.
    s, e = date(2003, 11, 1), date(2004, 5, 1)
    isda = year_fraction(DayCount.ACT_ACT_ISDA, s, e)
    assert isda == 61 / 365 + 121 / 366
    assert isda == pytest.approx(0.49772438056, abs=1e-11)
    icma = year_fraction(DayCount.ACT_ACT_ICMA, s, e, ref_start=s, ref_end=e,
                         frequency=Frequency.SEMI_ANNUAL)
    assert icma == 0.5


def test_act_act_example_b_short_first_period() -> None:
    # [ISDA-1998] (b): annual, 1-Feb-1999 .. 1-Jul-1999; notional period 1-Jul-1998 .. 1-Jul-1999.
    s, e = date(1999, 2, 1), date(1999, 7, 1)
    assert year_fraction(DayCount.ACT_ACT_ISDA, s, e) == pytest.approx(0.41095890411, abs=1e-11)
    icma = act_act_icma(s, e, date(1998, 7, 1), date(1999, 7, 1), Frequency.ANNUAL)
    assert icma == 150 / 365
    assert icma == pytest.approx(0.41095890411, abs=1e-11)


def test_act_act_example_c_long_first_period_split_by_caller() -> None:
    # [ISDA-1998] (c): semi-annual, 15-Aug-1999 .. 15-Jul-2000 (long first period crossing
    # into leap year 2000). ICMA splits it into notional periods 15-Jul-1999 .. 15-Jan-2000
    # and 15-Jan-2000 .. 15-Jul-2000.
    s, e = date(1999, 8, 15), date(2000, 7, 15)
    isda = year_fraction(DayCount.ACT_ACT_ISDA, s, e)
    assert isda == 139 / 365 + 196 / 366
    assert isda == pytest.approx(0.91634104349, abs=1e-11)
    mid = date(2000, 1, 15)
    icma = (act_act_icma(s, mid, date(1999, 7, 15), mid, Frequency.SEMI_ANNUAL)
            + act_act_icma(mid, e, mid, e, Frequency.SEMI_ANNUAL))
    assert icma == pytest.approx(0.91576086957, abs=1e-11)


def test_act_act_example_d_short_final_period_in_leap_year() -> None:
    # [ISDA-1998] (d): semi-annual, final period 30-Jan-2000 .. 30-Jun-2000;
    # notional period 30-Jan-2000 .. 30-Jul-2000 (182 days).
    s, e = date(2000, 1, 30), date(2000, 6, 30)
    assert year_fraction(DayCount.ACT_ACT_ISDA, s, e) == pytest.approx(0.41530054645, abs=1e-11)
    icma = act_act_icma(s, e, s, date(2000, 7, 30), Frequency.SEMI_ANNUAL)
    assert icma == pytest.approx(0.41758241758, abs=1e-11)


@pytest.mark.parametrize(
    "start, end, expected",
    [
        # Spans all of leap year 2024: 184/365 (2023 part) + 1 (2024) + 59/365 (2025 part).
        (date(2023, 7, 1), date(2025, 3, 1), 184 / 365 + 1.0 + 59 / 365),
        # Starts on 29-Feb of a leap year, ends in the next (non-leap) year.
        (date(2024, 2, 29), date(2025, 2, 28), 307 / 366 + 58 / 365),
        # Entirely inside a leap year.
        (date(2024, 1, 1), date(2024, 7, 1), 182 / 366),
        # 31-Dec to 1-Jan crossing INTO a leap year: 1 day in 2023.
        (date(2023, 12, 31), date(2024, 1, 1), 1 / 365),
    ],
)
def test_act_act_isda_leap_year_crossings(start: date, end: date, expected: float) -> None:
    assert year_fraction(DayCount.ACT_ACT_ISDA, start, end) == pytest.approx(expected, rel=1e-15)


def test_act_act_isda_whole_calendar_years() -> None:
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2024, 1, 1), date(2025, 1, 1)) == 1.0
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 1, 1), date(2026, 1, 1)) == 3.0


def test_act_act_icma_errors() -> None:
    s, e = date(2024, 1, 1), date(2024, 7, 1)
    with pytest.raises(ConventionError, match="requires ref_start"):
        year_fraction(DayCount.ACT_ACT_ICMA, s, e)
    with pytest.raises(ConventionError, match="outside reference period"):
        act_act_icma(date(2023, 12, 1), e, s, e, Frequency.SEMI_ANNUAL)  # long stub, not split
    with pytest.raises(ConventionError, match="empty"):
        act_act_icma(s, s, s, s, Frequency.SEMI_ANNUAL)
    with pytest.raises(ConventionError, match="Frequency"):
        act_act_icma(s, e, s, e, 2)  # type: ignore[arg-type]


# --- common edge cases ---------------------------------------------------------------------

@pytest.mark.parametrize("dc", NON_ICMA)
def test_zero_length_period_is_zero(dc: DayCount) -> None:
    for d in (date(2024, 2, 29), date(2023, 2, 28), date(2024, 1, 31)):
        assert year_fraction(dc, d, d) == 0.0


def test_zero_length_period_icma() -> None:
    s, e = date(2024, 1, 1), date(2024, 7, 1)
    assert year_fraction(DayCount.ACT_ACT_ICMA, s, s, ref_start=s, ref_end=e,
                         frequency=Frequency.SEMI_ANNUAL) == 0.0


@pytest.mark.parametrize("dc", list(DayCount))
def test_start_after_end_raises(dc: DayCount) -> None:
    s, e = date(2024, 2, 1), date(2024, 1, 1)
    with pytest.raises(ValidationError, match="start <= end"):
        year_fraction(dc, s, e, ref_start=e, ref_end=s, frequency=Frequency.SEMI_ANNUAL)


def test_string_day_count_is_rejected() -> None:
    with pytest.raises(ConventionError, match="DayCount.parse"):
        year_fraction("30/360", date(2024, 1, 1), date(2024, 2, 1))  # type: ignore[arg-type]


def test_datetime_is_rejected() -> None:
    from datetime import datetime
    with pytest.raises(ValidationError):
        year_fraction(DayCount.ACT_365F, datetime(2024, 1, 1), date(2024, 2, 1))  # type: ignore[arg-type]


# --- invariants on seeded random dates -------------------------------------------------------

def _random_dates(n: int, seed: int) -> list[tuple[date, date, date]]:
    """Return ``n`` sorted triples (a <= b <= c) of dates in 1990..2060."""
    rng = np.random.default_rng(seed)
    base = date(1990, 1, 1)
    out = []
    for _ in range(n):
        offs = sorted(int(x) for x in rng.integers(0, 365 * 70, size=3))
        out.append(tuple(base + timedelta(days=o) for o in offs))  # type: ignore[arg-type]
    return out


@pytest.mark.parametrize("dc", [DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA])
def test_act_conventions_are_additive(dc: DayCount) -> None:
    """ACT-based fractions over [a,c] equal [a,b] + [b,c] (to float rounding)."""
    for a, b, c in _random_dates(3000, seed=7):
        whole = year_fraction(dc, a, c)
        parts = year_fraction(dc, a, b) + year_fraction(dc, b, c)
        assert whole == pytest.approx(parts, rel=1e-13, abs=1e-13)


@pytest.mark.parametrize("dc", NON_ICMA)
def test_monotone_and_non_negative(dc: DayCount) -> None:
    for a, b, c in _random_dates(3000, seed=11):
        assert 0.0 <= year_fraction(dc, a, b) <= year_fraction(dc, a, c)


def test_act_act_isda_close_to_act_365_over_long_horizons() -> None:
    """Sanity: ISDA and ACT/365F differ by at most ~1 day per leap year spanned."""
    for a, _, c in _random_dates(1000, seed=3):
        diff = abs(year_fraction(DayCount.ACT_ACT_ISDA, a, c) - year_fraction(DayCount.ACT_365F, a, c))
        years = (c - a).days / 365.0
        assert diff <= (years / 4 + 1) / 365 + 1e-12


def test_deterministic_repeat_calls() -> None:
    triples = _random_dates(500, seed=99)
    first = [year_fraction(dc, a, c) for a, _, c in triples for dc in NON_ICMA]
    second = [year_fraction(dc, a, c) for a, _, c in triples for dc in NON_ICMA]
    assert first == second
