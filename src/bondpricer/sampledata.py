"""Seeded sample-data generator: ``bonds.csv``, ``market.csv`` and ``holidays.csv``.

Everything is generated from the seed. The files hold INPUTS only (term sheets, quotes and a
curve), never expected outputs. Quotes are made by pricing each bond off the generated curve
at a random, segment-typical Z-spread and rounding the way the market quotes: clean prices to
4 dp, yields to 4 dp in percent (6 dp as a decimal). The engine then has to recover everything
from those rounded quotes.

Named bonds (about 50) cover every supported convention with Indian-market-style terms:
  * G-secs: semi-annual, 30/360, street yield, 0-day record period, 1-50y maturities.
  * SDLs (state loans): semi-annual, 30/360, street.
  * T-bills: zero coupon, XIRR (annual compounding, ACT/365 on actual dates).
  * Corporate bonds and NCDs: annual ACT/365 XIRR (the SEBI convention), plus semi-annual,
    quarterly and monthly payers, 15-day record dates, Modified Following, odd first coupons,
    month-end maturities, and premium redemption.
Random bonds (default 10,000) follow the same segment mix with random terms.

ASSUMPTIONS (illustrative data, not real securities):
  * IDs are descriptive (e.g. ``GS-2033-7.18``), not real ISINs.
  * ``holidays.csv`` lists only fixed-date Indian national holidays (26-Jan, 15-Aug, 2-Oct,
    25-Dec) through 2080, not a full exchange calendar.
  * The curve is an indicative INR G-sec par curve as of the valuation date, not live data.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from bondpricer.accrued import settlement_from_trade
from bondpricer.bond import FixedRateBond
from bondpricer.calendar import HolidayCalendar
from bondpricer.csvio import BOND_COLUMNS, bond_to_row, format_float, write_csv
from bondpricer.curve import ZeroCurve, build_curve
from bondpricer.curve_pricing import price_from_curve
from bondpricer.dates import add_months
from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, StubType, YieldMethod
from bondpricer.marketdata import SNAPSHOT_COLUMNS, parse_snapshot
from bondpricer.solver import yield_from_price

VALUATION_DATE = date(2026, 12, 4)       # a Friday; T+1 settlement is Monday 7-Dec-2026
CURVE_TENORS = ("3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y")
CURVE_PAR = (0.0655, 0.0668, 0.0675, 0.0684, 0.0690, 0.0698, 0.0705, 0.0712, 0.0722, 0.0728, 0.0735,
             0.0738, 0.0740)
FIXED_HOLIDAYS = ((1, 26), (8, 15), (10, 2), (12, 25))

S, A, Q, M = Frequency.SEMI_ANNUAL, Frequency.ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY
STREET, XIRR, SIMPLE = YieldMethod.STREET, YieldMethod.XIRR, YieldMethod.SIMPLE
MF = BusinessDayConvention.MODIFIED_FOLLOWING


@dataclass(frozen=True)
class Named:
    """A hand-specified sample bond, its segment spread (decimal, continuous) and quote style."""

    bond: FixedRateBond
    spread: float
    quote: str               # "clean", "ytm" or "none"


def _gsec(mat: date, cpn: float, years: int, quote: str = "clean") -> Named:
    issue = add_months(mat, -12 * years)
    return Named(FixedRateBond(f"GS-{mat.year}-{cpn * 100:.2f}", issue, mat, cpn, S, DayCount.THIRTY_360), 0.0003, quote)


def _sdl(state: str, mat: date, cpn: float, years: int) -> Named:
    issue = add_months(mat, -12 * years)
    bond = FixedRateBond(f"SDL-{state}-{mat.year}-{cpn * 100:.2f}", issue, mat, cpn, S, DayCount.THIRTY_360)
    return Named(bond, 0.0035, "clean")


def _tbill(days: int, issue: date) -> Named:
    bond = FixedRateBond(f"TB-{days}D-{issue.isoformat()}", issue, issue + timedelta(days=days), 0.0, A,
                         DayCount.ACT_365F, yield_method=SIMPLE)          # RBI T-bill simple yield
    return Named(bond, 0.0002, "none")


def _corp(name: str, issue: date, mat: date, cpn: float, spread: float, quote: str = "ytm", **kw: object) -> Named:
    kw.setdefault("frequency", A)
    kw.setdefault("day_count", DayCount.ACT_365F)
    kw.setdefault("yield_method", XIRR)
    kw.setdefault("ex_coupon_days", 15)
    return Named(FixedRateBond(f"CORP-{name}", issue, mat, cpn, **kw), spread, quote)  # type: ignore[arg-type]


def named_bonds() -> list[Named]:
    """The fixed, convention-covering sample set (about 50 bonds)."""
    g = [
        _gsec(date(2027, 6, 20), 0.0738, 5), _gsec(date(2028, 4, 10), 0.0706, 5),
        _gsec(date(2029, 4, 18), 0.0710, 5), _gsec(date(2030, 11, 13), 0.0732, 7, "ytm"),
        _gsec(date(2031, 10, 7), 0.0679, 10), _gsec(date(2032, 8, 15), 0.0754, 10),
        _gsec(date(2033, 8, 14), 0.0718, 10), _gsec(date(2034, 6, 26), 0.0710, 10, "ytm"),
        _gsec(date(2036, 7, 4), 0.0733, 10), _gsec(date(2037, 12, 6), 0.0641, 15),
        _gsec(date(2039, 1, 29), 0.0757, 20), _gsec(date(2043, 10, 25), 0.0730, 20),
        _gsec(date(2053, 6, 19), 0.0725, 30, "none"), _gsec(date(2063, 10, 9), 0.0746, 40),
        _gsec(date(2073, 12, 31), 0.0709, 50),   # 50y, month-end maturity: EOM roll
    ]
    sdl = [
        _sdl("MH", date(2029, 3, 13), 0.0758, 10), _sdl("TN", date(2031, 2, 26), 0.0729, 10),
        _sdl("KA", date(2034, 9, 30), 0.0745, 10), _sdl("UP", date(2036, 11, 22), 0.0752, 15),
        _sdl("GJ", date(2039, 5, 15), 0.0761, 15),
    ]
    tb = [_tbill(91, date(2026, 11, 20)), _tbill(182, date(2026, 9, 10)), _tbill(364, date(2026, 6, 4))]
    c = [
        _corp("NHAI-2031", date(2021, 3, 25), date(2031, 3, 25), 0.0727, 0.0060),
        _corp("PFC-2029", date(2024, 1, 15), date(2029, 1, 15), 0.0777, 0.0080, "clean"),
        _corp("REC-2034", date(2024, 2, 28), date(2034, 2, 28), 0.0755, 0.0075),
        _corp("NABARD-2028", date(2023, 7, 31), date(2028, 7, 31), 0.0750, 0.0065, business_day=MF),
        _corp("HDFCBANK-2033", date(2023, 5, 8), date(2033, 5, 8), 0.0780, 0.0090, "clean"),
        _corp("RIL-2032", date(2022, 11, 2), date(2032, 11, 2), 0.0795, 0.0095),
        _corp("TATASTEEL-2030", date(2025, 6, 12), date(2030, 6, 12), 0.0825, 0.0160, "clean"),
        _corp("LNT-2028", date(2025, 4, 21), date(2028, 4, 21), 0.0790, 0.0110),
        _corp("BAJFIN-2027", date(2024, 10, 29), date(2027, 10, 29), 0.0810, 0.0130, "clean"),
        _corp("SBI-PERPLIKE-2040", date(2025, 1, 10), date(2040, 1, 10), 0.0745, 0.0085),
        _corp("NTPC-SEMI-2035", date(2025, 3, 3), date(2035, 3, 3), 0.0748, 0.0070,
              frequency=S, ex_coupon_days=0),
        _corp("IRFC-SEMI-2038", date(2023, 9, 29), date(2038, 9, 29), 0.0742, 0.0060, "clean",
              frequency=S, day_count=DayCount.THIRTY_360, yield_method=STREET, ex_coupon_days=0),
        _corp("MUTHOOT-NCD-Q-2029", date(2025, 8, 18), date(2029, 8, 18), 0.0935, 0.0280,
              frequency=Q, ex_coupon_days=7),
        _corp("SHRIRAM-NCD-M-2028", date(2025, 2, 14), date(2028, 2, 14), 0.0965, 0.0310, "clean",
              frequency=M, ex_coupon_days=5),
        _corp("IIFL-NCD-M-2030", date(2026, 1, 30), date(2030, 1, 31), 0.0990, 0.0340,
              frequency=M, ex_coupon_days=5, business_day=MF),
        _corp("ADANIPORTS-ODD-2031", date(2026, 2, 17), date(2031, 6, 30), 0.0870, 0.0190, "clean",
              first_coupon_date=date(2026, 6, 30)),                     # short odd first coupon
        _corp("JSW-LONGSTUB-2032", date(2026, 1, 5), date(2032, 9, 15), 0.0890, 0.0210,
              stub=StubType.LONG_FRONT),                              # long odd first coupon
        _corp("LEAPDAY-2028", date(2024, 2, 29), date(2028, 2, 29), 0.0760, 0.0070,
              day_count=DayCount.ACT_ACT_ISDA),
        _corp("PREMIUM-REDEMPTION-2030", date(2025, 9, 1), date(2030, 9, 1), 0.0800, 0.0120, "clean",
              redemption_pct=102.0),
        _corp("ZCB-CORP-2029", date(2024, 12, 6), date(2029, 12, 6), 0.0, 0.0090),
        _corp("ICMA-STYLE-2033", date(2023, 11, 15), date(2033, 11, 15), 0.0650, 0.0050, "clean",
              frequency=S, day_count=DayCount.ACT_ACT_ICMA, yield_method=STREET, ex_coupon_days=0),
        _corp("ACT360-2027", date(2025, 7, 1), date(2027, 7, 1), 0.0815, 0.0100, frequency=Q,
              day_count=DayCount.ACT_360, ex_coupon_days=0),
        _corp("30E360-2031", date(2024, 5, 31), date(2031, 5, 31), 0.0770, 0.0085, "clean",
              day_count=DayCount.THIRTY_E_360, ex_coupon_days=0),
        _corp("30US-2029", date(2025, 2, 28), date(2029, 2, 28), 0.0780, 0.0080,
              frequency=S, day_count=DayCount.THIRTY_360_US, ex_coupon_days=0),
        _corp("T0-SETTLE-2028", date(2025, 3, 20), date(2028, 3, 20), 0.0760, 0.0070, "clean",
              settlement_days=0),
        _corp("PRECEDING-2030", date(2025, 8, 31), date(2030, 8, 31), 0.0790, 0.0090,
              business_day=BusinessDayConvention.PRECEDING),
        _corp("UNADJ-2029", date(2024, 6, 15), date(2029, 6, 15), 0.0775, 0.0085, "none",
              business_day=BusinessDayConvention.UNADJUSTED),
    ]
    return g + sdl + tb + c


# --- random bonds -----------------------------------------------------------------------------

def random_bond(rng: np.random.Generator, i: int, val: date) -> tuple[FixedRateBond, float, str]:
    """A random G-sec/SDL-style (40%) or corporate/NCD-style (60%) bond alive at ``val``,
    with its segment Z-spread and quote style (clean 60%, ytm 20%, none 20%)."""
    seg = rng.random()
    issue = val - timedelta(days=int(rng.integers(1, 365 * 15)))
    mat = val + timedelta(days=int(rng.integers(30, 365 * 40)))
    if mat <= issue + timedelta(days=30):
        mat = issue + timedelta(days=400)
    level = float(np.interp((mat - val).days / 365, [0, 5, 10, 40], [0.066, 0.070, 0.0712, 0.074]))
    if seg < 0.4:        # G-sec / SDL style
        spread = float(rng.choice([0.0002, 0.0035]))
        bond = FixedRateBond(f"RND-GS-{i:06d}", issue, mat, round(level + float(rng.normal(0, 0.004)), 4), S,
                             DayCount.THIRTY_360, end_of_month=bool(rng.integers(0, 2)))
    else:                # corporate / NCD
        spread = float(rng.uniform(0.004, 0.035))
        freq = Frequency(int(rng.choice([1, 1, 1, 2, 4, 12])))
        bond = FixedRateBond(
            f"RND-CORP-{i:06d}", issue, mat, round(level + spread + float(rng.normal(0, 0.003)), 4), freq,
            DayCount.ACT_365F, yield_method=XIRR, ex_coupon_days=int(rng.choice([0, 7, 15])),
            business_day=BusinessDayConvention.FOLLOWING if rng.random() < 0.7 else MF,
            end_of_month=bool(rng.integers(0, 2)), stub=StubType.SHORT_FRONT if rng.random() < 0.8 else StubType.LONG_FRONT,
        )
    quote = str(rng.choice(["clean", "clean", "clean", "ytm", "none"]))
    return bond, spread, quote


def _random_bonds(n: int, rng: np.random.Generator, val: date) -> Iterator[tuple[FixedRateBond, float, str]]:
    for i in range(n):
        yield random_bond(rng, i, val)


# --- quotes, files ----------------------------------------------------------------------------

def _quote(bond: FixedRateBond, spread: float, style: str, curve: ZeroCurve,
           cal: HolidayCalendar) -> tuple[float | None, float | None]:
    """Market-style quote from the curve + spread: (clean_price, ytm), at most one set."""
    if style == "none":
        return None, None
    s = settlement_from_trade(bond, curve.valuation_date, cal)
    clean = price_from_curve(bond, curve, s, cal, z_spread=spread).clean_price
    if style == "clean":
        return round(clean, 4), None
    return None, round(yield_from_price(bond, s, clean, cal), 6)


def holiday_dates(start_year: int, end_year: int = 2080) -> list[date]:
    """Fixed-date national holidays (illustrative subset) for the given years."""
    return [date(y, m, d) for y in range(start_year, end_year + 1) for m, d in FIXED_HOLIDAYS]


def market_lines(val: date = VALUATION_DATE) -> list[str]:
    """``market.csv`` content: a PAR snapshot of the indicative G-sec curve."""
    return [",".join(SNAPSHOT_COLUMNS)] + [f"{val.isoformat()},{t},PAR,{format_float(r)}" for t, r in zip(CURVE_TENORS, CURVE_PAR)]


def generate(out_dir: Path | str, *, seed: int = 42, n_random: int = 10_000) -> dict[str, Path]:
    """Write ``bonds.csv``, ``market.csv``, ``holidays.csv`` under ``out_dir``; return their paths.

    Quotes need a price, which needs a valid bond and a settlement before maturity; every
    generated bond satisfies that by construction (maturity >= valuation + 30 days).
    """
    out = Path(out_dir)
    paths = {"bonds": out / "bonds.csv", "market": out / "market.csv", "holidays": out / "holidays.csv"}
    lines = market_lines()
    write_csv(paths["market"], lines[0].split(","), (ln.split(",") for ln in lines[1:]))
    days = holiday_dates(VALUATION_DATE.year)
    write_csv(paths["holidays"], ["date"], ([d.isoformat()] for d in days))
    cal = HolidayCalendar.from_dates(days, name="IN_FIXED")
    curve = build_curve(parse_snapshot(lines, source="market.csv"))
    rng = np.random.default_rng(seed)
    rows = []
    for nb in named_bonds():
        rows.append(bond_to_row(nb.bond, *_quote(nb.bond, nb.spread, nb.quote, curve, cal)))
    for bond, spread, style in _random_bonds(n_random, rng, VALUATION_DATE):
        rows.append(bond_to_row(bond, *_quote(bond, spread, style, curve, cal)))
    write_csv(paths["bonds"], BOND_COLUMNS, rows)
    return paths


__all__ = ["VALUATION_DATE", "generate", "named_bonds", "market_lines", "holiday_dates"]
