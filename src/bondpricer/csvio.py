"""CSV formats: bond term sheets (+ optional quote), holidays, and pricing results.

Bond file (``bonds.csv``), one bond per row; header names are case-insensitive:

    required: bond_id, issue_date, maturity_date, coupon_rate, frequency, day_count
    optional: face_value=100, redemption_pct=100, yield_method=STREET, business_day=FOLLOWING,
              end_of_month=true, settlement_days=1, ex_coupon_days=0, first_coupon_date=,
              stub=SHORT_FRONT, clean_price=, ytm=

Rates are decimals (0.0718 = 7.18%); prices are per 100 face; dates are YYYY-MM-DD. A row may
carry AT MOST one quote: ``clean_price`` or ``ytm``. With neither, the bond is priced off the
curve. An empty optional cell means "use the default".

Error policy: header problems (missing required or unknown columns) reject the file with a
``DataError``, since every row would be wrong. A bad data row becomes a ``BondRow`` with
``error`` set, so one typo does not stop a 10,000-bond run; the error is reported in the output.

Output floats are written with ``repr``, the shortest string that round-trips exactly. It is
deterministic, so identical inputs give byte-identical files. Line endings are always ``\\n``.
"""

import csv
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import TypeVar

from bondpricer.bond import FixedRateBond
from bondpricer.calendar import HolidayCalendar
from bondpricer.dates import parse_iso_date
from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, StubType, YieldMethod
from bondpricer.errors import BondPricerError, DataError, ValidationError
from bondpricer.validation import parse_decimal

REQUIRED_BOND_COLUMNS = ("bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count")
OPTIONAL_BOND_COLUMNS = ("face_value", "redemption_pct", "yield_method", "business_day", "end_of_month",
                         "settlement_days", "ex_coupon_days", "first_coupon_date", "stub", "clean_price", "ytm")
BOND_COLUMNS = REQUIRED_BOND_COLUMNS + OPTIONAL_BOND_COLUMNS

_INT_RE = re.compile(r"[+-]?\d+", re.ASCII)
T = TypeVar("T")
E = TypeVar("E", bound=Enum)
_TRUE, _FALSE = {"true", "t", "yes", "y", "1"}, {"false", "f", "no", "n", "0"}


@dataclass(frozen=True, slots=True)
class BondRow:
    """One parsed row of the bond file: a valid bond with its quote, or an error."""

    line: int
    bond_id: str
    bond: FixedRateBond | None
    clean_price: float | None = None
    ytm: float | None = None
    error: str | None = None


# --- cell parsers ------------------------------------------------------------------------------

def parse_int(text: str, name: str) -> int:
    """Strict ASCII integer (no underscores, no decimals)."""
    s = text.strip()
    if not _INT_RE.fullmatch(s):
        raise ValidationError(f"{name} {text!r} is not an integer")
    return int(s)


def parse_bool(text: str, name: str) -> bool:
    """true/false, t/f, yes/no, y/n, 1/0 (case-insensitive)."""
    s = text.strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    raise ValidationError(f"{name} {text!r} is not a boolean (use true/false)")


def _data_lines(lines: Iterable[str]) -> Iterable[tuple[int, list[str]]]:
    """Yield ``(line_number, cells)``; skip blank lines, ``#`` comments, and a leading BOM."""
    for n, cells in enumerate(csv.reader(lines), start=1):
        if n == 1 and cells:
            cells[0] = cells[0].lstrip("﻿")
        if not cells or all(not c.strip() for c in cells) or cells[0].lstrip().startswith("#"):
            continue
        yield n, cells


def _read_lines(path: Path | str) -> list[str]:
    try:
        return Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc


# --- bonds -----------------------------------------------------------------------------------

def _header(cells: list[str], source: str) -> list[str]:
    names = [c.strip().lower() for c in cells]
    problems = []
    missing = [c for c in REQUIRED_BOND_COLUMNS if c not in names]
    if missing:
        problems.append(f"missing required column(s): {', '.join(missing)}")
    unknown = [c for c in names if c not in BOND_COLUMNS]
    if unknown:
        problems.append(f"unknown column(s): {', '.join(map(repr, unknown))} (allowed: {', '.join(BOND_COLUMNS)})")
    dupes = sorted({c for c in names if names.count(c) > 1})
    if dupes:
        problems.append(f"duplicate column(s): {', '.join(dupes)}")
    if problems:
        raise DataError(f"{source}: bad bond-file header: " + "; ".join(problems))
    return names


def _optional(cells: dict[str, str], name: str, parse: Callable[[str, str], T], default: T) -> T:
    """Parse optional cell ``name``; an absent column or empty cell gives ``default``."""
    text = cells.get(name, "").strip()
    return default if text == "" else parse(text, name)


def _enum(cls: type[E]) -> Callable[[str, str], E]:
    """Adapt ``cls.parse`` to the ``(text, name)`` parser signature."""
    return lambda text, _name: cls.parse(text)


def _bond_from_cells(c: dict[str, str]) -> tuple[FixedRateBond, float | None, float | None]:
    bond = FixedRateBond(
        bond_id=c["bond_id"].strip(),
        issue_date=parse_iso_date(c["issue_date"], "issue_date"),
        maturity_date=parse_iso_date(c["maturity_date"], "maturity_date"),
        coupon_rate=parse_decimal(c["coupon_rate"], "coupon_rate"),
        frequency=Frequency.parse(c["frequency"].strip()),
        day_count=DayCount.parse(c["day_count"]),
        face_value=_optional(c, "face_value", parse_decimal, 100.0),
        redemption_pct=_optional(c, "redemption_pct", parse_decimal, 100.0),
        yield_method=_optional(c, "yield_method", _enum(YieldMethod), YieldMethod.STREET),
        business_day=_optional(c, "business_day", _enum(BusinessDayConvention), BusinessDayConvention.FOLLOWING),
        end_of_month=_optional(c, "end_of_month", parse_bool, True),
        settlement_days=_optional(c, "settlement_days", parse_int, 1),
        ex_coupon_days=_optional(c, "ex_coupon_days", parse_int, 0),
        first_coupon_date=_optional(c, "first_coupon_date", parse_iso_date, None),
        stub=_optional(c, "stub", _enum(StubType), StubType.SHORT_FRONT),
    )
    clean = _optional(c, "clean_price", parse_decimal, None)
    ytm = _optional(c, "ytm", parse_decimal, None)
    if clean is not None and ytm is not None:
        raise ValidationError("give at most one quote per bond: clean_price OR ytm, not both")
    return bond, clean, ytm


def parse_bonds(lines: Iterable[str], source: str = "<bonds>") -> list[BondRow]:
    """Parse bond-file lines. Header errors raise; row errors are returned as error rows.

    Raises:
        DataError: no header, or a bad header.
    """
    rows = _data_lines(lines)
    first = next(rows, None)
    if first is None:
        raise DataError(f"{source}: bond file has no header")
    names = _header(first[1], source)
    out: list[BondRow] = []
    seen: dict[str, int] = {}
    for line, cells in rows:
        bond_id = cells[0].strip() if names[0] == "bond_id" and cells else ""
        if len(cells) != len(names):
            out.append(BondRow(line, bond_id, None, error=f"{source}:{line}: expected {len(names)} columns, got {len(cells)}"))
            continue
        c = dict(zip(names, cells))
        bond_id = c["bond_id"].strip()
        try:
            if bond_id in seen:
                raise ValidationError(f"duplicate bond_id {bond_id!r} (first on line {seen[bond_id]})")
            bond, clean, ytm = _bond_from_cells(c)
        except BondPricerError as exc:
            out.append(BondRow(line, bond_id, None, error=f"{source}:{line}: {exc}"))
            continue
        seen[bond_id] = line
        out.append(BondRow(line, bond_id, bond, clean, ytm))
    return out


def load_bonds(path: Path | str) -> list[BondRow]:
    """Read and parse a bond file (see the module docstring for the schema)."""
    return parse_bonds(_read_lines(path), source=str(path))


def bond_to_row(bond: FixedRateBond, clean_price: float | None = None, ytm: float | None = None) -> list[str]:
    """Serialise a bond (and optional quote) in ``BOND_COLUMNS`` order."""
    fc = bond.first_coupon_date.isoformat() if bond.first_coupon_date else ""
    return [bond.bond_id, bond.issue_date.isoformat(), bond.maturity_date.isoformat(), format_float(bond.coupon_rate),
            str(int(bond.frequency)), bond.day_count.value, format_float(bond.face_value),
            format_float(bond.redemption_pct), bond.yield_method.value, bond.business_day.value,
            str(bond.end_of_month).lower(), str(bond.settlement_days), str(bond.ex_coupon_days), fc,
            bond.stub.value, format_float(clean_price), format_float(ytm)]


# --- holidays ----------------------------------------------------------------------------------

def parse_holidays(lines: Iterable[str], source: str = "<holidays>") -> HolidayCalendar:
    """Holiday file: header ``date`` (an optional ``name`` column is ignored); weekends Sat/Sun.

    Raises:
        DataError: bad header or any bad date (all problems reported together).
    """
    rows = _data_lines(lines)
    first = next(rows, None)
    names = [c.strip().lower() for c in first[1]] if first else []
    if not names or names[0] != "date" or any(n not in ("date", "name") for n in names):
        raise DataError(f"{source}: holiday header must be 'date' or 'date,name', got {names}")
    days, problems = set(), []
    for line, cells in rows:
        try:
            days.add(parse_iso_date(cells[0], "date"))
        except ValidationError as exc:
            problems.append(f"{source}:{line}: {exc}")
    if problems:
        raise DataError(f"{len(problems)} problem(s) in holiday file:\n" + "\n".join(problems))
    return HolidayCalendar.from_dates(days, name=Path(source).stem.upper() or "CUSTOM")


def load_holidays(path: Path | str) -> HolidayCalendar:
    """Read a holiday calendar file."""
    return parse_holidays(_read_lines(path), source=str(path))


# --- writing -----------------------------------------------------------------------------------

def format_float(x: float | None) -> str:
    """Shortest exact round-trip text for a float; empty for None."""
    if x is None:
        return ""
    return repr(float(x))


def format_cell(value: object) -> str:
    """CSV text for a result value: floats via ``format_float``, dates ISO, enums by value."""
    if value is None:
        return ""
    if isinstance(value, float):
        return format_float(value)
    if isinstance(value, date):
        return value.isoformat()
    return str(getattr(value, "value", value))


def write_csv(path: Path | str, header: Sequence[str], rows: Iterable[Sequence[str]]) -> None:
    """Write a UTF-8 CSV with ``\\n`` line endings, creating parent directories."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
