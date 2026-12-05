"""Market-data snapshot: load and validate a curve CSV.

CSV schema (header required, one row per tenor, UTF-8, ``#`` lines and blank lines ignored):

    valuation_date,tenor,rate_type,rate
    2024-05-03,3M,PAR,0.0685
    2024-05-03,6M,PAR,0.0698

    valuation_date  YYYY-MM-DD, identical on every row.
    tenor           <n><unit>, unit in D/W/M/Y (e.g. 7D, 2W, 3M, 10Y); maturity = valuation + tenor
                    (calendar months, day clamped to month length; no business-day adjustment).
    rate_type       ZERO or PAR, identical on every row.
    rate            Decimal rate (0.0685 = 6.85%) in [MIN_RATE, MAX_RATE].

Rows must be sorted by tenor with no duplicate maturities (``12M`` and ``1Y`` are duplicates).
Every problem in the file is collected and reported together in one ``DataError``
(``source:line: message`` per problem) instead of failing on the first.
"""

import csv
import math
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

from bondpricer.dates import add_months, parse_iso_date
from bondpricer.enums import RateType
from bondpricer.errors import ConventionError, DataError, ValidationError
from bondpricer.validation import parse_decimal

SNAPSHOT_COLUMNS = ("valuation_date", "tenor", "rate_type", "rate")
# Plausible-rate guard. The upper bound mainly catches percent-vs-decimal typos (6.85 for 0.0685).
MIN_RATE, MAX_RATE = -0.05, 0.50
MAX_TENOR_YEARS = 100
_TENOR_RE = re.compile(r"^\s*(\d{1,5})\s*([DWMY])\s*$", re.IGNORECASE | re.ASCII)


@dataclass(frozen=True, slots=True)
class Tenor:
    """A tenor such as ``3M`` or ``10Y``."""

    count: int
    unit: str  # one of "D", "W", "M", "Y"

    @classmethod
    def parse(cls, text: str) -> "Tenor":
        """Parse ``<n><D|W|M|Y>`` (case-insensitive), ``n >= 1``, at most 100 years."""
        if not isinstance(text, str):
            raise ValidationError(f"tenor must be a string like '3M', got {type(text).__name__}")
        match = _TENOR_RE.match(text)
        if not match:
            raise ValidationError(f"invalid tenor {text!r}; expected e.g. 7D, 2W, 3M, 10Y")
        count, unit = int(match.group(1)), match.group(2).upper()
        approx_days = count * {"D": 1, "W": 7, "M": 31, "Y": 366}[unit]
        if count < 1 or approx_days > MAX_TENOR_YEARS * 366:
            raise ValidationError(f"tenor {text!r} must be between 1 day and {MAX_TENOR_YEARS} years")
        return cls(count, unit)

    def add_to(self, start: date) -> date:
        """Return ``start + tenor``."""
        if self.unit == "D":
            return start + timedelta(days=self.count)
        if self.unit == "W":
            return start + timedelta(weeks=self.count)
        months = self.count * (12 if self.unit == "Y" else 1)
        return add_months(start, months)

    def __str__(self) -> str:
        return f"{self.count}{self.unit}"


@dataclass(frozen=True, slots=True)
class CurveQuote:
    """One validated snapshot row."""

    tenor: Tenor
    maturity: date
    rate: float


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """A validated curve snapshot: one valuation date, one rate type, sorted unique tenors."""

    valuation_date: date
    rate_type: RateType
    quotes: tuple[CurveQuote, ...]

    def __post_init__(self) -> None:
        """Re-check the invariants so snapshots built in code are as safe as parsed ones."""
        if not self.quotes:
            raise ValidationError("snapshot must contain at least one quote")
        if not isinstance(self.rate_type, RateType):
            raise ValidationError(f"rate_type must be a RateType, got {self.rate_type!r}")
        prev = self.valuation_date
        for q in self.quotes:
            if q.maturity <= prev:
                raise ValidationError(
                    f"quotes must have strictly increasing maturities after the valuation date; "
                    f"{q.tenor} ({q.maturity}) is not after {prev}"
                )
            if not (math.isfinite(q.rate) and MIN_RATE <= q.rate <= MAX_RATE):
                raise ValidationError(f"rate for {q.tenor} is not a plausible decimal rate: {q.rate!r}")
            prev = q.maturity


@dataclass(slots=True)
class _Row:
    line: int
    valuation_date: date
    tenor: Tenor
    rate_type: RateType
    rate: float


def _parse_rate(text: str) -> float:
    value = parse_decimal(text, "rate")
    if not MIN_RATE <= value <= MAX_RATE:
        raise ValidationError(
            f"rate {value!r} outside plausible range [{MIN_RATE}, {MAX_RATE}] "
            "(rates are decimals: 0.0685 means 6.85%)"
        )
    return value


def _parse_row(cells: list[str], line: int) -> tuple[_Row | None, list[str]]:
    """Parse one data row; return the row (or None) and the list of problems found."""
    if len(cells) != len(SNAPSHOT_COLUMNS):
        return None, [f"expected {len(SNAPSHOT_COLUMNS)} columns, got {len(cells)}"]
    raw = dict(zip(SNAPSHOT_COLUMNS, (c.strip() for c in cells)))
    problems: list[str] = []
    parsed: dict[str, object] = {}
    parsers = {
        "valuation_date": lambda t: parse_iso_date(t, "valuation_date"),
        "tenor": Tenor.parse,
        "rate_type": RateType.parse,
        "rate": _parse_rate,
    }
    for col, parser in parsers.items():
        try:
            parsed[col] = parser(raw[col])
        except (ValidationError, ConventionError) as exc:
            problems.append(f"{col}: {exc}")
    if problems:
        return None, problems
    return _Row(line, **parsed), []  # type: ignore[arg-type]


def _cross_row_problems(rows: list[_Row]) -> list[tuple[int, str]]:
    """Checks spanning rows: one valuation date, one rate type, sorted, no duplicates."""
    problems: list[tuple[int, str]] = []
    first = rows[0]
    seen: dict[date, _Row] = {}
    prev: _Row | None = None
    for r in rows:
        if r.valuation_date != first.valuation_date:
            problems.append((r.line, f"valuation_date {r.valuation_date} differs from "
                                     f"{first.valuation_date} on line {first.line}"))
        if r.rate_type is not first.rate_type:
            problems.append((r.line, f"rate_type {r.rate_type.value} differs from "
                                     f"{first.rate_type.value} on line {first.line}; one curve per file"))
        maturity = r.tenor.add_to(first.valuation_date)
        if maturity in seen:
            other = seen[maturity]
            problems.append((r.line, f"duplicate tenor {r.tenor} (same maturity {maturity} as "
                                     f"{other.tenor} on line {other.line})"))
        elif prev is not None and maturity < prev.tenor.add_to(first.valuation_date):
            problems.append((r.line, f"tenors must be sorted ascending: {r.tenor} comes after "
                                     f"{prev.tenor} on line {prev.line}"))
        seen.setdefault(maturity, r)
        prev = r
    return problems


def parse_snapshot(lines: Iterable[str], source: str = "<snapshot>") -> MarketSnapshot:
    """Parse and validate snapshot CSV text.

    Raises:
        DataError: listing every problem found, as ``source:line: message``.
    """
    reader = csv.reader(lines)
    header: list[str] | None = None
    rows: list[_Row] = []
    problems: list[tuple[int, str]] = []
    for cells in reader:
        line = reader.line_num
        if not cells or all(not c.strip() for c in cells) or cells[0].lstrip().startswith("#"):
            continue
        if header is None:
            header = [c.strip().lower() for c in cells]
            if tuple(header) != SNAPSHOT_COLUMNS:
                raise DataError(f"{source}:{line}: header must be {','.join(SNAPSHOT_COLUMNS)}, "
                                f"got {','.join(cells)}")
            continue
        row, row_problems = _parse_row(cells, line)
        problems.extend((line, p) for p in row_problems)
        if row is not None:
            rows.append(row)
    if header is None:
        raise DataError(f"{source}: empty snapshot (no header)")
    if not rows and not problems:
        raise DataError(f"{source}: snapshot has a header but no data rows")
    if rows:
        problems.extend(_cross_row_problems(rows))
    if problems:
        problems.sort(key=lambda p: p[0])
        detail = "\n".join(f"  {source}:{line}: {msg}" for line, msg in problems)
        raise DataError(f"{len(problems)} problem(s) in market-data snapshot {source}:\n{detail}")
    val = rows[0].valuation_date
    quotes = tuple(CurveQuote(r.tenor, r.tenor.add_to(val), r.rate) for r in rows)
    return MarketSnapshot(val, rows[0].rate_type, quotes)


def load_snapshot(path: str | Path) -> MarketSnapshot:
    """Load and validate a snapshot CSV file.

    Raises:
        DataError: unreadable file or any validation problem.
    """
    p = Path(path)
    try:
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            return parse_snapshot(fh, source=str(p))
    except OSError as exc:
        raise DataError(f"cannot read market-data snapshot {p}: {exc}") from None
