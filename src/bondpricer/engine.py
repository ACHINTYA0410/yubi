"""Portfolio pricing pipeline used by the CLI.

For each bond row, with the curve's valuation date as the trade date:

1. settlement = trade date + ``settlement_days`` business days (holiday calendar);
2. cash-flow profile (scalar reference code);
3. curve clean price (``price_from_curve``), reported for every bond;
4. yield: the quoted ``ytm``; or solved (batch engine) from the quoted ``clean_price``;
   or, with no quote, solved from the CURVE clean price;
5. price and risk at that yield (batch engine);
6. Z-spread of the clean price over the curve.

Bad rows never stop the run. A row that fails at any step carries an ``error`` message and
empty numbers (never NaN). If a batch call rejects its input, that step is redone row by row
with the scalar engine, so only the offending rows fail. A Z-spread failure on an otherwise
priced bond leaves ``z_spread`` empty and is reported in ``error``, prefixed ``z_spread:``.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from bondpricer.accrued import settlement_from_trade
from bondpricer.batch import risk_batch, solve_yields
from bondpricer.batch_pack import BatchBook
from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.csvio import BondRow
from bondpricer.curve import ZeroCurve
from bondpricer.curve_pricing import SpreadProfile, spread_profile_from_flows, z_spread_from_profile
from bondpricer.errors import BondPricerError
from bondpricer.pricing import CashFlowProfile, profile_from_flows, remaining_flows
from bondpricer.risk import RiskMetrics, risk_from_profile
from bondpricer.solver import solve_yield

RESULT_COLUMNS = (
    "bond_id", "settlement_date", "yield_method", "quote_source", "ytm", "clean_price", "dirty_price",
    "accrued", "macaulay_duration", "modified_duration", "convexity", "dv01", "dv01_fd", "elasticity",
    "curve_clean_price", "z_spread", "error",
)


@dataclass(frozen=True, slots=True)
class PricingResult:
    """One output row (see ``RESULT_COLUMNS``); numbers are None when the row failed."""

    bond_id: str
    settlement_date: date | None = None
    yield_method: str | None = None
    quote_source: str | None = None
    ytm: float | None = None
    clean_price: float | None = None
    dirty_price: float | None = None
    accrued: float | None = None
    macaulay_duration: float | None = None
    modified_duration: float | None = None
    convexity: float | None = None
    dv01: float | None = None
    dv01_fd: float | None = None
    elasticity: float | None = None
    curve_clean_price: float | None = None
    z_spread: float | None = None
    error: str | None = None

    def cells(self) -> tuple[object, ...]:
        """Values in ``RESULT_COLUMNS`` order."""
        return tuple(getattr(self, c) for c in RESULT_COLUMNS)


@dataclass
class _Work:
    """Mutable per-run state, indexed by row number."""

    rows: Sequence[BondRow]
    errors: dict[int, str]
    settlement: dict[int, date]
    profiles: dict[int, CashFlowProfile]
    curve_profiles: dict[int, SpreadProfile]
    curve_clean: dict[int, float]
    ytm: dict[int, float]
    risk: dict[int, RiskMetrics]
    zspread: dict[int, float]
    notes: dict[int, str]

    def live(self) -> list[int]:
        return [i for i in range(len(self.rows)) if i not in self.errors]


def _per_row(work: _Work, rows: list[int], fn: Callable[[int], None]) -> None:
    for i in rows:
        try:
            fn(i)
        except BondPricerError as exc:
            work.errors[i] = str(exc)


def _prepare(work: _Work, curve: ZeroCurve, calendar: HolidayCalendar) -> None:
    def one(i: int) -> None:
        bond = work.rows[i].bond
        s = settlement_from_trade(bond, curve.valuation_date, calendar)
        work.settlement[i] = s
        schedule = bond.schedule(calendar)
        state, flows = remaining_flows(bond, schedule, s)  # computed once, used by both profiles
        work.profiles[i] = profile_from_flows(bond, schedule, state, flows)
        cp = spread_profile_from_flows(bond, curve, state, flows)
        work.curve_profiles[i] = cp
        work.curve_clean[i] = cp.price(0.0) - cp.accrued

    _per_row(work, work.live(), one)


def _solve(work: _Work) -> None:
    for i in work.live():
        if work.rows[i].ytm is not None:
            work.ytm[i] = work.rows[i].ytm
    need = [i for i in work.live() if work.rows[i].ytm is None]
    targets = [(work.rows[i].clean_price if work.rows[i].clean_price is not None else work.curve_clean[i])
               + work.profiles[i].accrued for i in need]
    try:
        solved = solve_yields(BatchBook.from_profiles([work.profiles[i] for i in need]), targets)
        work.ytm.update(zip(need, solved.ytm.tolist()))
    except BondPricerError:                       # isolate the bad rows with the scalar solver
        target_of = dict(zip(need, targets))

        def one(i: int) -> None:
            work.ytm[i] = solve_yield(work.profiles[i], target_of[i]).ytm

        _per_row(work, need, one)


def _risk(work: _Work) -> None:
    live = work.live()
    try:
        r = risk_batch(BatchBook.from_profiles([work.profiles[i] for i in live]), [work.ytm[i] for i in live])
        work.risk.update((i, r.row(k)) for k, i in enumerate(live))
    except BondPricerError:                       # isolate the bad rows with the scalar engine

        def one(i: int) -> None:
            work.risk[i] = risk_from_profile(work.profiles[i], work.ytm[i])

        _per_row(work, live, one)


def _zspreads(work: _Work) -> None:
    for i in work.live():
        try:
            work.zspread[i] = z_spread_from_profile(work.curve_profiles[i], work.risk[i].clean_price)
        except BondPricerError as exc:
            work.notes[i] = f"z_spread: {exc}"


def _quote_source(row: BondRow) -> str:
    if row.ytm is not None:
        return "ytm"
    return "clean_price" if row.clean_price is not None else "curve"


def _result(work: _Work, i: int) -> PricingResult:
    row = work.rows[i]
    if i in work.errors:
        return PricingResult(row.bond_id, settlement_date=work.settlement.get(i), error=work.errors[i])
    r = work.risk[i]
    return PricingResult(
        bond_id=row.bond_id, settlement_date=work.settlement[i], yield_method=row.bond.yield_method.value,
        quote_source=_quote_source(row), ytm=r.ytm, clean_price=r.clean_price, dirty_price=r.dirty_price,
        accrued=r.accrued, macaulay_duration=r.macaulay_duration, modified_duration=r.modified_duration,
        convexity=r.convexity, dv01=r.dv01, dv01_fd=r.dv01_fd, elasticity=r.elasticity,
        curve_clean_price=work.curve_clean[i], z_spread=work.zspread.get(i), error=work.notes.get(i),
    )


def price_portfolio(
    rows: Sequence[BondRow], curve: ZeroCurve, calendar: HolidayCalendar = WEEKENDS_ONLY
) -> list[PricingResult]:
    """Price every row against ``curve``; output is in input order, one result per row."""
    errors = {i: r.error or "no bond on this row" for i, r in enumerate(rows) if r.error or r.bond is None}
    work = _Work(rows, errors, {}, {}, {}, {}, {}, {}, {}, {})
    _prepare(work, curve, calendar)
    _solve(work)
    _risk(work)
    _zspreads(work)
    return [_result(work, i) for i in range(len(rows))]


def summarise(results: Sequence[PricingResult]) -> dict[str, float | int]:
    """Portfolio-level aggregates over successfully priced rows."""
    ok = [r for r in results if r.ytm is not None]
    out: dict[str, float | int] = {"bonds": len(results), "priced": len(ok), "errors": len(results) - len(ok)}
    if ok:
        out["mean_ytm"] = math.fsum(r.ytm for r in ok) / len(ok)
        out["mean_modified_duration"] = math.fsum(r.modified_duration for r in ok) / len(ok)
        out["total_dv01_per_100_face"] = math.fsum(r.dv01 for r in ok)
    return out
