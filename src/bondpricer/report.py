"""Plain-text tables for the CLI (no dependencies): a per-bond sample and per-segment summary."""

import math
from collections import defaultdict
from collections.abc import Sequence

from bondpricer.engine import PricingResult


def _fmt(value: float | None, spec: str) -> str:
    return "" if value is None else format(value, spec)


def table(header: Sequence[str], rows: Sequence[Sequence[str]], right: Sequence[bool]) -> str:
    """Fixed-width text table; ``right[i]`` right-aligns column ``i``."""
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(header)]

    def line(cells: Sequence[str]) -> str:
        return "  ".join(c.rjust(w) if r else c.ljust(w) for c, w, r in zip(cells, widths, right))

    rule = "  ".join("-" * w for w in widths)
    return "\n".join([line(header), rule, *(line(r) for r in rows)])


def bond_table(results: Sequence[PricingResult], limit: int = 15) -> str:
    """The first ``limit`` results: yield in %, prices, durations, DV01, Z-spread in bp."""
    header = ("bond_id", "settle", "method", "quote", "ytm %", "clean", "dirty", "accrued",
              "mod dur", "convex", "DV01", "z bp", "error")
    rows = [
        (r.bond_id[:26], r.settlement_date.isoformat() if r.settlement_date else "", r.yield_method or "",
         r.quote_source or "", _fmt(None if r.ytm is None else r.ytm * 100, ".4f"), _fmt(r.clean_price, ".4f"),
         _fmt(r.dirty_price, ".4f"), _fmt(r.accrued, ".4f"), _fmt(r.modified_duration, ".3f"),
         _fmt(r.convexity, ".2f"), _fmt(r.dv01, ".5f"), _fmt(None if r.z_spread is None else r.z_spread * 1e4, ".1f"),
         (r.error or "")[:40])
        for r in results[:limit]
    ]
    return table(header, rows, (False, False, False, False, *([True] * 8), False))


def segment_table(results: Sequence[PricingResult]) -> str:
    """Count and averages per (yield method, quote source)."""
    groups: dict[tuple[str, str], list[PricingResult]] = defaultdict(list)
    for r in results:
        if r.ytm is not None:
            groups[(r.yield_method or "", r.quote_source or "")].append(r)

    def mean(xs: list[float]) -> float:
        return math.fsum(xs) / len(xs)

    rows = []
    for (method, quote), rs in sorted(groups.items()):
        zs = [r.z_spread for r in rs if r.z_spread is not None]
        rows.append((method, quote, str(len(rs)), f"{mean([r.ytm for r in rs]) * 100:.3f}",
                     f"{mean([r.modified_duration for r in rs]):.3f}", f"{math.fsum(r.dv01 for r in rs):.3f}",
                     f"{mean(zs) * 1e4:.1f}" if zs else ""))
    header = ("method", "quote", "bonds", "avg ytm %", "avg mod dur", "sum DV01", "avg z bp")
    return table(header, rows, (False, False, True, True, True, True, True))
