"""Command line: ``python -m bondpricer {price,generate,bench,serve} ...``.

Exit codes: 0 success; 1 ``--strict`` and some bonds failed; 2 unusable input file (bad header,
bad market data, missing file) or bad arguments.
"""

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from bondpricer import __version__
from bondpricer.calendar import WEEKENDS_ONLY
from bondpricer.csvio import format_cell, load_bonds, load_holidays, write_csv
from bondpricer.curve import build_curve
from bondpricer.engine import ENGINES, RESULT_COLUMNS, price_portfolio, summarise
from bondpricer.errors import BondPricerError
from bondpricer.marketdata import load_snapshot
from bondpricer.report import bond_table, segment_table


def _cmd_price(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    rows = load_bonds(args.bonds)
    curve = build_curve(load_snapshot(args.market))
    calendar = load_holidays(args.holidays) if args.holidays else WEEKENDS_ONLY
    t1 = time.perf_counter()
    results = price_portfolio(rows, curve, calendar, engine=args.engine)
    t2 = time.perf_counter()
    write_csv(args.out, RESULT_COLUMNS, ([format_cell(v) for v in r.cells()] for r in results))
    s = summarise(results)
    print(f"valuation date {curve.valuation_date} | calendar {calendar.name} | {s['bonds']:,} bonds: "
          f"{s['priced']:,} priced, {s['errors']:,} errors")
    print(f"load {t1 - t0:.2f}s, price {t2 - t1:.2f}s with the {args.engine} engine "
          f"({len(results) / max(t2 - t1, 1e-9):,.0f} bonds/s end-to-end incl. schedules, curve price and Z-spread)\n")
    print(bond_table(results, args.show))
    print("\nBy yield method and quote source:")
    print(segment_table(results))
    failed = [r for r in results if r.ytm is None]
    for r in failed[:10]:
        print(f"ERROR {r.bond_id}: {r.error}", file=sys.stderr)
    if len(failed) > 10:
        print(f"... and {len(failed) - 10} more errors (see the error column)", file=sys.stderr)
    print(f"\nwrote {args.out}")
    return 1 if (args.strict and failed) else 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from bondpricer.sampledata import generate

    t0 = time.perf_counter()
    paths = generate(args.out_dir, seed=args.seed, n_random=args.random)
    print(f"generated (seed {args.seed}, {args.random:,} random bonds) in {time.perf_counter() - t0:.1f}s:")
    for p in paths.values():
        print(f"  {p}")
    return 0


def _sizes(text: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(x.replace("_", "")) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"sizes must be comma-separated integers, got {text!r}") from None
    if not sizes or any(n < 1 for n in sizes):
        raise argparse.ArgumentTypeError("sizes must be positive")
    return sizes


def _cmd_bench(args: argparse.Namespace) -> int:
    from bondpricer.bench import format_report, run

    report = run(args.sizes, seed=args.seed, pool_size=args.pool, scalar_cap=args.scalar_cap,
                 batch_chunk=args.chunk)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print()
    print(format_report(report))
    print(f"\nwrote {out}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from bondpricer.web import serve

    serve(args.host, args.port, quiet=not args.verbose)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The argument parser (exposed for tests and ``--help``)."""
    p = argparse.ArgumentParser(prog="bondpricer", description="Deterministic fixed-rate bond pricing engine.")
    p.add_argument("--version", action="version", version=f"bondpricer {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("price", help="price a bond file against a market-data snapshot")
    pr.add_argument("--bonds", required=True, help="bond term sheets (+ optional quotes) CSV")
    pr.add_argument("--market", required=True, help="curve snapshot CSV (valuation_date,tenor,rate_type,rate)")
    pr.add_argument("--holidays", help="optional holiday CSV (header: date); weekends are always holidays")
    pr.add_argument("--out", required=True, help="results CSV to write")
    pr.add_argument("--show", type=int, default=15, help="bonds to show in the summary table (default 15)")
    pr.add_argument("--strict", action="store_true", help="exit 1 if any bond fails")
    pr.add_argument("--engine", choices=ENGINES, default="batch",
                    help="batch: vectorised numpy, scalar fallback per failing row (default); "
                         "scalar: the reference engine row by row")
    pr.set_defaults(func=_cmd_price)

    g = sub.add_parser("generate", help="write seeded sample data (bonds, market, holidays)")
    g.add_argument("--out-dir", default="data")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--random", type=int, default=10_000, help="random bonds after the ~50 named ones")
    g.set_defaults(func=_cmd_generate)

    b = sub.add_parser("bench", help="scalar vs batch throughput and latency")
    b.add_argument("--sizes", type=_sizes, default=(1_000, 10_000, 100_000, 1_000_000))
    b.add_argument("--out", default="out/benchmarks.json")
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--pool", type=int, default=10_000, help="distinct bonds, cycled to reach N")
    b.add_argument("--scalar-cap", type=int, default=20_000, help="max bonds timed for the scalar engine")
    b.add_argument("--chunk", type=int, default=10_000, help="bonds per batch call")
    b.set_defaults(func=_cmd_bench)

    w = sub.add_parser("serve", help="local web UI: upload CSVs, price, browse and download results")
    w.add_argument("--host", default="127.0.0.1",
                   help="interface to bind (default 127.0.0.1; use 0.0.0.0 inside Docker)")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--verbose", action="store_true", help="log every request")
    w.set_defaults(func=_cmd_serve)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except BondPricerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
