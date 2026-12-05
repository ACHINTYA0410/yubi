"""Throughput and latency benchmark: scalar reference engine vs numpy batch engine.

Workload per bond (both engines): implied yield from a clean price, then dirty/clean price,
accrued, durations, convexity, DV01 (analytic and finite-difference) and elasticity at that
yield. That is what ``price`` does for a quoted bond.

What is timed, and what is not:
  * Cash-flow profiles (schedule, day counts, settlement state) are built ONCE, untimed. Term
    sheets are static intraday while quotes move, so pricing systems cache them. Their cold
    build cost is reported separately as ``profile_build`` (pure Python, about 0.5-1 ms per bond).
  * Bonds: a pool of ``pool`` distinct seeded random bonds (all segments and conventions),
    cycled to reach N. The kernels' cost depends on each bond's flow count, not on whether
    the bond is distinct.
  * Scalar latency is per bond. Its throughput is measured on min(N, scalar_cap) bonds and
    marked ``sampled`` when N is larger (1M scalar solves would take minutes and teach nothing new).
  * Batch latency is per CALL: one call packs and prices a chunk of
    ``min(N, batch_chunk)`` bonds, including the packing. Memory stays constant in N because
    chunks are streamed. Calls are repeated until there are at least 10 latency samples.
  * ``batch_prepacked``: the same calls on books packed beforehand (term sheets cached, only
    quotes move). Packing walks every cash flow as a Python float, so it is about half the
    cold batch cost.
  * Percentiles use numpy's default linear interpolation; times come from ``perf_counter_ns``.
"""

import math
import os
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np
import scipy

from bondpricer.accrued import settlement_from_trade
from bondpricer.batch import risk_batch, yields_from_clean
from bondpricer.batch_pack import BatchBook
from bondpricer.pricing import CashFlowProfile, build_profile, dirty_price
from bondpricer.risk import risk_from_profile
from bondpricer.report import table
from bondpricer.sampledata import VALUATION_DATE, random_bond
from bondpricer.solver import solve_yield

DEFAULT_SIZES = (1_000, 10_000, 100_000, 1_000_000)


@dataclass(frozen=True)
class Pool:
    """Prepared benchmark inputs: profiles and their clean-price quotes."""

    profiles: list[CashFlowProfile]
    clean: np.ndarray
    build_ns: np.ndarray       # per-bond profile build time


def cpu_model() -> str:
    """Best-effort CPU model string (Linux /proc/cpuinfo, Windows registry, else platform)."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown"


def environment() -> dict[str, object]:
    """CPU, cores, OS, interpreter and library versions."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {
        "cpu_model": cpu_model(),
        "logical_cores": os.cpu_count(),
        "cores_available_to_process": available,
        "os": platform.platform(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "threads_used": 1,
    }


def make_pool(n: int, seed: int) -> Pool:
    """``n`` distinct random bonds at T+n from the sample valuation date, each with a clean
    price quote implied by a random yield in [5%, 11%]."""
    rng = np.random.default_rng(seed)
    profiles, clean, build = [], [], []
    i = 0
    while len(profiles) < n:
        bond, _, _ = random_bond(rng, i, VALUATION_DATE)
        i += 1
        s: date = settlement_from_trade(bond, VALUATION_DATE)
        t0 = time.perf_counter_ns()
        prof = build_profile(bond, s)
        build.append(time.perf_counter_ns() - t0)
        profiles.append(prof)
        clean.append(dirty_price(prof, float(rng.uniform(0.05, 0.11))) - prof.accrued)
    return Pool(profiles, np.array(clean), np.array(build, dtype=np.int64))


def _stats(latency_ns: np.ndarray, bonds: int, total_ns: int) -> dict[str, float]:
    p50, p95, p99 = np.percentile(latency_ns, [50, 95, 99]) / 1e3
    return {"bonds_per_sec": bonds / (total_ns / 1e9), "p50_us": float(p50), "p95_us": float(p95),
            "p99_us": float(p99), "samples": int(latency_ns.size)}


def bench_scalar(pool: Pool, n: int) -> dict[str, object]:
    """Per-bond latency of yield-from-clean + full risk with the scalar engine."""
    lat = np.empty(n, dtype=np.int64)
    m = len(pool.profiles)
    for k in range(n):
        prof = pool.profiles[k % m]
        t0 = time.perf_counter_ns()
        y = solve_yield(prof, float(pool.clean[k % m]) + prof.accrued).ytm
        risk_from_profile(prof, y)
        lat[k] = time.perf_counter_ns() - t0
    return _stats(lat, n, int(lat.sum()))


def bench_batch(pool: Pool, n: int, chunk: int, *, prepacked: bool = False) -> dict[str, object]:
    """Per-call latency for chunks of ``chunk`` bonds: pack + yield solve + risk, or (with
    ``prepacked``) solve + risk on a book packed beforehand, as when term sheets are cached
    and only quotes move."""
    m = len(pool.profiles)
    n_chunks = math.ceil(n / chunk)
    repeats = max(1, math.ceil(10 / n_chunks))
    books: dict[tuple[int, int], BatchBook] = {}
    lat = []
    for _ in range(repeats):
        for c in range(n_chunks):
            start, size = (c * chunk) % m, min(chunk, n - c * chunk)
            idx = [(start + j) % m for j in range(size)]
            clean = pool.clean[idx]
            if prepacked and (start, size) not in books:
                books[(start, size)] = BatchBook.from_profiles([pool.profiles[j] for j in idx])
            profs = None if prepacked else [pool.profiles[j] for j in idx]
            t0 = time.perf_counter_ns()
            book = books[(start, size)] if prepacked else BatchBook.from_profiles(profs)
            y = yields_from_clean(book, clean).ytm
            risk_batch(book, y)
            lat.append(time.perf_counter_ns() - t0)
    arr = np.array(lat, dtype=np.int64)
    out: dict[str, object] = _stats(arr, n * repeats, int(arr.sum()))
    out.update(chunk_bonds=min(n, chunk), per_bond_amortised_us=float(arr.sum() / (n * repeats) / 1e3))
    return out


def run(sizes: tuple[int, ...] = DEFAULT_SIZES, *, seed: int = 7, pool_size: int = 10_000,
        scalar_cap: int = 20_000, batch_chunk: int = 10_000,
        log: Callable[[str], None] = print) -> dict[str, object]:
    """Run the benchmark; returns a JSON-ready dict."""
    log(f"building {pool_size:,} distinct bond profiles ...")
    pool = make_pool(pool_size, seed)
    build = _stats(pool.build_ns, pool_size, int(pool.build_ns.sum()))
    results = []
    for n in sizes:
        ns = min(n, scalar_cap)
        log(f"N={n:>9,}: scalar on {ns:,} bonds ...")
        sc = bench_scalar(pool, ns)
        sc["sampled"] = ns < n
        sc["bonds_timed"] = ns
        log(f"N={n:>9,}: batch ...")
        bt = bench_batch(pool, n, batch_chunk)
        bp = bench_batch(pool, n, batch_chunk, prepacked=True)
        results.append({"n": n, "scalar": sc, "batch": bt, "batch_prepacked": bp,
                        "speedup_batch_vs_scalar": bt["bonds_per_sec"] / sc["bonds_per_sec"],
                        "speedup_prepacked_vs_scalar": bp["bonds_per_sec"] / sc["bonds_per_sec"]})
    return {
        "environment": environment(),
        "config": {"seed": seed, "pool_size": pool_size, "scalar_cap": scalar_cap, "batch_chunk": batch_chunk,
                   "workload": "yield from clean price + price/accrued/durations/convexity/DV01/elasticity"},
        "profile_build": build,
        "results": results,
    }


def format_report(report: dict[str, object]) -> str:
    """Human-readable summary of ``run``'s output."""
    env = report["environment"]
    rows = []
    for r in report["results"]:
        for name in ("scalar", "batch", "batch_prepacked"):
            s = r[name]
            note = ("sampled " + f"{s['bonds_timed']:,}" if s.get("sampled") else "") if name == "scalar" \
                else f"per call of {s['chunk_bonds']:,}; {s['per_bond_amortised_us']:.2f} us/bond"
            rows.append((f"{r['n']:,}", name, f"{s['bonds_per_sec']:,.0f}", f"{s['p50_us']:,.1f}",
                         f"{s['p95_us']:,.1f}", f"{s['p99_us']:,.1f}", note))
    b = report["profile_build"]
    head = (f"CPU: {env['cpu_model']} | cores: {env['logical_cores']} logical, {env['cores_available_to_process']} "
            f"available (1 used) | Python {env['python']} | numpy {env['numpy']} | scipy {env['scipy']}\n"
            f"profile build (untimed setup, per bond): {b['bonds_per_sec']:,.0f} bonds/s, p50 {b['p50_us']:.0f} us, "
            f"p99 {b['p99_us']:.0f} us\n")
    return head + table(("N", "engine", "bonds/s", "p50 us", "p95 us", "p99 us", "note"), rows,
                        (True, False, True, True, True, True, False))
