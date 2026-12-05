"""Vectorised batch engine: price, yield and risk for N bonds at once with numpy.

The scalar engine (``pricing``, ``solver``, ``risk``) is the reference; this module evaluates
the same formulas on whole blocks of bonds, and the parity tests require every result to
match the scalar one within 1e-10.

Memory layout (details in ``batch_pack``)
-----------------------------------------
Each bond's remaining cash flows are precomputed once by the scalar code as (a_j, t_j, m,
accrued) and packed into structure-of-arrays blocks:

    amounts (R, W) float64 | times (R, W) float64 | mask (R, W) bool | m, accrued (R,)

Rows are bonds and columns are flow slots, left-aligned and C-contiguous, so a row reduction
walks contiguous memory. Padding is (amount 0, time 0) and contributes exactly 0.0. Rows are
bucketed by width W = next power of two >= max(n_flows, 8), so padding wastes less than 2x, and
buckets are chunked to <= 65,536 slots (512 KiB per array) to stay cache-resident.

Every evaluation is the same three steps over a block, with no Python loop over bonds:

    lg = log1p(y / m)                (R,)
    pv = amounts * exp(-times * lg)  (R, W)
    P  = pv.sum(axis=1); S1 = (pv * times).sum(axis=1); S2 = (pv * times * (times + 1)).sum(axis=1)

Complexity (N bonds, F = sum of real flows, S = padded slots, F <= S < 2F + 8N)
----------------------------------------------------------------------------------
* Packing: O(F) time after the scalar profile build (O(F) Python work, the dominant cost of
  a cold run). Storage 17 bytes per slot: O(S), plus O(N) per-row vectors.
* One price/risk evaluation: O(S) time; O(chunk) temporary memory, independent of N.
* Yield solve: bracket search, then Newton on an ACTIVE SET that shrinks as rows converge,
  so the total is O(sum over rows of iterations_i * W_i), typically 4-6 iterations per row.
  Rows Newton cannot finish (bracket not found, slope unusable, iterate leaves the bracket,
  stall or iteration cap) are re-solved by the scalar ``solve_yield`` (bracketed Newton plus
  Brent), so they are as robust as the reference and raise the same clear errors.

Determinism
-----------
* No threads and no BLAS (``dot``/``matmul`` reduction order can depend on the thread count).
  Only element-wise ufuncs and ``ndarray.sum(axis=1)``, whose pairwise reduction order is
  fixed by the row length.
* A row's width depends only on that bond's flow count, so its result is bit-identical
  whatever other bonds share the batch, in any order or chunking (this is tested).
* Same input on the same platform and numpy build gives bit-identical output. Across CPUs,
  numpy's SIMD ``exp``/``log1p`` may differ in the last ulp, far inside 1e-10.

Errors: invalid inputs raise ``ValidationError`` naming the bond and row; an unsolvable yield
raises ``ConvergenceError`` from the scalar fallback. Nothing is returned as NaN.

Portfolio runs use the row-isolating variants ``solve_yields_rows`` and ``risk_rows``: each
returns one entry per row, either the result or the exception the SCALAR engine raises for that
row. Only rows the vectorised kernel cannot finish are recomputed by the scalar engine, so one
bad bond costs one scalar call instead of aborting (or de-vectorising) the whole batch, and
error messages are exactly the scalar engine's.
"""

from collections.abc import Callable
from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import ArrayLike

from bondpricer.batch_pack import BatchBook, PackedBlock
from bondpricer.errors import BondPricerError, ValidationError
from bondpricer.risk import ONE_BP, RiskMetrics, risk_from_profile
from bondpricer.solver import DEFAULT_MAX_NEWTON_ITER, DEFAULT_PRICE_TOL, MAX_YIELD, solve_yield
from bondpricer.validation import require_finite, require_int_in_range

_EPS = float(np.finfo(np.float64).eps)
_LO_STEPS = 52            # same bracket ladder as solver.find_bracket: -m (1 - 2^-k), k < 52


# --- results ---------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True, eq=False)
class BatchRisk:
    """Price and risk per bond: one (N,) float64 array per ``RiskMetrics`` field."""

    ytm: np.ndarray
    dirty_price: np.ndarray
    clean_price: np.ndarray
    accrued: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray
    dv01_fd: np.ndarray
    elasticity: np.ndarray

    def __len__(self) -> int:
        return int(self.ytm.shape[0])

    def row(self, i: int) -> RiskMetrics:
        """Row ``i`` as a scalar ``RiskMetrics``."""
        return RiskMetrics(**{f.name: float(getattr(self, f.name)[i]) for f in fields(self)})


@dataclass(frozen=True, slots=True, eq=False)
class BatchSolve:
    """Yields solved from prices.

    Attributes:
        ytm: (N,) solved yields (each bond's own convention).
        iterations: (N,) Newton iterations, plus the scalar solver's iterations for fallback rows.
        fallback: (N,) True where the scalar solver produced the result.
    """

    ytm: np.ndarray
    iterations: np.ndarray
    fallback: np.ndarray


# --- input checks ----------------------------------------------------------------------------

def _row_vector(values: ArrayLike, book: BatchBook, name: str) -> np.ndarray:
    """``values`` as a finite (N,) float64 array; a scalar is broadcast to every row."""
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be numeric: {exc}") from exc
    n = len(book)
    if arr.ndim == 0:
        arr = np.full(n, float(arr))
    if arr.shape != (n,):
        raise ValidationError(f"{name} must have shape ({n},) or be a scalar, got {arr.shape}")
    bad = np.flatnonzero(~np.isfinite(arr))
    if bad.size:
        raise ValidationError(f"{book.label(int(bad[0]))}: {name} must be finite, got {arr[bad[0]]!r}")
    return arr


def _check_yield_domain(book: BatchBook, y: np.ndarray, shift: float, what: str) -> None:
    """Raise unless ``y - shift > -m`` on every row (``1 + y/m`` must stay positive)."""
    for block in book.blocks:
        m = block.periods_per_year
        bad = np.flatnonzero(~(y[block.rows] - shift > -m))
        if bad.size:
            r = int(bad[0])
            row = int(block.rows[r])
            raise ValidationError(
                f"{book.label(row)}: ytm {float(y[row])!r} must be > {-m[r]:g}{what} "
                f"(1 + y/{m[r]:g} must be positive)"
            )


def _require_finite_rows(book: BatchBook, block: PackedBlock, values: np.ndarray, what: str) -> None:
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        row = int(block.rows[bad[0]])
        raise ValidationError(f"{book.label(row)}: {what} overflowed; ytm is too close to -m")


# --- block kernels ---------------------------------------------------------------------------

def _discounted(amounts: np.ndarray, times: np.ndarray, lg: np.ndarray) -> np.ndarray:
    """``a_j * exp(-t_j * lg)`` per slot; padding (0, 0) gives exactly 0.0."""
    return amounts * np.exp(-times * lg[:, None])


def _price(amounts: np.ndarray, times: np.ndarray, lg: np.ndarray) -> np.ndarray:
    return _discounted(amounts, times, lg).sum(axis=1)


def _price_s1(amounts: np.ndarray, times: np.ndarray, lg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pv = _discounted(amounts, times, lg)
    return pv.sum(axis=1), (pv * times).sum(axis=1)


def _moments(amounts: np.ndarray, times: np.ndarray, lg: np.ndarray) -> tuple[np.ndarray, ...]:
    """``(P, S1, S2)`` exactly as ``pricing.price_moments`` defines them."""
    pv = _discounted(amounts, times, lg)
    s1_terms = pv * times
    return pv.sum(axis=1), s1_terms.sum(axis=1), (s1_terms * (times + 1.0)).sum(axis=1)


def _log_growth(block: PackedBlock, y: np.ndarray, idx: np.ndarray | slice = slice(None)) -> np.ndarray:
    return np.log1p(y / block.periods_per_year[idx])


def _scatter(book: BatchBook, kernel: Callable[[PackedBlock], tuple[np.ndarray, ...]], k: int) -> list[np.ndarray]:
    """Run ``kernel`` on every block and scatter its ``k`` (R,) outputs into (N,) arrays."""
    out = [np.empty(len(book), dtype=np.float64) for _ in range(k)]
    for block in book.blocks:
        for dst, src in zip(out, kernel(block)):
            dst[block.rows] = src
    return out


# --- pricing and risk ------------------------------------------------------------------------

def dirty_prices(book: BatchBook, ytms: ArrayLike) -> np.ndarray:
    """(N,) dirty prices per 100 face at the given yields (scalar or (N,) array)."""
    y = _row_vector(ytms, book, "ytm")
    _check_yield_domain(book, y, 0.0, "")

    def kernel(block: PackedBlock) -> tuple[np.ndarray]:
        with np.errstate(over="ignore"):
            p = _price(block.amounts, block.times, _log_growth(block, y[block.rows]))
        _require_finite_rows(book, block, p, "dirty price")
        return (p,)

    return _scatter(book, kernel, 1)[0]


def _risk_block(block: PackedBlock, yb: np.ndarray) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Risk columns (``RiskMetrics`` order after ``ytm``) for one block, plus a per-row mask of
    rows whose every intermediate and output is a finite float with P > 0 (the same condition
    under which the scalar ``risk_from_profile`` succeeds). Rows outside the domain are evaluated
    at a dummy yield and flagged bad, so the kernel itself never raises."""
    m = block.periods_per_year
    a, t = block.amounts, block.times
    valid = np.isfinite(yb) & (yb - ONE_BP > -m)
    ys = np.where(valid, yb, 0.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        p, s1, s2 = _moments(a, t, _log_growth(block, ys))
        p_dn = _price(a, t, _log_growth(block, ys - ONE_BP))
        p_up = _price(a, t, _log_growth(block, ys + ONE_BP))
        growth = 1.0 + ys / m
        convexity_den = (m * growth) ** 2 * p
        dp_dy = -s1 / (m * growth)
        modified = -dp_dy / p
        cols = (p, p - block.accrued, block.accrued, s1 / (m * p), modified, s2 / convexity_den,
                -dp_dy * ONE_BP, (p_dn - p_up) / 2.0, -modified * ys)
    good = valid & (p > 0.0)
    for v in (s2, p_dn, p_up, convexity_den, *cols):
        good &= np.isfinite(v)
    return cols, good


def risk_batch(book: BatchBook, ytms: ArrayLike) -> BatchRisk:
    """Price, accrued, durations, convexity, DV01 (analytic and central-difference), elasticity.

    Same definitions as ``risk.risk_from_profile`` (see that module for units and meaning).

    Raises:
        ValidationError: non-finite yields, ``y - 1bp <= -m`` on any row, or a row whose price or
            risk measures are not representable as floats.
    """
    y = _row_vector(ytms, book, "ytm")
    _check_yield_domain(book, y, ONE_BP, " + 1bp (finite-difference DV01 bumps down 1bp)")

    def kernel(block: PackedBlock) -> tuple[np.ndarray, ...]:
        cols, good = _risk_block(block, y[block.rows])
        bad = np.flatnonzero(~good)
        if bad.size:
            row = int(block.rows[bad[0]])
            raise ValidationError(f"{book.label(row)}: price or risk overflowed; ytm is too close to -m "
                                  f"or too large ({float(y[row])!r})")
        return cols

    cols = _scatter(book, kernel, 9)
    return BatchRisk(y.copy(), *cols)


def _row_values(values: ArrayLike, book: BatchBook, name: str) -> np.ndarray:
    """(N,) float64 view of per-row inputs WITHOUT the finiteness check (bad rows are isolated)."""
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be numeric: {exc}") from exc
    if arr.shape != (len(book),):
        raise ValidationError(f"{name} must have shape ({len(book)},), got {arr.shape}")
    return arr


def risk_rows(book: BatchBook, ytms: ArrayLike) -> list[RiskMetrics | BondPricerError]:
    """Row-isolating ``risk_batch`` for portfolio runs.

    Entry ``i`` is row ``i``'s ``RiskMetrics`` or, for a row the vectorised kernel cannot
    represent (non-finite yield, ``y - 1bp <= -m``, overflow/underflow), whatever the scalar
    ``risk_from_profile`` returns or raises for it (its exception object, unprefixed).

    Raises:
        ValidationError: only if ``ytms`` is not numeric or not shape (N,).
    """
    y = _row_values(ytms, book, "ytm")
    n = len(book)
    cols = [np.empty(n, dtype=np.float64) for _ in range(9)]
    good = np.zeros(n, dtype=bool)
    for block in book.blocks:
        block_cols, block_good = _risk_block(block, y[block.rows])
        for dst, src in zip(cols, block_cols):
            dst[block.rows] = src
        good[block.rows] = block_good
    y_list, good_list = y.tolist(), good.tolist()
    rows = list(zip(*(c.tolist() for c in cols))) if n else []
    out: list[RiskMetrics | BondPricerError] = []
    for i in range(n):
        if good_list[i]:
            out.append(RiskMetrics(y_list[i], *rows[i]))
            continue
        try:
            out.append(risk_from_profile(book.profiles[i], y_list[i]))
        except BondPricerError as exc:
            out.append(exc)
    return out


# --- yield solver ----------------------------------------------------------------------------

def _price_or_inf(block: PackedBlock, idx: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Dirty prices of rows ``idx`` at yields ``y``; overflow maps to +inf (like ``_safe_price``)."""
    with np.errstate(over="ignore", invalid="ignore"):
        p = _price(block.amounts[idx], block.times[idx], _log_growth(block, y, idx))
    return np.where(np.isnan(p), np.inf, p)


def _bracket(block: PackedBlock, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised ``solver.find_bracket``: ``(lo, hi, ok)`` with P(lo) >= target >= P(hi) where ok."""
    n = len(block)
    hi, lo = np.ones(n), np.zeros(n)
    ok, found = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    pending = np.arange(n)
    while pending.size:                                   # hi: 1, 2, 4, ... until P(hi) <= target
        pending = pending[_price_or_inf(block, pending, hi[pending]) > target[pending]]
        hi[pending] *= 2.0
        too_far = hi[pending] > MAX_YIELD
        ok[pending[too_far]] = False
        pending = pending[~too_far]
    pending = np.flatnonzero(ok)
    m = block.periods_per_year
    for k in range(_LO_STEPS):                            # lo: 0, -m/2, -3m/4, ... towards -m
        if not pending.size:
            break
        cand = -m[pending] * (1.0 - 2.0 ** -k)
        p = _price_or_inf(block, pending, cand)
        hit = p >= target[pending]
        rows = pending[hit]
        lo[rows], found[rows] = cand[hit], True
        ok[rows[np.isinf(p[hit])]] = False                # yield within float precision of -m
        pending = pending[~hit]
    return lo, hi, ok & found


def _initial_guess(block: PackedBlock, target: np.ndarray) -> np.ndarray:
    """Yield reproducing ``target`` if all cash were paid at the last flow date (as the scalar)."""
    m = block.periods_per_year
    t_last = block.times[np.arange(len(block)), block.n_flows - 1]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        g = m * ((block.amounts.sum(axis=1) / target) ** (1.0 / t_last) - 1.0)
    return np.where((t_last > 0.0) & np.isfinite(g), g, 0.0)


def _newton_block(
    block: PackedBlock, target: np.ndarray, tol_eff: np.ndarray, max_iter: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bracketed Newton on all rows of a block at once. Returns ``(y, iterations, fallback)``.

    Mirrors ``solver.solve_yield`` row by row: shrink the bracket after every evaluation and
    send a row to fallback when its slope is unusable, its step leaves the bracket or stalls,
    or it runs out of iterations. Converged and failed rows drop out of the active set.
    """
    lo, hi, ok = _bracket(block, target)
    y = np.minimum(np.maximum(_initial_guess(block, target), lo), hi)
    iters = np.zeros(len(block), dtype=np.int64)
    fallback = ~ok
    active = np.flatnonzero(ok)
    m_all = block.periods_per_year
    for it in range(1, max_iter + 1):
        if not active.size:
            break
        ya, m = y[active], m_all[active]
        p, s1 = _price_s1(block.amounts[active], block.times[active], _log_growth(block, ya, active))
        r = p - target[active]
        iters[active] = it
        keep = ~(np.abs(r) <= tol_eff[active])
        active, ya, m, s1, r = active[keep], ya[keep], m[keep], s1[keep], r[keep]
        above = r > 0.0                                   # price too high -> yield must rise
        lo[active] = np.where(above, np.maximum(lo[active], ya), lo[active])
        hi[active] = np.where(above, hi[active], np.minimum(hi[active], ya))
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = -s1 / (m * (1.0 + ya / m))
            y_next = ya - r / slope
        good = (slope < 0.0) & (lo[active] <= y_next) & (y_next <= hi[active]) & (y_next != ya)
        fallback[active[~good]] = True
        active = active[good]
        y[active] = y_next[good]
    fallback[active] = True                               # iteration cap reached
    return y, iters, fallback


def _check_solver_args(tol: float, max_newton_iter: int) -> float:
    tol = require_finite(tol, "tol")
    if tol <= 0.0:
        raise ValidationError(f"tol must be > 0, got {tol!r}")
    require_int_in_range(max_newton_iter, "max_newton_iter", 0, 10_000)
    return tol


def _newton_all(
    book: BatchBook, target: np.ndarray, tol: float, max_newton_iter: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised Newton over every block: ``(ytm, iterations, needs_scalar)`` per row.
    ``target`` must be finite and > 0 on every row."""
    tol_eff = np.maximum(tol, 16.0 * _EPS * target)
    n = len(book)
    ytm, iters, fallback = np.empty(n), np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    for block in book.blocks:
        rows = block.rows
        ytm[rows], iters[rows], fallback[rows] = _newton_block(block, target[rows], tol_eff[rows], max_newton_iter)
    return ytm, iters, fallback


def solve_yields(
    book: BatchBook,
    target_dirty: ArrayLike,
    *,
    tol: float = DEFAULT_PRICE_TOL,
    max_newton_iter: int = DEFAULT_MAX_NEWTON_ITER,
) -> BatchSolve:
    """Yields reproducing the target DIRTY prices to ``max(tol, 16 eps target)``.

    Vectorised Newton with a per-row convergence mask; rows it cannot finish go to the
    scalar ``solve_yield`` in row order.

    Raises:
        ValidationError: non-finite or non-positive targets, bad ``tol``/``max_newton_iter``.
        ConvergenceError: a row has no yield (message names the bond and row).
    """
    target = _row_vector(target_dirty, book, "target dirty price")
    nonpos = np.flatnonzero(target <= 0.0)
    if nonpos.size:
        raise ValidationError(
            f"{book.label(int(nonpos[0]))}: dirty price must be > 0 to have a yield, got "
            f"{float(target[nonpos[0]])!r} (clean price + accrued; accrued is negative ex-coupon)"
        )
    tol = _check_solver_args(tol, max_newton_iter)
    ytm, iters, fallback = _newton_all(book, target, tol, max_newton_iter)
    for row in np.flatnonzero(fallback).tolist():
        try:
            res = solve_yield(book.profiles[row], float(target[row]), tol=tol, max_newton_iter=max_newton_iter)
        except BondPricerError as exc:
            raise type(exc)(f"{book.label(row)}: {exc}") from exc
        ytm[row] = res.ytm
        iters[row] += res.iterations
    return BatchSolve(ytm, iters, fallback)


def solve_yields_rows(
    book: BatchBook,
    target_dirty: ArrayLike,
    *,
    tol: float = DEFAULT_PRICE_TOL,
    max_newton_iter: int = DEFAULT_MAX_NEWTON_ITER,
) -> list[float | BondPricerError]:
    """Row-isolating ``solve_yields`` for portfolio runs.

    Entry ``i`` is row ``i``'s yield, or the exception the scalar ``solve_yield`` raises for it
    (unprefixed). Rows with a non-finite or non-positive target, and rows vectorised Newton
    cannot finish, go to the scalar solver; every other row is solved in the batch.

    Raises:
        ValidationError: only for a malformed ``target_dirty`` array or bad ``tol``/``max_newton_iter``.
    """
    target = _row_values(target_dirty, book, "target dirty price")
    tol = _check_solver_args(tol, max_newton_iter)
    valid = np.isfinite(target) & (target > 0.0)
    ytm, _, fallback = _newton_all(book, np.where(valid, target, 1.0), tol, max_newton_iter)
    fallback |= ~valid
    out: list[float | BondPricerError] = ytm.tolist()
    for row in np.flatnonzero(fallback).tolist():
        try:
            out[row] = solve_yield(book.profiles[row], float(target[row]), tol=tol,
                                   max_newton_iter=max_newton_iter).ytm
        except BondPricerError as exc:
            out[row] = exc
    return out


def yields_from_clean(
    book: BatchBook,
    clean_prices: ArrayLike,
    *,
    tol: float = DEFAULT_PRICE_TOL,
    max_newton_iter: int = DEFAULT_MAX_NEWTON_ITER,
) -> BatchSolve:
    """Yields implied by CLEAN prices per 100 face (dirty = clean + accrued per row)."""
    clean = _row_vector(clean_prices, book, "clean price")
    accrued = np.fromiter((p.accrued for p in book.profiles), dtype=np.float64, count=len(book))
    return solve_yields(book, clean + accrued, tol=tol, max_newton_iter=max_newton_iter)
