"""Vectorised curve prices and Z-spreads for N bonds (batch counterpart of ``curve_pricing``).

A ``SpreadProfile`` holds each bond's remaining flows already discounted on the curve, so the
dirty price at spread ``z`` is

    P(z) = sum_j a_j exp(-z tau_j),          dP/dz = -sum_j a_j tau_j exp(-z tau_j)

This is the yield kernel of ``batch.py`` (``a * exp(-t * x)``) with ``x = z`` instead of
``x = log1p(y/m)``, so the profiles are packed with the same ``batch_pack.pack_blocks`` layout
(times = tau, padding (0, 0) contributes exactly 0.0) and inherit its determinism: a row's
result depends only on that bond, never on the rest of the batch.

The solve mirrors the scalar ``z_spread_from_profile`` row by row: a doubling bracket from
+/-1%, Newton from z = 0 that shrinks the bracket every step, and the scalar solver (Newton then
Brent) for any row the vectorised loop cannot finish. Results agree with the scalar engine to
far inside 1e-10 (tested); error messages are the scalar engine's.

Complexity: as for yields, O(sum over rows of iterations_i * W_i) time, O(chunk) temporaries.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from bondpricer.batch_pack import DEFAULT_CHUNK_ELEMS, PackedBlock, pack_blocks
from bondpricer.curve_pricing import MAX_ABS_SPREAD, SpreadProfile, z_spread_from_profile
from bondpricer.errors import BondPricerError, ValidationError
from bondpricer.validation import require_finite, require_int_in_range

_EPS = float(np.finfo(np.float64).eps)
DEFAULT_SPREAD_TOL = 1e-12          # same defaults as the scalar z_spread_from_profile
DEFAULT_SPREAD_MAX_ITER = 50


@dataclass(frozen=True, slots=True, eq=False)
class SpreadBook:
    """Curve spread profiles packed for vectorised evaluation.

    Attributes:
        profiles: The scalar profiles (kept for the scalar fallback).
        blocks: Packed blocks; ``times`` hold tau_j and ``periods_per_year`` is unused (1.0).
    """

    profiles: tuple[SpreadProfile, ...]
    blocks: tuple[PackedBlock, ...]

    @classmethod
    def from_profiles(
        cls, profiles: Sequence[SpreadProfile], *, chunk_elems: int = DEFAULT_CHUNK_ELEMS
    ) -> "SpreadBook":
        """Pack prepared spread profiles.

        Raises:
            ValidationError: a non-``SpreadProfile`` element, a profile with no flows, or bad ``chunk_elems``.
        """
        profiles = tuple(profiles)
        for i, p in enumerate(profiles):
            if not isinstance(p, SpreadProfile):
                raise ValidationError(f"row {i}: expected SpreadProfile, got {type(p).__name__}")
        blocks = pack_blocks([p.amounts for p in profiles], [p.taus for p in profiles],
                             [1.0] * len(profiles), [p.accrued for p in profiles], chunk_elems)
        return cls(profiles, blocks)

    def __len__(self) -> int:
        return len(self.profiles)


def _price(block: PackedBlock, idx: np.ndarray, z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return (block.amounts[idx] * np.exp(-block.times[idx] * z[:, None])).sum(axis=1)


def curve_dirty_prices(book: SpreadBook, z_spreads: ArrayLike = 0.0) -> np.ndarray:
    """(N,) dirty prices on the curve plus a spread (scalar or (N,) array; default 0).

    Raises:
        ValidationError: non-finite spreads, wrong shape, or a price that overflows.
    """
    try:
        z = np.broadcast_to(np.asarray(z_spreads, dtype=np.float64), (len(book),))
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"z_spreads must be a number or shape ({len(book)},): {exc}") from exc
    if not np.isfinite(z).all():
        raise ValidationError("z_spreads must be finite")
    out = np.empty(len(book), dtype=np.float64)
    for block in book.blocks:
        p = _price(block, np.arange(len(block)), z[block.rows])
        if not np.isfinite(p).all():
            raise ValidationError("curve price overflowed; the spread is too negative")
        out[block.rows] = p
    return out


def _bracket(block: PackedBlock, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised ``curve_pricing._bracket``: ``(lo, hi, ok)`` with P(lo) >= target >= P(hi)."""
    n = len(block)
    lo, hi = np.full(n, -0.01), np.full(n, 0.01)
    ok = np.ones(n, dtype=bool)
    for side, bound, sign in ((hi, MAX_ABS_SPREAD, 1.0), (lo, -MAX_ABS_SPREAD, -1.0)):
        pending = np.arange(n)
        while pending.size:
            p = _price(block, pending, side[pending])
            pending = pending[(p > target[pending]) if sign > 0 else ~(p >= target[pending])]
            side[pending] *= 2.0
            out = (side[pending] > bound) if sign > 0 else (side[pending] < bound)
            ok[pending[out]] = False
            pending = pending[~out]
    return lo, hi, ok


def _newton_block(
    block: PackedBlock, target: np.ndarray, tol_eff: np.ndarray, max_iter: int
) -> tuple[np.ndarray, np.ndarray]:
    """Bracketed Newton from z = 0 on all rows of a block. Returns ``(z, needs_scalar)``."""
    lo, hi, ok = _bracket(block, target)
    z = np.zeros(len(block))                    # lo < 0 < hi always, as in the scalar solver
    fallback = ~ok
    active = np.flatnonzero(ok)
    for _ in range(max_iter):
        if not active.size:
            break
        za = z[active]
        with np.errstate(over="ignore", invalid="ignore"):
            pv = block.amounts[active] * np.exp(-block.times[active] * za[:, None])
            p, s1 = pv.sum(axis=1), (pv * block.times[active]).sum(axis=1)
        r = p - target[active]
        keep = ~(np.abs(r) <= tol_eff[active])
        active, za, s1, r = active[keep], za[keep], s1[keep], r[keep]
        above = r > 0.0                         # price too high -> spread must rise
        lo[active] = np.where(above, np.maximum(lo[active], za), lo[active])
        hi[active] = np.where(above, hi[active], np.minimum(hi[active], za))
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = -s1
            z_next = za - r / slope
        good = (slope < 0.0) & (lo[active] <= z_next) & (z_next <= hi[active]) & (z_next != za)
        fallback[active[~good]] = True
        active = active[good]
        z[active] = z_next[good]
    fallback[active] = True                     # iteration cap reached
    return z, fallback


def z_spreads_rows(
    book: SpreadBook,
    clean_prices: ArrayLike,
    *,
    tol: float = DEFAULT_SPREAD_TOL,
    max_newton_iter: int = DEFAULT_SPREAD_MAX_ITER,
) -> list[float | BondPricerError]:
    """Z-spread per row for CLEAN market prices per 100 face, row-isolated.

    Entry ``i`` is row ``i``'s spread, or the exception the scalar ``z_spread_from_profile``
    raises for it. Rows with a non-finite price or non-positive dirty price, and rows the
    vectorised Newton cannot finish, are solved by the scalar function.

    Raises:
        ValidationError: only for a malformed ``clean_prices`` array or bad ``tol``/``max_newton_iter``.
    """
    try:
        clean = np.asarray(clean_prices, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"clean prices must be numeric: {exc}") from exc
    n = len(book)
    if clean.shape != (n,):
        raise ValidationError(f"clean prices must have shape ({n},), got {clean.shape}")
    tol = require_finite(tol, "tol")
    if tol <= 0.0:
        raise ValidationError(f"tol must be > 0, got {tol!r}")
    require_int_in_range(max_newton_iter, "max_newton_iter", 0, 10_000)

    z, fallback = np.zeros(n), np.zeros(n, dtype=bool)
    for block in book.blocks:
        rows = block.rows
        target = clean[rows] + block.accrued
        valid = np.isfinite(target) & (target > 0.0)
        target = np.where(valid, target, 1.0)
        tol_eff = np.maximum(tol, 16.0 * _EPS * target)
        z[rows], fb = _newton_block(block, target, tol_eff, max_newton_iter)
        fallback[rows] = fb | ~valid
    out: list[float | BondPricerError] = z.tolist()
    for row in np.flatnonzero(fallback).tolist():
        try:
            out[row] = z_spread_from_profile(book.profiles[row], float(clean[row]), tol=tol,
                                             max_newton_iter=max_newton_iter)
        except BondPricerError as exc:
            out[row] = exc
    return out
