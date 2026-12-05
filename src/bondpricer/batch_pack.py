"""Pack scalar cash-flow profiles into padded, width-bucketed numpy blocks for ``batch.py``.

Memory layout (structure of arrays, C-contiguous float64):

    block.amounts  (R, W)  cash per 100 face; 0.0 in padding slots
    block.times    (R, W)  discount exponents t_j (periods or years); 0.0 in padding
    block.mask     (R, W)  bool, True on real flows: mask[r, j] == (j < n_flows[r])
    block.periods_per_year, accrued, n_flows, rows   (R,)

Row ``r`` of a block is bond ``rows[r]`` of the book, and its real flows sit left-aligned in
slots ``0 .. n_flows[r]-1``. Padding is (amount 0, time 0), so each padding term is
``0 * exp(-0 * lg) == 0.0`` exactly: it can never overflow, never yield NaN, and adds exactly
0.0 to every sum. Arithmetic therefore needs no per-element masking; the mask is kept for
gathers (e.g. the last flow time) and for checking the layout.

Why buckets instead of one (N, K_max) array: K_max is up to 360 (30y monthly) while a typical
bond has 10-60 flows, so a single padded array would waste most of its memory (100k bonds x 360
slots x 8 B = 288 MB per array). Instead each bond's row width is ``bucket_width(n)``, the next
power of two >= max(n, 8), which wastes less than half of every row. Each bucket is cut into
chunks of at most ``chunk_elems`` slots, so a block plus its temporaries stays cache-sized.

A row's width depends ONLY on its own flow count, never on which other bonds share the batch.
numpy's pairwise row sum depends on the row length, so this makes every bond's result
bit-identical however the input is ordered, filtered or chunked.
"""

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from bondpricer.bond import FixedRateBond
from bondpricer.calendar import WEEKENDS_ONLY, HolidayCalendar
from bondpricer.errors import BondPricerError, ValidationError
from bondpricer.pricing import CashFlowProfile, build_profile
from bondpricer.validation import require_int_in_range

MIN_WIDTH = 8                  # numpy's pairwise sum unrolls by 8; narrower rows gain nothing
DEFAULT_CHUNK_ELEMS = 1 << 16  # 65,536 slots = 512 KiB per float64 array


def bucket_width(n_flows: int) -> int:
    """Padded row width for a bond with ``n_flows`` cash flows: next power of two, at least 8."""
    require_int_in_range(n_flows, "n_flows", 1, 1 << 30)
    return max(MIN_WIDTH, 1 << (n_flows - 1).bit_length())


def _readonly(*arrays: np.ndarray) -> None:
    for a in arrays:
        a.flags.writeable = False


@dataclass(frozen=True, slots=True, eq=False)
class PackedBlock:
    """``R`` bonds sharing one padded width ``W`` (see the module docstring for the layout).

    Attributes:
        rows: (R,) int64 positions of these bonds in the book.
        amounts: (R, W) float64 cash flows, zero-padded.
        times: (R, W) float64 discount exponents, zero-padded.
        mask: (R, W) bool, True on real flows.
        periods_per_year: (R,) float64 compounding frequency ``m``.
        accrued: (R,) float64 accrued interest per 100 face.
        n_flows: (R,) int64 number of real flows (>= 1).
    """

    rows: np.ndarray
    amounts: np.ndarray
    times: np.ndarray
    mask: np.ndarray
    periods_per_year: np.ndarray
    accrued: np.ndarray
    n_flows: np.ndarray

    @property
    def width(self) -> int:
        """Padded row width ``W``."""
        return int(self.amounts.shape[1])

    def __len__(self) -> int:
        return int(self.rows.shape[0])


def _floats(values: Iterable[float], count: int) -> np.ndarray:
    return np.fromiter(values, dtype=np.float64, count=count)


def _pack_block(
    rows: Sequence[int],
    amounts: Sequence[Sequence[float]],
    times: Sequence[Sequence[float]],
    periods_per_year: Sequence[float],
    accrued: Sequence[float],
    width: int,
) -> PackedBlock:
    """Pack rows ``rows`` of the parallel per-bond sequences into one zero-padded block."""
    r = len(rows)
    n = np.fromiter((len(amounts[i]) for i in rows), dtype=np.int64, count=r)
    mask = np.arange(width, dtype=np.int64)[None, :] < n[:, None]
    total = int(n.sum())
    a_block = np.zeros((r, width), dtype=np.float64)
    t_block = np.zeros((r, width), dtype=np.float64)
    # Boolean-mask assignment fills row-major, matching the concatenation order below.
    a_block[mask] = _floats(itertools.chain.from_iterable(amounts[i] for i in rows), total)
    t_block[mask] = _floats(itertools.chain.from_iterable(times[i] for i in rows), total)
    block = PackedBlock(
        rows=np.asarray(rows, dtype=np.int64),
        amounts=a_block,
        times=t_block,
        mask=mask,
        periods_per_year=_floats((float(periods_per_year[i]) for i in rows), r),
        accrued=_floats((accrued[i] for i in rows), r),
        n_flows=n,
    )
    _readonly(block.rows, a_block, t_block, mask, block.periods_per_year, block.accrued, n)
    return block


def pack_blocks(
    amounts: Sequence[Sequence[float]],
    times: Sequence[Sequence[float]],
    periods_per_year: Sequence[float],
    accrued: Sequence[float],
    chunk_elems: int = DEFAULT_CHUNK_ELEMS,
) -> tuple[PackedBlock, ...]:
    """Lay out N bonds' flows as width-bucketed blocks (parallel per-bond sequences).

    Groups rows by ``bucket_width`` (ascending, rows in input order), then chunks each bucket
    to at most ``chunk_elems`` slots. Used for yield profiles (``BatchBook``) and for curve
    spread profiles (``batch_spread.SpreadBook``), which share the kernel ``a * exp(-t * x)``.

    Raises:
        ValidationError: sequences of different lengths, an empty flow list, or bad ``chunk_elems``.
    """
    n = len(amounts)
    if not len(times) == len(periods_per_year) == len(accrued) == n:
        raise ValidationError("amounts, times, periods_per_year and accrued must have one entry per bond")
    require_int_in_range(chunk_elems, "chunk_elems", 1, 1 << 30)
    buckets: dict[int, list[int]] = {}
    for i in range(n):
        if len(times[i]) != len(amounts[i]):
            raise ValidationError(f"row {i}: {len(amounts[i])} amounts but {len(times[i])} times")
        buckets.setdefault(bucket_width(len(amounts[i])), []).append(i)
    blocks = []
    for width in sorted(buckets):
        rows = buckets[width]
        step = max(1, chunk_elems // width)
        blocks.extend(_pack_block(rows[k:k + step], amounts, times, periods_per_year, accrued, width)
                      for k in range(0, len(rows), step))
    return tuple(blocks)


@dataclass(frozen=True, slots=True, eq=False)
class BatchBook:
    """A batch of bonds prepared for vectorised pricing.

    Attributes:
        profiles: The scalar profiles, kept for the scalar fallback solver and for reporting.
        blocks: Padded numpy blocks; together their ``rows`` are a partition of ``range(N)``.
        ids: One label per bond, used in error messages.
    """

    profiles: tuple[CashFlowProfile, ...]
    blocks: tuple[PackedBlock, ...]
    ids: tuple[str, ...]

    @classmethod
    def from_profiles(
        cls,
        profiles: Sequence[CashFlowProfile],
        ids: Sequence[str] | None = None,
        *,
        chunk_elems: int = DEFAULT_CHUNK_ELEMS,
    ) -> "BatchBook":
        """Pack prepared profiles. ``ids`` defaults to ``"#<row>"``.

        Raises:
            ValidationError: a non-profile element, mismatched ``ids`` length, bad ``chunk_elems``.
        """
        profiles = tuple(profiles)
        for i, p in enumerate(profiles):
            if not isinstance(p, CashFlowProfile):
                raise ValidationError(f"row {i}: expected CashFlowProfile, got {type(p).__name__}")
        labels = tuple(f"#{i}" for i in range(len(profiles))) if ids is None else tuple(map(str, ids))
        if len(labels) != len(profiles):
            raise ValidationError(f"got {len(labels)} ids for {len(profiles)} profiles")
        blocks = pack_blocks([p.amounts for p in profiles], [p.times for p in profiles],
                             [p.periods_per_year for p in profiles], [p.accrued for p in profiles],
                             chunk_elems)
        return cls(profiles, blocks, labels)

    @classmethod
    def from_bonds(
        cls,
        bonds: Sequence[FixedRateBond],
        settlements: Sequence[date],
        calendar: HolidayCalendar = WEEKENDS_ONLY,
        *,
        chunk_elems: int = DEFAULT_CHUNK_ELEMS,
    ) -> "BatchBook":
        """Build each bond's profile at its settlement date (scalar code), then pack.

        Raises:
            ValidationError: length mismatch, or any bond/settlement the scalar engine rejects
                (the message names the bond and row).
        """
        if len(bonds) != len(settlements):
            raise ValidationError(f"got {len(settlements)} settlement dates for {len(bonds)} bonds")
        profiles = []
        for i, (bond, s) in enumerate(zip(bonds, settlements)):
            try:
                profiles.append(build_profile(bond, s, calendar))
            except BondPricerError as exc:
                raise type(exc)(f"bond {bond.bond_id!r} (row {i}): {exc}") from exc
        return cls.from_profiles(profiles, [b.bond_id for b in bonds], chunk_elems=chunk_elems)

    def __len__(self) -> int:
        return len(self.profiles)

    def label(self, row: int) -> str:
        """Human-readable name of a row for error messages."""
        return f"bond {self.ids[row]!r} (row {row})"

    @property
    def padded_slots(self) -> int:
        """Total allocated flow slots across all blocks (real + padding)."""
        return sum(b.amounts.size for b in self.blocks)

    @property
    def real_slots(self) -> int:
        """Total number of real cash flows."""
        return sum(len(p.amounts) for p in self.profiles)
