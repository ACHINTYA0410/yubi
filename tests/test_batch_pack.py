"""Tests for the padded, bucketed memory layout used by the batch engine."""

import numpy as np
import pytest

from bondpricer.batch_pack import MIN_WIDTH, BatchBook, bucket_width, pack_blocks
from bondpricer.errors import ValidationError
from bondpricer.pricing import build_profile
from factories import random_cases


@pytest.fixture(scope="module")
def cases() -> list:
    return random_cases(400, seed=77)


@pytest.mark.parametrize("n, width", [(1, 8), (7, 8), (8, 8), (9, 16), (16, 16), (17, 32), (360, 512)])
def test_bucket_width(n: int, width: int) -> None:
    assert bucket_width(n) == width


@pytest.mark.parametrize("bad", [0, -1, 2.0, True])
def test_bucket_width_rejects(bad: object) -> None:
    with pytest.raises(ValidationError):
        bucket_width(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("chunk_elems", [1, 100, 4096, 1 << 16])
def test_layout_invariants(cases: list, chunk_elems: int) -> None:
    profiles = [build_profile(b, s) for b, s, _ in cases]
    book = BatchBook.from_profiles(profiles, chunk_elems=chunk_elems)
    all_rows = np.concatenate([blk.rows for blk in book.blocks])
    assert sorted(all_rows.tolist()) == list(range(len(profiles)))          # partition of rows
    for blk in book.blocks:
        assert blk.width >= MIN_WIDTH
        assert blk.width & (blk.width - 1) == 0                              # power of two
        assert len(blk) == 1 or blk.amounts.size <= chunk_elems
        assert blk.amounts.flags.c_contiguous
        assert blk.amounts.dtype == np.float64
        assert not blk.amounts.flags.writeable
        assert not blk.mask.flags.writeable
        assert np.array_equal(blk.mask, np.arange(blk.width)[None, :] < blk.n_flows[:, None])
        assert np.all(blk.amounts[~blk.mask] == 0.0)
        assert np.all(blk.times[~blk.mask] == 0.0)
        for r, row in enumerate(blk.rows.tolist()):
            p = profiles[row]
            assert blk.width == bucket_width(len(p.amounts))
            assert blk.amounts[r, blk.mask[r]].tolist() == list(p.amounts)
            assert blk.times[r, blk.mask[r]].tolist() == list(p.times)
            assert blk.periods_per_year[r] == p.periods_per_year
            assert blk.accrued[r] == p.accrued


def test_padding_overhead_is_bounded(cases: list) -> None:
    book = BatchBook.from_bonds([b for b, _, _ in cases], [s for _, s, _ in cases])
    assert book.real_slots <= book.padded_slots < 2 * book.real_slots + MIN_WIDTH * len(book)


def test_rows_of_a_bucket_keep_input_order(cases: list) -> None:
    book = BatchBook.from_bonds([b for b, _, _ in cases], [s for _, s, _ in cases], chunk_elems=1)
    for blk in book.blocks:
        assert np.all(np.diff(blk.rows) > 0)


def test_from_bonds_matches_from_profiles(cases: list) -> None:
    bonds, setts = [b for b, _, _ in cases], [s for _, s, _ in cases]
    a = BatchBook.from_bonds(bonds, setts)
    b = BatchBook.from_profiles([build_profile(x, s) for x, s in zip(bonds, setts)])
    assert a.profiles == b.profiles
    assert a.ids == tuple(x.bond_id for x in bonds)
    assert b.ids[:2] == ("#0", "#1")


def test_from_bonds_error_names_bond_and_row(cases: list) -> None:
    bonds = [b for b, _, _ in cases[:3]]
    setts = [s for _, s, _ in cases[:3]]
    setts[2] = bonds[2].maturity_date
    with pytest.raises(ValidationError, match=rf"bond '{bonds[2].bond_id}' \(row 2\):.*maturity"):
        BatchBook.from_bonds(bonds, setts)


def test_construction_validation(cases: list) -> None:
    bond, s, _ = cases[0]
    prof = build_profile(bond, s)
    with pytest.raises(ValidationError, match="settlement dates"):
        BatchBook.from_bonds([bond], [])
    with pytest.raises(ValidationError, match="ids"):
        BatchBook.from_profiles([prof], ["a", "b"])
    with pytest.raises(ValidationError, match="row 1: expected CashFlowProfile"):
        BatchBook.from_profiles([prof, (1.0,)])  # type: ignore[list-item]
    with pytest.raises(ValidationError, match="chunk_elems"):
        BatchBook.from_profiles([prof], chunk_elems=0)


def test_empty_book() -> None:
    book = BatchBook.from_bonds([], [])
    assert len(book) == 0
    assert book.blocks == ()
    assert book.padded_slots == 0


def test_pack_blocks_generic_layout_and_errors() -> None:
    blocks = pack_blocks([(1.0, 2.0, 3.0), (5.0,)], [(0.5, 1.0, 1.5), (2.0,)], [2, 1], [0.1, 0.2])
    assert len(blocks) == 1 and blocks[0].width == MIN_WIDTH
    b = blocks[0]
    assert b.amounts[0, :3].tolist() == [1.0, 2.0, 3.0] and b.amounts[1, 0] == 5.0
    assert b.times[1, 0] == 2.0 and not b.amounts[1, 1:].any() and not b.times[1, 1:].any()
    assert b.periods_per_year.tolist() == [2.0, 1.0] and b.accrued.tolist() == [0.1, 0.2]
    with pytest.raises(ValidationError, match="one entry per bond"):
        pack_blocks([(1.0,)], [(1.0,)], [1, 2], [0.0])
    with pytest.raises(ValidationError, match="row 0: 2 amounts but 1 times"):
        pack_blocks([(1.0, 2.0)], [(1.0,)], [1], [0.0])
    with pytest.raises(ValidationError, match="n_flows"):
        pack_blocks([()], [()], [1], [0.0])
    with pytest.raises(ValidationError, match="chunk_elems"):
        pack_blocks([], [], [], [], chunk_elems=0)
    assert pack_blocks([], [], [], []) == ()
