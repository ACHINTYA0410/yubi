"""Tests for market-data snapshot parsing and validation."""

from datetime import date
from pathlib import Path

import pytest

from bondpricer.enums import RateType
from bondpricer.errors import DataError, ValidationError
from bondpricer.marketdata import CurveQuote, MarketSnapshot, Tenor, load_snapshot, parse_snapshot

HEADER = "valuation_date,tenor,rate_type,rate"


def _parse(*rows: str) -> MarketSnapshot:
    return parse_snapshot([HEADER, *rows], source="t.csv")


def _errors(*rows: str) -> str:
    with pytest.raises(DataError) as exc:
        _parse(*rows)
    return str(exc.value)


# --- tenors -------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("7D", date(2024, 5, 10)),
        ("2w", date(2024, 5, 17)),
        ("3M", date(2024, 8, 3)),
        (" 10Y ", date(2034, 5, 3)),
        ("18M", date(2025, 11, 3)),
    ],
)
def test_tenor_parse_and_add(text: str, expected: date) -> None:
    assert Tenor.parse(text).add_to(date(2024, 5, 3)) == expected


def test_tenor_month_end_clamp() -> None:
    assert Tenor.parse("1M").add_to(date(2024, 1, 31)) == date(2024, 2, 29)


@pytest.mark.parametrize("bad", ["", "M", "3", "3X", "0M", "-1Y", "1.5Y", "101Y", "1Y2M"])
def test_tenor_rejects(bad: str) -> None:
    with pytest.raises(ValidationError, match="tenor"):
        Tenor.parse(bad)


# --- valid snapshots ----------------------------------------------------------------------

def test_parse_valid_zero_snapshot() -> None:
    snap = _parse("2024-05-03,3M,ZERO,0.068", "2024-05-03,1Y,zero,0.07", "2024-05-03,10Y,Zero,-0.001")
    assert snap.valuation_date == date(2024, 5, 3)
    assert snap.rate_type is RateType.ZERO
    assert [str(q.tenor) for q in snap.quotes] == ["3M", "1Y", "10Y"]
    assert [q.maturity for q in snap.quotes] == [date(2024, 8, 3), date(2025, 5, 3), date(2034, 5, 3)]
    assert snap.quotes[2].rate == -0.001


def test_comments_blank_lines_and_whitespace_ignored() -> None:
    snap = parse_snapshot(["# curve from desk", "", HEADER, "  2024-05-03 , 6M , PAR , 0.0698 ", "",
                           "# trailing"])
    assert len(snap.quotes) == 1
    assert snap.rate_type is RateType.PAR


def test_load_snapshot_file_with_bom(tmp_path: Path) -> None:
    p = tmp_path / "curve.csv"
    p.write_text("﻿" + HEADER + "\n2024-05-03,1Y,PAR,0.07\n", encoding="utf-8")
    assert load_snapshot(p).quotes[0].rate == 0.07


def test_load_snapshot_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="cannot read"):
        load_snapshot(tmp_path / "nope.csv")


# --- rejected snapshots: one clear message per problem --------------------------------------

def test_duplicate_tenors_including_equivalent_spellings() -> None:
    msg = _errors("2024-05-03,1Y,ZERO,0.07", "2024-05-03,12M,ZERO,0.071")
    assert "t.csv:3: duplicate tenor 12M" in msg
    assert "1Y on line 2" in msg


def test_unsorted_tenors() -> None:
    msg = _errors("2024-05-03,5Y,ZERO,0.07", "2024-05-03,2Y,ZERO,0.07")
    assert "t.csv:3: tenors must be sorted ascending: 2Y comes after 5Y" in msg


@pytest.mark.parametrize("bad", ["nan", "NaN", "inf", "-inf"])
def test_non_finite_rates(bad: str) -> None:
    assert "not finite" in _errors(f"2024-05-03,1Y,ZERO,{bad}")


@pytest.mark.parametrize("bad", ["6.85", "0.51", "-0.06"])
def test_implausible_rates(bad: str) -> None:
    assert "outside plausible range" in _errors(f"2024-05-03,1Y,ZERO,{bad}")


def test_non_numeric_and_empty_rate() -> None:
    msg = _errors("2024-05-03,1Y,ZERO,abc", "2024-05-03,2Y,ZERO,")
    assert "t.csv:2: rate: rate 'abc' is not a number" in msg
    assert "t.csv:3: rate: rate '' is not a number" in msg


def test_bad_date_type_and_columns() -> None:
    msg = _errors("2024-13-03,1Y,ZERO,0.07", "2024-05-03,1Y,SWAP,0.07", "2024-05-03,1Y,ZERO")
    assert "t.csv:2: valuation_date" in msg
    assert "t.csv:3: rate_type" in msg
    assert "t.csv:4: expected 4 columns, got 3" in msg


def test_mixed_valuation_dates_and_rate_types() -> None:
    msg = _errors("2024-05-03,1Y,ZERO,0.07", "2024-05-06,2Y,ZERO,0.07", "2024-05-03,3Y,PAR,0.07")
    assert "t.csv:3: valuation_date 2024-05-06 differs" in msg
    assert "t.csv:4: rate_type PAR differs" in msg


def test_all_problems_reported_together() -> None:
    msg = _errors("2024-05-03,1Y,ZERO,nan", "2024-05-03,1X,ZERO,0.07", "2024-05-03,2Y,ZERO,9")
    assert msg.startswith("3 problem(s)")


def test_bad_header_and_empty() -> None:
    with pytest.raises(DataError, match="header must be"):
        parse_snapshot(["date,tenor,rate", "2024-05-03,1Y,0.07"])
    with pytest.raises(DataError, match="no header"):
        parse_snapshot([])
    with pytest.raises(DataError, match="no data rows"):
        parse_snapshot([HEADER])


def test_snapshot_object_invariants() -> None:
    q1 = CurveQuote(Tenor(1, "Y"), date(2025, 5, 3), 0.07)
    q0 = CurveQuote(Tenor(6, "M"), date(2024, 11, 3), 0.07)
    with pytest.raises(ValidationError, match="strictly increasing"):
        MarketSnapshot(date(2024, 5, 3), RateType.ZERO, (q1, q0))
    with pytest.raises(ValidationError, match="at least one"):
        MarketSnapshot(date(2024, 5, 3), RateType.ZERO, ())
    with pytest.raises(ValidationError, match="plausible"):
        MarketSnapshot(date(2024, 5, 3), RateType.ZERO, (CurveQuote(Tenor(1, "Y"), date(2025, 5, 3), 7.0),))
