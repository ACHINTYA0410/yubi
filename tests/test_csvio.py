"""Tests for the bond / holiday / results CSV formats."""

from datetime import date
from pathlib import Path

import pytest

from bondpricer.csvio import (
    BOND_COLUMNS,
    bond_to_row,
    format_cell,
    format_float,
    load_bonds,
    load_holidays,
    parse_bonds,
    parse_bool,
    parse_holidays,
    parse_int,
    write_csv,
)
from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, StubType, YieldMethod
from bondpricer.errors import DataError, ValidationError
from factories import random_bonds

MIN_HEADER = "bond_id,issue_date,maturity_date,coupon_rate,frequency,day_count"
FULL_HEADER = ",".join(BOND_COLUMNS)


def test_minimal_row_gets_indian_gsec_defaults() -> None:
    [row] = parse_bonds([MIN_HEADER, "GS2033,2023-08-14,2033-08-14,0.0718,2,30/360"])
    b = row.bond
    assert row.error is None
    assert (b.frequency, b.day_count, b.yield_method) == (Frequency.SEMI_ANNUAL, DayCount.THIRTY_360, YieldMethod.STREET)
    assert (b.settlement_days, b.ex_coupon_days, b.face_value, b.redemption_pct) == (1, 0, 100.0, 100.0)
    assert (b.business_day, b.end_of_month, b.stub) == (BusinessDayConvention.FOLLOWING, True, StubType.SHORT_FRONT)
    assert row.clean_price is None and row.ytm is None


def test_header_is_case_insensitive_and_column_order_free() -> None:
    [row] = parse_bonds(["Day_Count,FREQUENCY,coupon_rate,maturity_date,issue_date,bond_id,ytm",
                         "ACT/365,annual,0.08,2030-01-15,2025-01-15,C1,0.0825"])
    assert row.bond.day_count is DayCount.ACT_365F
    assert row.ytm == 0.0825


def test_round_trip_through_bond_to_row() -> None:
    bonds = random_bonds(300, seed=4, ex_coupon=True)
    lines = [FULL_HEADER] + [",".join(bond_to_row(b, clean_price=99.5 if k % 2 else None)) for k, b in enumerate(bonds)]
    rows = parse_bonds(lines)
    assert [r.bond for r in rows] == bonds
    assert [r.clean_price for r in rows] == [99.5 if k % 2 else None for k in range(len(bonds))]


@pytest.mark.parametrize("header, message", [
    ("bond_id,issue_date,maturity_date,coupon_rate,frequency", "missing required column(s): day_count"),
    (MIN_HEADER + ",coupon", "unknown column(s): 'coupon'"),
    (MIN_HEADER + ",ytm,YTM", "duplicate column(s): ytm"),
])
def test_bad_header_rejects_file(header: str, message: str) -> None:
    with pytest.raises(DataError) as exc:
        parse_bonds([header, "x"], source="b.csv")
    assert message in str(exc.value)
    assert str(exc.value).startswith("b.csv: bad bond-file header")


def test_empty_file_rejected() -> None:
    with pytest.raises(DataError, match="no header"):
        parse_bonds(["# only a comment", ""])


@pytest.mark.parametrize("row, message", [
    ("B,2023-08-14,2033-08-14,7.18,2,30/360", "coupon_rate"),                     # percent typed
    ("B,2033-08-14,2023-08-14,0.07,2,30/360", "must be after issue_date"),
    ("B,2023-08-14,2033-08-14,0.07,3,30/360", "Frequency"),
    ("B,2023-08-14,2033-08-14,0.07,2,ACT/ACT", "DayCount"),
    ("B,14/08/2023,2033-08-14,0.07,2,30/360", "issue_date"),
    ("B,2023-08-14,2033-08-14,0.0_7,2,30/360", "is not a number"),
    ("B,2023-08-14,2033-08-14,0.07,2", "expected 6 columns, got 5"),
    (",2023-08-14,2033-08-14,0.07,2,30/360", "bond_id"),
])
def test_bad_rows_become_error_rows(row: str, message: str) -> None:
    rows = parse_bonds([MIN_HEADER, "OK,2023-08-14,2033-08-14,0.07,2,30/360", row], source="b.csv")
    assert rows[0].error is None
    assert rows[1].bond is None
    assert rows[1].error.startswith("b.csv:3: ")
    assert message in rows[1].error


def test_quote_and_option_cells() -> None:
    header = MIN_HEADER + ",clean_price,ytm,end_of_month,settlement_days,ex_coupon_days"
    rows = parse_bonds([header,
                        "A,2023-08-14,2033-08-14,0.07,2,30/360,99.5,0.07,,,",
                        "B,2023-08-14,2033-08-14,0.07,2,30/360,,,no,2,15",
                        "C,2023-08-14,2033-08-14,0.07,2,30/360,,,maybe,,",
                        "D,2023-08-14,2033-08-14,0.07,2,30/360,,,,1.5,",
                        "B,2023-08-14,2033-08-14,0.07,2,30/360,,,,,"])
    assert "at most one quote" in rows[0].error
    assert rows[1].bond.end_of_month is False
    assert rows[1].bond.settlement_days == 2
    assert rows[1].bond.ex_coupon_days == 15
    assert "not a boolean" in rows[2].error
    assert "not an integer" in rows[3].error
    assert "duplicate bond_id 'B' (first on line 3)" in rows[4].error


def test_load_bonds_file_and_missing(tmp_path: Path) -> None:
    p = tmp_path / "b.csv"
    p.write_text("﻿" + MIN_HEADER + "\r\nA,2023-08-14,2033-08-14,0.07,2,30/360\r\n", encoding="utf-8")
    assert load_bonds(p)[0].bond.bond_id == "A"
    with pytest.raises(DataError, match="cannot read"):
        load_bonds(tmp_path / "missing.csv")


@pytest.mark.parametrize("text, value", [("1", 1), (" -3 ", -3), ("+15", 15)])
def test_parse_int(text: str, value: int) -> None:
    assert parse_int(text, "n") == value


@pytest.mark.parametrize("text", ["1.0", "1_0", "", "one", "١"])
def test_parse_int_rejects(text: str) -> None:
    with pytest.raises(ValidationError, match="not an integer"):
        parse_int(text, "n")


@pytest.mark.parametrize("text, value", [("TRUE", True), ("y", True), ("1", True), ("False", False), ("no", False), ("0", False)])
def test_parse_bool(text: str, value: bool) -> None:
    assert parse_bool(text, "b") is value


def test_holidays(tmp_path: Path) -> None:
    cal = parse_holidays(["date,name", "2026-12-25,Christmas", "2027-01-26,Republic Day"], source="in.csv")
    assert cal.is_holiday(date(2026, 12, 25))
    assert not cal.is_business_day(date(2027, 1, 26))
    assert cal.is_business_day(date(2026, 12, 24))
    with pytest.raises(DataError, match="header"):
        parse_holidays(["day", "2026-12-25"])
    with pytest.raises(DataError, match=r"2 problem\(s\)"):
        parse_holidays(["date", "2026-13-01", "25/12/2026"])
    p = tmp_path / "h.csv"
    p.write_text("date\n2026-12-25\n", encoding="utf-8")
    assert load_holidays(p).is_holiday(date(2026, 12, 25))


def test_float_formatting_is_exact_and_deterministic() -> None:
    for x in (0.1, 1 / 3, 100.00000000000001, -0.0, 1e-300, 5e-324):
        assert float(format_float(x)) == x
    assert format_float(None) == ""
    assert format_cell(date(2026, 12, 7)) == "2026-12-07"
    assert format_cell(YieldMethod.XIRR) == "XIRR"
    assert format_cell(3) == "3"


def test_write_csv_uses_lf_and_creates_dirs(tmp_path: Path) -> None:
    p = tmp_path / "a" / "b" / "out.csv"
    write_csv(p, ["x", "y"], [["1", "a,b"]])
    assert p.read_bytes() == b'x,y\n1,"a,b"\n'
