"""Tests for the plain-text summary tables."""

from datetime import date

from bondpricer.engine import PricingResult
from bondpricer.report import bond_table, segment_table, table

OK = PricingResult("A", date(2026, 12, 7), "STREET", "clean_price", 0.07, 101.0, 102.0, 1.0, 5.0, 4.8, 30.0,
                   0.049, 0.049, -0.336, 100.9, 0.0003)
BAD = PricingResult("B", error="bad coupon")


def test_table_alignment() -> None:
    t = table(("name", "n"), [("a", "1"), ("bbb", "22")], (False, True))
    assert t.splitlines() == ["name   n", "----  --", "a      1", "bbb   22"]
    assert table(("x",), [], (False,)) == "x\n-"


def test_bond_table_formats_units_and_errors() -> None:
    lines = bond_table([OK, BAD]).splitlines()
    assert "7.0000" in lines[2]                # ytm in percent
    assert "3.0" in lines[2]                   # z-spread in bp
    assert lines[3].startswith("B ") and lines[3].rstrip().endswith("bad coupon")
    assert len(bond_table([OK] * 30, limit=5).splitlines()) == 2 + 5


def test_segment_table_skips_failed_rows() -> None:
    lines = segment_table([OK, OK, BAD]).splitlines()
    assert len(lines) == 3
    assert lines[2].split()[:3] == ["STREET", "clean_price", "2"]
