"""Tests for shared input validators."""

from datetime import date, datetime

import pytest

from bondpricer.enums import Frequency
from bondpricer.errors import ValidationError
from bondpricer import validation as v
from bondpricer.validation import parse_decimal


def test_require_date() -> None:
    d = date(2024, 1, 1)
    assert v.require_date(d, "x") is d
    for bad in (datetime(2024, 1, 1), "2024-01-01", None):
        with pytest.raises(ValidationError, match="x must be"):
            v.require_date(bad, "x")


def test_require_finite_normalises_int_to_float() -> None:
    out = v.require_finite(3, "x")
    assert out == 3.0 and type(out) is float


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, "1.0", None])
def test_require_finite_rejects(bad: object) -> None:
    with pytest.raises(ValidationError):
        v.require_finite(bad, "x")


def test_require_positive() -> None:
    assert v.require_positive(0.5, "x") == 0.5
    for bad in (0, 0.0, -1e-300):
        with pytest.raises(ValidationError, match="> 0"):
            v.require_positive(bad, "x")


def test_require_in_range_bounds() -> None:
    assert v.require_in_range(0.0, "x", 0.0, 1.0) == 0.0
    assert v.require_in_range(1.0, "x", 0.0, 1.0) == 1.0
    with pytest.raises(ValidationError, match=r"\[0.0, 1.0\)"):
        v.require_in_range(1.0, "x", 0.0, 1.0, hi_inclusive=False)
    with pytest.raises(ValidationError, match=r"\(0.0, 1.0\]"):
        v.require_in_range(0.0, "x", 0.0, 1.0, lo_inclusive=False)


def test_require_int_in_range() -> None:
    assert v.require_int_in_range(5, "n", 0, 10) == 5
    for bad in (True, 5.0, "5"):
        with pytest.raises(ValidationError, match="must be an int"):
            v.require_int_in_range(bad, "n", 0, 10)
    with pytest.raises(ValidationError, match=r"\[0, 10\]"):
        v.require_int_in_range(11, "n", 0, 10)


def test_require_non_empty_str() -> None:
    assert v.require_non_empty_str("abc", "s") == "abc"
    for bad in ("", "   ", None, 5):
        with pytest.raises(ValidationError):
            v.require_non_empty_str(bad, "s")


def test_require_enum_no_coercion() -> None:
    assert v.require_enum(Frequency.ANNUAL, Frequency, "f") is Frequency.ANNUAL
    for bad in (1, "1", "ANNUAL"):
        with pytest.raises(ValidationError, match="Frequency member"):
            v.require_enum(bad, Frequency, "f")


@pytest.mark.parametrize("text, expected", [("0.07", 0.07), (" -1.5 ", -1.5), ("+3", 3.0), ("7.", 7.0),
                                            (".5", 0.5), ("1e-2", 0.01), ("6.85E+00", 6.85), ("0", 0.0)])
def test_parse_decimal_accepts_plain_decimals(text: str, expected: float) -> None:
    assert parse_decimal(text, "x") == expected


@pytest.mark.parametrize("text", ["", " ", "0.0_7", "1_000", "7%", "0x1p-4", "1,5", "١٢", "１", "e5", ".", "--1",
                                  "1e", "0.07\x00", "abc"])
def test_parse_decimal_rejects_non_decimals(text: str) -> None:
    with pytest.raises(ValidationError, match="x .* is not a number"):
        parse_decimal(text, "x")


@pytest.mark.parametrize("text", ["nan", "NaN", "-inf", "+Infinity", "1e999", "-1e400"])
def test_parse_decimal_rejects_non_finite(text: str) -> None:
    with pytest.raises(ValidationError, match="not finite"):
        parse_decimal(text, "x")


def test_parse_decimal_rejects_non_text() -> None:
    with pytest.raises(ValidationError, match="must be text"):
        parse_decimal(0.07, "x")
