"""Reusable input validators.

Each validator returns the (possibly normalised) value on success and raises
``ValidationError`` with the offending field name on failure. ``bool`` is rejected
wherever a number is expected because ``True``/``False`` are ``int`` subclasses and
would otherwise slip through silently.
"""

import math
import re
from datetime import date, datetime
from enum import Enum
from typing import TypeVar

from bondpricer.errors import ValidationError

_E = TypeVar("_E", bound=Enum)


def require_date(value: object, name: str) -> date:
    """Return ``value`` if it is a ``datetime.date`` (and not a ``datetime``)."""
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValidationError(f"{name} must be a datetime.date, got {type(value).__name__}")
    return value


def require_finite(value: object, name: str) -> float:
    """Return ``value`` as ``float`` if it is a finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{name} must be finite, got {result!r}")
    return result


def require_positive(value: object, name: str) -> float:
    """Return ``value`` as ``float`` if it is finite and strictly positive."""
    result = require_finite(value, name)
    if result <= 0.0:
        raise ValidationError(f"{name} must be > 0, got {result!r}")
    return result


def require_in_range(
    value: object,
    name: str,
    lo: float,
    hi: float,
    *,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    """Return ``value`` as ``float`` if it is finite and within ``[lo, hi]`` (bounds configurable)."""
    result = require_finite(value, name)
    lo_ok = result >= lo if lo_inclusive else result > lo
    hi_ok = result <= hi if hi_inclusive else result < hi
    if not (lo_ok and hi_ok):
        left = "[" if lo_inclusive else "("
        right = "]" if hi_inclusive else ")"
        raise ValidationError(f"{name} must be in {left}{lo}, {hi}{right}, got {result!r}")
    return result


def require_int_in_range(value: object, name: str, lo: int, hi: int) -> int:
    """Return ``value`` if it is an ``int`` (not ``bool``) with ``lo <= value <= hi``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an int, got {type(value).__name__}")
    if not lo <= value <= hi:
        raise ValidationError(f"{name} must be in [{lo}, {hi}], got {value}")
    return value


def require_non_empty_str(value: object, name: str) -> str:
    """Return ``value`` if it is a string containing at least one non-space character."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty string, got {value!r}")
    return value


def require_enum(value: object, enum_cls: type[_E], name: str) -> _E:
    """Return ``value`` if it is a member of ``enum_cls`` (no implicit string coercion)."""
    if not isinstance(value, enum_cls):
        raise ValidationError(
            f"{name} must be a {enum_cls.__name__} member, got {type(value).__name__} ({value!r})"
        )
    return value


# ASCII-only decimal: optional sign, digits with optional fraction, optional exponent.
# Rejects what Python's float() would otherwise accept from a CSV cell: "0.0_7" (digit
# separators), non-ASCII digits, "nan"/"inf" spelled out, hex floats, and "7%".
_DECIMAL_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_NON_FINITE_WORDS = {"nan", "inf", "infinity"}


def parse_decimal(text: object, name: str) -> float:
    """Parse a strict ASCII decimal number from text (surrounding whitespace allowed).

    Raises:
        ValidationError: not a plain decimal number, or not finite (``nan``, ``inf``, ``1e999``).
    """
    if not isinstance(text, str):
        raise ValidationError(f"{name} must be text, got {type(text).__name__}")
    s = text.strip()
    if s.lstrip("+-").lower() in _NON_FINITE_WORDS:
        raise ValidationError(f"{name} {text!r} is not finite")
    if not _DECIMAL_RE.fullmatch(s):
        raise ValidationError(f"{name} {text!r} is not a number")
    value = float(s)
    if not math.isfinite(value):
        raise ValidationError(f"{name} {text!r} is not finite")
    return value
