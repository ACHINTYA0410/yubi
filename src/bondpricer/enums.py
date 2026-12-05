"""Enumerations for term-sheet conventions, with strict string parsing.

Each enum has a ``parse`` classmethod that accepts the enum member itself, its
canonical value, or one of a small set of documented aliases (case-insensitive,
surrounding whitespace ignored). Anything else raises ``ConventionError``.
"""

from enum import Enum, IntEnum
from typing import Mapping, TypeVar

from bondpricer.errors import ConventionError

_E = TypeVar("_E", bound=Enum)


def _normalise(text: str) -> str:
    """Upper-case and strip a convention string; collapse internal spaces/underscores."""
    return text.strip().upper().replace(" ", "").replace("_", "").replace("-", "")


def _parse(enum_cls: type[_E], value: object, aliases: Mapping[str, _E]) -> _E:
    """Resolve ``value`` to a member of ``enum_cls`` using ``aliases``.

    Raises:
        ConventionError: if ``value`` is not a member, string, or known alias.
    """
    if isinstance(value, enum_cls):
        return value
    if not isinstance(value, str):
        raise ConventionError(
            f"{enum_cls.__name__}: expected str or {enum_cls.__name__}, "
            f"got {type(value).__name__} ({value!r})"
        )
    key = _normalise(value)
    if key in aliases:
        return aliases[key]
    valid = sorted({str(m.value) for m in enum_cls})  # type: ignore[attr-defined]
    raise ConventionError(f"Unknown {enum_cls.__name__} {value!r}; valid values: {valid}")


class Frequency(IntEnum):
    """Coupon payments per year."""

    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @property
    def months(self) -> int:
        """Length of one regular coupon period in months."""
        return 12 // int(self)

    @classmethod
    def parse(cls, value: object) -> "Frequency":
        """Parse ``1/2/4/12``, ``A/S/Q/M`` or ``ANNUAL/SEMIANNUAL/QUARTERLY/MONTHLY``."""
        if isinstance(value, int) and not isinstance(value, bool) and not isinstance(value, cls):
            try:
                return cls(value)
            except ValueError:
                raise ConventionError(
                    f"Unknown Frequency {value!r}; valid values: [1, 2, 4, 12]"
                ) from None
        return _parse(cls, value, _FREQUENCY_ALIASES)


_FREQUENCY_ALIASES: dict[str, Frequency] = {
    "1": Frequency.ANNUAL, "A": Frequency.ANNUAL, "ANNUAL": Frequency.ANNUAL,
    "2": Frequency.SEMI_ANNUAL, "S": Frequency.SEMI_ANNUAL, "SA": Frequency.SEMI_ANNUAL,
    "SEMIANNUAL": Frequency.SEMI_ANNUAL,
    "4": Frequency.QUARTERLY, "Q": Frequency.QUARTERLY, "QUARTERLY": Frequency.QUARTERLY,
    "12": Frequency.MONTHLY, "M": Frequency.MONTHLY, "MONTHLY": Frequency.MONTHLY,
}


class DayCount(str, Enum):
    """Day-count conventions.

    ASSUMPTION: ``30/360`` means the ISDA 2006 "30/360 Bond Basis" rule
    (D1=31 -> 30; D2=31 -> 30 only if D1 >= 30; no February rule). This is our
    default for Indian G-Secs; it differs from 30E/360 only when the period ends on
    the 31st and starts before the 30th. ``30/360-US`` is the separate SIA/SIFMA
    variant that also treats the last day of February as day 30.
    ``ACT/365`` is read as ACT/365 *Fixed* (no leap-year 366 denominator); use
    ACT/ACT-ISDA when a leap-year-aware basis is wanted.
    """

    THIRTY_360 = "30/360"
    THIRTY_360_US = "30/360-US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"

    @classmethod
    def parse(cls, value: object) -> "DayCount":
        """Parse a day-count string such as ``"30/360"`` or ``"ACT/365"``."""
        return _parse(cls, value, _DAYCOUNT_ALIASES)


_DAYCOUNT_ALIASES: dict[str, DayCount] = {
    "30/360": DayCount.THIRTY_360, "30/360BONDBASIS": DayCount.THIRTY_360,
    "BONDBASIS": DayCount.THIRTY_360,
    "30/360US": DayCount.THIRTY_360_US, "30/360SIA": DayCount.THIRTY_360_US,
    "30U/360": DayCount.THIRTY_360_US,
    "30E/360": DayCount.THIRTY_E_360, "30/360E": DayCount.THIRTY_E_360,
    "EUROBONDBASIS": DayCount.THIRTY_E_360,
    "ACT/360": DayCount.ACT_360, "ACTUAL/360": DayCount.ACT_360, "A/360": DayCount.ACT_360,
    "ACT/365": DayCount.ACT_365F, "ACT/365F": DayCount.ACT_365F,
    "ACTUAL/365": DayCount.ACT_365F, "ACTUAL/365FIXED": DayCount.ACT_365F,
    "A/365F": DayCount.ACT_365F, "ACT/365FIXED": DayCount.ACT_365F,
    # Bare "ACT/ACT" is deliberately NOT an alias: it means ISDA to swap desks and
    # ICMA to bond desks, so we force the caller to say which.
    "ACT/ACTISDA": DayCount.ACT_ACT_ISDA, "ACTUAL/ACTUALISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACTICMA": DayCount.ACT_ACT_ICMA, "ACTUAL/ACTUALICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACTISMA": DayCount.ACT_ACT_ICMA,
}


class BusinessDayConvention(str, Enum):
    """Rule for rolling a date that falls on a non-business day."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"

    @classmethod
    def parse(cls, value: object) -> "BusinessDayConvention":
        """Parse e.g. ``"Following"``, ``"MF"``, ``"modified following"``."""
        return _parse(cls, value, _BDC_ALIASES)


_BDC_ALIASES: dict[str, BusinessDayConvention] = {
    "UNADJUSTED": BusinessDayConvention.UNADJUSTED, "NONE": BusinessDayConvention.UNADJUSTED,
    "FOLLOWING": BusinessDayConvention.FOLLOWING, "F": BusinessDayConvention.FOLLOWING,
    "MODIFIEDFOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MF": BusinessDayConvention.MODIFIED_FOLLOWING,
    "PRECEDING": BusinessDayConvention.PRECEDING, "P": BusinessDayConvention.PRECEDING,
}


class StubType(str, Enum):
    """Placement of an irregular first period when the schedule is rolled back from maturity."""

    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"

    @classmethod
    def parse(cls, value: object) -> "StubType":
        """Parse ``"short_front"`` / ``"long_front"`` (or ``SHORT`` / ``LONG``)."""
        return _parse(cls, value, _STUB_ALIASES)


_STUB_ALIASES: dict[str, StubType] = {
    "SHORTFRONT": StubType.SHORT_FRONT, "SHORT": StubType.SHORT_FRONT,
    "LONGFRONT": StubType.LONG_FRONT, "LONG": StubType.LONG_FRONT,
}


class YieldMethod(str, Enum):
    """How yield-to-maturity is defined for a bond.

    STREET: compounding at the coupon frequency, fractional first period measured
        with the bond's own day count (standard street convention; G-Sec default).
    XIRR: annual compounding on actual cash-flow dates with ACT/365 exponents
        (SEBI XIRR convention for Indian corporate bonds).
    SIMPLE: money-market simple yield on actual days, ``P = A / (1 + y * d / 365)``, i.e.
        ``y = (A - P) / P * 365 / d`` (RBI T-bill convention; also CPs/CDs). Defined only
        for a single remaining cash flow ``A`` paid ``d`` days after settlement.
    """

    STREET = "STREET"
    XIRR = "XIRR"
    SIMPLE = "SIMPLE"

    @classmethod
    def parse(cls, value: object) -> "YieldMethod":
        """Parse ``"street"``, ``"xirr"`` or ``"simple"`` (aliases: ``"money market"``, ``"t-bill"``)."""
        return _parse(cls, value, _YIELD_ALIASES)


_YIELD_ALIASES: dict[str, YieldMethod] = {
    "STREET": YieldMethod.STREET, "STREETCONVENTION": YieldMethod.STREET,
    "XIRR": YieldMethod.XIRR, "SEBIXIRR": YieldMethod.XIRR,
    "SIMPLE": YieldMethod.SIMPLE, "MONEYMARKET": YieldMethod.SIMPLE, "TBILL": YieldMethod.SIMPLE,
}


class RateType(str, Enum):
    """Kind of rate quoted in a market-data snapshot."""

    ZERO = "ZERO"
    PAR = "PAR"

    @classmethod
    def parse(cls, value: object) -> "RateType":
        """Parse ``"zero"`` / ``"par"`` (also ``"ZERO_RATE"``, ``"PAR_YIELD"``)."""
        return _parse(cls, value, _RATE_TYPE_ALIASES)


_RATE_TYPE_ALIASES: dict[str, RateType] = {
    "ZERO": RateType.ZERO, "ZERORATE": RateType.ZERO, "Z": RateType.ZERO,
    "PAR": RateType.PAR, "PARYIELD": RateType.PAR, "P": RateType.PAR,
}
