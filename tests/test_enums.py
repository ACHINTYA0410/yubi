"""Tests for convention enums and their string parsing."""

import pytest

from bondpricer.enums import BusinessDayConvention, DayCount, Frequency, RateType, StubType, YieldMethod
from bondpricer.errors import ConventionError


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2", Frequency.SEMI_ANNUAL),
        (2, Frequency.SEMI_ANNUAL),
        ("semi-annual", Frequency.SEMI_ANNUAL),
        (" Semi_Annual ", Frequency.SEMI_ANNUAL),
        ("A", Frequency.ANNUAL),
        ("quarterly", Frequency.QUARTERLY),
        (12, Frequency.MONTHLY),
        (Frequency.ANNUAL, Frequency.ANNUAL),
    ],
)
def test_frequency_parse(text: object, expected: Frequency) -> None:
    assert Frequency.parse(text) is expected


@pytest.mark.parametrize("bad", [3, 0, -2, True, 2.0, "weekly", "", None])
def test_frequency_parse_rejects(bad: object) -> None:
    with pytest.raises(ConventionError):
        Frequency.parse(bad)


@pytest.mark.parametrize("freq, months", [(Frequency.ANNUAL, 12), (Frequency.SEMI_ANNUAL, 6),
                                          (Frequency.QUARTERLY, 3), (Frequency.MONTHLY, 1)])
def test_frequency_months(freq: Frequency, months: int) -> None:
    assert freq.months == months
    assert freq.months * int(freq) == 12


@pytest.mark.parametrize(
    "text, expected",
    [
        ("30/360", DayCount.THIRTY_360),
        ("30E/360", DayCount.THIRTY_E_360),
        ("act/360", DayCount.ACT_360),
        ("ACT/365", DayCount.ACT_365F),
        ("Actual/365 Fixed", DayCount.ACT_365F),
        ("ACT/ACT-ISDA", DayCount.ACT_ACT_ISDA),
        ("act/act icma", DayCount.ACT_ACT_ICMA),
    ],
)
def test_daycount_parse(text: str, expected: DayCount) -> None:
    assert DayCount.parse(text) is expected


def test_every_canonical_value_round_trips() -> None:
    for enum_cls in (DayCount, BusinessDayConvention, StubType, YieldMethod, RateType):
        for member in enum_cls:
            assert enum_cls.parse(member.value) is member
    for freq in Frequency:
        assert Frequency.parse(str(int(freq))) is freq


def test_bare_act_act_is_ambiguous_and_rejected() -> None:
    with pytest.raises(ConventionError, match="Unknown DayCount"):
        DayCount.parse("ACT/ACT")


@pytest.mark.parametrize("bad", ["ACT/364", "", 360, None])
def test_daycount_parse_rejects(bad: object) -> None:
    with pytest.raises(ConventionError):
        DayCount.parse(bad)


def test_other_enum_aliases() -> None:
    assert BusinessDayConvention.parse("MF") is BusinessDayConvention.MODIFIED_FOLLOWING
    assert BusinessDayConvention.parse("modified following") is BusinessDayConvention.MODIFIED_FOLLOWING
    assert StubType.parse("long") is StubType.LONG_FRONT
    assert YieldMethod.parse("xirr") is YieldMethod.XIRR
    for text in ("simple", "Money Market", "T-Bill", "tbill"):
        assert YieldMethod.parse(text) is YieldMethod.SIMPLE
    with pytest.raises(ConventionError):
        YieldMethod.parse("bey")
