"""Tests for the exception hierarchy."""

import pytest

from bondpricer import errors


@pytest.mark.parametrize(
    "exc",
    [
        errors.ValidationError,
        errors.ConventionError,
        errors.ScheduleError,
        errors.ConvergenceError,
        errors.DataError,
    ],
)
def test_all_errors_derive_from_base(exc: type[Exception]) -> None:
    assert issubclass(exc, errors.BondPricerError)
    with pytest.raises(errors.BondPricerError, match="boom"):
        raise exc("boom")


def test_input_errors_are_value_errors() -> None:
    assert issubclass(errors.ValidationError, ValueError)
    assert issubclass(errors.ConventionError, ValueError)
