"""Exception hierarchy for bondpricer.

Every error raised deliberately by this package derives from ``BondPricerError`` so
callers can catch package failures with a single ``except`` clause.
"""


class BondPricerError(Exception):
    """Base class for all bondpricer errors."""


class ValidationError(BondPricerError, ValueError):
    """An input value is missing, malformed, out of range, or inconsistent."""


class ConventionError(BondPricerError, ValueError):
    """A market convention is unknown, unsupported, or misapplied."""


class ScheduleError(BondPricerError):
    """A coupon schedule cannot be generated for the given term sheet."""


class ConvergenceError(BondPricerError):
    """A numerical solver failed to converge within its tolerance/iteration budget."""


class DataError(BondPricerError):
    """An input file is unreadable or does not match the documented schema."""
