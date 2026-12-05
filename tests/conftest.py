"""Shared pytest fixtures."""

from datetime import date
from typing import Any, Callable

import pytest

from bondpricer.bond import FixedRateBond
from bondpricer.enums import DayCount, Frequency


def _bond(**overrides: Any) -> FixedRateBond:
    """Build a valid 5y 7.18% semi-annual 30/360 G-Sec-like bond, with field overrides."""
    fields: dict[str, Any] = dict(
        bond_id="IN0020230001",
        issue_date=date(2023, 8, 14),
        maturity_date=date(2028, 8, 14),
        coupon_rate=0.0718,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.THIRTY_360,
    )
    fields.update(overrides)
    return FixedRateBond(**fields)


@pytest.fixture
def make_bond() -> Callable[..., FixedRateBond]:
    """Factory fixture: ``make_bond(coupon_rate=0.05)`` returns a valid FixedRateBond."""
    return _bond


# --- smoke subset ------------------------------------------------------------------------------
# `make run` runs only tests marked `smoke` (pytest -m smoke, < 10 s); `make test` runs everything.
# Smoke = every test EXCEPT the large seeded sweeps: the 10k-bond batch parity and 5k-bond
# invariant modules, and the per-module random-bond property sweeps listed below. Every layer
# (conventions, schedules, pricing, solver, risk, curve, CSV, engine incl. batch-vs-scalar parity
# with adversarial rows, CLI end to end) still runs in the smoke subset.
_HEAVY_MODULES = {"test_batch.py", "test_invariants.py", "test_batch_spread.py"}
_SMOKE_FROM_HEAVY = {
    "test_par_bond_on_coupon_date_and_row_accessor", "test_zero_and_negative_yields", "test_empty_book",
    "test_yield_input_errors", "test_solver_input_errors", "test_unsolvable_row_raises_with_bond_label",
    "test_solve_yields_rows_isolates_bad_rows", "test_risk_rows_isolates_bad_rows",
    "test_row_variants_reject_malformed_arrays", "test_bad_rows_are_isolated_with_scalar_messages",
    "test_input_errors",
}
_RANDOM_SWEEPS = {
    "test_accrual_periods_are_contiguous_and_cover_issue_to_maturity", "test_structure_invariants",
    "test_schedule_is_deterministic", "test_act_fractions_sum_to_whole_life",
    "test_icma_regular_periods_are_exactly_one_over_frequency", "test_round_trip_invariant_random_bonds",
    "test_solver_is_deterministic", "test_price_strictly_decreasing_in_yield",
    "test_profile_from_flows_equals_build_profile", "test_risk_invariants_random_bonds",
    "test_period_flows_match_build_cashflows", "test_build_cashflows_from_start_index_is_the_tail",
    "test_bootstrap_reprices_random_par_curves", "test_cum_minus_ex_accrued_equals_full_coupon_invariant",
    "test_layout_invariants", "test_from_bonds_matches_from_profiles",
    "test_flat_curve_equals_yield_pricing_random_bonds", "test_bench_small_writes_json",
    "test_batch_engine_is_deterministic_and_order_independent",
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tag the smoke subset (see above)."""
    for item in items:
        name = getattr(item, "originalname", item.name)
        heavy = item.path.name in _HEAVY_MODULES and name not in _SMOKE_FROM_HEAVY
        if not heavy and name not in _RANDOM_SWEEPS:
            item.add_marker(pytest.mark.smoke)
