"""Tests for src/overbooking.py."""

import numpy as np

from src.config import Scenario
from src.overbooking import expected_cost, optimal_authorization_level

CAPACITY = 180
NO_SHOW_RATE = 0.09
SPOILAGE_COST = Scenario().average_fare()
DENIED_BOARDING_COST = 800.0


def test_optimal_au_between_capacity_and_max_multiplier():
    result = optimal_authorization_level(CAPACITY, NO_SHOW_RATE, SPOILAGE_COST, DENIED_BOARDING_COST)
    assert CAPACITY <= result.optimal_au <= int(round(CAPACITY * 1.4))


def test_optimal_au_strictly_above_capacity_when_spoilage_cost_positive():
    # With a genuine no-show rate and a positive spoilage cost, some
    # overbooking should always pay off.
    result = optimal_authorization_level(CAPACITY, NO_SHOW_RATE, SPOILAGE_COST, DENIED_BOARDING_COST)
    assert result.optimal_au > CAPACITY


def test_optimal_au_converges_to_capacity_as_db_cost_rises():
    aus = [
        optimal_authorization_level(CAPACITY, NO_SHOW_RATE, SPOILAGE_COST, db_cost).optimal_au
        for db_cost in [800.0, 10_000.0, 100_000.0, 10_000_000.0, 10_000_000_000.0]
    ]
    # Monotonically non-increasing as denied-boarding cost rises, converging
    # to capacity in the limit (an infinitely costly denied boarding means
    # zero tolerance for any overbooking risk).
    assert all(a >= b for a, b in zip(aus, aus[1:]))
    assert aus[-1] == CAPACITY


def test_zero_no_show_rate_makes_capacity_optimal():
    # No one ever no-shows, so there is no spoilage to guard against and
    # overbooking only risks denied boarding.
    result = optimal_authorization_level(CAPACITY, 0.0, SPOILAGE_COST, DENIED_BOARDING_COST)
    assert result.optimal_au == CAPACITY


def test_expected_cost_curve_is_returned_for_plotting():
    result = optimal_authorization_level(CAPACITY, NO_SHOW_RATE, SPOILAGE_COST, DENIED_BOARDING_COST)
    assert len(result.authorization_levels) == len(result.expected_costs)
    assert result.authorization_levels[0] == CAPACITY


def test_expected_cost_at_capacity_matches_manual_binomial_sum():
    au = CAPACITY
    manual_cost = 0.0
    from scipy.stats import binom

    for shows in range(au + 1):
        p = binom.pmf(shows, au, 1 - NO_SHOW_RATE)
        if shows < CAPACITY:
            manual_cost += p * SPOILAGE_COST * (CAPACITY - shows)
        elif shows > CAPACITY:
            manual_cost += p * DENIED_BOARDING_COST * (shows - CAPACITY)

    computed = expected_cost(au, CAPACITY, NO_SHOW_RATE, SPOILAGE_COST, DENIED_BOARDING_COST)
    np.testing.assert_allclose(computed, manual_cost, rtol=1e-9)
