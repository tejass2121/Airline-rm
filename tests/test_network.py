"""Tests for src/network.py."""

import numpy as np
import pulp

from src.network import NetworkScenario, default_two_leg_scenario, greedy_allocation, select_solver, solve_network_lp


def test_solver_resolves_on_this_machine():
    # select_solver() layers bundled CBC -> system cbc on PATH -> any other
    # registered PuLP solver, verifying each by actually solving a trivial
    # problem. This should resolve to *something* usable in the test
    # environment; if it can't, solve_network_lp() will raise a clear,
    # actionable RuntimeError rather than the opaque OSError PuLP itself
    # raises when a solver binary is the wrong CPU architecture.
    solver = select_solver()
    assert isinstance(solver, pulp.LpSolver)


def test_lp_strictly_beats_greedy_on_default_scenario():
    scenario = default_two_leg_scenario()
    lp_result = solve_network_lp(scenario)
    greedy_result = greedy_allocation(scenario)
    assert lp_result.revenue > greedy_result.revenue


def test_shadow_prices_non_negative():
    scenario = default_two_leg_scenario()
    lp_result = solve_network_lp(scenario)
    assert np.all(lp_result.bid_prices >= 0.0)


def test_lp_respects_leg_capacity():
    scenario = default_two_leg_scenario()
    lp_result = solve_network_lp(scenario)
    for leg in range(len(scenario.leg_names)):
        used = sum(
            lp_result.allocation[i]
            for i in range(len(scenario.itinerary_names))
            if scenario.leg_usage[i][leg] == 1
        )
        assert used <= scenario.leg_capacities[leg] + 1e-6


def test_lp_respects_demand_caps():
    scenario = default_two_leg_scenario()
    lp_result = solve_network_lp(scenario)
    for i, demand in enumerate(scenario.demands):
        assert lp_result.allocation[i] <= demand + 1e-6


def test_greedy_respects_leg_capacity():
    scenario = default_two_leg_scenario()
    greedy_result = greedy_allocation(scenario)
    for leg in range(len(scenario.leg_names)):
        used = sum(
            greedy_result.allocation[i]
            for i in range(len(scenario.itinerary_names))
            if scenario.leg_usage[i][leg] == 1
        )
        assert used <= scenario.leg_capacities[leg] + 1e-6


def test_single_leg_no_connection_gives_identical_results():
    # With no shared-capacity conflict, greedy and LP should agree exactly.
    scenario = NetworkScenario(
        leg_names=("A", "B"),
        leg_capacities=(50, 50),
        itinerary_names=("local_a", "local_b"),
        fares=(100.0, 90.0),
        demands=(40.0, 40.0),
        leg_usage=((1, 0), (0, 1)),
    )
    lp_result = solve_network_lp(scenario)
    greedy_result = greedy_allocation(scenario)
    np.testing.assert_allclose(lp_result.revenue, greedy_result.revenue)


def test_invalid_scenario_raises():
    import pytest

    with pytest.raises(ValueError):
        NetworkScenario(
            leg_names=("A",),
            leg_capacities=(50,),
            itinerary_names=("x", "y"),
            fares=(100.0, 90.0),
            demands=(40.0,),  # wrong length
            leg_usage=((1,), (1,)),
        )
