"""Tests for src/simulate.py, including the §10 sanity checks from PROJECT_BRIEF.md.

The most important test in this file is
`test_demand_far_below_capacity_emsr_underperforms_fcfs`: it locks in the
negative-lift finding at low demand. If a future change makes this test
fail because EMSR-b suddenly wins at low demand, the booking limits are not
binding correctly — do not "fix" this test by loosening its threshold.
"""

import numpy as np

from src.config import Scenario, SimulationSettings
from src import emsr, simulate


def _booking_limits_for(scenario: Scenario) -> np.ndarray:
    pl = emsr.emsr_b_protection_levels(
        scenario.fares_array(), scenario.mean_demand_array(), scenario.std_demand_array()
    )
    return emsr.booking_limits(pl, scenario.capacity)


def test_fcfs_load_factor_never_exceeds_capacity():
    scenario = Scenario()
    rng = np.random.default_rng(0)
    for _ in range(50):
        result = simulate.simulate_departure(scenario, rng, policy="fcfs")
        assert result.load_factor <= 1.0


def test_emsr_load_factor_never_exceeds_capacity():
    scenario = Scenario()
    bl = _booking_limits_for(scenario)
    rng = np.random.default_rng(0)
    for _ in range(50):
        result = simulate.simulate_departure(scenario, rng, policy="emsr", booking_limits=bl)
        assert result.load_factor <= 1.0


def test_demand_far_below_capacity_emsr_underperforms_fcfs():
    # Demand well under capacity: nothing is worth protecting, since a
    # protected seat just flies empty instead of being sold. This is the
    # headline negative-lift finding from PROJECT_BRIEF.md §9 and must
    # never be "fixed" to be positive.
    low_demand = Scenario(
        mean_demand=(28 * 166 / 196, 42 * 166 / 196, 56 * 166 / 196, 70 * 166 / 196),
        std_demand=(9 * 166 / 196, 13 * 166 / 196, 17 * 166 / 196, 21 * 166 / 196),
    )
    bl = _booking_limits_for(low_demand)
    settings = SimulationSettings(n_departures=400, seed=7)
    result = simulate.compare(low_demand, settings, bl)

    assert result.lift_pct < 0.0
    assert result.emsr_revenue.mean() <= result.fcfs_revenue.mean()


def test_high_demand_emsr_outperforms_fcfs():
    high_demand = Scenario(
        mean_demand=(28 * 238 / 196, 42 * 238 / 196, 56 * 238 / 196, 70 * 238 / 196),
        std_demand=(9 * 238 / 196, 13 * 238 / 196, 17 * 238 / 196, 21 * 238 / 196),
    )
    bl = _booking_limits_for(high_demand)
    settings = SimulationSettings(n_departures=400, seed=7)
    result = simulate.compare(high_demand, settings, bl)

    assert result.lift_pct > 0.0


def test_nearly_equal_fares_give_near_zero_lift():
    # If every class costs almost the same, there is nothing worth
    # protecting and EMSR-b should behave like FCFS.
    scenario = Scenario(fares=(420.0, 415.0, 410.0, 405.0))
    bl = _booking_limits_for(scenario)
    settings = SimulationSettings(n_departures=400, seed=3)
    result = simulate.compare(scenario, settings, bl)

    assert abs(result.lift_pct) < 2.0


def test_zero_variance_shrinks_lift_relative_to_baseline():
    # Protection exists partly to hedge demand uncertainty: at the
    # crossover demand regime (mean demand ~ capacity), removing that
    # uncertainty (std = 0) should shrink EMSR-b's edge over FCFS, since
    # there's no longer a bad draw of early low-fare demand to hedge against.
    baseline = Scenario()
    zero_var = Scenario(std_demand=(0.0, 0.0, 0.0, 0.0))

    settings = SimulationSettings(n_departures=500, seed=11)
    baseline_result = simulate.compare(baseline, settings, _booking_limits_for(baseline))
    zero_var_result = simulate.compare(zero_var, settings, _booking_limits_for(zero_var))

    assert zero_var_result.lift_pct < baseline_result.lift_pct


def test_compare_returns_full_arrays_not_just_means():
    scenario = Scenario()
    bl = _booking_limits_for(scenario)
    settings = SimulationSettings(n_departures=50, seed=0)
    result = simulate.compare(scenario, settings, bl)

    assert len(result.fcfs_revenue) == 50
    assert len(result.emsr_revenue) == 50
    assert result.lift_ci_low <= result.lift_pct <= result.lift_ci_high
