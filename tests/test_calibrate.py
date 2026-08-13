"""Tests for src/calibrate.py."""

import numpy as np

from src.config import Scenario, SimulationSettings
from src import demand
from src.calibrate import calibration_weight, implied_demand, run_calibration_experiment, update_forecast

HORIZON = 90
CHECKPOINTS_DAYS_OUT = (60, 45, 30, 15)
WEIGHT_FLOOR = 0.15


def test_calibration_weight_decreases_as_horizon_elapses():
    # Checkpoints are listed furthest-from-departure first; as the horizon
    # elapses (days_out shrinks), trust in the prior should shrink too.
    weights = [calibration_weight(d, HORIZON, WEIGHT_FLOOR) for d in CHECKPOINTS_DAYS_OUT]
    assert all(w1 > w2 for w1, w2 in zip(weights, weights[1:]))


def test_calibration_weight_bounds():
    assert calibration_weight(HORIZON, HORIZON, WEIGHT_FLOOR) == 1.0
    assert calibration_weight(0, HORIZON, WEIGHT_FLOOR) == WEIGHT_FLOOR


def _checkpoint_sequence_error(prior_mean: np.ndarray, prior_std: np.ndarray, true_mean: np.ndarray, curve: np.ndarray):
    """Run the checkpoint update sequence against a bookings trajectory that
    exactly tracks true demand, and return the forecast error after each
    checkpoint — the same building blocks (`implied_demand`,
    `calibration_weight`, `update_forecast`) that `calibrate.py`'s internal
    simulation loop uses, exercised directly and deterministically.
    """
    current_mean, current_std = prior_mean.copy(), prior_std.copy()
    errors = [float(np.abs(current_mean - true_mean).sum())]
    for days_out in CHECKPOINTS_DAYS_OUT:
        day = HORIZON - days_out
        cumulative_bookings = true_mean * curve[:, :day].sum(axis=1)
        implied = implied_demand(cumulative_bookings, curve, day)
        w = calibration_weight(days_out, HORIZON, WEIGHT_FLOOR)
        current_mean, current_std = update_forecast(current_mean, current_std, implied, w)
        errors.append(float(np.abs(current_mean - true_mean).sum()))
    return current_mean, current_std, errors


def test_overstated_prior_moves_toward_truth_after_checkpoints():
    scenario = Scenario()
    true_mean = scenario.mean_demand_array()
    true_std = scenario.std_demand_array()
    curve = demand.booking_curve(scenario.n_classes, scenario.horizon_days)

    wrong_mean = true_mean * 1.3
    wrong_std = true_std * 1.3
    final_mean, _, errors = _checkpoint_sequence_error(wrong_mean, wrong_std, true_mean, curve)

    # Error shrinks monotonically at every checkpoint...
    assert all(e1 > e2 for e1, e2 in zip(errors, errors[1:]))
    # ...and ends up close to the truth, not just closer than it started.
    assert np.abs(final_mean - true_mean).sum() < 0.1 * np.abs(wrong_mean - true_mean).sum()


def test_correct_prior_left_roughly_unchanged():
    # If the prior already equals the truth, blending it with an (equally
    # correct) implied estimate should leave it close to the truth — there
    # is nothing to correct. Not *exactly* unchanged: `implied_demand`
    # floors the elapsed-fraction denominator so an early checkpoint with
    # almost no bookings yet (e.g. the top fare class, which books latest,
    # at the very first 60-days-out checkpoint) can't extrapolate wildly
    # from a handful of bookings. That protective floor causes a small,
    # expected one-checkpoint dip even from a correct prior, which later
    # checkpoints mostly wash back out.
    scenario = Scenario()
    true_mean = scenario.mean_demand_array()
    true_std = scenario.std_demand_array()
    curve = demand.booking_curve(scenario.n_classes, scenario.horizon_days)

    final_mean, _, errors = _checkpoint_sequence_error(true_mean, true_std, true_mean, curve)
    assert errors[-1] < 0.02 * true_mean.sum()
    np.testing.assert_allclose(final_mean, true_mean, rtol=0.02)


def test_calibrated_beats_static_under_overstated_prior():
    scenario = Scenario()
    settings = SimulationSettings(n_departures=500, seed=7)
    result = run_calibration_experiment(scenario, settings, forecast_error_multiplier=1.3)

    assert result.calibrated_revenue.mean() > result.static_revenue.mean()
    assert result.oracle_revenue.mean() >= result.calibrated_revenue.mean()
    assert result.revenue_recovered_by_calibration > 0.0


def test_recovery_fraction_between_zero_and_full():
    scenario = Scenario()
    settings = SimulationSettings(n_departures=500, seed=7)
    result = run_calibration_experiment(scenario, settings, forecast_error_multiplier=1.3)

    assert 0.0 < result.recovery_fraction_pct < 100.0
