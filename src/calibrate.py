"""In-horizon re-forecasting: correcting a wrong demand forecast while bookings are still open.

`emsr.py` computes protection levels from a forecast set months before
departure, and forecasts are wrong — a new competitor route, a local event,
simple estimation error. If the airline just committed to that forecast's
booking limits for the full 90-day horizon, a bad forecast would cost
revenue for the entire booking window. Real revenue management systems
instead re-forecast periodically using the one piece of ground truth they
accumulate as the horizon elapses: how many bookings actually came in.

At each checkpoint (a fixed number of days before departure) we compare
cumulative bookings-to-date against what the booking curve *predicted*
should have arrived by now, back out an "implied" full-horizon demand from
that comparison, and blend it with the current forecast:

    μ_updated = w · μ_prior + (1 − w) · μ_implied_from_bookings_so_far

`w` — the weight kept on the prior forecast — shrinks as the horizon
elapses. Early checkpoints are based on few bookings, so a noisy implied
demand shouldn't overwhelm the prior; late checkpoints are based on most of
the eventual bookings already having arrived, so the implied demand is
close to ground truth and should dominate. Protection levels are
recomputed from the updated forecast at every checkpoint, so the booking
limits actually in force adapt over the horizon instead of being frozen at
whatever the original forecast said.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src import demand, emsr
from src.config import Scenario, SimulationSettings
from src.simulate import DepartureResult, draw_realized_demand


def implied_demand(
    cumulative_bookings: np.ndarray, curve: np.ndarray, day: int
) -> np.ndarray:
    """Back out an implied full-horizon demand from bookings observed by `day`.

    `curve` row `j`'s first `day` entries sum to the fraction of class
    `j`'s eventual bookings the model expects to have already seen; dividing
    observed bookings by that fraction rescales them up to a full-horizon
    estimate. The fraction is floored well above zero so an early checkpoint
    with a near-empty curve can't blow the implied estimate up.
    """
    cumulative_fraction = np.clip(curve[:, :day].sum(axis=1), 0.05, 1.0)
    return cumulative_bookings / cumulative_fraction


def calibration_weight(days_out: int, horizon: int, weight_floor: float) -> float:
    """Weight kept on the prior forecast at a checkpoint `days_out` before departure.

    Falls linearly from `1 - weight_floor` fraction of the way at horizon
    open down to `weight_floor` as departure approaches, so later, more
    informative checkpoints trust the newly observed bookings more.
    """
    return weight_floor + (1.0 - weight_floor) * (days_out / horizon)


def update_forecast(
    prior_mean: np.ndarray, prior_std: np.ndarray, implied_mean: np.ndarray, weight_on_prior: float
) -> tuple[np.ndarray, np.ndarray]:
    """Blend a prior forecast with an implied demand estimate from bookings-to-date.

    This is `μ_updated = w · μ_prior + (1 − w) · μ_implied` from the module
    docstring, applied per class, plus the corresponding std update: each
    class's coefficient of variation (std ÷ mean) is held fixed, so
    uncertainty rescales in proportion to the updated mean rather than being
    left stale at whatever the original prior's absolute std was.
    """
    updated_mean = weight_on_prior * prior_mean + (1.0 - weight_on_prior) * implied_mean
    coefficient_of_variation = np.divide(
        prior_std, prior_mean, out=np.zeros_like(prior_std), where=prior_mean > 0
    )
    updated_std = coefficient_of_variation * updated_mean
    return updated_mean, updated_std


@dataclass
class CalibrationExperimentResult:
    """Static-forecast vs. calibrated-forecast vs. oracle-forecast revenue comparison."""

    static_revenue: np.ndarray
    calibrated_revenue: np.ndarray
    oracle_revenue: np.ndarray

    @property
    def revenue_lost_to_wrong_forecast(self) -> float:
        return float(self.oracle_revenue.mean() - self.static_revenue.mean())

    @property
    def revenue_recovered_by_calibration(self) -> float:
        return float(self.calibrated_revenue.mean() - self.static_revenue.mean())

    @property
    def recovery_fraction_pct(self) -> float:
        lost = self.revenue_lost_to_wrong_forecast
        if lost <= 0:
            return 0.0
        return 100.0 * self.revenue_recovered_by_calibration / lost


def _simulate_one_departure(
    scenario: Scenario,
    realized_demand: np.ndarray,
    daily_counts: np.ndarray,
    curve: np.ndarray,
    prior_mean_demand: np.ndarray,
    prior_std_demand: np.ndarray,
    checkpoints_days_out: tuple[int, ...],
    weight_floor: float,
    calibrate: bool,
    order_seed: int,
) -> DepartureResult:
    """Replay one departure's true arrival stream against a policy that may recalibrate.

    `realized_demand` and `daily_counts` are the *true* world, unknown to
    the booking-limit policy except through what it observes as bookings
    accumulate. `prior_mean_demand` / `prior_std_demand` are the forecast
    the policy starts with, which may be deliberately wrong.
    """
    horizon = scenario.horizon_days
    checkpoint_days = {horizon - d for d in checkpoints_days_out}

    current_mean = prior_mean_demand.copy()
    current_std = prior_std_demand.copy()
    protection_levels = emsr.emsr_b_protection_levels(scenario.fares_array(), current_mean, current_std)
    booking_limits = emsr.booking_limits(protection_levels, scenario.capacity)

    seats_sold = np.zeros(scenario.n_classes, dtype=int)
    spill = np.zeros(scenario.n_classes, dtype=int)
    total_sold = 0
    # Seeded from the caller so static/calibrated/oracle see the identical
    # within-day arrival order for this departure (common random numbers).
    rng = np.random.default_rng(order_seed)

    for day in range(horizon):
        if calibrate and day in checkpoint_days and day > 0:
            implied = implied_demand(seats_sold.astype(float), curve, day)
            days_out = horizon - day
            w = calibration_weight(days_out, horizon, weight_floor)
            current_mean, current_std = update_forecast(current_mean, current_std, implied, w)
            protection_levels = emsr.emsr_b_protection_levels(
                scenario.fares_array(), current_mean, current_std
            )
            booking_limits = emsr.booking_limits(protection_levels, scenario.capacity)

        day_events = np.repeat(np.arange(scenario.n_classes), daily_counts[:, day])
        rng.shuffle(day_events)
        for cls in day_events:
            if total_sold < booking_limits[cls]:
                seats_sold[cls] += 1
                total_sold += 1
            else:
                spill[cls] += 1

    revenue = float(seats_sold @ scenario.fares_array())
    load_factor = total_sold / scenario.capacity
    return DepartureResult(revenue, seats_sold, spill, load_factor, realized_demand)


def run_calibration_experiment(
    scenario: Scenario,
    sim_settings: SimulationSettings,
    forecast_error_multiplier: float = 1.3,
) -> CalibrationExperimentResult:
    """Compare static, calibrated, and oracle EMSR-b under a deliberately wrong initial forecast.

    `forecast_error_multiplier` scales the true mean demand up to produce
    the wrong starting forecast (1.3 = forecast 30% above the truth — an
    overhyped new-route-style forecast). This direction is deliberate: an
    *overstated* forecast makes EMSR-b protect more seats than the true
    demand justifies, so some of them fly empty (spoilage) — a clean,
    unambiguous revenue loss that calibration can be shown to claw back. An
    understated forecast under-protects instead, and because EMSR-b is a
    heuristic rather than a provably optimal control, under-protection can
    occasionally out-earn the theoretically "correct" oracle booking limits
    at high demand-to-capacity ratios by accident — a real property of the
    heuristic, but a confusing one to build a recovery demo around. All
    three policies see the identical realised demand and arrival order per
    departure (common random numbers), so any revenue difference is
    attributable to the forecast and calibration policy alone.

    - "static": booking limits fixed at the wrong forecast for the whole horizon.
    - "calibrated": recalibrates at `sim_settings.checkpoints_days_out`.
    - "oracle": booking limits set from the true demand from day one — the
      revenue ceiling calibration is chasing.
    """
    true_mean = scenario.mean_demand_array()
    true_std = scenario.std_demand_array()
    wrong_prior_mean = true_mean * forecast_error_multiplier
    wrong_prior_std = true_std * forecast_error_multiplier

    curve = demand.booking_curve(scenario.n_classes, scenario.horizon_days)
    rng = np.random.default_rng(sim_settings.seed)

    static_revenue = np.empty(sim_settings.n_departures)
    calibrated_revenue = np.empty(sim_settings.n_departures)
    oracle_revenue = np.empty(sim_settings.n_departures)

    for i in range(sim_settings.n_departures):
        realized = draw_realized_demand(scenario, rng)
        daily_means = demand.daily_arrival_means(realized, curve)
        daily_counts = rng.poisson(daily_means)
        order_seed = int(rng.integers(0, 2**32 - 1))

        static_result = _simulate_one_departure(
            scenario, realized, daily_counts, curve, wrong_prior_mean, wrong_prior_std,
            sim_settings.checkpoints_days_out, sim_settings.calibration_weight_floor, calibrate=False,
            order_seed=order_seed,
        )
        calibrated_result = _simulate_one_departure(
            scenario, realized, daily_counts, curve, wrong_prior_mean, wrong_prior_std,
            sim_settings.checkpoints_days_out, sim_settings.calibration_weight_floor, calibrate=True,
            order_seed=order_seed,
        )
        oracle_result = _simulate_one_departure(
            scenario, realized, daily_counts, curve, true_mean, true_std,
            sim_settings.checkpoints_days_out, sim_settings.calibration_weight_floor, calibrate=False,
            order_seed=order_seed,
        )

        static_revenue[i] = static_result.revenue
        calibrated_revenue[i] = calibrated_result.revenue
        oracle_revenue[i] = oracle_result.revenue

    return CalibrationExperimentResult(static_revenue, calibrated_revenue, oracle_revenue)
