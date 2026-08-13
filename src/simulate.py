"""Monte Carlo booking simulation: the only place we find out if a policy actually works.

`emsr.py` computes protection levels from the *forecast* demand distribution;
this module is the reality check. For each simulated departure we draw a
*realised* demand (which will not equal the forecast — that's the point),
spread it across the booking horizon using the arrival curve from
`demand.py`, and then replay the resulting stream of passenger requests
against a booking policy that only sees one request at a time and can never
see the future.

Two policies are implemented:

- `"fcfs"` — first-come, first-served. Accept any request as long as a
  physical seat remains. No protection, no memory of fare class.
- `"emsr"` — accept a request only if total seats sold so far is below that
  class's nested booking limit. Because a higher class's booking limit is
  always at least as large as a lower class's (nesting), a single running
  count of total seats sold, compared against the requesting class's limit,
  is sufficient to implement the full nested hierarchy correctly — there is
  no need to track per-class sub-pools.

`compare()` runs both policies against *identical* arrival streams (common
random numbers), departure by departure, so that the measured revenue
difference is attributable to the policy and not to which random passengers
happened to show up. This is what makes a small number of simulated
departures give a tight confidence interval on the lift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src import demand
from src.config import Scenario, SimulationSettings


@dataclass
class DepartureResult:
    """Outcome of simulating one departure under one policy."""

    revenue: float
    seats_sold: np.ndarray
    spill: np.ndarray
    load_factor: float
    realized_demand: np.ndarray


@dataclass
class CompareResult:
    """Paired FCFS-vs-EMSR comparison across many simulated departures."""

    fcfs_revenue: np.ndarray
    emsr_revenue: np.ndarray
    lift_pct: float
    lift_ci_low: float
    lift_ci_high: float
    fcfs_load_factor: np.ndarray
    emsr_load_factor: np.ndarray
    fcfs_seats_sold_mean: np.ndarray
    emsr_seats_sold_mean: np.ndarray
    fcfs_spill_mean: np.ndarray
    emsr_spill_mean: np.ndarray


def draw_realized_demand(scenario: Scenario, rng: np.random.Generator) -> np.ndarray:
    """Sample one departure's true per-class demand around the forecast mean.

    The forecast (`scenario.mean_demand`) is a planning input, not a
    guarantee — every simulated departure has its own realised demand drawn
    from a normal approximation, rounded to whole passengers and floored at
    zero.
    """
    draws = rng.normal(scenario.mean_demand_array(), scenario.std_demand_array())
    return np.clip(np.round(draws), 0, None).astype(int)


def generate_event_stream(
    scenario: Scenario, rng: np.random.Generator, curve: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one departure's realised demand and its chronological arrival sequence.

    Returns `(realized_demand, events)` where `events` is a 1-D array of
    fare-class indices in the order those passengers show up: day by day
    following the booking curve, with arrivals inside a single day shuffled
    (many independent passengers with no meaningful sub-day ordering).
    """
    realized_demand = draw_realized_demand(scenario, rng)
    daily_means = demand.daily_arrival_means(realized_demand, curve)
    daily_counts = rng.poisson(daily_means)

    events: list[int] = []
    for day in range(scenario.horizon_days):
        day_events = np.repeat(np.arange(scenario.n_classes), daily_counts[:, day])
        rng.shuffle(day_events)
        events.extend(day_events.tolist())
    return realized_demand, np.array(events, dtype=int)


def run_policy(
    scenario: Scenario,
    events: np.ndarray,
    policy: str,
    booking_limits: np.ndarray | None,
    realized_demand: np.ndarray,
) -> DepartureResult:
    """Replay an arrival stream against a booking policy and tally the outcome."""
    if policy == "emsr" and booking_limits is None:
        raise ValueError("emsr policy requires booking_limits")

    seats_sold = np.zeros(scenario.n_classes, dtype=int)
    spill = np.zeros(scenario.n_classes, dtype=int)
    total_sold = 0

    for cls in events:
        limit = scenario.capacity if policy == "fcfs" else booking_limits[cls]
        if total_sold < limit:
            seats_sold[cls] += 1
            total_sold += 1
        else:
            spill[cls] += 1

    revenue = float(seats_sold @ scenario.fares_array())
    load_factor = total_sold / scenario.capacity
    return DepartureResult(revenue, seats_sold, spill, load_factor, realized_demand)


def simulate_departure(
    scenario: Scenario,
    rng: np.random.Generator,
    policy: str = "fcfs",
    booking_limits: np.ndarray | None = None,
    curve: np.ndarray | None = None,
) -> DepartureResult:
    """Simulate a single departure end to end under one policy."""
    if curve is None:
        curve = demand.booking_curve(scenario.n_classes, scenario.horizon_days)
    realized_demand, events = generate_event_stream(scenario, rng, curve)
    return run_policy(scenario, events, policy, booking_limits, realized_demand)


def _bootstrap_lift_ci(
    fcfs_revenue: np.ndarray,
    emsr_revenue: np.ndarray,
    confidence_level: float,
    rng: np.random.Generator,
    n_boot: int = 5000,
) -> tuple[float, float]:
    """Bootstrap a confidence interval on the percentage revenue lift.

    Resamples departures (paired, so the same departure's FCFS and EMSR
    outcomes always move together) with replacement, recomputes the lift
    statistic each time, and reads off the percentile interval. This avoids
    assuming normality of the lift statistic itself.
    """
    n = len(fcfs_revenue)
    lifts = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        fcfs_mean = fcfs_revenue[idx].mean()
        emsr_mean = emsr_revenue[idx].mean()
        lifts[b] = (emsr_mean - fcfs_mean) / fcfs_mean * 100

    alpha = 1.0 - confidence_level
    lo, hi = np.percentile(lifts, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def compare(
    scenario: Scenario,
    sim_settings: SimulationSettings,
    booking_limits: np.ndarray,
) -> CompareResult:
    """Run FCFS and EMSR-b head to head over many simulated departures.

    Uses one random-number stream to generate each departure's demand and
    arrival order, then replays that identical stream through both
    policies, so the only thing that can differ between them is the
    booking-limit decision itself.
    """
    rng = np.random.default_rng(sim_settings.seed)
    curve = demand.booking_curve(scenario.n_classes, scenario.horizon_days)

    fcfs_revenue = np.empty(sim_settings.n_departures)
    emsr_revenue = np.empty(sim_settings.n_departures)
    fcfs_load = np.empty(sim_settings.n_departures)
    emsr_load = np.empty(sim_settings.n_departures)
    fcfs_seats = np.zeros((sim_settings.n_departures, scenario.n_classes))
    emsr_seats = np.zeros((sim_settings.n_departures, scenario.n_classes))
    fcfs_spill = np.zeros((sim_settings.n_departures, scenario.n_classes))
    emsr_spill = np.zeros((sim_settings.n_departures, scenario.n_classes))

    for i in range(sim_settings.n_departures):
        realized_demand, events = generate_event_stream(scenario, rng, curve)
        fcfs_result = run_policy(scenario, events, "fcfs", None, realized_demand)
        emsr_result = run_policy(scenario, events, "emsr", booking_limits, realized_demand)

        fcfs_revenue[i] = fcfs_result.revenue
        emsr_revenue[i] = emsr_result.revenue
        fcfs_load[i] = fcfs_result.load_factor
        emsr_load[i] = emsr_result.load_factor
        fcfs_seats[i] = fcfs_result.seats_sold
        emsr_seats[i] = emsr_result.seats_sold
        fcfs_spill[i] = fcfs_result.spill
        emsr_spill[i] = emsr_result.spill

    lift_pct = float((emsr_revenue.mean() - fcfs_revenue.mean()) / fcfs_revenue.mean() * 100)
    ci_rng = np.random.default_rng(sim_settings.seed + 1)
    lift_ci_low, lift_ci_high = _bootstrap_lift_ci(
        fcfs_revenue, emsr_revenue, sim_settings.confidence_level, ci_rng
    )

    return CompareResult(
        fcfs_revenue=fcfs_revenue,
        emsr_revenue=emsr_revenue,
        lift_pct=lift_pct,
        lift_ci_low=lift_ci_low,
        lift_ci_high=lift_ci_high,
        fcfs_load_factor=fcfs_load,
        emsr_load_factor=emsr_load,
        fcfs_seats_sold_mean=fcfs_seats.mean(axis=0),
        emsr_seats_sold_mean=emsr_seats.mean(axis=0),
        fcfs_spill_mean=fcfs_spill.mean(axis=0),
        emsr_spill_mean=emsr_spill.mean(axis=0),
    )
