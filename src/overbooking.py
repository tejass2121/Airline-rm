"""Overbooking: selling more tickets than seats, on purpose, to fight no-shows.

No-shows are a second, opposite source of lost revenue to spoilage: a
passenger books a seat and simply doesn't turn up, and unless the airline
sold more tickets than it has seats, that seat departs empty anyway. The
lever here is the **authorisation level (AU)** — how many bookings to allow
before closing the flight — and it trades off two costs that pull in
opposite directions:

- Authorise too few and too many booked seats go unused when passengers
  no-show (spoilage).
- Authorise too many and, on the days everyone who booked actually shows
  up, some ticketed passengers must be denied boarding — an expensive,
  reputationally costly event.

Because each of the `AU` booked passengers independently shows up with
probability `1 - no_show_rate`, the number of passengers who actually show
follows `Binomial(AU, 1 - no_show_rate)` exactly. That means the expected
cost at any `AU` can be computed in closed form from the binomial
distribution — there is no need to Monte Carlo simulate no-show outcomes,
which is why this module uses `scipy.stats.binom` directly rather than
`simulate.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom


@dataclass
class OverbookingResult:
    """Result of sweeping authorisation levels for one cost trade-off."""

    authorization_levels: np.ndarray
    expected_costs: np.ndarray
    optimal_au: int

    @property
    def optimal_cost(self) -> float:
        idx = int(np.argmin(self.expected_costs))
        return float(self.expected_costs[idx])


def expected_cost(au: int, capacity: int, no_show_rate: float, spoilage_cost: float, denied_boarding_cost: float) -> float:
    """Expected spoilage + denied-boarding cost of authorising `au` bookings.

    `shows` ~ Binomial(au, 1 - no_show_rate). Spoilage cost applies to
    expected empty seats `E[(capacity - shows)+]`; denied-boarding cost
    applies to expected excess passengers `E[(shows - capacity)+]`. Both
    expectations are computed exactly by summing the binomial PMF rather
    than sampling, since `au` rarely exceeds a few hundred.
    """
    shows = np.arange(0, au + 1)
    pmf = binom.pmf(shows, au, 1 - no_show_rate)

    empty_seats = np.clip(capacity - shows, 0, None)
    excess_passengers = np.clip(shows - capacity, 0, None)

    expected_spoilage = float((pmf * empty_seats).sum())
    expected_denied_boarding = float((pmf * excess_passengers).sum())

    return spoilage_cost * expected_spoilage + denied_boarding_cost * expected_denied_boarding


def optimal_authorization_level(
    capacity: int,
    no_show_rate: float,
    spoilage_cost: float,
    denied_boarding_cost: float,
    max_multiplier: float = 1.4,
) -> OverbookingResult:
    """Sweep AU from `capacity` to `max_multiplier * capacity` and return the minimiser.

    The sweep never goes below `capacity`: authorising fewer bookings than
    physical seats is never worth exploring here since no-shows can only
    reduce the number of passengers who show, not increase it.
    """
    au_levels = np.arange(capacity, int(round(capacity * max_multiplier)) + 1)
    costs = np.array(
        [expected_cost(int(au), capacity, no_show_rate, spoilage_cost, denied_boarding_cost) for au in au_levels]
    )
    optimal_au = int(au_levels[np.argmin(costs)])
    return OverbookingResult(authorization_levels=au_levels, expected_costs=costs, optimal_au=optimal_au)
