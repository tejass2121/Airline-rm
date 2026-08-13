"""Scenario configuration for the airline revenue management engine.

Every other module imports its parameters from here rather than hard-coding
values, so a single scenario change (a different fleet, a different fare
ladder) propagates everywhere consistently. `Scenario` holds the commercial
and operational description of one flight departure; `SimulationSettings`
holds the knobs that control how we *experiment* on that scenario (how many
Monte Carlo runs, what seed, which policy) rather than the flight itself.

All numbers in the default scenario are synthetic, chosen to be
directionally realistic for a single-cabin domestic narrow-body flight, not
fitted to any real airline's data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Scenario:
    """Static description of a single flight departure's revenue problem.

    Fare classes are ordered highest fare first (index 0 = Y = most
    expensive). This ordering is relied on throughout the codebase: EMSR-b
    protects classes 1..j from class j+1, and nesting means a class-0 seat
    request can always be satisfied by any class's remaining inventory.
    """

    capacity: int = 180
    horizon_days: int = 90
    fare_classes: tuple[str, ...] = ("Y", "B", "M", "Q")
    fares: tuple[float, ...] = (420.0, 310.0, 215.0, 140.0)
    mean_demand: tuple[float, ...] = (28.0, 42.0, 56.0, 70.0)
    std_demand: tuple[float, ...] = (9.0, 13.0, 17.0, 21.0)
    no_show_rate: float = 0.09
    denied_boarding_cost: float = 800.0

    def __post_init__(self) -> None:
        n = len(self.fare_classes)
        if not (len(self.fares) == len(self.mean_demand) == len(self.std_demand) == n):
            raise ValueError("fare_classes, fares, mean_demand, std_demand must be equal length")
        if any(f2 >= f1 for f1, f2 in zip(self.fares, self.fares[1:])):
            raise ValueError("fares must be strictly decreasing (highest fare first)")
        if any(m < 0 for m in self.mean_demand) or any(s < 0 for s in self.std_demand):
            raise ValueError("demand mean and std must be non-negative")
        if not 0.0 <= self.no_show_rate < 1.0:
            raise ValueError("no_show_rate must be in [0, 1)")

    @property
    def n_classes(self) -> int:
        return len(self.fare_classes)

    def fares_array(self) -> np.ndarray:
        return np.array(self.fares, dtype=float)

    def mean_demand_array(self) -> np.ndarray:
        return np.array(self.mean_demand, dtype=float)

    def std_demand_array(self) -> np.ndarray:
        return np.array(self.std_demand, dtype=float)

    def average_fare(self) -> float:
        """Demand-weighted average fare — the opportunity cost of one empty seat.

        Used as the default spoilage cost in `overbooking.py`: a seat that
        departs empty forgoes, on average, a booking worth this much given
        the class mix.
        """
        mu = self.mean_demand_array()
        return float((self.fares_array() * mu).sum() / mu.sum())

    def scaled(self, demand_multiplier: float) -> "Scenario":
        """Return a copy with mean (and proportionally std) demand scaled.

        Used to sweep demand-to-capacity ratio in experiments and the
        Streamlit demo without touching fares or capacity.
        """
        return Scenario(
            capacity=self.capacity,
            horizon_days=self.horizon_days,
            fare_classes=self.fare_classes,
            fares=self.fares,
            mean_demand=tuple(m * demand_multiplier for m in self.mean_demand),
            std_demand=tuple(s * demand_multiplier for s in self.std_demand),
            no_show_rate=self.no_show_rate,
            denied_boarding_cost=self.denied_boarding_cost,
        )


@dataclass(frozen=True)
class SimulationSettings:
    """Controls for a Monte Carlo experiment, separate from the flight itself."""

    n_departures: int = 600
    seed: int = 0
    confidence_level: float = 0.90
    checkpoints_days_out: tuple[int, ...] = (60, 45, 30, 15)
    calibration_weight_floor: float = 0.15
    ancillary_price_grid: tuple[float, ...] = field(
        default_factory=lambda: tuple(np.arange(5.0, 105.0, 2.5))
    )
