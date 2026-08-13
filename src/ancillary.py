"""Ancillary pricing: what to charge for a checked bag, personalised by who's asking.

Fare class and booking timing aren't just useful for seat inventory control
— they're also a signal about how price-sensitive a passenger is likely to
be for an add-on like a checked bag or seat selection. A leisure traveller
who booked the cheapest fare class three months out is shopping on price
and will balk at a high bag fee; a business traveller booking the top fare
class the day before departure has already revealed they care more about
getting on the flight than about saving a few hundred rupees. This module
models that with a willingness-to-pay curve that shifts with both signals,
then picks the fee that maximises expected revenue per passenger — which is
*not* the same as the fee that maximises the probability of a sale.

We model the probability a passenger buys at a given price as a logistic
curve in price, with two shifts:

- **Fare class** moves the midpoint (discount-class passengers have a lower
  willingness to pay) and the slope (discount-class demand is more price
  elastic — probability falls off faster as price rises).
- **Days to departure** raises the midpoint as departure nears (urgency:
  a passenger who still needs a bag the day before departure is
  less willing to walk away over price than one browsing three months out).

`optimal_price` sweeps a price grid and returns the revenue-maximising fee
along with the full expected-revenue curve, so a caller can see how peaked
or flat that optimum is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASE_MIDPOINT = 40.0
CLASS_MIDPOINT_SHIFT = -6.0
URGENCY_MIDPOINT_SHIFT_MAX = 15.0
BASE_SLOPE = 0.06
CLASS_SLOPE_INCREMENT = 0.02


def buy_probability(
    price: np.ndarray | float, cls_idx: int, n_classes: int, days_out: float, horizon: int
) -> np.ndarray:
    """Logistic probability of purchase at `price`, shifted by class and urgency.

    `cls_idx` follows the highest-fare-first convention (0 = Y): higher
    indices are more price-sensitive discount classes, so both a lower
    willingness-to-pay midpoint and a steeper slope apply as `cls_idx`
    grows. Smaller `days_out` (closer to departure) raises the midpoint —
    urgency makes passengers less willing to walk away over price.
    """
    price = np.asarray(price, dtype=float)
    urgency_fraction = 1.0 - days_out / horizon
    midpoint = BASE_MIDPOINT + CLASS_MIDPOINT_SHIFT * cls_idx + URGENCY_MIDPOINT_SHIFT_MAX * urgency_fraction
    slope = BASE_SLOPE + CLASS_SLOPE_INCREMENT * cls_idx
    return 1.0 / (1.0 + np.exp(slope * (price - midpoint)))


@dataclass
class OptimalPriceResult:
    """Result of sweeping a price grid for one fare class and days-out."""

    price_grid: np.ndarray
    expected_revenue_curve: np.ndarray
    optimal_price: float

    @property
    def optimal_expected_revenue(self) -> float:
        idx = int(np.argmax(self.expected_revenue_curve))
        return float(self.expected_revenue_curve[idx])


def optimal_price(
    price_grid: np.ndarray, cls_idx: int, n_classes: int, days_out: float, horizon: int
) -> OptimalPriceResult:
    """Find the ancillary fee that maximises expected revenue per passenger.

    Expected revenue at a price is `price * P(buy | price)` — maximising
    this is not the same as maximising the sale probability alone, since a
    lower price sells more often but earns less per sale.
    """
    price_grid = np.asarray(price_grid, dtype=float)
    probabilities = buy_probability(price_grid, cls_idx, n_classes, days_out, horizon)
    expected_revenue = price_grid * probabilities
    best_idx = int(np.argmax(expected_revenue))
    return OptimalPriceResult(
        price_grid=price_grid,
        expected_revenue_curve=expected_revenue,
        optimal_price=float(price_grid[best_idx]),
    )
