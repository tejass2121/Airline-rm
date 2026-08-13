"""EMSR-b: how many seats to hold back for a better fare that might not come.

At every fare-class boundary the airline faces the same question: given `j`
higher-fare classes are open, how many seats should be protected from the
next, cheaper class `j+1`? Sell too few of the cheap seats and the aircraft
departs with empty seats (spoilage). Sell too many and a late, high-fare
passenger finds nothing left (dilution, or spill).

**Why EMSR-b aggregates instead of comparing pairwise (EMSR-a).** The
naive approach (EMSR-a) protects seats for class `j+1` against each higher
class separately — a protection level for class 1 vs class 2, another for
class 1 vs class 3, and so on — then sums them. That double-counts: classes
1 and 2 are not two separate pools of seats fighting for protection, they
are two demand streams competing for the *same* shared inventory, and under
nesting a class-1 passenger can always use a seat protected for class 2.
EMSR-b instead pools classes `1..j` into one aggregate pseudo-class with
combined mean `μ_agg = Σμ_i` and combined standard deviation
`σ_agg = √(Σσ_i²)` (variances of independent demands add), and asks one
well-posed question: what's the probability this *combined* higher-fare
demand exceeds `y_j` seats? Protect that many. This is both simpler and,
because it doesn't double-count shared inventory, more accurate than EMSR-a
in the common case where higher classes have comparable fares.

**Why the revenue-weighted average fare.** The aggregate pseudo-class isn't
sold at one price — it's a mixture of classes `1..j`, and a seat within it
is proportionally more likely to represent a class-`i` sale the larger that
class's share of the aggregate demand. The correct fare to compare against
`f_{j+1}` is therefore the demand-weighted average
`f̄ = Σ(f_i · μ_i) / Σμ_i`, not a plain average across classes — a plain
average would overweight a small, high-fare class and understate the
protection actually justified by the mix.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def emsr_b_protection_levels(
    fares: np.ndarray, mean_demand: np.ndarray, std_demand: np.ndarray
) -> np.ndarray:
    """Protection levels `y_1..y_{n-1}` for a fare ladder ordered highest fare first.

    `y_j` is the number of seats protected for classes `0..j` against class
    `j+1`. Returns an array of length `n - 1`; there is no protection level
    above the lowest class since nothing is protected from it.
    """
    fares = np.asarray(fares, dtype=float)
    mean_demand = np.asarray(mean_demand, dtype=float)
    std_demand = np.asarray(std_demand, dtype=float)
    n = len(fares)

    if not (len(mean_demand) == n and len(std_demand) == n):
        raise ValueError("fares, mean_demand, std_demand must be equal length")
    if n < 2:
        raise ValueError("need at least two fare classes to compute a protection level")
    if np.any(np.diff(fares) >= 0):
        raise ValueError("fares must be strictly decreasing (highest fare first)")
    if np.any(mean_demand < 0) or np.any(std_demand < 0):
        raise ValueError("mean_demand and std_demand must be non-negative")

    protection_levels = np.zeros(n - 1)
    for j in range(n - 1):
        mu_agg = mean_demand[: j + 1].sum()
        sigma_agg = np.sqrt((std_demand[: j + 1] ** 2).sum())
        weighted_fare = (fares[: j + 1] * mean_demand[: j + 1]).sum() / mu_agg
        protection_ratio = fares[j + 1] / weighted_fare
        z = norm.ppf(1 - protection_ratio)
        protection_levels[j] = max(0.0, mu_agg + z * sigma_agg)

    return protection_levels


def booking_limits(protection_levels: np.ndarray, capacity: float) -> np.ndarray:
    """Convert protection levels into nested booking limits per class.

    `booking_limits[0]` is always the full capacity (the top class is never
    restricted — nesting means it can sell into any other class's space).
    `booking_limits[k] = capacity - protection_levels[k-1]` for `k >= 1`.
    """
    protection_levels = np.asarray(protection_levels, dtype=float)
    n = len(protection_levels) + 1
    limits = np.empty(n)
    limits[0] = capacity
    limits[1:] = capacity - protection_levels
    return np.clip(limits, 0.0, capacity)
