"""Booking curve: when, not just how much, passengers arrive.

Airlines don't see total demand until the flight departs — they see a
trickle of bookings arriving over the 90-day horizon, and the *order* of
arrival is the entire reason revenue management exists. If every passenger
arrived simultaneously we'd just sell to the highest bidders; instead
cheap-fare leisure travellers book early and expensive-fare business
travellers book late, so the airline must decide, in real time and without
knowing who's still coming, whether to accept today's cheap request or hold
the seat for a possible future expensive one.

We model each fare class's arrival timing as a Gaussian bump centred at a
class-specific point in the horizon: low fare classes (large `cls_idx`,
since classes are ordered highest-fare-first) peak early relative to
departure, high fare classes peak late. This is a stylised stand-in for the
two-humped, market-specific curves airlines fit from history — the shape is
illustrative, not fitted to any real booking data.
"""

from __future__ import annotations

import numpy as np


def arrival_intensity(
    cls_idx: int, n_classes: int, days_out: np.ndarray | float, horizon: int
) -> np.ndarray:
    """Relative likelihood of a class-`cls_idx` booking on a day `days_out` before departure.

    `cls_idx` follows the highest-fare-first convention used throughout the
    project (0 = Y). `peak` walks from 0.15 (class 0, books latest) to 0.90
    (the lowest class, books earliest) as a fraction of the horizon measured
    from departure, so the more expensive the class the closer to departure
    its bookings cluster.
    """
    days_out = np.asarray(days_out, dtype=float)
    t = 1.0 - days_out / horizon
    peak = 0.15 + 0.75 * (cls_idx / max(1, n_classes - 1))
    return np.exp(-((t - (1.0 - peak)) ** 2) / (2 * 0.22**2))


def booking_curve(n_classes: int, horizon: int) -> np.ndarray:
    """Per-class daily arrival probability mass over the horizon.

    Returns an (n_classes, horizon) array. Row `j` sums to 1: it is the
    probability that any single class-`j` booking lands on each day of the
    horizon, day 0 being the day the booking window opens (`days_out =
    horizon`) and day `horizon - 1` being the day before departure
    (`days_out = 1`). Normalising per class (rather than using raw
    intensities) is what lets us later scale by realised demand to get
    expected daily arrival counts.
    """
    days_out = np.arange(horizon, 0, -1)
    curve = np.zeros((n_classes, horizon))
    for cls_idx in range(n_classes):
        intensity = arrival_intensity(cls_idx, n_classes, days_out, horizon)
        curve[cls_idx] = intensity / intensity.sum()
    return curve


def daily_arrival_means(realized_demand: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Expected bookings per class per day, given a realised total demand per class.

    This is the mean of the Poisson process `simulate.py` samples from: the
    booking curve says *when* within the horizon a class's demand tends to
    land, `realized_demand` says *how much* of it exists this departure.
    """
    return realized_demand[:, np.newaxis] * curve
