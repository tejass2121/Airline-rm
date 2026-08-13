"""Tests for src/ancillary.py."""

import numpy as np

from src.ancillary import buy_probability, optimal_price

PRICE_GRID = np.arange(5.0, 105.0, 2.5)
HORIZON = 90


def test_buy_probability_decreases_with_price():
    probs = buy_probability(PRICE_GRID, cls_idx=0, n_classes=4, days_out=45, horizon=HORIZON)
    assert np.all(np.diff(probs) < 0)


def test_expected_revenue_curve_is_unimodal():
    # p * P(buy | p) for a logistic P(buy | p) is not globally concave — it
    # has convex tails where the sigmoid saturates near 0 (very high price)
    # and near 1 (very low price) — but it is single-peaked: strictly
    # increasing up to the optimum and strictly decreasing after. That
    # single-peakedness, not literal concavity, is what makes grid search
    # find the true optimum rather than getting stuck on a local one.
    for cls_idx in range(4):
        for days_out in [80, 45, 10, 1]:
            result = optimal_price(PRICE_GRID, cls_idx, 4, days_out, HORIZON)
            curve = result.expected_revenue_curve
            peak = int(np.argmax(curve))
            assert np.all(np.diff(curve[: peak + 1]) > 0), f"not increasing to peak: cls={cls_idx}, days_out={days_out}"
            assert np.all(np.diff(curve[peak:]) < 0), f"not decreasing after peak: cls={cls_idx}, days_out={days_out}"


def test_optimal_fee_strictly_ordered_by_fare_class():
    # Y (cls_idx=0, least price-sensitive) should command the highest fee,
    # descending strictly through B, M, to Q (most price-sensitive).
    days_out = 45
    fees = [
        optimal_price(PRICE_GRID, cls_idx, 4, days_out, HORIZON).optimal_price
        for cls_idx in range(4)
    ]
    assert fees[0] > fees[1] > fees[2] > fees[3]


def test_optimal_fee_rises_as_departure_approaches():
    # Urgency: a passenger asked the day before departure is less willing to
    # walk away over price than one browsing months out.
    far_out_fee = optimal_price(PRICE_GRID, cls_idx=0, n_classes=4, days_out=80, horizon=HORIZON).optimal_price
    mid_fee = optimal_price(PRICE_GRID, cls_idx=0, n_classes=4, days_out=45, horizon=HORIZON).optimal_price
    near_fee = optimal_price(PRICE_GRID, cls_idx=0, n_classes=4, days_out=5, horizon=HORIZON).optimal_price

    assert far_out_fee <= mid_fee <= near_fee
    assert far_out_fee < near_fee


def test_optimal_price_is_within_grid_bounds():
    result = optimal_price(PRICE_GRID, cls_idx=2, n_classes=4, days_out=30, horizon=HORIZON)
    assert PRICE_GRID.min() <= result.optimal_price <= PRICE_GRID.max()


def test_optimal_expected_revenue_matches_curve_max():
    result = optimal_price(PRICE_GRID, cls_idx=1, n_classes=4, days_out=30, horizon=HORIZON)
    assert result.optimal_expected_revenue == result.expected_revenue_curve.max()
