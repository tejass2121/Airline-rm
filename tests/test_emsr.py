"""Tests for src/emsr.py against the verified reference values in PROJECT_BRIEF.md §9."""

import numpy as np
import pytest

from src.emsr import booking_limits, emsr_b_protection_levels

REFERENCE_FARES = [420, 310, 215, 140]
REFERENCE_MU = [22, 34, 48, 62]
REFERENCE_SD = [7, 10, 14, 18]
REFERENCE_CAPACITY = 180


def test_protection_levels_match_reference():
    pl = emsr_b_protection_levels(REFERENCE_FARES, REFERENCE_MU, REFERENCE_SD)
    np.testing.assert_allclose(pl, [17.5, 52.6, 104.8], atol=0.1)


def test_booking_limits_match_reference():
    pl = emsr_b_protection_levels(REFERENCE_FARES, REFERENCE_MU, REFERENCE_SD)
    bl = booking_limits(pl, REFERENCE_CAPACITY)
    np.testing.assert_allclose(bl, [180.0, 162.5, 127.4, 75.2], atol=0.1)


def test_protection_levels_strictly_increasing():
    pl = emsr_b_protection_levels(REFERENCE_FARES, REFERENCE_MU, REFERENCE_SD)
    assert np.all(np.diff(pl) > 0)


def test_raising_lowest_fare_lowers_top_protection_level():
    # If the discount fare nearly matches full fare, there's less reason to
    # hold seats back from it.
    pl_baseline = emsr_b_protection_levels(REFERENCE_FARES, REFERENCE_MU, REFERENCE_SD)
    fares_raised = [420, 310, 215, 205]
    pl_raised = emsr_b_protection_levels(fares_raised, REFERENCE_MU, REFERENCE_SD)

    assert pl_raised[-1] < pl_baseline[-1]
    np.testing.assert_allclose(pl_raised[-1], 93.8, atol=0.5)


def test_fares_must_be_strictly_decreasing():
    with pytest.raises(ValueError):
        emsr_b_protection_levels([100, 150, 90], [10, 10, 10], [1, 1, 1])


def test_mismatched_array_lengths_raise():
    with pytest.raises(ValueError):
        emsr_b_protection_levels([100, 90], [10, 10, 10], [1, 1])


def test_negative_demand_raises():
    with pytest.raises(ValueError):
        emsr_b_protection_levels([100, 90], [-5, 10], [1, 1])


def test_protection_levels_clamped_at_zero():
    # A tiny fare gap relative to demand can push the raw z-score negative
    # enough that protection would be negative; it must clamp to zero.
    pl = emsr_b_protection_levels([100.0, 99.9], [5.0, 5.0], [1.0, 1.0])
    assert pl[0] >= 0.0


def test_nearly_equal_fares_give_near_zero_protection():
    # With virtually no fare gap there is nothing worth protecting: the
    # discount class pays almost as much as the class above it. (The full
    # "lift ~ 0" version of this sanity check lives in test_simulate.py,
    # since protection can still be non-trivial for classes further down a
    # longer ladder even when adjacent gaps are tiny.)
    pl = emsr_b_protection_levels([100.0, 99.99], [30.0, 30.0], [8.0, 8.0])
    assert pl[0] < 5.0


def test_booking_limit_zero_always_equals_capacity():
    pl = emsr_b_protection_levels(REFERENCE_FARES, REFERENCE_MU, REFERENCE_SD)
    bl = booking_limits(pl, REFERENCE_CAPACITY)
    assert bl[0] == REFERENCE_CAPACITY


def test_booking_limits_clamped_within_capacity():
    # Extremely small demand for the top class can push a protection level
    # near zero and the resulting limit should still sit within [0, capacity].
    pl = np.array([0.0, 10.0, 20.0])
    bl = booking_limits(pl, 50)
    assert np.all(bl >= 0.0)
    assert np.all(bl <= 50.0)
