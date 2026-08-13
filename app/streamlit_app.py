"""Streamlit demo: an airline revenue analyst's decision tool for EMSR-b protection.

This app answers one question interactively: at these demand and cost
assumptions, does protecting seats for high-fare passengers actually pay
off? It is deliberately plain — an analyst deciding whether to trust a
booking-limit recommendation needs the numbers and the crossover point, not
a portfolio showpiece. The most important panel is the third one: lift
versus demand-to-capacity ratio, with the point where EMSR-b stops being
worth it marked explicitly, because that crossover is the central finding
of this whole project (see README.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src import emsr, simulate
from src.config import Scenario, SimulationSettings

st.set_page_config(page_title="Airline Revenue Management — EMSR-b", layout="wide")


def spread_fares(base_fares: np.ndarray, spread: float) -> np.ndarray:
    """Scale fares outward from their mean, preserving order, to explore fare gap sensitivity."""
    mean_fare = base_fares.mean()
    return mean_fare + (base_fares - mean_fare) * spread


@st.cache_data(show_spinner=False)
def compute_booking_limits(fares: tuple, mean_demand: tuple, std_demand: tuple, capacity: int):
    protection_levels = emsr.emsr_b_protection_levels(np.array(fares), np.array(mean_demand), np.array(std_demand))
    booking_limits = emsr.booking_limits(protection_levels, capacity)
    return protection_levels, booking_limits


@st.cache_data(show_spinner=False)
def run_compare(
    fares: tuple,
    mean_demand: tuple,
    std_demand: tuple,
    capacity: int,
    horizon_days: int,
    fare_classes: tuple,
    no_show_rate: float,
    denied_boarding_cost: float,
    n_departures: int,
    seed: int,
):
    scenario = Scenario(
        capacity=capacity,
        horizon_days=horizon_days,
        fare_classes=fare_classes,
        fares=fares,
        mean_demand=mean_demand,
        std_demand=std_demand,
        no_show_rate=no_show_rate,
        denied_boarding_cost=denied_boarding_cost,
    )
    _, booking_limits = compute_booking_limits(fares, mean_demand, std_demand, capacity)
    settings = SimulationSettings(n_departures=n_departures, seed=seed)
    return simulate.compare(scenario, settings, booking_limits)


@st.cache_data(show_spinner=False)
def lift_vs_demand_ratio(
    fares: tuple,
    base_mean_demand: tuple,
    base_std_demand: tuple,
    capacity: int,
    horizon_days: int,
    fare_classes: tuple,
    no_show_rate: float,
    denied_boarding_cost: float,
    seed: int,
):
    """Sweep demand-to-capacity ratio and return lift at each point, for the headline chart."""
    multipliers = np.arange(0.6, 1.61, 0.1)
    ratios = []
    lifts = []
    for mult in multipliers:
        mean_demand = tuple(m * mult for m in base_mean_demand)
        std_demand = tuple(s * mult for s in base_std_demand)
        result = run_compare(
            fares, mean_demand, std_demand, capacity, horizon_days, fare_classes,
            no_show_rate, denied_boarding_cost, n_departures=250, seed=seed,
        )
        ratios.append(sum(mean_demand) / capacity)
        lifts.append(result.lift_pct)
    return np.array(ratios), np.array(lifts)


def find_zero_crossing(ratios: np.ndarray, lifts: np.ndarray) -> float | None:
    """Linear-interpolate the demand ratio where lift crosses from negative to positive."""
    for i in range(len(lifts) - 1):
        if lifts[i] < 0 <= lifts[i + 1]:
            frac = -lifts[i] / (lifts[i + 1] - lifts[i])
            return float(ratios[i] + frac * (ratios[i + 1] - ratios[i]))
    return None


st.title("Airline Revenue Management — EMSR-b Protection")
st.caption(
    "Single-flight booking-limit decision tool. All demand data on this page is synthetic — "
    "there is no real airline booking history behind these numbers."
)

st.sidebar.header("Scenario controls")
demand_multiplier = st.sidebar.slider("Demand multiplier", 0.6, 1.6, 1.0, 0.05)
fare_spread = st.sidebar.slider("Fare spread", 0.3, 1.5, 1.0, 0.05,
                                 help="Scales fare gaps outward from the mean fare. 1.0 = baseline fares; "
                                      "near 0 makes all classes cost almost the same.")
no_show_rate = st.sidebar.slider("No-show rate", 0.0, 0.30, 0.09, 0.01)
denied_boarding_cost = st.sidebar.slider("Denied-boarding cost", 200, 3000, 800, 100)
n_departures = st.sidebar.slider("Number of simulated departures", 100, 2000, 600, 100)

base = Scenario()
fares = tuple(spread_fares(base.fares_array(), fare_spread).tolist())
mean_demand = tuple((base.mean_demand_array() * demand_multiplier).tolist())
std_demand = tuple((base.std_demand_array() * demand_multiplier).tolist())

protection_levels, booking_limits = compute_booking_limits(fares, mean_demand, std_demand, base.capacity)

st.header("1. Protection levels and booking limits")
fig1, ax1 = plt.subplots(figsize=(7, 3.5))
x = np.arange(base.n_classes)
ax1.bar(x - 0.15, booking_limits, width=0.3, label="Booking limit", color="#2b6cb0")
ax1.bar(x[:-1] + 0.15, protection_levels, width=0.3, label="Protection level (for classes above)", color="#c05621")
ax1.set_xticks(x)
ax1.set_xticklabels(base.fare_classes)
ax1.set_ylabel("Seats")
ax1.legend()
ax1.set_title("Nested booking limits by fare class")
st.pyplot(fig1)
plt.close(fig1)

result = run_compare(
    fares, mean_demand, std_demand, base.capacity, base.horizon_days, base.fare_classes,
    no_show_rate, denied_boarding_cost, n_departures, seed=0,
)

st.header("2. Revenue distributions — EMSR-b vs FCFS")
fig2, ax2 = plt.subplots(figsize=(7, 3.5))
ax2.hist(result.fcfs_revenue, bins=30, alpha=0.6, label="FCFS", color="#718096")
ax2.hist(result.emsr_revenue, bins=30, alpha=0.6, label="EMSR-b", color="#2b6cb0")
ax2.set_xlabel("Revenue per departure")
ax2.set_ylabel("Departures")
ax2.legend()
st.pyplot(fig2)
plt.close(fig2)

st.header("3. Lift vs demand-to-capacity ratio")
ratios, lifts = lift_vs_demand_ratio(
    fares, mean_demand, std_demand, base.capacity, base.horizon_days, base.fare_classes,
    no_show_rate, denied_boarding_cost, seed=0,
)
crossing = find_zero_crossing(ratios, lifts)

fig3, ax3 = plt.subplots(figsize=(7, 3.5))
ax3.axhline(0, color="black", linewidth=0.8)
ax3.plot(ratios, lifts, marker="o", color="#2b6cb0")
current_ratio = sum(mean_demand) / base.capacity
ax3.axvline(current_ratio, color="#c05621", linestyle="--", linewidth=1, label="Current setting")
if crossing is not None:
    ax3.axvline(crossing, color="#38a169", linestyle=":", linewidth=1.5, label=f"Zero crossing ≈ {crossing:.2f}")
ax3.set_xlabel("Demand ÷ capacity")
ax3.set_ylabel("EMSR-b revenue lift over FCFS (%)")
ax3.legend()
st.pyplot(fig3)
plt.close(fig3)

st.header("4. Verdict")
verdict_color = "green" if result.lift_pct > 0 else "red"
st.markdown(
    f"**At these settings, EMSR-b yields "
    f":{verdict_color}[{result.lift_pct:+.1f}%] "
    f"(90% CI: {result.lift_ci_low:+.1f}% to {result.lift_ci_high:+.1f}%).**"
)
if result.lift_pct < 0:
    st.markdown(
        "Demand is below capacity at this setting — protecting seats only holds them empty. "
        "FCFS is the better policy here."
    )
else:
    st.markdown(
        "Demand exceeds capacity at this setting — protecting seats for high-fare passengers "
        "captures revenue that FCFS would give away to early low-fare bookings."
    )
