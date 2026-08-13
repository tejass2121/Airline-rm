"""Regenerates every number and figure quoted in README.md and docs/memo.md.

Run with `python scripts/run_experiments.py` from the repository root. Every
number this script prints is the source of truth for the write-ups — if a
figure in the README doesn't match a fresh run of this script, the README is
wrong, not this script. All randomness is seeded, so re-running reproduces
the same numbers exactly.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import ancillary, calibrate, demand, emsr, network, overbooking, simulate
from src.config import Scenario, SimulationSettings

FIGURES_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
SEED = 0
N_DEPARTURES = 800


def section(title: str) -> None:
    print()
    print("=" * len(title))
    print(title)
    print("=" * len(title))


def booking_limits_for(scenario: Scenario) -> np.ndarray:
    pl = emsr.emsr_b_protection_levels(
        scenario.fares_array(), scenario.mean_demand_array(), scenario.std_demand_array()
    )
    return emsr.booking_limits(pl, scenario.capacity)


def run_emsr_reference_check() -> None:
    section("1. EMSR-b reference values (PROJECT_BRIEF.md §9)")
    fares = [420, 310, 215, 140]
    mu = [22, 34, 48, 62]
    sd = [7, 10, 14, 18]
    pl = emsr.emsr_b_protection_levels(fares, mu, sd)
    bl = emsr.booking_limits(pl, 180)
    print(f"protection levels: {np.round(pl, 1)}  (reference: [17.5 52.6 104.8])")
    print(f"booking limits   : {np.round(bl, 1)}  (reference: [180.0 162.5 127.4 75.2])")

    fares_raised = [420, 310, 215, 205]
    pl_raised = emsr.emsr_b_protection_levels(fares_raised, mu, sd)
    print(
        f"sensitivity check: raising lowest fare 140 -> 205 moves top protection "
        f"level {pl[2]:.1f} -> {pl_raised[2]:.1f} (reference: 104.8 -> 93.8, must fall)"
    )


def run_three_regime_lift_table() -> dict:
    section("2. Three-regime simulation lift table (PROJECT_BRIEF.md §9)")
    base = Scenario()
    regimes = {"low (166)": 166 / 196, "baseline (196)": 1.0, "high (238)": 238 / 196}
    rows = []
    for label, mult in regimes.items():
        scenario = base.scaled(mult)
        bl = booking_limits_for(scenario)
        settings = SimulationSettings(n_departures=N_DEPARTURES, seed=SEED)
        result = simulate.compare(scenario, settings, bl)
        total_demand = scenario.mean_demand_array().sum()
        rows.append(
            {
                "label": label,
                "total_demand": total_demand,
                "fcfs": result.fcfs_revenue.mean(),
                "emsr": result.emsr_revenue.mean(),
                "lift_pct": result.lift_pct,
                "ci_low": result.lift_ci_low,
                "ci_high": result.lift_ci_high,
            }
        )
        print(
            f"{label:>16}: total_demand={total_demand:6.0f}  FCFS={result.fcfs_revenue.mean():8.0f}  "
            f"EMSR-b={result.emsr_revenue.mean():8.0f}  lift={result.lift_pct:+6.1f}%  "
            f"90% CI=[{result.lift_ci_low:+.1f}%, {result.lift_ci_high:+.1f}%]"
        )
    return {"rows": rows}


def run_lift_vs_demand_ratio_sweep() -> dict:
    section("3. Lift vs demand-to-capacity ratio (headline chart)")
    base = Scenario()
    multipliers = np.arange(0.6, 1.61, 0.05)
    ratios, lifts, ci_los, ci_his = [], [], [], []
    for mult in multipliers:
        scenario = base.scaled(mult)
        bl = booking_limits_for(scenario)
        settings = SimulationSettings(n_departures=400, seed=SEED)
        result = simulate.compare(scenario, settings, bl)
        ratios.append(scenario.mean_demand_array().sum() / scenario.capacity)
        lifts.append(result.lift_pct)
        ci_los.append(result.lift_ci_low)
        ci_his.append(result.lift_ci_high)
    ratios, lifts = np.array(ratios), np.array(lifts)

    crossing = None
    for i in range(len(lifts) - 1):
        if lifts[i] < 0 <= lifts[i + 1]:
            frac = -lifts[i] / (lifts[i + 1] - lifts[i])
            crossing = float(ratios[i] + frac * (ratios[i + 1] - ratios[i]))
            break
    print(f"zero crossing at demand/capacity ~= {crossing:.2f}" if crossing else "no zero crossing found in range")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.fill_between(ratios, ci_los, ci_his, alpha=0.2, color="#2b6cb0", label="90% CI")
    ax.plot(ratios, lifts, marker="o", markersize=4, color="#2b6cb0", label="EMSR-b lift over FCFS")
    if crossing is not None:
        ax.axvline(crossing, color="#c05621", linestyle="--", linewidth=1.2, label=f"Zero crossing ~ {crossing:.2f}")
    ax.set_xlabel("Demand ÷ capacity")
    ax.set_ylabel("EMSR-b revenue lift over FCFS (%)")
    ax.set_title("Revenue lift vs. demand-to-capacity ratio")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lift_vs_demand_ratio.png", dpi=150)
    plt.close(fig)
    print(f"saved {FIGURES_DIR / 'lift_vs_demand_ratio.png'}")

    return {"ratios": ratios, "lifts": lifts, "crossing": crossing}


def run_overbooking_experiment() -> dict:
    section("4. Overbooking authorisation level")
    scenario = Scenario()
    spoilage_cost = scenario.average_fare()
    result = overbooking.optimal_authorization_level(
        scenario.capacity, scenario.no_show_rate, spoilage_cost, scenario.denied_boarding_cost
    )
    print(f"capacity={scenario.capacity}  optimal AU={result.optimal_au}  optimal expected cost={result.optimal_cost:.0f}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(result.authorization_levels, result.expected_costs, color="#2b6cb0")
    ax.axvline(result.optimal_au, color="#c05621", linestyle="--", label=f"Optimal AU = {result.optimal_au}")
    ax.set_xlabel("Authorisation level")
    ax.set_ylabel("Expected cost (spoilage + denied boarding)")
    ax.set_title("Overbooking cost trade-off")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "overbooking_cost_curve.png", dpi=150)
    plt.close(fig)
    print(f"saved {FIGURES_DIR / 'overbooking_cost_curve.png'}")

    db_costs = [800.0, 10_000.0, 10_000_000_000.0]
    convergence = [
        overbooking.optimal_authorization_level(scenario.capacity, scenario.no_show_rate, spoilage_cost, c).optimal_au
        for c in db_costs
    ]
    print(f"AU as DB cost rises {db_costs} -> {convergence} (should converge to capacity={scenario.capacity})")

    return {"optimal_au": result.optimal_au, "convergence": convergence}


def run_network_experiment() -> dict:
    section("5. Network LP vs greedy baseline")
    scenario = network.default_two_leg_scenario()
    lp_result = network.solve_network_lp(scenario)
    greedy_result = network.greedy_allocation(scenario)
    gap_pct = (lp_result.revenue / greedy_result.revenue - 1) * 100

    print(f"itineraries: {scenario.itinerary_names}")
    print(f"LP allocation    : {lp_result.allocation}  revenue={lp_result.revenue:.0f}")
    print(f"greedy allocation: {greedy_result.allocation}  revenue={greedy_result.revenue:.0f}")
    print(f"displacement gap : {lp_result.revenue - greedy_result.revenue:.0f} ({gap_pct:+.1f}%)")
    print(f"bid prices (shadow prices per leg): {dict(zip(scenario.leg_names, lp_result.bid_prices))}")

    return {
        "lp_revenue": lp_result.revenue,
        "greedy_revenue": greedy_result.revenue,
        "gap_pct": gap_pct,
        "bid_prices": lp_result.bid_prices,
    }


def run_calibration_experiment() -> dict:
    section("6. In-horizon calibration recovery (30%-overstated forecast)")
    scenario = Scenario()
    settings = SimulationSettings(n_departures=N_DEPARTURES, seed=SEED)
    result = calibrate.run_calibration_experiment(scenario, settings, forecast_error_multiplier=1.3)

    print(f"static (wrong forecast, never updated) : {result.static_revenue.mean():.0f}")
    print(f"calibrated (recalibrates at checkpoints): {result.calibrated_revenue.mean():.0f}")
    print(f"oracle (correct forecast from day one)  : {result.oracle_revenue.mean():.0f}")
    print(f"revenue lost to wrong forecast   : {result.revenue_lost_to_wrong_forecast:.0f}")
    print(f"revenue recovered by calibration : {result.revenue_recovered_by_calibration:.0f}")
    print(f"recovery fraction: {result.recovery_fraction_pct:.1f}%")

    return {
        "static": result.static_revenue.mean(),
        "calibrated": result.calibrated_revenue.mean(),
        "oracle": result.oracle_revenue.mean(),
        "recovery_pct": result.recovery_fraction_pct,
    }


def run_ancillary_experiment() -> dict:
    section("7. Ancillary fee optimisation by fare class")
    scenario = Scenario()
    sim_settings = SimulationSettings()
    grid = np.array(sim_settings.ancillary_price_grid)
    days_out = 45

    rows = []
    for i, cls in enumerate(scenario.fare_classes):
        r = ancillary.optimal_price(grid, i, scenario.n_classes, days_out=days_out, horizon=scenario.horizon_days)
        rows.append({"class": cls, "optimal_price": r.optimal_price, "expected_revenue": r.optimal_expected_revenue})
        print(f"  {cls}: optimal fee={r.optimal_price:6.1f}  expected revenue per passenger={r.optimal_expected_revenue:6.2f}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, cls in enumerate(scenario.fare_classes):
        r = ancillary.optimal_price(grid, i, scenario.n_classes, days_out=days_out, horizon=scenario.horizon_days)
        ax.plot(grid, r.expected_revenue_curve, label=cls)
    ax.set_xlabel("Ancillary fee")
    ax.set_ylabel("Expected revenue per passenger")
    ax.set_title(f"Ancillary fee optimisation by fare class (at {days_out} days out)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ancillary_fee_by_class.png", dpi=150)
    plt.close(fig)
    print(f"saved {FIGURES_DIR / 'ancillary_fee_by_class.png'}")

    return {"rows": rows}


def main() -> None:
    print(f"Running full experiment suite. seed={SEED}, n_departures={N_DEPARTURES}")
    run_emsr_reference_check()
    run_three_regime_lift_table()
    run_lift_vs_demand_ratio_sweep()
    run_overbooking_experiment()
    run_network_experiment()
    run_calibration_experiment()
    run_ancillary_experiment()
    section("Done")
    print(f"Figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
