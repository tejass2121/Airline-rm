"""Network revenue management: allocating capacity across a connecting itinerary.

A single-leg EMSR model treats every flight as an island, but a passenger
flying BLR → DEL → BOM consumes capacity on *two* legs for one ticket. Fare
class alone can't tell you whether to accept that booking — a connecting
itinerary can carry a higher fare than either local leg on its own and still
be a poor use of capacity, because it displaces two potential local sales
(one per leg) for the price of one.

This module solves that trade-off exactly with a linear program over a
small network: two legs (BLR→DEL, DEL→BOM), three itineraries (the two
locals plus the BLR→BOM connection). The LP's dual variables on the leg
capacity constraints are **bid prices** — the marginal revenue value of one
more seat on that leg — which is the network generalisation of a booking
limit: accept an itinerary only if its fare exceeds the sum of the bid
prices of every leg it uses.

A **greedy baseline** — allocate demand fare-descending, leg capacity be
damned — is included deliberately to demonstrate why this matters. Greedy
looks at the connection's fare in isolation, sees it is the single highest
number, and fills it first; only afterwards does it discover both legs are
short of capacity for the locals it should have prioritised. The LP sees
the whole network at once and won't make that mistake. The revenue gap
between the two is the **displacement cost** of ignoring network effects.
"""

from __future__ import annotations

import functools
import shutil
from dataclasses import dataclass

import numpy as np
import pulp


def _solves_trivial_problem(solver: pulp.LpSolver) -> bool:
    """Actually run `solver` on a one-variable LP to confirm the binary works.

    PuLP's own `listSolvers(onlyAvailable=True)` only checks that a solver's
    executable *file exists*, not that it runs — on Apple Silicon macOS the
    bundled CBC binary exists but is built for the wrong CPU architecture
    and crashes at solve time. The only reliable check is to solve something
    and see whether it reports optimal.
    """
    try:
        problem = pulp.LpProblem("solver_check", pulp.LpMaximize)
        x = pulp.LpVariable("x", lowBound=0, upBound=1)
        problem += x
        problem.solve(solver)
        return pulp.LpStatus[problem.status] == "Optimal"
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def select_solver() -> pulp.LpSolver:
    """Pick a working LP solver, trying progressively less-preferred options.

    Layered fallback, each one verified by actually solving a trivial
    problem rather than merely being importable or "listed as available":

    1. PuLP's bundled CBC (`PULP_CBC_CMD`) — zero setup, works out of the box
       on Linux, Windows, and Intel macOS.
    2. A system `cbc` binary on `PATH` (e.g. `brew install cbc`,
       `apt install coinor-cbc`) — needed on Apple Silicon macOS, where the
       bundled binary is the wrong architecture.
    3. Any other solver PuLP has registered and reports available
       (GLPK, HiGHS, a commercial solver, etc.), in case CBC isn't
       installable at all in this environment.

    Raises `RuntimeError` with actionable install instructions if none of
    the above actually solve a problem. Cached after the first successful
    resolution so repeated LP solves in one process don't re-probe.
    """
    attempts: list[str] = []

    bundled = pulp.PULP_CBC_CMD(msg=False)
    if _solves_trivial_problem(bundled):
        return bundled
    attempts.append("bundled CBC (PULP_CBC_CMD): did not solve a trivial test problem")

    system_cbc = shutil.which("cbc")
    if system_cbc:
        path_cbc = pulp.COIN_CMD(path=system_cbc, msg=False)
        if _solves_trivial_problem(path_cbc):
            return path_cbc
        attempts.append(f"system cbc on PATH ({system_cbc}): did not solve a trivial test problem")
    else:
        attempts.append("system cbc on PATH: no `cbc` executable found")

    for name in pulp.listSolvers(onlyAvailable=True):
        if name in ("PULP_CBC_CMD", "COIN_CMD"):
            continue  # already tried above
        try:
            other = pulp.getSolver(name, msg=False)
        except TypeError:
            other = pulp.getSolver(name)
        except Exception as exc:
            attempts.append(f"{name}: could not construct ({exc})")
            continue
        if _solves_trivial_problem(other):
            return other
        attempts.append(f"{name}: did not solve a trivial test problem")

    raise RuntimeError(
        "No working LP solver found for src/network.py. Tried, in order:\n  - "
        + "\n  - ".join(attempts)
        + "\n\nFix: install a CBC binary and ensure it's on PATH, e.g.:\n"
        "  macOS:            brew install cbc\n"
        "  Debian/Ubuntu:    apt install coinor-cbc\n"
        "  conda (any OS):   conda install -c conda-forge coincbc\n"
        "  Windows:          download a CBC release from "
        "https://github.com/coin-or/Cbc/releases and add it to PATH\n"
        "Any other PuLP-supported solver (GLPK, HiGHS, ...) on PATH will also work."
    )


@dataclass
class NetworkScenario:
    """A small network: itineraries, the legs they consume, and capacity per leg."""

    leg_names: tuple[str, ...]
    leg_capacities: tuple[int, ...]
    itinerary_names: tuple[str, ...]
    fares: tuple[float, ...]
    demands: tuple[float, ...]
    # leg_usage[i][l] = 1 if itinerary i uses leg l, else 0.
    leg_usage: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        n_itin = len(self.itinerary_names)
        n_legs = len(self.leg_names)
        if not (len(self.fares) == len(self.demands) == n_itin):
            raise ValueError("fares and demands must match itinerary_names in length")
        if len(self.leg_usage) != n_itin or any(len(row) != n_legs for row in self.leg_usage):
            raise ValueError("leg_usage must be an (n_itineraries x n_legs) matrix")


@dataclass
class AllocationResult:
    """Seats allocated to each itinerary, total revenue, and (for the LP) bid prices."""

    allocation: np.ndarray
    revenue: float
    bid_prices: np.ndarray | None = None


def default_two_leg_scenario() -> NetworkScenario:
    """BLR-DEL-BOM network, constructed so the connection looks attractive per
    booking but is a poor use of shared leg capacity.

    The connection (BLR-BOM) fare (260) is deliberately set below the sum of
    the two local fares (200 + 180 = 380): serving one connecting passenger
    costs the network the capacity to serve one BLR-DEL and one DEL-BOM
    passenger, for less combined revenue. A fare-sorted greedy baseline
    can't see that — it only sees 260 is the single largest number and fills
    the connection first.
    """
    return NetworkScenario(
        leg_names=("BLR-DEL", "DEL-BOM"),
        leg_capacities=(100, 100),
        itinerary_names=("BLR-DEL (local)", "DEL-BOM (local)", "BLR-BOM (connection)"),
        fares=(200.0, 180.0, 260.0),
        demands=(80.0, 80.0, 60.0),
        leg_usage=((1, 0), (0, 1), (1, 1)),
    )


def solve_network_lp(scenario: NetworkScenario) -> AllocationResult:
    """Maximise network revenue subject to leg capacity and itinerary demand caps.

    Returns the optimal allocation, the objective value, and the shadow
    price (bid price) on each leg's capacity constraint — PuLP exposes this
    directly as `constraint.pi` once the problem is solved.
    """
    n_itin = len(scenario.itinerary_names)
    n_legs = len(scenario.leg_names)

    problem = pulp.LpProblem("network_revenue_max", pulp.LpMaximize)
    x = [
        pulp.LpVariable(f"x_{i}", lowBound=0, upBound=scenario.demands[i])
        for i in range(n_itin)
    ]
    problem += pulp.lpSum(scenario.fares[i] * x[i] for i in range(n_itin))

    leg_constraints = []
    for leg in range(n_legs):
        constraint = pulp.lpSum(
            x[i] for i in range(n_itin) if scenario.leg_usage[i][leg] == 1
        ) <= scenario.leg_capacities[leg]
        problem.addConstraint(constraint, name=f"leg_{scenario.leg_names[leg]}")
        leg_constraints.append(constraint)

    problem.solve(select_solver())

    allocation = np.array([pulp.value(var) for var in x])
    revenue = float(pulp.value(problem.objective))
    bid_prices = np.array([constraint.pi for constraint in leg_constraints])

    return AllocationResult(allocation=allocation, revenue=revenue, bid_prices=bid_prices)


def greedy_allocation(scenario: NetworkScenario) -> AllocationResult:
    """Naive baseline: fill itineraries fare-descending, oblivious to shared leg capacity.

    Each itinerary gets as much demand as the *currently remaining* capacity
    on every leg it uses allows, processed strictly in fare order. This
    never looks ahead to see whether a later, lower-fare itinerary would
    have made better use of that same capacity.
    """
    n_itin = len(scenario.itinerary_names)
    remaining_capacity = np.array(scenario.leg_capacities, dtype=float)
    allocation = np.zeros(n_itin)

    order = sorted(range(n_itin), key=lambda i: scenario.fares[i], reverse=True)
    for i in order:
        legs_used = [leg for leg in range(len(scenario.leg_names)) if scenario.leg_usage[i][leg] == 1]
        max_by_capacity = min(remaining_capacity[leg] for leg in legs_used)
        seats = min(scenario.demands[i], max_by_capacity)
        allocation[i] = seats
        for leg in legs_used:
            remaining_capacity[leg] -= seats

    revenue = float((allocation * np.array(scenario.fares)).sum())
    return AllocationResult(allocation=allocation, revenue=revenue, bid_prices=None)
