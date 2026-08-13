# Airline Revenue Management Engine

An aircraft's seats become worthless the instant it departs. Passengers arrive over a 90-day
booking window, cheap-fare buyers early and expensive-fare buyers late, and the airline must
decide — in real time, without knowing who's still coming — how many cheap seats to sell today
versus how many to hold back for tomorrow's expensive buyer. Sell too many cheap seats and a
high-fare passenger finds nothing left (**dilution**); hold back too many and the aircraft departs
with empty seats that would have sold (**spoilage**). This project builds and simulates a
single-flight revenue management engine — EMSR-b protection levels, overbooking, a two-leg network
LP, in-horizon demand re-forecasting, and ancillary fee pricing — to quantify that trade-off.

**All demand figures in this project are synthetic** — a Gaussian booking-curve model calibrated
by hand to be directionally realistic, not fit to any real airline's booking data.

## Install and run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Regenerate every number and figure in this README and `docs/memo.md`:

```bash
python scripts/run_experiments.py
```

Run the test suite:

```bash
pytest
```

Launch the interactive demo:

```bash
streamlit run app/streamlit_app.py
```

> **LP solver setup:** `network.py` needs a working linear programming solver. It tries, in order,
> (1) PuLP's bundled CBC binary — works out of the box on Linux, Windows, and Intel macOS, (2) a
> system `cbc` on `PATH`, and (3) any other PuLP-registered solver it finds — verifying each by
> actually solving a trivial problem, not just checking the binary exists. **On Apple Silicon
> macOS**, PuLP's bundled CBC binary is built for the wrong CPU architecture and step (1) always
> fails, so you need step (2): `brew install cbc`. If none of the three resolve, `select_solver()`
> raises a `RuntimeError` listing exactly what was tried and how to fix it.

## Headline finding: revenue lift vs. demand-to-capacity ratio

![Revenue lift vs demand-to-capacity ratio](docs/figures/lift_vs_demand_ratio.png)

This is the central result of the project. EMSR-b protection is not universally good — it only
pays off once demand exceeds capacity by enough that protecting a seat has a realistic chance of
selling it to someone else. Below that crossover point (**demand ÷ capacity ≈ 1.03** in this
scenario), a protected seat usually just flies empty, and first-come-first-served outperforms
EMSR-b.

## Three-regime results table

Reproduced by `scripts/run_experiments.py` (seed 0, 800 simulated departures per row, common
random numbers between policies, 90% confidence interval via bootstrap):

| Total mean demand | FCFS revenue | EMSR-b revenue | Lift | 90% CI |
|---:|---:|---:|---:|---:|
| 166 | 37,361 | 36,460 | **−2.4%** | [−2.8%, −2.0%] |
| 196 (baseline) | 38,813 | 39,723 | **+2.3%** | [+1.6%, +3.1%] |
| 238 | 37,158 | 42,892 | **+15.4%** | [+14.3%, +16.6%] |

**The negative result at 166 total demand is correct, not a bug.** When demand sits below
capacity, revenue management destroys value: a seat "protected" for a high-fare passenger who
never materializes simply departs empty, while first-come-first-served would have sold it to
whoever showed up first. EMSR-b only earns its keep once demand presses against the aircraft's
capacity.

## In-horizon calibration recovery

Airlines rarely start a booking horizon with a perfectly correct demand forecast. This experiment
deliberately overstates the initial forecast by 30% (an over-hyped new-route-style forecast, which
causes EMSR-b to over-protect and spoil seats), then compares three policies over 800 simulated
departures, all seeing identical realised demand and booking order:

| Policy | Revenue |
|---|---:|
| Static (wrong forecast, never updated) | 36,984 |
| Calibrated (re-forecasts at days 60/45/30/15 out) | 37,738 |
| Oracle (correct forecast from day one) | 39,665 |

The wrong forecast costs **2,680** in revenue relative to the oracle. Periodically re-forecasting
from bookings-to-date and recomputing protection levels recovers **754** of that, or **28.1%** of
the loss — without ever being told the forecast was wrong, purely from watching how bookings
actually arrived.

## Network LP vs. greedy baseline: displacement cost

A two-leg network (BLR→DEL, DEL→BOM) with two local itineraries and one BLR→BOM connection,
deliberately constructed so the connection's single-ticket fare (260) is *higher* than either
local fare alone, but *lower* than the two locals combined (200 + 180 = 380):

| Method | Allocation (local·local·connection) | Revenue |
|---|---|---:|
| Network LP | 80, 80, 20 | 35,600 |
| Greedy (fare-descending, ignores leg usage) | 40, 40, 60 | 30,800 |

Greedy fills the connection first because it has the single highest fare, then discovers both legs
are short of capacity for the locals it should have prioritised. The LP sees the whole network at
once: **4,800 (+15.6%)** more revenue than greedy, purely from accounting for shared leg capacity.
The gap is the connection's **displacement cost** — what it costs the network, per booking, to let
a connecting passenger consume capacity on two legs instead of one.

## Ancillary fee personalisation

Optimal checked-bag fee by fare class at 45 days before departure (logistic willingness-to-pay,
shifted by class price-sensitivity and booking urgency):

| Class | Optimal fee | Expected revenue/passenger |
|---|---:|---:|
| Y | 40.0 | 24.43 |
| B | 35.0 | 21.95 |
| M | 30.0 | 19.02 |
| Q | 25.0 | 15.80 |

Discount-class passengers are modelled as more price-sensitive, so the revenue-maximising fee is
lower for them even though a flat fee across all classes would leave money on the table at both
ends.

## Repository structure

```
src/           core modules (config, demand, emsr, overbooking, network, simulate, calibrate, ancillary)
app/           Streamlit demo
tests/         pytest suite
scripts/       run_experiments.py — regenerates every number/figure in this README and the memo
docs/          memo.md and figures/
```

See `docs/memo.md` for the full analyst-facing write-up: approach, assumptions, limitations, and
what would need to change to run this on real booking data.
