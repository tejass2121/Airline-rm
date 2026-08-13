# Revenue Management Engine — Analyst Memo

*Draft for review. All figures below come from `python scripts/run_experiments.py` (seed 0, 800
simulated departures per experiment) and are reproducible exactly by re-running that script.*

## 1. Problem

An aircraft has a fixed number of seats that become worthless the moment it departs, so every
empty seat at wheels-up is revenue permanently lost — this is what makes airline inventory a
*perishable* good, unlike a warehouse of physical stock that can simply wait for the next buyer.
Passengers book over a multi-month window, with price-sensitive leisure travellers typically
booking early and price-insensitive business travellers booking late, which means the airline must
decide whether to accept today's low-fare request without knowing whether a higher-fare request
for that same seat is still coming. Get this wrong in one direction and seats depart empty
(**spoilage**); get it wrong in the other and a high-fare passenger buys down into a cheap seat
that was never protected (**dilution**) — this memo quantifies that trade-off and the tools built
to manage it.

## 2. Approach

The engine has four layers, each addressing a different piece of the same trade-off:

- **EMSR-b (Belobaba)** computes how many seats to *protect* for higher fare classes against a
  lower one opening beneath them. It aggregates all higher classes into one pseudo-class (mean
  `Σμᵢ`, std `√Σσᵢ²`, revenue-weighted average fare `f̄ = Σ(fᵢμᵢ)/Σμᵢ`) and sets the protection
  level so the probability that combined higher-class demand exceeds it matches the price ratio
  with the class below:

  `y_j = μ_agg + z·σ_agg`, where `z = Φ⁻¹(1 − f_{j+1}/f̄)`

- **Overbooking** sells more tickets than seats to counteract no-shows, choosing the authorisation
  level that minimises expected spoilage cost plus expected denied-boarding cost, computed exactly
  from the binomial distribution of how many booked passengers actually show up.
- **Network LP** extends single-leg protection to a connecting itinerary: a linear program
  allocates capacity across two legs to maximise total network revenue, and its dual (shadow)
  prices — **bid prices** — are the marginal value of one more seat on each leg.
- **Calibration** re-forecasts demand mid-horizon by comparing bookings-to-date against what the
  booking curve predicted, blending the new signal into the forecast with a weight that shifts
  toward the new data as the horizon elapses and the signal gets less noisy.

## 3. Assumptions

Being exhaustive, since every one of these is a place real behaviour would diverge from the model:

- Demand is entirely synthetic: a hand-specified Gaussian booking curve, not fit to any airline's
  actual booking history.
- Each fare class's demand is drawn **independently** — no passenger who finds Q closed considers
  buying up into M (no buy-down modelling in the core simulation).
- Class-level demand is approximated as **normally distributed**, per EMSR-b's standard formulation;
  real demand is closer to Poisson/negative-binomial and can't go negative, which the normal
  approximation handles only by clamping.
- **No competitor response** — fares and availability are fixed; a real market would see rivals
  react to a sold-out low fare class.
- **No group bookings** — every passenger is a single seat request, never a block.
- **No cancellations mid-horizon** — once booked, a seat stays booked until the no-show/show
  outcome on departure day (overbooking is modelled; cancellations are not).
- Single departure date, single flight, single cabin — no multi-flight network beyond the
  two-leg LP illustration, and no day-of-week or seasonality effects.
- The network LP scenario (three itineraries, two legs) is illustrative, not a real route network.
- Ancillary willingness-to-pay is a stylised logistic curve, not fit to purchase data.

## 4. Results

**Three-regime lift table** (FCFS vs. EMSR-b, 800 simulated departures per row, 90% bootstrap CI):

| Total mean demand | FCFS revenue | EMSR-b revenue | Lift | 90% CI |
|---:|---:|---:|---:|---:|
| 166 | 37,361 | 36,460 | **−2.4%** | [−2.8%, −2.0%] |
| 196 (baseline) | 38,813 | 39,723 | **+2.3%** | [+1.6%, +3.1%] |
| 238 | 37,158 | 42,892 | **+15.4%** | [+14.3%, +16.6%] |

**Demand-ratio crossover:** sweeping demand-to-capacity ratio from 0.6 to 1.6 (see
`docs/figures/lift_vs_demand_ratio.png`), lift crosses from negative to positive at
**demand ÷ capacity ≈ 1.03**. Below that point, EMSR-b measurably *loses* to FCFS because protected
seats have nowhere near enough excess demand to fill; above it, protection pays off increasingly
as excess demand grows.

**Calibration recovery:** under a demand forecast deliberately overstated by 30% at the start of
the horizon, static EMSR-b (never updated) earns 36,984 versus an oracle (correct forecast from
day one) at 39,665 — a loss of 2,680. Recalibrating at 60/45/30/15 days before departure recovers
754 of that, or **28.1%**, using only observed bookings-to-date.

**LP vs. greedy displacement gap:** on the two-leg BLR-DEL-BOM network, the LP allocates
80/80/20 seats (local/local/connection) for 35,600 in revenue; a fare-descending greedy baseline
allocates 40/40/60 for 30,800. The **4,800 (+15.6%)** gap is the cost of ignoring that the
connecting itinerary consumes capacity on two legs at once.

## 5. Limitations

- **Class independence is false, and this makes the model conservative.** Real passengers buy
  down when a preferred class is closed; the simulation here treats a closed class as pure spill
  (lost demand) rather than demand shifting to another open class. Since buy-down effectively adds
  more low-fare demand than modelled, this means the simulation likely *understates* the true value
  of protection — real EMSR-b gains in practice may exceed what's shown here.
- **Single departure date.** No seasonality, day-of-week effects, or portfolio-level effects across
  multiple flights sharing a market.
- **No mid-horizon cancellations.** Only no-shows on departure day are modelled; a real airline
  also sees cancellations throughout the horizon, which free up inventory unpredictably.
- EMSR-b itself is a heuristic, not a provably optimal control — at very high demand-to-capacity
  ratios it can over-protect relative to what a full dynamic program would choose (visible in the
  calibration experiment's design notes in `src/calibrate.py`).

## 6. With real data

To move this from a synthetic demo to something deployable: fit arrival-rate curves per
market and day-of-week from historical booking (DBD) data rather than the hand-specified Gaussian
curve here; validate the fitted booking curve and protection levels against held-out departures
(train on past seasons, test on a recent one) rather than only simulating against the same
generative model used to fit it; and calibrate the overbooking no-show rate and denied-boarding
cost from actual show-up and IDB (involuntary denied boarding) records instead of the single
flat rate used throughout this project.
