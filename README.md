# Race Strategy Tool

A single-seater race strategy tool: a PySide6 GUI over a Python strategy
engine that computes the optimal tyre strategy (compound choice, stint
lengths, number of pit stops) for a given race distance, tyre wear model,
and weather conditions.

## Features

- **Strategy optimizer** — dynamic programming search over stint length,
  compound choice and pit stop count, minimising total race time subject to
  a configurable max stop count and (optionally) the mandatory two-compound
  rule for dry races.
- **Tyre degradation model** — linear wear per lap plus a quadratic "cliff"
  penalty once a tyre exceeds its rated life, with a weather-based wear
  multiplier and a lap time penalty for running the wrong compound for the
  conditions (slicks in the wet, wets on a dry track).
- **GUI** — editable inputs for race distance, average lap time, pit stop
  loss, weather, track temperature, max stops, and a full tyre compound
  table (add/remove compounds, edit pace delta / wear rate / tyre life /
  cliff severity per compound).
- **Results** — a ranked table of the top candidate strategies, a lap time
  chart for the optimal strategy (with pit stops marked), and a bar chart
  comparing the top strategies by time delta to the optimum.
- **Monte Carlo simulation** — takes a fixed strategy from the optimizer and
  re-runs it thousands of times with tyre wear, driver pace and pit stop
  execution drawn from probability distributions instead of fixed values,
  following Heilmeier et al. (2020). Produces a distribution of race
  outcomes (not just a point estimate), a win-probability comparison
  between the top two strategies, and an undercut calculator that estimates
  the probability an early pit stop jumps a car ahead of a rival who stays
  out.
- **FastF1 calibration** — fetches a real F1 session's lap-by-lap data and
  fits base lap time, pit stop loss, tyre compound pace/wear/tyre life,
  and the Monte Carlo uncertainty parameters from it, instead of the
  illustrative defaults. One multiple regression separates tyre
  degradation from the race's fuel-burn trend so the two aren't conflated,
  and every compound fit is flagged low-confidence when its sample is too
  thin to trust — see the Calibration section below.

## How the optimizer works

The race is modelled as a sequence of stints, each on a fresh tyre of some
compound. The optimizer runs a DP over:

```
dp[lap][compound_mask][stops] = minimum cumulative race time
```

- `lap` — laps completed
- `compound_mask` — bitmask of which compounds have been used at least once
  (needed to enforce the mandatory two-compound rule)
- `stops` — pit stops made so far, capped at the configured max

For every reachable state, the DP tries every (compound, stint length)
combination and keeps the cheapest way to reach each subsequent state.
Backtracking from the finishing states that satisfy the compound rule and
stop-count cap gives the ranked strategy list. Runtime is well under a
second for realistic race distances (tens of laps, 3-5 compounds, up to 5
stops).

## Monte Carlo layer

`simulate_strategy` re-runs a fixed stint plan `n_sims` times, redrawing on
every simulation:

- wear rate and cliff onset per stint (`CompoundUncertainty`) — a tyre that
  runs hotter/greener degrades faster or falls off the cliff sooner, and
  not every tyre of the same compound behaves identically
- lap time noise per lap (`RaceUncertainty.lap_time_noise_std`) — driver
  and track variability on top of the degradation model
- pit stop execution time per stop (`RaceUncertainty.pit_stop_std`)

With every std dev set to 0 it reduces exactly to the deterministic model
in `degradation.py` (see `tests/test_monte_carlo.py`), so the two engines
are guaranteed to agree at the point estimate.

`compare_strategies` runs two strategies through independent draws and
reports how often one beats the other on total time — a genuine win
probability, not just a comparison of means.

`undercut_probability` models the classic "undercut": the attacker pits
now and pushes on a fresh tyre for a settling window; the defender stays
out one more lap on the ageing tyre before pitting into their own fresh
tyre. The undercut succeeds in a simulation if the time the defender loses
over that window exceeds the attacker's starting gap.

All three are vectorised with numpy — one array operation per lap across
all simulations, not a Python loop per simulation.

## Calibration (FastF1)

The "Calibrate From Real FastF1 Data" panel at the top of the GUI fetches a
session (year, event, session type — defaults to the race) and fits:

- **base lap time & per-compound pace/wear** — one combined least-squares
  regression across every compound present:

  ```
  lap_time = compound_pace[c] + fuel_slope * lap_number + wear_rate[c] * tyre_age + noise
  ```

  Fitting every compound together with a single shared fuel-burn slope
  matters: fitting wear_rate per compound in isolation would let the
  fuel-burn trend (laps get quicker as the car gets lighter) leak into it —
  a compound that happened to run mostly in the second half of the race
  would look like it degrades less than it really does, just because fuel
  effect was working in its favour over that window.
- **pit stop loss** — the in-lap and out-lap time penalty relative to each
  driver's own median clean lap, summed, averaged across every stop in the
  session.
- **tyre life & cliff onset variability** — the 90th percentile (and std
  dev) of the longest tyre age drivers actually ran each compound to,
  across every stint in the session.
- **Monte Carlo uncertainty** — `wear_rate_std` comes directly from the
  regression's own coefficient standard error (`SessionCalibration.to_uncertainty()`),
  not a guess; `lap_time_noise_std` is the regression's residual std.

A single anomalous lap (traffic, a lock-up) has outsized leverage on a
linear fit when a compound's sample is small, so the fit is run once,
laps with residuals beyond 3 std devs are dropped, and it's refit on the
trimmed set. Compounds are still flagged **low-confidence** when the
sample is thin (too few laps, too narrow an observed tyre-age range so the
pace intercept is a long extrapolation back to age 0, or laps from only
one stint) — this happened in practice on 2023 Bahrain, where 8 laps from
a single Medium stint produced a wear rate 3x the fitted Soft/Hard values
before the confidence gates were added (see `tests/test_calibration.py`).
Below `MIN_LAPS_PER_COMPOUND` (20) a compound is dropped from the fit
entirely rather than kept and flagged.

`tests/fixtures/bahrain_2023_race_laps.pkl` is a trimmed, real lap dataset
(5 drivers, 2023 Bahrain GP) checked into the repo so the calibration
tests run offline with no network dependency; `tests/test_calibration.py`
also includes a synthetic-data test with known ground-truth parameters,
which is what actually proves the regression correctly separates fuel
burn-off from tyre wear (the real-data tests can't isolate that on their
own). FastF1 caches fetched sessions locally under `.fastf1_cache/`
(gitignored) so re-running calibration on the same session doesn't re-hit
the API.

Caveats: FastF1 fuzzy-matches event names, so a typo (e.g.
`NotARealGrandPrix`) can silently resolve to an unrelated event rather
than erroring — check the status label's summary after a fetch. Fitting a
practice session works but its pit "stops" are setup runs, not race
strategy — stick to `R` (race) or `S` (sprint) for pit stop loss figures
that mean anything strategically.

## Project structure

```
strategy/
    models.py           # TyreCompound, RaceConditions, Stint, StrategyResult
    degradation.py        # deterministic lap time model
    optimizer.py           # DP strategy search
    uncertainty.py          # std-dev parameters layered on the deterministic model
    monte_carlo.py          # simulate_strategy, compare_strategies, undercut_probability
calibration/
    fastf1_loader.py       # fetches + cleans a FastF1 session's laps
    fit.py                  # fits TyreCompound / RaceUncertainty from real lap data
gui/
    fastf1_panel.py        # session fetch UI, runs the fetch on a QThread
    input_panel.py          # race parameters + compound table
    widgets.py               # compound table, results table, matplotlib canvas
    monte_carlo_panel.py     # risk profile / win probability / undercut calculator
    main_window.py           # wires input panel to optimizer, renders results
main.py                      # entry point
tests/                        # pytest unit tests for the strategy engine
    fixtures/                  # trimmed real FastF1 data for offline calibration tests
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Test

```bash
pytest
```

## Notes / possible extensions

- The tyre and race parameters are illustrative defaults, not telemetry-
  derived figures — swap in real wear rates and pit loss times from session
  data for a specific series/track.
- Safety car / VSC modelling (which changes the effective cost of a pit
  stop) isn't included — it would slot in as a probability-weighted
  reduction to `pit_stop_loss` per stint.
- Fuel-load effect on lap time isn't modelled separately from tyre
  degradation; it could be added as a per-lap time term in
  `degradation.effective_lap_time`.
