# Race Strategy Tool

A tyre strategy tool for single-seater racing. A PySide6 GUI sits on a Python
strategy engine that finds the fastest combination of tyre compounds, stint
lengths and pit stops for a race, given a tyre wear model and the weather. A
Monte Carlo layer then shows how that strategy holds up when wear, pace and
pit stops are random, and a FastF1 panel can fit the model from a real
session.

## Features

- **Strategy optimiser.** A dynamic programming search over compound, stint
  length and number of stops. It minimises total race time within a maximum
  stop count and, on dry races, can enforce the rule that two different
  compounds must be used.
- **Tyre model.** Linear wear per lap, plus a quadratic penalty for every lap
  past a compound's rated life. Weather and track temperature scale the wear
  rate. A flat 25 s per lap penalty applies to slicks in the wet and to wet
  tyres on a dry track.
- **GUI inputs.** Race distance, average lap time, pit stop loss, weather,
  track temperature multiplier, maximum stops, and an editable compound table
  (pace delta, wear rate, tyre life, cliff factor, wet suitability).
- **Results.** A ranked table of the best strategies, a lap time chart for
  the best one with pit stops marked, and a bar chart of the top few against
  the best.
- **Monte Carlo simulation.** Re-runs a chosen strategy thousands of times
  with random tyre wear, lap-to-lap noise and pit stop time. It gives a
  distribution of race times, the probability that the best strategy beats
  the runner-up, and an undercut calculator.
- **FastF1 calibration.** Fits base lap time, pit stop loss, compound pace,
  wear rate, tyre life and the Monte Carlo spreads from a real session's
  lap data.

## How the optimiser works

The race is a sequence of stints, each on a fresh tyre of one compound. The
optimiser fills a table:

```
dp[lap][compound_mask][stops] = minimum cumulative race time
```

- `lap` is the number of laps completed
- `compound_mask` is a bitmask of the compounds used so far, which the
  two-compound rule needs
- `stops` is the number of pit stops made, capped at the configured maximum

From each reachable state it tries every compound and every stint length, and
keeps the cheapest route to each later state. It then takes the finishing
states that satisfy the compound rule and the stop cap, sorts them by time,
and backtracks to recover the stint plans. With 3 to 5 compounds and up to 5
stops, a race of tens of laps runs in under a second.

A stint can run at most 15 laps past its compound's `tyre_life`
(`MAX_LAPS_PAST_CLIFF` in `strategy/optimizer.py`). With the default cliff
factors, a lap 15 past the cliff costs over 20 s more than a fresh-tyre lap,
about the cost of a pit stop, so longer stints are not expected to win. If you
set a cliff factor close to 0, raise this limit.

## Monte Carlo layer

`simulate_strategy` runs a fixed stint plan `n_sims` times. Each run draws:

- a wear rate and a cliff lap for every stint (`CompoundUncertainty`), so one
  tyre can wear faster or fall off earlier than another of the same compound
- lap time noise for every lap (`RaceUncertainty.lap_time_noise_std`)
- a pit stop time for every stop (`RaceUncertainty.pit_stop_std`)

With every standard deviation at 0 it returns the same total as the
deterministic model in `degradation.py`. `tests/test_monte_carlo.py` checks
this.

`compare_strategies` simulates two strategies with independent draws and
reports the fraction of runs where the first has the lower total time.

`undercut_probability` models one undercut. The attacker pits now and runs a
window of laps on fresh tyres. The defender stays out one more lap on the old
tyre, then pits. The undercut works in a run if the defender loses more time
over the window than the gap between the cars.

Each lap is computed for all simulations at once with numpy, so the Python
loops run over laps and stints, not over simulations.

The approach follows the idea in Heilmeier et al. (2020), replacing fixed
parameters with distributions and simulating the race many times. This is a
much smaller model than theirs. It simulates one car at a time, with no
safety cars, retirements or overtaking, and the undercut calculator treats
the two cars independently.

Reference: Heilmeier, A., Graf, M., Betz, J. and Lienkamp, M. (2020)
'Application of Monte Carlo Methods to Consider Probabilistic Effects in a
Race Simulation for Circuit Motorsport', *Applied Sciences*, 10(12), 4229.

## Calibration (FastF1)

The "Calibrate From Real FastF1 Data" panel takes a year, an event and a
session type (race by default) and fits the following.

**Pace and wear.** One least-squares regression over every compound in the
session:

```
lap_time = compound_pace[c] + fuel_slope * lap_number + wear_rate[c] * tyre_age + noise
```

The fuel slope is shared by all compounds. Fitting each compound alone would
push the fuel effect into its wear rate. A compound used mostly late in the
race would look like it wears less than it does, because the car was getting
lighter over those laps.

**Pit stop loss.** For each stop, the in-lap time minus the driver's median
clean lap, plus the out-lap time minus the same median. The panel uses the
mean over all stops in the session. Losses of 120 s or more are discarded as
penalties, red flags or data errors.

**Tyre life and cliff spread.** For each compound, the 90th percentile and the
standard deviation of the longest tyre age each driver reached in each stint.

**Cliff factor.** Fitted from laps past that tyre life when there are at least
10 of them. Otherwise the default of 0.15 is used. The Bahrain 2023 fixture
has too few laps past the cliff, so its cliff factors are defaults.

**Monte Carlo spreads.** `wear_rate_std` is the standard error of the fitted
wear rate. `lap_time_noise_std` is the standard deviation of the regression
residuals. `SessionCalibration.to_uncertainty()` packages them for the Monte
Carlo layer.

**Outliers.** One bad lap (traffic, a lock-up) pulls a linear fit hard when a
compound has few laps. The fit is run once, laps with residuals beyond 3
standard deviations are dropped, and it is run again. This is skipped if it
would drop more than 20% of the laps.

**Confidence.** A compound with fewer than 20 clean laps is dropped. A compound
with fewer than 30 laps, a tyre age range under 6 laps, or laps from a single
stint is kept but flagged low confidence, and the GUI names it in the status
line. These rules came from the Bahrain 2023 race, where 8 laps from one
Medium stint gave a wear rate about three times the Soft and Hard values.

`base_lap_time` is the fitted pace of the fastest compound at tyre age 0 and
lap number 0. Because the fuel slope is negative, it is higher than the lap
times drivers actually set. The deterministic model has no fuel term, so treat
it as a reference level and not as a measured lap time.

### Data and tests

`tests/fixtures/bahrain_2023_race_laps.pkl` holds laps for 5 drivers from the
2023 Bahrain Grand Prix, so the calibration tests run without network access.
The data comes from the F1 live timing feed through FastF1. Formula 1 timing
data is not covered by this project's code licence. Check the terms for your
use before redistributing it, or delete the fixture and the tests that depend
on it. `scripts/build_bahrain_fixture.py` rebuilds it.

`tests/test_calibration.py` also fits synthetic laps with known parameters and
checks that the regression recovers them. That test is what shows the fit
separates fuel from wear, which the real data cannot show on its own.

FastF1 caches downloads under `.fastf1_cache/`, which git ignores.

### Caveats

- FastF1 matches event names loosely, so a typo can resolve to a different
  event without an error. Check the lap and stop counts in the status line
  after a fetch.
- Practice sessions work, but their pit stops are setup runs, so the pit stop
  loss means little. Use `R` or `S` for pit stop figures.

## Project structure

```
strategy/
    models.py             TyreCompound, RaceConditions, Stint, StrategyResult
    degradation.py        deterministic lap time model
    optimizer.py          dynamic programming strategy search
    uncertainty.py        standard deviations for the Monte Carlo layer
    monte_carlo.py        simulate_strategy, compare_strategies, undercut_probability
calibration/
    fastf1_loader.py      fetches a FastF1 session and filters its laps
    fit.py                fits TyreCompound and RaceUncertainty from lap data
gui/
    fastf1_panel.py       session fetch controls, fetch runs on a QThread
    input_panel.py        race parameters and compound table
    widgets.py            compound table, results table, matplotlib canvas
    monte_carlo_panel.py  risk profile, win probability, undercut calculator
    main_window.py        runs the optimiser and shows the results
scripts/
    build_bahrain_fixture.py  rebuilds the test fixture from FastF1
tests/                    pytest suite
    fixtures/             trimmed FastF1 data for the calibration tests
main.py                   entry point
```

## Setup

Python 3.10 or later.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`.

## Run

```powershell
python main.py
```

## Test

```powershell
pytest
```

The tests need no network access.

## Limitations and possible extensions

- The default compound values are illustrative. Use the FastF1 panel, or type
  in your own figures, for a specific track.
- Safety cars and virtual safety cars are not modelled. They could enter as a
  chance of a reduced `pit_stop_loss` in each stint.
- The fuel slope is fitted during calibration but the strategy model does not
  use it. It could be added as a per-lap term in
  `degradation.effective_lap_time`.
- The Monte Carlo layer simulates cars in isolation. Traffic and track
  position are not modelled.
