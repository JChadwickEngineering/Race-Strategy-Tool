# Race Strategy Tool

[![CI](https://github.com/JChadwickEngineering/Race-Strategy-Tool/actions/workflows/ci.yml/badge.svg)](https://github.com/JChadwickEngineering/Race-Strategy-Tool/actions/workflows/ci.yml)

A tyre strategy tool for single-seater racing. A PySide6 GUI sits on a Python
strategy engine that finds the fastest combination of tyre compounds, stint
lengths and pit stops, either for a whole race or for the laps still to run in
a race under way. A Monte Carlo layer shows how a strategy holds up when tyre
wear, pace, pit stops and safety cars are random. A FastF1 panel can fit the
model from a real session, and a backtest checks how well that fit predicts
laps it has not seen.

## Features

- **Strategy optimiser.** A dynamic programming search over compound, stint
  length and number of stops. It minimises total race time within a maximum
  stop count and, on dry races, can enforce the rule that two different
  compounds must be used.
- **Mid-race planning.** Give it the lap, the tyre on the car, the tyre's age,
  the stops made and the compounds used so far, and it plans the remaining
  laps. It decides whether to keep running the current tyre or pit now.
- **Tyre model.** Linear wear per lap, plus a quadratic penalty for every lap
  past a compound's rated life. Weather and track temperature scale the wear
  rate. A flat 25 s per lap penalty applies to slicks in the wet and to wet
  tyres on a dry track.
- **GUI inputs.** Race distance, average lap time, pit stop loss, weather,
  track temperature multiplier, maximum stops, an optional current race
  state, and an editable compound table (pace delta, wear rate, tyre life,
  cliff factor, wet suitability).
- **Results.** A ranked table of the best strategies, a lap time chart for
  the best one with pit stops marked, and a bar chart of the top few against
  the best.
- **Monte Carlo simulation.** Re-runs a chosen strategy thousands of times
  with random tyre wear, lap-to-lap noise, pit stop time and safety car or VSC
  periods. It gives a distribution of race times, the probability that the
  best strategy beats the runner-up, and an undercut calculator.
- **FastF1 calibration.** Fits base lap time, pit stop loss, compound pace,
  wear rate, tyre life and the Monte Carlo spreads from a real session's lap
  data.
- **Backtest.** Scores the fitted model on laps it was not fitted to, and
  compares the stint plans drivers ran with the model's optimum.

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

### Planning from a race state

Pass a `RaceState` to `optimize_strategy`, or tick "Plan From Current Race
State" in the GUI:

```python
state = RaceState(laps_completed=25, current_compound="Hard", tyre_age=25,
                  stops_made=1, compounds_used=("Soft",))
plans = optimize_strategy(conditions, compounds, top_n=5, state=state)
```

The table starts at that lap instead of lap 0. The first move is either to run
more laps on the current tyre, which costs no stop, or to pit now. Each
`StrategyResult` then covers only the laps still to run:

- `total_time` is the time to finish from that lap, not the whole race
- `stops` counts the stops still to come, and a pit stop made straight away
  counts as one
- the first `Stint` has a `start_age` above 0 if it continues the tyre on the
  car, and `pit_before_first_stint` is True if the plan pits at once, which
  `compound_sequence` shows as "Pit now -> ..."
- the stops already made count against `max_stops`, and the compounds already
  used count towards the two-compound rule

`tests/test_optimizer.py` checks that planning from lap 5 of the best
full-race strategy returns the same finishing time as the full-race plan.

## Monte Carlo layer

`simulate_strategy` runs a fixed stint plan `n_sims` times, lap by lap. Each
run draws:

- a wear rate and a cliff lap for every stint (`CompoundUncertainty`), so one
  tyre can wear faster or fall off earlier than another of the same compound
- lap time noise for every lap (`RaceUncertainty.lap_time_noise_std`)
- a pit stop time for every stop (`RaceUncertainty.pit_stop_std`)
- optionally, safety car and VSC periods (`SafetyCarModel`)

With every standard deviation at 0 and no safety car model it returns the same
total as the deterministic model in `degradation.py`, including for a plan made
from a race state. `tests/test_monte_carlo.py` checks both.

`compare_strategies` simulates two strategies with independent tyre and pit
stop draws and reports the fraction of runs where the first has the lower
total time. Safety car periods are shared between the two, because a safety
car comes out for the whole field.

`undercut_probability` models one undercut. The attacker pits now and runs a
window of laps on fresh tyres. The defender stays out one more lap on the old
tyre, then pits. The undercut works in a run if the defender loses more time
over the window than the gap between the cars.

Each lap is computed for all simulations at once with numpy, so the Python
loops run over laps, not over simulations.

### Safety cars and VSC

`SafetyCarModel` holds a list of `NeutralisationEvent` types. Each has a chance
per lap of starting, a duration, a lap time factor and a pit loss factor. While
one is active:

- every car runs at `base_lap_time * lap_time_factor`, with no wear term or
  lap noise
- a stop at the end of that lap costs `pit_loss_factor` times the usual loss
- a car whose planned stop is within `pit_lookahead_laps` (8 by default) pits
  at once to take the discount, and its last stint runs the laps it gave up

The defaults in `SafetyCarModel.default()` are rough assumed values for a
modern F1 race, about 0.5 safety cars and 0.4 VSC periods in 57 laps. They are
not fitted to any track. Neutralised laps still count towards tyre age, which
is conservative, and the field does not bunch up. In the GUI the rates sit in
a "Safety Cars and VSC" box on the Monte Carlo tab, which can be switched off.

A safety car adds the same slow laps to every car. It makes the risk profile of
one strategy much wider, but it mostly cancels in a comparison between two.
Use the comparison, not the spread, to choose between strategies.

The approach follows the idea in Heilmeier et al. (2020), replacing fixed
parameters with distributions and simulating the race many times. This is a
much smaller model than theirs. It simulates one car at a time, with no
retirements, traffic or overtaking, and the undercut calculator treats the two
cars independently.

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

**Base lap time.** The fitted pace of the fastest compound at tyre age 0,
moved to the fuel load of the middle lap. The pace intercept itself is at lap
number 0, about a race's worth of fuel burn-off above real lap times, and the
strategy model has no fuel term. With the shift, a modelled race total is close
to a real one. On Bahrain 2023 the backtest's mean error is under 14 s over a
race of about 5700 s.

**Pit stop loss.** For each stop, the in-lap time minus the driver's median
clean lap, plus the out-lap time minus the same median. The panel uses the
mean over all stops in the session. Losses of 120 s or more are discarded as
penalties, red flags or data errors.

**Wear spread.** `wear_rate_std`, the spread that the Monte Carlo layer draws
from, is the spread of wear rates between stints. Each stint with at least 6
clean laps over 4 or more laps of tyre age gets its own fuel-corrected slope.
Each slope is itself noisy, so the mean variance of the slope estimates is
subtracted from the variance between slopes. At least 3 stints are needed.
Otherwise the OLS standard error of the mean wear rate is used, and
`CompoundFit.wear_spread_stints` is 0.

The standard error says how well the mean wear rate is known and
shrinks as laps are added. It is not how much one tyre differs from another.
On Bahrain 2023 the standard error is 0.006 and 0.010 s per lap for Hard and
Soft, and the between-stint spread is 0.041 and 0.043 s per lap, 4 to 7 times
larger. The earlier version of this tool used the standard error and so
understated the spread of outcomes.

**Tyre life and cliff.** `tyre_life` is the 90th percentile of the longest tyre
age each driver reached in each stint. The cliff factor is fitted from laps past
that tyre life when there are at least 10 of them. Otherwise the default of
0.15 is used and `cliff_factor_fitted` is False.

**Cliff spread.** When the cliff was fitted, `cliff_onset_std` is the standard
deviation of those longest stint ages. When it was not, the data shows no cliff,
and the spread is assumed to be 10% of `tyre_life`
(`ASSUMED_CLIFF_ONSET_STD_FRACTION`). Stint lengths vary with strategy choices
as well as with the tyre, so they are a poor measure of the cliff lap unless a
cliff is actually seen. Using them anyway made the simulation penalise one-stop
strategies by roughly 40 s more than the data supports.

**Outliers.** One bad lap (traffic, a lock-up) pulls a linear fit hard when a
compound has few laps. The fit is run once, laps with residuals beyond 3
standard deviations are dropped, and it is run again. This is skipped if it
would drop more than 20% of the laps.

**Confidence.** A compound with fewer than 20 clean laps is dropped. A compound
with fewer than 30 laps, a tyre age range under 6 laps, or laps from a single
stint is kept but flagged low confidence, and the GUI names it in the status
line. These rules came from the Bahrain 2023 race, where 8 laps from one
Medium stint gave a wear rate about three times the Soft and Hard values.

Calibrating on the race you are advising on uses hindsight. It suits a
post-race review. For a decision before a race, calibrate on an earlier session
such as last year's race at the same track, as in the cross-session test below.

## Backtest

`calibration/backtest.py` and `scripts/run_backtest.py` check the fitted model
against real laps.

```powershell
python scripts/run_backtest.py 2023 Bahrain --train-year 2022
```

**Lap prediction.** `leave_one_driver_out` fits on every driver but one and
predicts the held-out driver's laps. `cross_session` fits on one session and
predicts another. Each is scored by the root mean square error (RMSE) of the
lap time prediction, against a model with no tyre wear term. The "offset
removed" figures take off each driver's mean error first, which strips out car
and driver pace that the model cannot know for an unseen driver.

**Strategy plausibility.** Each driver's real stint plan is priced with the
fitted model and compared with the model's optimum. The difference is the
plan's regret. If the model rated plans that real teams ran as far slower than
its own optimum, the model would be missing something.

**Results so far: one race.** The only race run is Bahrain 2023, with the 2022
race as the training session for the cross-session test. I tried further
races, but the F1 timing service returned HTTP 401 for sessions that were not
already cached, so these figures rest on a single race.

| Test | Model | No tyre wear term |
|---|---|---|
| Leave one driver out, 881 laps, RMSE | 0.83 s | 2.14 s |
| Same, driver offset removed | 0.57 s | 2.01 s |
| Fit on 2022, predict 2023, 889 laps, RMSE | 1.15 s | 1.18 s |
| Same, driver offset removed | 0.56 s | 0.84 s |

- Within one race the wear term cuts the error a great deal. Without it, the
  model cannot explain the lap time rising over a stint.
- Across seasons the raw error is almost the same with and without wear,
  because car pace changed between 2022 and 2023. With the offset removed,
  the wear term still helps.
- The model's optimum for Bahrain 2023 is Soft 18, Hard 19, Hard 20. Eight
  drivers ran two-stop plans, and the model prices all eight within 1.4 to
  6.3 s of its optimum. It prices the three-stop plans 18 to 21 s slower.
- Real race times were on average 13.9 s above the model's totals. Safety
  cars, the first lap and traffic are not modelled and sit in that gap.

These results show the model is reasonable on this race. They do not show that
its recommendations would win races. Run the script on more races before
leaning on them.

### Data and tests

`tests/fixtures/bahrain_2023_race_laps.csv` holds laps for 5 drivers from the
2023 Bahrain Grand Prix, so the calibration and backtest tests run without
network access. The data comes from the F1 live timing feed through FastF1.
Formula 1 timing data is not covered by this project's code licence. Check the
terms for your use before redistributing it, or delete the fixture and the
tests that depend on it. `scripts/build_bahrain_fixture.py` rebuilds it.

`tests/test_calibration.py` and `tests/test_backtest.py` also use synthetic laps
with known parameters. They check that the regression recovers pace, wear and
fuel slope exactly, that the wear spread estimate recovers a known spread
through lap noise, and that the backtest scores are exact on noiseless data.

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
    models.py             TyreCompound, RaceConditions, RaceState, Stint, StrategyResult
    degradation.py        deterministic lap time model
    optimizer.py          dynamic programming strategy search, from the grid or a race state
    uncertainty.py        standard deviations for the Monte Carlo layer
    neutralisation.py     safety car and VSC model
    monte_carlo.py        simulate_strategy, compare_strategies, undercut_probability
calibration/
    fastf1_loader.py      fetches a FastF1 session and filters its laps
    lap_csv.py            reads and writes lap data as CSV, for the test fixture
    fit.py                fits TyreCompound and RaceUncertainty from lap data
    backtest.py           lap prediction and strategy plausibility checks
gui/
    fastf1_panel.py       session fetch controls, fetch runs on a QThread
    input_panel.py        race parameters, race state and compound table
    widgets.py            compound table, results table, matplotlib canvas
    monte_carlo_panel.py  risk profile, win probability, undercut calculator, safety cars
    main_window.py        runs the optimiser and shows the results
scripts/
    build_bahrain_fixture.py  rebuilds the test fixture from FastF1
    run_backtest.py           runs the backtests on a real race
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

- The default compound values and the safety car rates are illustrative. Use
  the FastF1 panel, or type in your own figures, for a specific track.
- The Monte Carlo layer ranks only the strategies the deterministic optimiser
  returns. A strategy that is slightly slower on paper but less exposed to variance may not
  be among them. Simulating a wider candidate set and ranking by mean, P90 or
  win probability would fix that.
- Cars are simulated in isolation. Gaps, traffic, dirty air and overtaking
  difficulty are not modelled, so the tool minimises time and does not
  protect track position.
- The fuel slope is fitted but the strategy model has no fuel term. Adding
  one would change absolute lap times, not the ranking of strategies, because
  a term in the lap number adds the same total to every strategy.
- The cliff is fitted only when a session has enough laps past `tyre_life`,
  which is rare. Otherwise it uses a default factor and an assumed spread.
- The backtest rests on one race so far.
