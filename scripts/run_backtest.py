"""Run the calibration backtests on a real race and print the results.

Usage, from the project root:

    python scripts/run_backtest.py 2023 Bahrain
    python scripts/run_backtest.py 2023 Bahrain --train-year 2022

The first form fits and tests on the same race, holding out one driver at a
time. With --train-year it also fits on that year's race at the same event and
predicts this year's laps. The first fetch of a session needs network access.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from calibration.backtest import cross_session, run_backtest  # noqa: E402
from calibration.fastf1_loader import clean_laps, load_session_laps  # noqa: E402


def format_lap_score(title: str, score) -> str:
    return (
        f"{title} ({score.n_laps} laps)\n"
        f"  model          RMSE {score.rmse_model:.3f} s   offset removed {score.rmse_model_offset:.3f} s\n"
        f"  no tyre wear   RMSE {score.rmse_no_wear:.3f} s   offset removed {score.rmse_no_wear_offset:.3f} s"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("year", type=int)
    parser.add_argument("event")
    parser.add_argument("--train-year", type=int, help="also fit on this year's race and predict the main one")
    args = parser.parse_args()

    laps, _session = load_session_laps(args.year, args.event, "R")
    clean = clean_laps(laps)
    report = run_backtest(laps, clean)
    calibration = report.calibration

    print(f"{args.year} {args.event}: {calibration.total_laps} laps, base lap time {calibration.base_lap_time:.2f} s, "
          f"pit loss {calibration.pit_stop_loss_mean:.1f} s over {calibration.n_pit_stops} stops")
    for note in report.notes:
        print(f"  note: {note}")
    print()
    print(format_lap_score("Leave one driver out", report.lap_prediction))

    if args.train_year is not None:
        train_laps, _ = load_session_laps(args.train_year, args.event, "R")
        print()
        score = cross_session(clean_laps(train_laps), clean)
        print(format_lap_score(f"Fit on {args.train_year}, predict {args.year}", score))

    strategy = report.strategy
    if strategy is None:
        print("\nNo driver ran a complete race on fitted compounds, so no strategy comparison.")
        return
    print(f"\nModel optimum: {strategy.optimal_plan} ({strategy.optimal_stops} stops, {strategy.optimal_time:.1f} s)")
    print("Real plans priced by the model (regret = model time minus model optimum):")
    for plan in sorted(strategy.plans, key=lambda p: p.regret):
        print(f"  {plan.driver}  {plan.plan:<32} regret {plan.regret:6.1f} s")
    print(f"Mean of actual minus predicted time: {strategy.mean_time_error:.1f} s "
          "(safety cars, the first lap and traffic are not modelled)")


if __name__ == "__main__":
    main()
