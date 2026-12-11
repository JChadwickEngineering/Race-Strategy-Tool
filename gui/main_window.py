"""Main window: runs the optimiser on the input panel's values and shows the
results as a ranked table, two charts and the Monte Carlo tab."""

from PySide6.QtWidgets import QHBoxLayout, QMainWindow, QMessageBox, QTabWidget, QWidget

from gui.input_panel import InputPanel
from gui.monte_carlo_panel import MonteCarloPanel
from gui.widgets import MplCanvas, ResultsTable
from strategy.degradation import effective_lap_time
from strategy.optimizer import optimize_strategy

TOP_N_STRATEGIES = 8
COMPARISON_BARS = 5


def _stops_label(strategy) -> str:
    return f"{strategy.stops} stop{'s' if strategy.stops != 1 else ''}"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Single Seater Race Strategy Tool")
        self.resize(1200, 750)

        central = QWidget()
        layout = QHBoxLayout(central)
        self.setCentralWidget(central)

        self.input_panel = InputPanel()
        self.input_panel.setMaximumWidth(420)
        self.input_panel.calculate_button.clicked.connect(self.run_optimizer)
        layout.addWidget(self.input_panel)

        self.results_table = ResultsTable()
        self.lap_chart = MplCanvas()
        self.comparison_chart = MplCanvas()
        self.mc_panel = MonteCarloPanel()

        self.tabs = QTabWidget()
        self.tabs.addTab(self.results_table, "Ranked Strategies")
        self.tabs.addTab(self.lap_chart, "Optimal Strategy Lap Times")
        self.tabs.addTab(self.comparison_chart, "Strategy Comparison")
        self.tabs.addTab(self.mc_panel, "Monte Carlo")
        layout.addWidget(self.tabs)

    def run_optimizer(self):
        conditions = self.input_panel.get_conditions()
        try:
            compounds = self.input_panel.compound_table.compounds()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid input", f"Check the compound table values: {exc}")
            return

        if not compounds:
            QMessageBox.warning(self, "Invalid input", "Add at least one tyre compound.")
            return

        try:
            state = self.input_panel.get_race_state(compounds)
            strategies = optimize_strategy(conditions, compounds, top_n=TOP_N_STRATEGIES, state=state)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid input", f"Check the race state: {exc}")
            return

        if not strategies:
            self.input_panel.status_label.setText(
                "No valid strategy found. Check tyre life against race distance, "
                "or raise the maximum number of stops."
            )
            self.results_table.populate([])
            return

        if state is None:
            self.input_panel.status_label.setText(f"{len(strategies)} strategies found.")
        else:
            self.input_panel.status_label.setText(
                f"{len(strategies)} strategies found for the {conditions.race_distance - state.laps_completed} "
                f"laps after lap {state.laps_completed}. Times are the time to finish from there."
            )
        self.results_table.populate(strategies)
        self._plot_optimal_lap_times(strategies[0], conditions)
        self._plot_comparison(strategies)
        self.mc_panel.set_context(strategies, conditions, compounds, self.input_panel.fetched_uncertainty)
        self.tabs.setCurrentIndex(0)

    def _plot_optimal_lap_times(self, strategy, conditions):
        ax = self.lap_chart.axes
        ax.clear()

        laps = [stint.start_lap + i for stint in strategy.stints for i in range(stint.length)]
        lap_times = [
            effective_lap_time(stint.compound, stint.start_age + i, conditions)
            for stint in strategy.stints
            for i in range(stint.length)
        ]
        ax.plot(laps, lap_times, marker="o", markersize=3, linewidth=1)

        # Dashed line at each pit stop. A plan that pits straight away starts with one.
        stop_lines = [stint.start_lap - 0.5 for stint in strategy.stints[1:]]
        if strategy.pit_before_first_stint:
            stop_lines.insert(0, strategy.stints[0].start_lap - 0.5)
        for x in stop_lines:
            ax.axvline(x=x, color="red", linestyle="--", linewidth=1)

        ax.set_xlabel("Lap")
        ax.set_ylabel("Lap Time (s)")
        ax.set_title(f"Optimal Strategy: {strategy.compound_sequence} ({_stops_label(strategy)})")
        ax.grid(True, alpha=0.3)
        self.lap_chart.fig.tight_layout()
        self.lap_chart.draw()

    def _plot_comparison(self, strategies):
        ax = self.comparison_chart.axes
        ax.clear()

        top = strategies[:COMPARISON_BARS]
        labels = [f"{s.compound_sequence}\n({_stops_label(s)})" for s in top]
        deltas = [s.total_time - top[0].total_time for s in top]

        bars = ax.bar(range(len(top)), deltas, color="#1f77b4")
        bars[0].set_color("#2ca02c")

        ax.set_xticks(range(len(top)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Delta to Optimal Strategy (s)")
        ax.set_title("Top Strategy Comparison")
        ax.grid(True, axis="y", alpha=0.3)
        self.comparison_chart.fig.tight_layout()
        self.comparison_chart.draw()
