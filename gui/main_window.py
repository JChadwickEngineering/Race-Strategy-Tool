"""Main application window: wires the input panel to the strategy optimizer
and displays results as a ranked table plus lap-time charts."""

from PySide6.QtWidgets import QMainWindow, QWidget, QHBoxLayout, QTabWidget, QMessageBox

from strategy.optimizer import optimize_strategy
from strategy.degradation import effective_lap_time
from gui.input_panel import InputPanel
from gui.widgets import ResultsTable, MplCanvas
from gui.monte_carlo_panel import MonteCarloPanel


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

        self.tabs = QTabWidget()
        self.results_table = ResultsTable()
        self.lap_chart = MplCanvas()
        self.comparison_chart = MplCanvas()
        self.mc_panel = MonteCarloPanel()
        self.tabs.addTab(self.results_table, "Ranked Strategies")
        self.tabs.addTab(self.lap_chart, "Optimal Strategy Lap Times")
        self.tabs.addTab(self.comparison_chart, "Strategy Comparison")
        self.tabs.addTab(self.mc_panel, "Monte Carlo")
        layout.addWidget(self.tabs)

        self.current_strategies = []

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

        strategies = optimize_strategy(conditions, compounds, top_n=8)

        if not strategies:
            self.input_panel.status_label.setText(
                "No valid strategy found — check compound tyre life vs. race "
                "distance, or increase the max stop count."
            )
            self.results_table.populate([])
            return

        self.input_panel.status_label.setText(f"{len(strategies)} strategies evaluated.")
        self.current_strategies = strategies
        self.results_table.populate(strategies)
        self._plot_optimal_lap_times(strategies[0], conditions)
        self._plot_comparison(strategies, conditions)
        self.mc_panel.set_context(strategies, conditions, compounds, self.input_panel.fetched_uncertainty)
        self.tabs.setCurrentIndex(0)

    def _plot_optimal_lap_times(self, strategy, conditions):
        ax = self.lap_chart.axes
        ax.clear()

        lap_numbers, lap_times = [], []
        lap = 0
        for stint in strategy.stints:
            for age in range(stint.length):
                lap += 1
                lap_numbers.append(lap)
                lap_times.append(effective_lap_time(conditions.base_lap_time, stint.compound, age, conditions))

        ax.plot(lap_numbers, lap_times, marker="o", markersize=3, linewidth=1)

        lap = 0
        for stint in strategy.stints[:-1]:
            lap += stint.length
            ax.axvline(x=lap + 0.5, color="red", linestyle="--", linewidth=1)

        ax.set_xlabel("Lap")
        ax.set_ylabel("Lap Time (s)")
        stops_label = f"{strategy.stops} stop{'s' if strategy.stops != 1 else ''}"
        ax.set_title(f"Optimal Strategy: {strategy.compound_sequence} ({stops_label})")
        ax.grid(True, alpha=0.3)
        self.lap_chart.fig.tight_layout()
        self.lap_chart.draw()

    def _plot_comparison(self, strategies, conditions):
        ax = self.comparison_chart.axes
        ax.clear()

        top = strategies[:5]
        labels = [f"{s.compound_sequence}\n({s.stops} stop{'s' if s.stops != 1 else ''})" for s in top]
        best_time = top[0].total_time
        deltas = [s.total_time - best_time for s in top]

        bars = ax.bar(range(len(top)), deltas, color="#1f77b4")
        if deltas:
            bars[0].set_color("#2ca02c")

        ax.set_xticks(range(len(top)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Delta to Optimal Strategy (s)")
        ax.set_title("Top Strategy Comparison")
        ax.grid(True, axis="y", alpha=0.3)
        self.comparison_chart.fig.tight_layout()
        self.comparison_chart.draw()
