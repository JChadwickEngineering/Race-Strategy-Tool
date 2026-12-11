"""Monte Carlo tab: spread of race times for the optimal strategy, its win
probability against the runner-up, and an undercut calculator.

Run the optimiser first. This tab starts from its ranked strategies and
re-runs them with random tyre wear, lap-to-lap pace, pit stop time and safety cars.
"""

import numpy as np
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from gui.widgets import MplCanvas
from strategy.monte_carlo import compare_strategies, simulate_strategy, undercut_probability
from strategy.neutralisation import SafetyCarModel
from strategy.uncertainty import RaceUncertainty

# Used until a FastF1 session is calibrated. Only the two race-wide noise terms
# are set, so tyre wear is not random here. The values are illustrative.
DEFAULT_UNCERTAINTY = RaceUncertainty(lap_time_noise_std=0.15, pit_stop_std=1.5)


class MonteCarloPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.strategies = []
        self.conditions = None
        self.compounds = []
        self.uncertainty = DEFAULT_UNCERTAINTY

        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        layout.addWidget(self._build_safety_car_group())
        layout.addWidget(self._build_risk_profile_group())
        layout.addWidget(self._build_comparison_group())
        layout.addWidget(self._build_undercut_group())
        layout.addStretch()

    def _build_safety_car_group(self) -> QGroupBox:
        self.safety_car_group = QGroupBox("Safety Cars and VSC (assumed rates)")
        self.safety_car_group.setCheckable(True)
        self.safety_car_group.setChecked(True)
        self.safety_car_group.setToolTip(
            "Random neutralised laps. A stop under one costs less, so stop timing carries luck. "
            "The defaults are rough values for a modern F1 race, not fitted to any track."
        )
        form = QFormLayout(self.safety_car_group)

        defaults = SafetyCarModel.default().events
        self.sc_probability = QDoubleSpinBox()
        self.sc_probability.setDecimals(3)
        self.sc_probability.setRange(0.0, 0.2)
        self.sc_probability.setSingleStep(0.001)
        self.sc_probability.setValue(defaults[0].probability_per_lap)
        form.addRow("Safety car chance per lap:", self.sc_probability)

        self.vsc_probability = QDoubleSpinBox()
        self.vsc_probability.setDecimals(3)
        self.vsc_probability.setRange(0.0, 0.2)
        self.vsc_probability.setSingleStep(0.001)
        self.vsc_probability.setValue(defaults[1].probability_per_lap)
        form.addRow("VSC chance per lap:", self.vsc_probability)
        return self.safety_car_group

    def _safety_car_model(self) -> SafetyCarModel | None:
        """The model set by the controls, or None if safety cars are switched off."""
        if not self.safety_car_group.isChecked():
            return None
        model = SafetyCarModel.default()
        model.events[0].probability_per_lap = self.sc_probability.value()
        model.events[1].probability_per_lap = self.vsc_probability.value()
        return model

    def _build_risk_profile_group(self) -> QGroupBox:
        group = QGroupBox("Risk Profile: Optimal Strategy")
        group_layout = QVBoxLayout(group)

        controls = QHBoxLayout()
        self.n_sims = QSpinBox()
        self.n_sims.setRange(200, 50000)
        self.n_sims.setSingleStep(500)
        self.n_sims.setValue(5000)
        controls.addWidget(QLabel("Simulations:"))
        controls.addWidget(self.n_sims)
        self.simulate_button = QPushButton("Simulate Optimal Strategy")
        self.simulate_button.clicked.connect(self.run_risk_profile)
        controls.addWidget(self.simulate_button)
        controls.addStretch()
        group_layout.addLayout(controls)

        self.risk_chart = MplCanvas(height=3)
        group_layout.addWidget(self.risk_chart)

        self.risk_label = QLabel("Run the optimiser, then simulate to see the time distribution.")
        self.risk_label.setWordWrap(True)
        group_layout.addWidget(self.risk_label)
        return group

    def _build_comparison_group(self) -> QGroupBox:
        group = QGroupBox("Win Probability: Optimal vs. Runner-Up")
        group_layout = QVBoxLayout(group)

        self.compare_button = QPushButton("Compare Top 2 Strategies")
        self.compare_button.clicked.connect(self.run_comparison)
        group_layout.addWidget(self.compare_button)

        self.compare_chart = MplCanvas(height=3)
        group_layout.addWidget(self.compare_chart)

        self.compare_label = QLabel("")
        self.compare_label.setWordWrap(True)
        group_layout.addWidget(self.compare_label)
        return group

    def _build_undercut_group(self) -> QGroupBox:
        group = QGroupBox("Undercut Calculator")
        form = QFormLayout(group)

        self.attacker_compound = QComboBox()
        form.addRow("Attacker's new tyre:", self.attacker_compound)

        self.defender_old_compound = QComboBox()
        form.addRow("Defender's current tyre:", self.defender_old_compound)

        self.defender_new_compound = QComboBox()
        form.addRow("Defender's new tyre:", self.defender_new_compound)

        self.tyre_age_at_pit = QSpinBox()
        self.tyre_age_at_pit.setRange(0, 60)
        self.tyre_age_at_pit.setValue(15)
        form.addRow("Defender's tyre age at attacker's stop (laps):", self.tyre_age_at_pit)

        self.gap_seconds = QDoubleSpinBox()
        self.gap_seconds.setRange(0.0, 30.0)
        self.gap_seconds.setValue(1.0)
        form.addRow("Attacker's gap to defender (s):", self.gap_seconds)

        self.window_laps = QSpinBox()
        self.window_laps.setRange(1, 10)
        self.window_laps.setValue(3)
        form.addRow("Settling window (laps):", self.window_laps)

        self.undercut_button = QPushButton("Calculate Undercut Probability")
        self.undercut_button.clicked.connect(self.run_undercut)
        form.addRow(self.undercut_button)

        self.undercut_label = QLabel("")
        self.undercut_label.setWordWrap(True)
        form.addRow(self.undercut_label)
        return group

    def set_context(self, strategies, conditions, compounds, uncertainty=None):
        """Store the optimiser's output. MainWindow calls this after every optimiser run.

        `uncertainty` is the fitted one from a FastF1 session, if there is
        one. Otherwise DEFAULT_UNCERTAINTY is used.
        """
        self.strategies = strategies
        self.conditions = conditions
        self.compounds = compounds
        self.uncertainty = uncertainty if uncertainty is not None else DEFAULT_UNCERTAINTY

        names = [c.name for c in compounds]
        for combo in (self.attacker_compound, self.defender_old_compound, self.defender_new_compound):
            previous = combo.currentText()
            combo.clear()
            combo.addItems(names)
            if previous in names:
                combo.setCurrentText(previous)

    def _compound_by_name(self, name: str):
        return next((c for c in self.compounds if c.name == name), None)

    def run_risk_profile(self):
        if not self.strategies or self.conditions is None:
            self.risk_label.setText("Run the optimiser first.")
            return

        strategy = self.strategies[0]
        times = simulate_strategy(strategy, self.conditions, self.uncertainty, n_sims=self.n_sims.value(),
                                  safety_car=self._safety_car_model())

        ax = self.risk_chart.axes
        ax.clear()
        ax.hist(times, bins=40, color="#1f77b4", alpha=0.85)
        ax.set_xlabel("Total Race Time (s)")
        ax.set_ylabel("Simulations")
        stops_label = f"{strategy.stops} stop{'s' if strategy.stops != 1 else ''}"
        ax.set_title(f"{strategy.compound_sequence} ({stops_label})")
        ax.grid(True, alpha=0.3)
        self.risk_chart.fig.tight_layout()
        self.risk_chart.draw()

        p10, p50, p90 = (float(v) for v in np.percentile(times, [10, 50, 90]))
        note = ""
        if self._safety_car_model() is not None:
            note = (" Safety cars add the same slow laps to every car, so use the comparison below, "
                    "not this spread, to choose between strategies.")
        self.risk_label.setText(
            f"Mean: {np.mean(times):.2f}s | Std: {np.std(times):.2f}s | P10: {p10:.2f}s | "
            f"P50: {p50:.2f}s | P90: {p90:.2f}s (deterministic estimate: {strategy.total_time:.2f}s).{note}"
        )

    def run_comparison(self):
        if len(self.strategies) < 2 or self.conditions is None:
            self.compare_label.setText("Run the optimiser first. This needs at least 2 ranked strategies.")
            return

        strategy_a, strategy_b = self.strategies[0], self.strategies[1]
        comparison = compare_strategies(strategy_a, strategy_b, self.conditions, self.uncertainty,
                                        n_sims=self.n_sims.value(), safety_car=self._safety_car_model())

        ax = self.compare_chart.axes
        ax.clear()
        ax.hist(comparison.times_a, bins=40, alpha=0.6, label=f"A: {strategy_a.compound_sequence}", color="#2ca02c")
        ax.hist(comparison.times_b, bins=40, alpha=0.6, label=f"B: {strategy_b.compound_sequence}", color="#d62728")
        ax.set_xlabel("Total Race Time (s)")
        ax.set_ylabel("Simulations")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        self.compare_chart.fig.tight_layout()
        self.compare_chart.draw()

        self.compare_label.setText(
            f"A beats B in {comparison.win_probability_a * 100:.1f}% of simulations "
            f"(mean A: {comparison.mean_a:.2f}s, mean B: {comparison.mean_b:.2f}s)."
        )

    def run_undercut(self):
        old_compound = self._compound_by_name(self.defender_old_compound.currentText())
        attacker_compound = self._compound_by_name(self.attacker_compound.currentText())
        defender_compound = self._compound_by_name(self.defender_new_compound.currentText())

        if not (old_compound and attacker_compound and defender_compound) or self.conditions is None:
            self.undercut_label.setText("Run the optimiser first to load the compounds and race conditions.")
            return

        result = undercut_probability(
            old_compound=old_compound, attacker_compound=attacker_compound, defender_compound=defender_compound,
            tyre_age_at_pit=self.tyre_age_at_pit.value(), conditions=self.conditions,
            uncertainty=self.uncertainty, gap_seconds=self.gap_seconds.value(),
            window_laps=self.window_laps.value(), n_sims=self.n_sims.value(),
        )

        self.undercut_label.setText(
            f"The undercut works in {result.probability * 100:.1f}% of simulations "
            f"(mean net gain to attacker: {result.mean_net_gain:+.2f}s)."
        )
