"""Left-hand panel: FastF1 calibration, race parameters and the tyre compound table."""

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from calibration.fit import SessionCalibration
from gui.fastf1_panel import FastF1Panel
from gui.widgets import CompoundTable
from strategy.models import RaceConditions, RaceState, TyreCompound, Weather
from strategy.uncertainty import RaceUncertainty


class InputPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        # Set when a FastF1 session is calibrated. MainWindow passes it to the Monte Carlo tab.
        self.fetched_uncertainty: RaceUncertainty | None = None

        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        self.fastf1_panel = FastF1Panel()
        self.fastf1_panel.calibrated.connect(self.apply_calibration)
        layout.addWidget(self.fastf1_panel)

        race_group = QGroupBox("Race Parameters")
        form = QFormLayout(race_group)

        self.race_distance = QSpinBox()
        self.race_distance.setRange(5, 100)
        self.race_distance.setValue(58)
        form.addRow("Race Distance (laps):", self.race_distance)

        self.base_lap_time = QDoubleSpinBox()
        self.base_lap_time.setRange(30.0, 180.0)
        self.base_lap_time.setDecimals(3)
        self.base_lap_time.setValue(90.0)
        self.base_lap_time.setToolTip("Lap time on a fresh tyre. Each compound's pace delta is added to it.")
        form.addRow("Average Lap Time (s):", self.base_lap_time)

        self.pit_stop_loss = QDoubleSpinBox()
        self.pit_stop_loss.setRange(5.0, 60.0)
        self.pit_stop_loss.setValue(22.0)
        form.addRow("Pit Stop Loss (s):", self.pit_stop_loss)

        self.weather = QComboBox()
        self.weather.addItems([w.value for w in Weather])
        form.addRow("Weather:", self.weather)

        self.track_temp = QDoubleSpinBox()
        self.track_temp.setRange(0.5, 2.0)
        self.track_temp.setSingleStep(0.05)
        self.track_temp.setValue(1.0)
        self.track_temp.setToolTip("Scales every compound's wear rate. 1.0 leaves it unchanged.")
        form.addRow("Track Temp Multiplier:", self.track_temp)

        self.max_stops = QSpinBox()
        self.max_stops.setRange(1, 5)
        self.max_stops.setValue(3)
        form.addRow("Max Pit Stops to Consider:", self.max_stops)

        self.enforce_rule = QCheckBox("Enforce mandatory 2-compound rule (dry races)")
        self.enforce_rule.setChecked(True)
        form.addRow(self.enforce_rule)

        layout.addWidget(race_group)
        layout.addWidget(self._build_state_group())

        compound_group = QGroupBox("Tyre Compounds")
        compound_layout = QVBoxLayout(compound_group)
        self.compound_table = CompoundTable()
        compound_layout.addWidget(self.compound_table)

        button_row = QHBoxLayout()
        add_button = QPushButton("Add Compound")
        # The lambda drops the `checked` argument that `clicked` sends.
        add_button.clicked.connect(lambda: self.compound_table.add_row())
        remove_button = QPushButton("Remove Selected")
        remove_button.clicked.connect(self.compound_table.remove_selected_row)
        button_row.addWidget(add_button)
        button_row.addWidget(remove_button)
        compound_layout.addLayout(button_row)

        layout.addWidget(compound_group)

        self.calculate_button = QPushButton("Calculate Optimal Strategy")
        self.calculate_button.setMinimumHeight(36)
        layout.addWidget(self.calculate_button)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        layout.addStretch()

    def _build_state_group(self) -> QGroupBox:
        """Optional inputs that turn the plan into one for a race already under way."""
        self.state_group = QGroupBox("Plan From Current Race State")
        self.state_group.setCheckable(True)
        self.state_group.setChecked(False)
        self.state_group.setToolTip("Plan only the laps still to run, starting on the tyre now on the car.")
        form = QFormLayout(self.state_group)

        self.laps_completed = QSpinBox()
        self.laps_completed.setRange(0, 99)
        self.laps_completed.setValue(20)
        form.addRow("Laps completed:", self.laps_completed)

        self.current_compound = QLineEdit("Medium")
        self.current_compound.setToolTip("Name of the compound on the car, as written in the compound table.")
        form.addRow("Current compound:", self.current_compound)

        self.tyre_age = QSpinBox()
        self.tyre_age.setRange(0, 99)
        self.tyre_age.setValue(20)
        form.addRow("Current tyre age (laps):", self.tyre_age)

        self.stops_made = QSpinBox()
        self.stops_made.setRange(0, 5)
        form.addRow("Stops made so far:", self.stops_made)

        self.compounds_used = QLineEdit()
        self.compounds_used.setPlaceholderText("e.g. Soft, Hard")
        self.compounds_used.setToolTip("Compounds used earlier in the race, for the two-compound rule.")
        form.addRow("Earlier compounds:", self.compounds_used)
        return self.state_group

    def get_race_state(self, compounds: list[TyreCompound]) -> RaceState | None:
        """The race state entered, or None if the group is not ticked.

        Compound names are matched to the table ignoring case. Raises
        ValueError for a name that is not in the table.
        """
        if not self.state_group.isChecked():
            return None

        by_lower_name = {c.name.lower(): c.name for c in compounds}

        def resolve(name: str) -> str:
            if name.lower() not in by_lower_name:
                raise ValueError(f"'{name}' is not in the compound table")
            return by_lower_name[name.lower()]

        earlier = tuple(resolve(n.strip()) for n in self.compounds_used.text().split(",") if n.strip())
        return RaceState(
            laps_completed=self.laps_completed.value(),
            current_compound=resolve(self.current_compound.text().strip()),
            tyre_age=self.tyre_age.value(),
            stops_made=self.stops_made.value(),
            compounds_used=earlier,
        )

    def apply_calibration(self, calibration: SessionCalibration):
        """Fill the race fields and compound table from a fetched FastF1 session."""
        self.race_distance.setValue(calibration.total_laps)
        self.base_lap_time.setValue(calibration.base_lap_time)
        self.pit_stop_loss.setValue(calibration.pit_stop_loss_mean)
        self.weather.setCurrentText(calibration.weather.value)

        self.compound_table.setRowCount(0)
        for fit in calibration.compounds.values():
            self.compound_table.add_row(fit.compound)

        self.fetched_uncertainty = calibration.to_uncertainty()

    def get_conditions(self) -> RaceConditions:
        return RaceConditions(
            race_distance=self.race_distance.value(),
            base_lap_time=self.base_lap_time.value(),
            pit_stop_loss=self.pit_stop_loss.value(),
            weather=Weather(self.weather.currentText()),
            track_temp_multiplier=self.track_temp.value(),
            max_stops=self.max_stops.value(),
            enforce_compound_rule=self.enforce_rule.isChecked(),
        )
