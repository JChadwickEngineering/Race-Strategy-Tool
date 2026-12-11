"""Optional panel: fetch a real FastF1 session and use it to fill in the race
parameters, the tyre compound table and the Monte Carlo uncertainty.

The first fetch of a session needs the network and can take tens of seconds.
Later fetches read FastF1's local cache. The fetch runs on a QThread so the
window stays responsive.
"""

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QComboBox, QFormLayout, QGroupBox, QLabel, QLineEdit, QPushButton, QSpinBox

from calibration.fastf1_loader import clean_laps, load_session_laps
from calibration.fit import SessionCalibration, calibrate_from_session


class _CalibrationWorker(QThread):
    succeeded = Signal(object)  # carries a SessionCalibration
    failed = Signal(str)

    def __init__(self, year: int, event: str, session_type: str, parent=None):
        super().__init__(parent)
        self.year = year
        self.event = event
        self.session_type = session_type

    def run(self):
        try:
            laps, _session = load_session_laps(self.year, self.event, self.session_type)
            clean = clean_laps(laps)
            calibration = calibrate_from_session(laps, clean)
        except Exception as exc:  # noqa: BLE001 - network errors, unknown events and thin data all go to the status label
            self.failed.emit(str(exc))
            return
        self.succeeded.emit(calibration)


class FastF1Panel(QGroupBox):
    calibrated = Signal(object)  # carries the SessionCalibration after a successful fetch

    def __init__(self, parent=None):
        super().__init__("Calibrate From Real FastF1 Data (optional)", parent)
        self._worker: _CalibrationWorker | None = None

        form = QFormLayout(self)

        self.year = QSpinBox()
        self.year.setRange(2018, 2026)
        self.year.setValue(2023)
        form.addRow("Year:", self.year)

        self.event = QLineEdit("Bahrain")
        form.addRow("Event (e.g. 'Bahrain', 'Silverstone'):", self.event)

        self.session_type = QComboBox()
        self.session_type.addItems(["R", "S", "Q", "FP1", "FP2", "FP3"])
        form.addRow("Session:", self.session_type)

        self.fetch_button = QPushButton("Fetch && Calibrate")  # && shows as a single &
        self.fetch_button.clicked.connect(self.start_fetch)
        form.addRow(self.fetch_button)

        self.status_label = QLabel(
            "Fits base lap time, pit stop loss, tyre compounds and their "
            "uncertainty from a real session's lap data."
        )
        self.status_label.setWordWrap(True)
        form.addRow(self.status_label)

    def start_fetch(self):
        if self._worker is not None and self._worker.isRunning():
            return

        event = self.event.text().strip()
        if not event:
            self.status_label.setText("Enter an event name or round number first.")
            return

        self.fetch_button.setEnabled(False)
        self.status_label.setText("Fetching session data. The first fetch of a session needs network access...")

        self._worker = _CalibrationWorker(self.year.value(), event, self.session_type.currentText())
        self._worker.succeeded.connect(self._on_success)
        self._worker.failed.connect(self._on_failure)
        self._worker.start()

    def _on_success(self, calibration: SessionCalibration):
        self.fetch_button.setEnabled(True)
        low_confidence = [fit.compound.name for fit in calibration.compounds.values() if fit.low_confidence]
        note = f" Low confidence: {', '.join(low_confidence)}." if low_confidence else ""
        self.status_label.setText(
            f"Calibrated from {calibration.total_laps} laps, "
            f"{len(calibration.compounds)} compound(s), {calibration.n_pit_stops} pit stops.{note}"
        )
        self.calibrated.emit(calibration)

    def _on_failure(self, message: str):
        self.fetch_button.setEnabled(True)
        self.status_label.setText(f"Fetch failed: {message}")
