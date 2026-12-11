"""Reusable widgets: the editable tyre compound table, the ranked results
table, and the embedded matplotlib canvas."""

from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QCheckBox, QWidget, QHBoxLayout
from PySide6.QtCore import Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from strategy.models import TyreCompound

COMPOUND_COLUMNS = ["Name", "Pace Delta (s)", "Wear Rate (s/lap)", "Tyre Life (laps)", "Cliff Factor", "Wet Suitable"]

# Reference compounds a user can add via the table. Only Soft/Medium/Hard
# are loaded by default; Intermediate/Wet are typically added when the
# Weather condition is set to Damp or Wet.
DEFAULT_COMPOUNDS = {
    "Soft": TyreCompound("Soft", pace_delta=-0.6, wear_rate=0.09, tyre_life=18, cliff_factor=0.20),
    "Medium": TyreCompound("Medium", pace_delta=0.0, wear_rate=0.06, tyre_life=28, cliff_factor=0.15),
    "Hard": TyreCompound("Hard", pace_delta=0.5, wear_rate=0.04, tyre_life=40, cliff_factor=0.10),
    "Intermediate": TyreCompound("Intermediate", pace_delta=4.0, wear_rate=0.05, tyre_life=25, cliff_factor=0.12, wet_suitable=True),
    "Wet": TyreCompound("Wet", pace_delta=7.0, wear_rate=0.04, tyre_life=35, cliff_factor=0.10, wet_suitable=True),
}


class CompoundTable(QTableWidget):
    """Editable table of tyre compounds fed into the optimizer, one row each."""

    def __init__(self, parent=None):
        super().__init__(0, len(COMPOUND_COLUMNS), parent)
        self.setHorizontalHeaderLabels(COMPOUND_COLUMNS)
        self.horizontalHeader().setStretchLastSection(True)
        for name in ("Soft", "Medium", "Hard"):
            self.add_row(DEFAULT_COMPOUNDS[name])

    def add_row(self, compound: TyreCompound = None):
        row = self.rowCount()
        self.insertRow(row)
        compound = compound or TyreCompound(name="New", pace_delta=0.0, wear_rate=0.05, tyre_life=25)

        values = [compound.name, compound.pace_delta, compound.wear_rate, compound.tyre_life, compound.cliff_factor]
        for col, value in enumerate(values):
            self.setItem(row, col, QTableWidgetItem(str(value)))

        checkbox = QCheckBox()
        checkbox.setChecked(compound.wet_suitable)
        holder = QWidget()
        holder_layout = QHBoxLayout(holder)
        holder_layout.addWidget(checkbox)
        holder_layout.setAlignment(Qt.AlignCenter)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        self.setCellWidget(row, 5, holder)

    def remove_selected_row(self):
        row = self.currentRow()
        if row >= 0:
            self.removeRow(row)

    def compounds(self) -> list[TyreCompound]:
        """Read the table back into TyreCompound objects.

        Raises ValueError if a numeric cell can't be parsed — the caller is
        expected to surface that to the user rather than crash.
        """
        result = []
        for row in range(self.rowCount()):
            name = self.item(row, 0).text().strip()
            if not name:
                raise ValueError(f"row {row + 1} has no compound name")
            pace_delta = float(self.item(row, 1).text())
            wear_rate = float(self.item(row, 2).text())
            tyre_life = int(float(self.item(row, 3).text()))
            cliff_factor = float(self.item(row, 4).text())
            checkbox = self.cellWidget(row, 5).findChild(QCheckBox)
            wet_suitable = checkbox.isChecked() if checkbox else False
            result.append(TyreCompound(
                name=name, pace_delta=pace_delta, wear_rate=wear_rate,
                tyre_life=tyre_life, cliff_factor=cliff_factor, wet_suitable=wet_suitable,
            ))
        return result


class ResultsTable(QTableWidget):
    """Ranked list of candidate strategies returned by the optimizer."""

    COLUMNS = ["Rank", "Stops", "Compound Sequence", "Stint Lengths", "Total Time", "Delta to Best"]

    def __init__(self, parent=None):
        super().__init__(0, len(self.COLUMNS), parent)
        self.setHorizontalHeaderLabels(self.COLUMNS)
        self.horizontalHeader().setStretchLastSection(True)
        self.setEditTriggers(QTableWidget.NoEditTriggers)

    def populate(self, strategies):
        self.setRowCount(len(strategies))
        if not strategies:
            return
        best_time = strategies[0].total_time
        for row, strat in enumerate(strategies):
            delta = strat.total_time - best_time
            values = [
                str(row + 1),
                str(strat.stops),
                strat.compound_sequence,
                strat.stint_lengths,
                _format_time(strat.total_time),
                f"+{delta:.2f}s" if delta > 0 else "-",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                self.setItem(row, col, item)


def _format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}:{secs:05.2f}"


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None, width=6, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
