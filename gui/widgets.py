"""Widgets shared by the GUI: the editable tyre compound table, the ranked
results table and an embedded matplotlib canvas."""

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QTableWidget, QTableWidgetItem, QWidget

from strategy.models import TyreCompound

COMPOUND_COLUMNS = ["Name", "Pace Delta (s)", "Wear Rate (s/lap)", "Tyre Life (laps)", "Cliff Factor", "Wet Suitable"]
RESULT_COLUMNS = ["Rank", "Stops", "Compound Sequence", "Stint Lengths", "Total Time", "Delta to Best"]
WET_SUITABLE_COLUMN = 5

# Starting values for the table. They are illustrative, not fitted to any
# series. Only Soft, Medium and Hard are loaded at start-up, and a fetched
# FastF1 session replaces them with fitted values.
DEFAULT_COMPOUNDS = {
    "Soft": TyreCompound("Soft", pace_delta=-0.6, wear_rate=0.09, tyre_life=18, cliff_factor=0.20),
    "Medium": TyreCompound("Medium", pace_delta=0.0, wear_rate=0.06, tyre_life=28, cliff_factor=0.15),
    "Hard": TyreCompound("Hard", pace_delta=0.5, wear_rate=0.04, tyre_life=40, cliff_factor=0.10),
    "Intermediate": TyreCompound("Intermediate", pace_delta=4.0, wear_rate=0.05, tyre_life=25,
                                 cliff_factor=0.12, wet_suitable=True),
    "Wet": TyreCompound("Wet", pace_delta=7.0, wear_rate=0.04, tyre_life=35, cliff_factor=0.10, wet_suitable=True),
}
STARTUP_COMPOUNDS = ("Soft", "Medium", "Hard")


class CompoundTable(QTableWidget):
    """One row per tyre compound. The rows are what the optimiser runs on."""

    def __init__(self, parent=None):
        super().__init__(0, len(COMPOUND_COLUMNS), parent)
        self.setHorizontalHeaderLabels(COMPOUND_COLUMNS)
        self.horizontalHeader().setStretchLastSection(True)
        for name in STARTUP_COMPOUNDS:
            self.add_row(DEFAULT_COMPOUNDS[name])

    def add_row(self, compound: TyreCompound | None = None):
        """Append a row, or a blank "New" compound if none is given."""
        compound = compound or TyreCompound(name="New", pace_delta=0.0, wear_rate=0.05, tyre_life=25)
        row = self.rowCount()
        self.insertRow(row)

        values = [compound.name, compound.pace_delta, compound.wear_rate, compound.tyre_life, compound.cliff_factor]
        for col, value in enumerate(values):
            self.setItem(row, col, QTableWidgetItem(str(value)))

        # Centre the checkbox in its cell by wrapping it in a layout.
        checkbox = QCheckBox()
        checkbox.setChecked(compound.wet_suitable)
        holder = QWidget()
        holder_layout = QHBoxLayout(holder)
        holder_layout.addWidget(checkbox)
        holder_layout.setAlignment(Qt.AlignCenter)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        self.setCellWidget(row, WET_SUITABLE_COLUMN, holder)

    def remove_selected_row(self):
        row = self.currentRow()
        if row >= 0:
            self.removeRow(row)

    def compounds(self) -> list[TyreCompound]:
        """Read the table back into `TyreCompound` objects.

        Raises ValueError if a name is empty or a number cannot be parsed.
        """
        result = []
        for row in range(self.rowCount()):
            name = self.item(row, 0).text().strip()
            if not name:
                raise ValueError(f"row {row + 1} has no compound name")
            checkbox = self.cellWidget(row, WET_SUITABLE_COLUMN).findChild(QCheckBox)
            result.append(TyreCompound(
                name=name,
                pace_delta=float(self.item(row, 1).text()),
                wear_rate=float(self.item(row, 2).text()),
                tyre_life=int(float(self.item(row, 3).text())),
                cliff_factor=float(self.item(row, 4).text()),
                wet_suitable=checkbox.isChecked() if checkbox else False,
            ))
        return result


class ResultsTable(QTableWidget):
    """Ranked strategies from the optimiser, fastest first."""

    def __init__(self, parent=None):
        super().__init__(0, len(RESULT_COLUMNS), parent)
        self.setHorizontalHeaderLabels(RESULT_COLUMNS)
        self.horizontalHeader().setStretchLastSection(True)
        self.setEditTriggers(QTableWidget.NoEditTriggers)

    def populate(self, strategies):
        self.setRowCount(len(strategies))
        if not strategies:
            return
        best_time = strategies[0].total_time
        for row, strategy in enumerate(strategies):
            delta = strategy.total_time - best_time
            values = [
                str(row + 1),
                str(strategy.stops),
                strategy.compound_sequence,
                strategy.stint_lengths,
                _format_time(strategy.total_time),
                f"+{delta:.2f}s" if delta > 0 else "-",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                self.setItem(row, col, item)


def _format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes}:{seconds % 60:05.2f}"


class MplCanvas(FigureCanvasQTAgg):
    """A single-axes matplotlib figure that can sit in a Qt layout."""

    def __init__(self, parent=None, width=6, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
