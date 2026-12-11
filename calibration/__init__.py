"""Calibrates the strategy engine's parameters (strategy.models,
strategy.uncertainty) from real FastF1 session data, instead of the
illustrative defaults in gui/widgets.py.

Kept separate from strategy/ deliberately: the core engine (models,
degradation, optimizer, monte_carlo) has no dependency on fastf1/pandas and
stays that way — this package's job is to turn real lap data into the
TyreCompound / RaceConditions / RaceUncertainty objects the engine already
understands.
"""
