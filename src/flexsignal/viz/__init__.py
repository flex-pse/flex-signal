"""Figures of what was done to the data, drawn by the objects that know it.

Every object that records a manipulation plots it itself, with no arguments
needed:

- ``case.plot_steps()``: a synthetic case's ``with_*`` calls, one panel per
  stream, one colour and marker per call; ``case.plot_detection(result)``
  scores a cleaner's flags against the faults the case injected.
- ``pipeline.plot_steps(data)``, ``fitted.plot_steps(data)`` and
  ``fs.run(...).plot_steps()``: what each pipeline step removed, filled or
  changed, in the same layout.
- ``signal_frame.plot()``: the streams with their flags (removed, filled,
  excluded, forecast with its interval).
- ``backtest.plot()``: every fold's forecasts against what happened.
- ``grid_values.plot()``: :func:`~flexsignal.handoff.to_grid` values as the
  model's time steps.

Every one returns a matplotlib figure, which a notebook shows as is, and takes
``save="name"`` to save it into the directory set by :func:`configure` (or the
``FLEXSIGNAL_FIGURE_DIR`` environment variable, else ``./figures``).
``configure(autosave=True)`` saves every figure under a name made from what it
shows. :data:`COLORS`, :func:`style` and :func:`new_figure` give figures you
draw yourself the same look; after adding your own lines to a method's figure,
:func:`figure_legend` gives it one legend again.

matplotlib is an optional dependency (``pip install flex-signal[viz]``),
imported only when a figure is drawn. This package depends on nothing above
:mod:`flexsignal.core`, so every layer can draw.

Example:
    >>> from flexsignal.testing import synthetic
    >>> case = synthetic.plant().with_spikes("flow", count=6).with_gaps("flow")
    >>> fig = case.plot_steps()
    >>> [ax.get_ylabel() for ax in fig.axes]
    ['flow [m^3/hr]']
"""

from flexsignal.viz.draw import figure_legend
from flexsignal.viz.saving import FigureSettings, configure, figure_settings, save
from flexsignal.viz.style import (
    COLORS,
    PALETTE,
    color_cycle,
    new_figure,
    style,
    time_axis,
    wall_clock,
)

__all__ = [
    "COLORS",
    "PALETTE",
    "FigureSettings",
    "color_cycle",
    "configure",
    "figure_legend",
    "figure_settings",
    "new_figure",
    "save",
    "style",
    "time_axis",
    "wall_clock",
]
