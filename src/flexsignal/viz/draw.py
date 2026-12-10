"""The drawing engine behind the plot methods: layers on one panel per stream.

The objects that know what was done to the data (a synthetic case, a fitted
pipeline, a SignalFrame's flags) turn it into :class:`Layer` objects; this
module only draws them. It depends on nothing above :mod:`flexsignal.core`,
so every layer of the package can use it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from flexsignal.core import SignalConfigError
from flexsignal.viz.saving import finish, slug
from flexsignal.viz.style import (
    COLORS,
    PALETTE,
    flat,
    new_figure,
    style,
    time_axis,
    title,
    wall_clock,
)

__all__ = [
    "STEP_COLORS",
    "figure_legend",
    "STEP_MARKERS",
    "Layer",
    "SaveAs",
    "Window",
    "cut",
    "draw_streams",
    "resolve_window",
    "step_look",
]

Window = tuple[Any, Any] | slice | str | None
"""A time window: ``(start, end)`` (either may be None), a slice of times, or a
duration such as ``"24h"`` for the last 24 hours of the data drawn."""

SaveAs = str | Path | bool | None
"""``save=``: a name, True (a name made from the figure), False, or None
(save only with ``viz.configure(autosave=True)``)."""

STEP_COLORS: tuple[str, ...] = PALETTE[1:]
"""One colour per step, in order (the data's own blue is left out)."""

STEP_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")
"""One marker per step, in order."""

LINE_SHARE = 0.3
"""A step that changed more than this share of a stream's samples in view is
drawn as a line (its output) instead of markers."""


def step_look(i: int) -> dict[str, str]:
    """The colour and marker of the ``i``-th step."""
    return {
        "color": STEP_COLORS[i % len(STEP_COLORS)],
        "marker": STEP_MARKERS[i % len(STEP_MARKERS)],
    }


@dataclass
class Layer:
    """One thing drawn on one stream's panel.

    ``kind``: ``"line"``, ``"marker"`` (``y`` at its times), ``"band"``
    (between ``y`` and ``y2``), ``"span"`` (shade the times where ``y`` is
    True, full height), ``"rug"`` (a tick at the bottom where ``y`` is True) or
    ``"vline"`` (a vertical line at ``y``'s first time), or ``"legend"`` (only an
    entry in the legend).
    """

    stream: str
    y: pd.Series
    label: str | None = None
    kind: str = "line"
    color: str = COLORS["signal"]
    marker: str = "o"
    hollow: bool = False
    y2: pd.Series | None = None
    options: dict[str, Any] = field(default_factory=dict)


def resolve_window(window: Window, *indexes: pd.Index) -> Window:
    """Turn a duration such as ``"24h"`` into ``(end - 24h, end)``.

    ``end`` is the latest time in ``indexes``, the data the figure draws, so
    "the last 24 hours" means the same in every panel. Other windows are
    returned unchanged.

    Raises:
        SignalConfigError: If a string window isn't a positive duration.
    """
    if not isinstance(window, str):
        return window
    try:
        span = pd.Timedelta(window)
    except ValueError:
        span = None
    if span is None or span <= pd.Timedelta(0):
        raise SignalConfigError(
            f"window {window!r} is not a positive duration; use e.g. '24h' or "
            "'7D' for the end of the data, or (start, end).",
            field="window",
        )
    ends = [index.max() for index in indexes if len(index)]
    if not ends:
        return None
    end = max(ends)
    return (end - span, end)


def cut(series: pd.Series | None, window: Window, timezone: str | None) -> Any:
    """Restrict a series to the window, then show its times in ``timezone``."""
    if series is None:
        return None
    if window is not None:
        start, end = (
            (window.start, window.stop) if isinstance(window, slice) else window
        )
        series = series.loc[_stamp(start, series.index) : _stamp(end, series.index)]
    if timezone is not None and getattr(series.index, "tz", None) is not None:
        series = series.tz_convert(timezone)
    return series


def _stamp(value: Any, index: pd.Index) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    tz = getattr(index, "tz", None)
    if tz is not None and ts.tzinfo is None:
        ts = ts.tz_localize(tz)
    elif tz is None and ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts


def _limits(series: Sequence[pd.Series]) -> tuple[float, float] | None:
    values = np.concatenate(
        [s.to_numpy(dtype=float) for s in series if s is not None and len(s)]
        or [np.array([])]
    )
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    lo, hi = float(values.min()), float(values.max())
    pad = (hi - lo) * 0.08 or abs(hi) * 0.08 or 1.0
    return lo - pad, hi + pad


def _draw(ax: Any, layer: Layer, window: Window, timezone: str | None, lim) -> None:
    y = cut(layer.y, window, timezone)
    if layer.kind == "legend":
        y = layer.y
    elif y is None or not len(y):
        return
    look = {"color": layer.color, "label": layer.label, **layer.options}
    if layer.kind == "line":
        look.setdefault("lw", 1.1)
        ax.plot(wall_clock(y.index), y.to_numpy(dtype=float), **look)
    elif layer.kind == "marker":
        y = y.dropna()
        if not len(y):
            return
        values = y.to_numpy(dtype=float)
        if lim is not None:  # off the scale (an error code): show it at the edge
            values = np.clip(values, *lim)
        look.setdefault("ms", 5)
        if layer.hollow:
            look.update(mfc="none", mew=1.2)
        ax.plot(wall_clock(y.index), values, layer.marker, ls="none", **look)
    elif layer.kind == "band":
        y2 = cut(layer.y2, window, timezone).reindex(y.index)
        look.setdefault("alpha", 0.18)
        ax.fill_between(
            wall_clock(y.index),
            y.to_numpy(dtype=float),
            y2.to_numpy(dtype=float),
            linewidth=0,
            **look,
        )
    elif layer.kind == "legend":
        look.setdefault("lw", 1.4)
        ax.plot([], [], **look)
    elif layer.kind == "vline":
        look.setdefault("lw", 1)
        look.setdefault("ls", ":")
        ax.axvline(wall_clock(y.index)[0], **look)
    elif layer.kind in ("span", "rug"):
        mask = y.fillna(False).astype(bool)
        if not mask.any():
            return
        if layer.kind == "span":
            look.setdefault("alpha", 1.0)
            ax.fill_between(
                wall_clock(mask.index),
                0,
                1,
                where=mask.to_numpy(),
                transform=ax.get_xaxis_transform(),
                linewidth=0,
                step="mid",
                **look,
            )
        else:
            x = wall_clock(mask.index[mask.to_numpy()])
            ax.plot(
                x,
                np.zeros(len(x)),
                "|",
                ms=9,
                mew=1.4,
                ls="none",
                transform=ax.get_xaxis_transform(),
                **look,
            )
    else:
        raise SignalConfigError(f"unknown layer kind {layer.kind!r}")


def draw_streams(
    streams: Sequence[str],
    layers: Sequence[Layer],
    *,
    limits: Mapping[str, Sequence[pd.Series]] | None = None,
    units: Mapping[str, str | None] | None = None,
    window: Window = None,
    timezone: str | None = None,
    title_text: str | None = None,
    panel_titles: Mapping[str, str] | None = None,
    ylabel: str | Mapping[str, str] | None = None,
    ax: Any = None,
    figsize: tuple[float, float] | None = None,
    panel_height: float = 2.3,
    save: SaveAs = None,
    show: bool = False,
    name: str = "figure",
) -> Any:
    """Draw the layers on one panel per stream, sharing the time axis.

    Args:
        streams: The streams, one panel each, in order.
        layers: What to draw, in order (later layers on top).
        limits: ``{stream: series}`` that set the panel's y range; markers
            beyond it are drawn at its edge. Default: everything drawn.
        units: ``{stream: units}`` for the y labels.
        window: Draw only ``(start, end)``.
        timezone: Show the times in this zone.
        title_text: The figure's title.
        panel_titles: ``{stream: title}`` over single panels.
        ylabel: The y label, or ``{stream: label}`` (default: stream [units]).
        ax: Draw into this axes (one stream only). What is already there
            keeps its scale and label, and the figure gets one legend.
        figsize: The figure's size.
        panel_height: Inches per panel.
        save: See :data:`SaveAs`.
        show: Call ``plt.show()`` after drawing, so a script opens the figure
            in a window and waits until it is closed. A notebook shows the
            returned figure anyway, so there it does nothing.
        name: The file name ``save=True`` uses.

    Returns:
        The matplotlib figure.
    """
    streams = list(streams)
    if not streams:
        raise SignalConfigError("nothing to draw: no streams.")
    if ax is not None:
        if len(streams) != 1:
            raise SignalConfigError(
                f"ax= draws one stream, but {len(streams)} were asked for: "
                f"{streams}. Pick one with streams=."
            )
        had = ax.has_data()
        before_lim, before_label = ax.get_ylim(), ax.get_ylabel()
        style(ax)
        fig, axes = ax.figure, [ax]
    else:
        had, before_lim, before_label = False, None, ""
        fig, axes = new_figure(
            len(streams),
            1,
            figsize=figsize or (10, 0.7 + panel_height * len(streams)),
            sharex=True,
        )
        axes = flat(axes)
    units = units or {}
    for panel, stream in zip(axes, streams, strict=True):
        mine = [layer for layer in layers if layer.stream == stream]
        given = (limits or {}).get(stream)
        source = (
            given
            if given is not None
            else [layer.y for layer in mine if layer.kind in ("line", "marker")]
        )
        lim = _limits([cut(s, window, timezone) for s in source])
        if had and lim is not None:  # an overlay: keep what is drawn in view
            lim = (min(lim[0], before_lim[0]), max(lim[1], before_lim[1]))
        for layer in mine:
            _draw(panel, layer, window, timezone, lim)
        if lim is not None:
            panel.set_ylim(*lim)
        unit = units.get(stream)
        given_label = ylabel.get(stream) if isinstance(ylabel, Mapping) else ylabel
        if given_label is None and had and before_label:
            given_label = before_label
        style(panel, given_label or (f"{stream} [{unit}]" if unit else stream))
        if (
            panel_titles
            and stream in panel_titles
            and not (panel is axes[0] and title_text)
        ):
            title(panel, panel_titles[stream])
        if isinstance(_first_index(mine), pd.DatetimeIndex):
            time_axis(panel)
    title(axes[0] if ax is None else ax, title_text)
    figure_legend(fig)
    return finish(fig, save, name, show=show)


def _first_index(layers: Sequence[Layer]) -> pd.Index | None:
    for layer in layers:
        return layer.y.index
    return None


def figure_legend(fig: Any) -> Any:
    """Give a figure one legend, right of its panels, of everything labelled.

    The plot methods call it; call it yourself after adding your own lines
    to one of their figures. Labels repeated across panels appear once.
    Returns ``fig``.
    """
    for old in list(fig.legends):
        old.remove()
    for ax in fig.axes:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    seen: dict[str, Any] = {}
    for ax in fig.axes:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            if label and not label.startswith("_"):
                seen.setdefault(label, handle)
    if seen:
        fig.legend(
            list(seen.values()),
            list(seen),
            loc="outside right upper",
            frameon=False,
            fontsize=8,
        )
    return fig


def changed(before: pd.Series, after: pd.Series) -> pd.Series:
    """True where a value differs (NaN equals NaN), on both indexes together."""
    index = before.index.union(after.index)
    a = before.reindex(index).to_numpy(dtype=float)
    b = after.reindex(index).to_numpy(dtype=float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    return pd.Series(~same, index=index)


@dataclass
class StepDraw:
    """What one step did to one stream: its layers and the counts in view."""

    layers: list[Layer]
    counts: dict[str, int]
    regrid: bool = False
    line: bool = False
    """The step is drawn as its dashed output line, not as markers."""
    is_result: bool = False
    """Its output line is the result itself, so it isn't drawn twice."""


def step_layers(
    stream: str,
    before: pd.Series,
    after: pd.Series,
    look: Mapping[str, str],
    *,
    window: Window = None,
    timezone: str | None = None,
    excluded: pd.Series | None = None,
    filled: pd.Series | None = None,
    result: pd.Series | None = None,
) -> StepDraw:
    """The layers that show what one step did to one stream, and what in view.

    Values the step removed (NaN after it) are hollow markers at their value
    before; values it changed are solid markers at their new value. A step that
    changed most of what is in view (a calibration) is drawn as its output
    line, dashed, unless that line is the ``result`` itself (no later step
    changed it), which is drawn anyway. A step that put the stream on a new
    time grid (align, resample) only gets a legend entry: its output is the
    line drawn anyway.

    Args:
        stream: The stream.
        before: Its values before the step (empty if the step made it).
        after: Its values after.
        look: The step's colour and marker.
        window: Count only what is in ``(start, end)``.
        timezone: The zone the window is in, if not UTC.
        excluded: True where the step's removals are exclusions (``Mask``).
        filled: True where the step's new values are fills (an imputer).
        result: The stream after the last step, to tell whether a step's
            output line is the result.
    """
    if len(before) and not before.index.isin(after.index).all():
        return StepDraw([], {}, regrid=True)
    diff = changed(before, after)
    b = before.reindex(diff.index)
    a = after.reindex(diff.index)
    gone = diff & a.isna() & b.notna()
    new = diff & a.notna()
    if not len(before):
        word_new = "new stream"
    elif filled is not None and filled.reindex(diff.index, fill_value=False)[new].any():
        word_new = "filled"
    else:
        word_new = "changed"
    left_out = (
        excluded.reindex(diff.index, fill_value=False)
        if excluded is not None
        else pd.Series(False, index=diff.index)
    )

    def seen(mask: pd.Series) -> int:
        return int(cut(mask, window, timezone).sum())

    counts = {
        "removed": seen(gone & ~left_out),
        "excluded": seen(gone & left_out),
        word_new: seen(new),
    }
    counts = {k: v for k, v in counts.items() if v}
    in_view = cut(after, window, timezone)
    layers = []
    if gone.any():
        layers.append(Layer(stream, b[gone], kind="marker", hollow=True, **look))
    line = is_result = False
    if new.any():
        if not len(before) or new.sum() > LINE_SHARE * max(in_view.notna().sum(), 1):
            line = True
            final = cut(result, window, timezone) if result is not None else None
            is_result = final is not None and not changed(in_view, final).any()
            if not is_result:
                layers.append(
                    Layer(
                        stream,
                        after,
                        kind="line",
                        color=look["color"],
                        options={"lw": 1.0, "ls": "--", "zorder": 3},
                    )
                )
        else:
            layers.append(
                Layer(stream, a[new], kind="marker", options={"ms": 4}, **look)
            )
    return StepDraw(layers, counts, line=line, is_result=is_result)


def step_label(head: str, counts: Mapping[str, int]) -> str:
    """``"3. stuck: 36 removed"``: a step's legend entry."""
    parts = [k if k == "new stream" else f"{v} {k}" for k, v in counts.items() if v]
    return f"{head}: {', '.join(parts)}" if parts else head


def near(values: pd.Series, reference: pd.Series, spread: float = 2.0) -> pd.Series:
    """The values within ``spread`` times the reference's range of it.

    What sets a panel's scale: outliers show, error codes like -999 don't.
    """
    lo, hi = reference.min(), reference.max()
    if pd.isna(lo):
        return values
    width = float(hi - lo) or abs(float(hi)) or 1.0
    return values[values.between(lo - spread * width, hi + spread * width)]


def name_of(*parts: object) -> str:
    """A file name made from parts (see :func:`flexsignal.viz.saving.slug`)."""
    return slug(*parts)
