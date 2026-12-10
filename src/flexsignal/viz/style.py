"""The look every flex-signal figure shares: colours, axes, a figure maker."""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping
from typing import Any

from flexsignal.core import SignalConfigError

__all__ = [
    "COLORS",
    "PALETTE",
    "color_cycle",
    "new_figure",
    "require_mpl",
    "style",
    "time_axis",
    "wall_clock",
]

COLORS: dict[str, str] = {
    "signal": "#2b6cb0",
    "truth": "#a0aec0",
    "fault": "#dd6b20",
    "filled": "#2f855a",
    "excluded": "#edf2f7",
    "forecast": "#805ad5",
    "text": "#4a5568",
    "grid": "#e2e8f0",
}
"""The colour of each kind of thing drawn. ``signal`` is the data, ``truth`` a
reference, ``fault`` raw or removed values, ``filled`` imputed values,
``excluded`` periods left out and ``forecast`` forecasts; ``text`` and ``grid``
are for the axes."""

PALETTE: tuple[str, ...] = (
    "#2b6cb0",
    "#dd6b20",
    "#2f855a",
    "#805ad5",
    "#d53f8c",
    "#319795",
    "#d69e2e",
    "#4a5568",
)
"""Colours for several methods or variants in one figure, in order."""

DPI = 110
"""Screen resolution of a new figure; saving uses the configured ``dpi``."""


def require_mpl() -> Any:
    """Import matplotlib, or say how to install it.

    Raises:
        SignalConfigError: If matplotlib isn't installed.
    """
    try:
        import matplotlib  # noqa: PLC0415
    except ImportError as exc:
        raise SignalConfigError(
            "plotting needs matplotlib, which is not installed: install it with "
            "`pip install flex-signal[viz]`."
        ) from exc
    return matplotlib


def style(ax: Any, ylabel: str | None = None) -> Any:
    """Give an axes the shared look: light grid, no box, muted ticks.

    Args:
        ax: A matplotlib axes.
        ylabel: The y-axis label.

    Returns:
        ``ax``, so calls chain: ``style(ax, "m3/h").set_title(...)``.
    """
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["truth"])
    ax.tick_params(colors=COLORS["text"], labelsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=COLORS["text"])
    return ax


_FILE_BACKENDS = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
"""matplotlib backends that only write files: no window to show a figure in."""


def _in_notebook() -> bool:
    """Whether this runs in a notebook, which shows a cell's figure itself."""
    marimo = sys.modules.get("marimo")
    if marimo is not None and getattr(marimo, "running_in_notebook", None):
        try:
            if marimo.running_in_notebook():
                return True
        except Exception:  # noqa: BLE001  (an old marimo: not a notebook)
            pass
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython is not None else None
    return shell is not None and getattr(shell, "kernel", None) is not None


def _for_pyplot() -> bool:
    """Whether to make pyplot figures: a script with a window backend."""
    if _in_notebook():
        return False
    import matplotlib  # noqa: PLC0415

    backend = matplotlib.get_backend().lower()
    return backend not in _FILE_BACKENDS and "inline" not in backend


def new_figure(
    rows: int = 1,
    cols: int = 1,
    *,
    figsize: tuple[float, float] | None = None,
    **subplots: Any,
) -> tuple[Any, Any]:
    """Make a figure and its axes, already styled.

    In a script with a window backend, the figure is a pyplot one, so
    ``plt.show()`` opens it as usual. In a notebook (Jupyter, marimo) or with a
    file-only backend such as ``Agg``, it is a plain
    :class:`matplotlib.figure.Figure`: a notebook shows it when it is a cell's
    result, once, and it is never left open in pyplot.

    Args:
        rows: Rows of axes.
        cols: Columns of axes.
        figsize: Width and height in inches (default: 9 wide, about 2.4 a row).
        **subplots: Passed to :meth:`matplotlib.figure.Figure.subplots`
            (``sharex``, ``sharey``, ``height_ratios``, ...).

    Returns:
        ``(figure, axes)``: one axes, or an array of them.
    """
    require_mpl()
    size = figsize or (9, 0.5 + 2.4 * rows)
    fig = None
    if _for_pyplot():
        import matplotlib.pyplot as plt  # noqa: PLC0415

        try:
            fig = plt.figure(figsize=size, dpi=DPI, layout="constrained")
        except Exception:  # noqa: BLE001  (a broken GUI, e.g. Tk: draw anyway)
            fig = None
    if fig is None:
        from matplotlib.figure import Figure  # noqa: PLC0415

        fig = Figure(figsize=size, dpi=DPI, layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=True, **subplots)
    for ax in flat(axes):
        style(ax)
    return fig, axes


def color_cycle(
    names: Iterable[str], given: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Give each name a colour: from ``given`` if it's there, else ``PALETTE``.

    Example:
        >>> from flexsignal import viz
        >>> viz.color_cycle(["a", "b"], {"b": "#000000"})
        {'a': '#2b6cb0', 'b': '#000000'}
    """
    given = dict(given or {})
    free = [c for c in PALETTE if c not in given.values()] or list(PALETTE)
    out, i = {}, 0
    for name in names:
        if name in given:
            out[name] = given[name]
        else:
            out[name] = free[i % len(free)]
            i += 1
    return out


def flat(axes: Any) -> list[Any]:
    """The axes of a figure as a list, whether one or many."""
    return list(axes.flat) if hasattr(axes, "flat") else [axes]


def time_axis(ax: Any) -> Any:
    """Give an axes concise date ticks, as every viz figure has them.

    Hours within a day, days within a month, and so on. Returns ``ax``.
    """
    import matplotlib.dates as mdates  # noqa: PLC0415

    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    return ax


format_time_axis = time_axis


def wall_clock(index: Any, timezone: str | None = None) -> Any:
    """Times as viz figures draw them: in ``timezone`` (default: as stored), naive.

    Use it to add your own lines to a viz figure, e.g.
    ``ax.plot(viz.wall_clock(lab.index), lab, "D")``.
    """
    index = getattr(index, "index", index)
    if getattr(index, "tz", None) is None:
        return index
    return (index.tz_convert(timezone) if timezone else index).tz_localize(None)


def legend(target: Any, where: str | None = "above", **kw: Any) -> None:
    """A frameless legend, if anything is labelled.

    Args:
        target: An axes or a figure.
        where: ``"above"`` the axes, to the ``"right"`` of them, None for no
            legend, or a matplotlib ``loc`` inside them (``"upper right"``,
            ``"best"``, ...).
        **kw: Passed to ``legend`` (``ncols``, ...).
    """
    handles, labels = target.get_legend_handles_labels()
    if not handles or where in (None, "none"):
        return
    seen: dict[str, Any] = {}
    for h, label in zip(handles, labels, strict=True):
        seen.setdefault(label, h)
    if where == "above":
        kw.setdefault("loc", "lower left")
        kw.setdefault("bbox_to_anchor", (0, 1.0))
        kw.setdefault("ncols", min(len(seen), 5))
    elif where == "right":
        kw.setdefault("loc", "upper left")
        kw.setdefault("bbox_to_anchor", (1.01, 1.0))
        kw["ncols"] = 1
    else:
        kw["loc"] = where
    target.legend(list(seen.values()), list(seen), frameon=False, fontsize=8, **kw)


def title(ax: Any, text: str | None) -> None:
    """A left-aligned title, as every figure has it."""
    if text:
        ax.set_title(text, loc="left", fontsize=10, color="#1a202c")
