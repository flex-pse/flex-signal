"""What :meth:`flexsignal.eval.BacktestResult.plot` draws."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from flexsignal.core import SignalConfigError
from flexsignal.viz.draw import SaveAs
from flexsignal.viz.saving import finish, slug
from flexsignal.viz.style import (
    COLORS,
    color_cycle,
    legend,
    new_figure,
    style,
    time_axis,
    title,
    wall_clock,
)

__all__ = ["draw_backtest"]


def _wall(ts: pd.Timestamp, timezone: str | None) -> pd.Timestamp:
    return wall_clock(pd.DatetimeIndex([ts]), timezone)[0]


def draw_backtest(
    forecasts: pd.DataFrame,
    summary: pd.DataFrame,
    baseline: str | None,
    stream: str | None = None,
    *,
    methods: Sequence[str] | None = None,
    folds: int | Sequence[int] | str | None = None,
    interval: str | bool | None = None,
    errors: bool = False,
    timezone: str | None = None,
    colors: Mapping[str, str] | None = None,
    ylabel: str | None = None,
    title_text: str | None = None,
    figsize: tuple[float, float] | None = None,
    legend_loc: str | None = "right",
    save: SaveAs = None,
    show: bool = False,
) -> Any:
    """Draw a backtest (see :meth:`flexsignal.eval.BacktestResult.plot`)."""
    df = forecasts
    if df.empty:
        raise SignalConfigError("the backtest has no forecasts to draw.")
    stream = stream or str(df["stream"].iloc[0])
    df = df[df["stream"] == stream]
    every = list(dict.fromkeys(df["method"]))
    methods = list(methods) if methods is not None else every
    unknown = [m for m in methods if m not in every]
    if unknown:
        raise SignalConfigError(
            f"no methods {unknown} in the backtest; it has {every}."
        )
    all_folds = sorted(df["fold"].unique())
    if folds == "last":
        chosen = [all_folds[-1]]
    elif folds is None:
        chosen = all_folds
    elif isinstance(folds, int | np.integer):
        chosen = [all_folds[folds]]
    else:
        chosen = list(folds)
    df = df[df["fold"].isin(chosen) & df["method"].isin(methods)]
    palette = color_cycle(methods, colors)
    if interval is None or interval is True:
        interval = methods[0]
    summary = summary[summary["stream"] == stream].set_index("method")

    def scored(method: str) -> str:
        if method not in summary.index:
            return method
        row = summary.loc[method]
        text = f"{method} (rmse {row['rmse']:#.3g}"
        if pd.notna(row["skill"]) and method != baseline:
            text += f", skill {row['skill']:.2f}"
        return text + ")"

    qcols = sorted(
        (c for c in df.columns if c.startswith("q") and c[1:].isdigit()),
        key=lambda c: int(c[1:]),
    )
    if errors:
        fig, (ax, err_ax) = new_figure(
            2, 1, figsize=figsize or (9, 5), sharex=True, height_ratios=[3, 1.6]
        )
    else:
        fig, ax = new_figure(figsize=figsize or (9, 3.2))
        err_ax = None

    def times(frame: pd.DataFrame) -> Any:
        t = pd.DatetimeIndex(frame["time"])
        if t.tz is not None:
            t = (t.tz_convert(timezone) if timezone else t).tz_localize(None)
        return t

    for fold in chosen:
        part = df[df["fold"] == fold]
        actual = part.drop_duplicates("time").sort_values("time")
        ax.plot(
            times(actual),
            actual["actual"],
            color=COLORS["truth"],
            lw=2.0,
            label="actual",
        )
        ax.axvline(
            _wall(pd.Timestamp(part["issue_time"].iloc[0]), timezone),
            color="#cbd5e0",
            lw=1,
            ls=":",
        )
        for method in methods:
            m = part[part["method"] == method].sort_values("time")
            if m.empty:
                continue
            if method == interval and len(qcols) >= 2:
                ax.fill_between(
                    times(m),
                    m[qcols[0]],
                    m[qcols[-1]],
                    color=palette[method],
                    alpha=0.15,
                    linewidth=0,
                    label=f"{method} {qcols[0]}-{qcols[-1]}",
                )
                if err_ax is not None:
                    err_ax.fill_between(
                        times(m),
                        m[qcols[0]] - m["actual"],
                        m[qcols[-1]] - m["actual"],
                        color=palette[method],
                        alpha=0.15,
                        linewidth=0,
                    )
            ax.plot(
                times(m),
                m["forecast"],
                color=palette[method],
                lw=1.2,
                label=scored(method),
            )
            if err_ax is not None:
                err_ax.plot(
                    times(m), m["forecast"] - m["actual"], color=palette[method], lw=1.0
                )
    time_axis(ax)
    style(ax, ylabel or stream)
    if err_ax is not None:
        err_ax.axhline(0, color=COLORS["truth"], lw=1)
        time_axis(err_ax)
        style(err_ax, "forecast - actual")
    title(ax, title_text)
    legend(ax, legend_loc, ncols=2)
    return finish(fig, save, slug("backtest", stream), show=show)
