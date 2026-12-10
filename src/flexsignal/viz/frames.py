"""What :meth:`SignalFrame.plot` and the pipeline ``plot_steps`` methods draw."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from flexsignal.core import Flag, SignalConfigError, SignalFrame
from flexsignal.core.flags import QUALITY_FLAGS
from flexsignal.viz.draw import (
    Layer,
    SaveAs,
    Window,
    changed,
    cut,
    draw_streams,
    name_of,
    near,
    resolve_window,
    step_label,
    step_layers,
    step_look,
)
from flexsignal.viz.style import COLORS

__all__ = ["plot_frame", "plot_trace"]

FILLED = Flag.IMPUTED_SHORT | Flag.IMPUTED_MODEL
"""Flags of values an imputer filled."""

TRUTH = {"color": COLORS["truth"], "options": {"lw": 2.8, "alpha": 0.45, "zorder": 1}}
"""How a reference (``truth=``) is drawn: thick, pale, underneath."""


def _plain(columns: Sequence[str]) -> list[str]:
    """The streams that aren't a forecast's quantiles."""
    return [c for c in columns if not _quantile_of(c, columns)]


def _quantile_of(column: str, columns: Sequence[str]) -> bool:
    base, sep, q = column.rpartition("__q")
    return bool(sep) and q.isdigit() and base in columns


def _quantiles(sf: SignalFrame, stream: str) -> list[str]:
    prefix = f"{stream}__q"
    return sorted(
        (c for c in sf.columns if c.startswith(prefix) and c[len(prefix) :].isdigit()),
        key=lambda c: int(c[len(prefix) :]),
    )


def _streams(sf: SignalFrame, streams: str | Sequence[str] | None) -> list[str]:
    if streams is None:
        return _plain(sf.columns)
    streams = [streams] if isinstance(streams, str) else list(streams)
    missing = [s for s in streams if s not in sf]
    if missing:
        raise SignalConfigError(
            f"no streams named {missing}; streams are {sf.columns}.", field="streams"
        )
    return streams


def _truth(
    truth: Any, stream: str, data: Sequence[SignalFrame] = ()
) -> pd.Series | None:
    """The reference drawn under ``stream``'s panel, or None.

    ``truth`` is a SignalFrame or DataFrame (matched by stream name), a Series
    (under every panel), the name of a stream in ``data`` (under every panel),
    or ``{panel stream: any of those}`` (only under the panels it names).
    ``data`` is searched in order, so callers put the frame they prefer first.
    """
    if truth is None:
        return None
    if isinstance(truth, Mapping):
        return _truth(truth.get(stream), stream, data)
    if isinstance(truth, str):
        for frame in data:
            if truth in frame:
                return frame.stream(truth)
        names = sorted({c for frame in data for c in frame.columns})
        raise SignalConfigError(
            f"truth names no stream: {truth!r}; streams are {names}.", field="truth"
        )
    if isinstance(truth, SignalFrame):
        return truth.stream(stream) if stream in truth else None
    if isinstance(truth, pd.DataFrame):
        return truth[stream] if stream in truth else None
    if isinstance(truth, pd.Series):
        return truth
    raise SignalConfigError(
        "truth must be a stream name, {stream: reference}, a SignalFrame, a "
        f"DataFrame or a Series, not {type(truth).__name__}.",
        field="truth",
    )


def frame_layers(
    sf: SignalFrame,
    stream: str,
    *,
    label: str | None = None,
    color: str | None = None,
    window: Window = None,
    timezone: str | None = None,
    many: bool = False,
) -> list[Layer]:
    """A stream and its flags: what was removed, filled, excluded and forecast.

    The counts in the legend are of what is in ``window``. With a forecast,
    ``label`` and ``color`` are the forecast's; the history before it is drawn
    as the data, so several forecasts can share it.
    """
    values = sf.stream(stream)
    flags = sf.has_flag
    forecast = flags(Flag.FORECAST)[stream]
    excluded = flags(Flag.EXCLUDED)[stream]
    removed = flags(QUALITY_FLAGS)[stream] & values.isna()
    missing = values.isna() & ~excluded & ~forecast
    filled = flags(FILLED)[stream] & values.notna()

    def seen(mask: pd.Series) -> int:
        return int(cut(mask, window, timezone).sum())

    has_forecast = bool(forecast.any())
    value_label = stream if has_forecast or (many and not label) else (label or stream)
    if many and not label and not has_forecast:
        value_label = "values"
    layers = [
        Layer(
            stream, excluded, label="excluded", kind="span", color=COLORS["excluded"]
        ),
        Layer(
            stream,
            missing,
            label="missing",
            kind="span",
            color=COLORS["fault"],
            options={"alpha": 0.15},
        ),
        Layer(
            stream,
            values.where(~forecast),
            label=value_label,
            color=COLORS["signal"] if has_forecast else (color or COLORS["signal"]),
        ),
    ]
    if seen(removed):
        layers.append(
            Layer(
                stream,
                removed,
                label=f"removed ({seen(removed)})",
                kind="rug",
                color=COLORS["fault"],
            )
        )
    if seen(filled):
        layers.append(
            Layer(
                stream,
                values[filled],
                label=f"filled ({seen(filled)})",
                kind="marker",
                color=color or COLORS["filled"],
                options={"ms": 3.5},
            )
        )
    if has_forecast:
        look = color or COLORS["forecast"]
        qs = _quantiles(sf, stream)
        if len(qs) >= 2:
            lo = sf.stream(qs[0])[forecast]
            hi = sf.stream(qs[-1])[forecast]
            band = f"{qs[0][-3:]}-{qs[-1][-3:]}"
            layers.append(
                Layer(
                    stream,
                    lo,
                    y2=hi,
                    label=f"{label} {band}" if label else band,
                    kind="band",
                    color=look,
                )
            )
        layers.append(
            Layer(
                stream,
                values[forecast],
                label=label or "forecast",
                color=look,
                options={"lw": 1.4, "ls": "--"},
            )
        )
        layers.append(
            Layer(stream, values[forecast].iloc[:1], kind="vline", color="#a0aec0")
        )
    return layers


def plot_frame(
    sf: SignalFrame,
    streams: str | Sequence[str] | None = None,
    *,
    truth: Any = None,
    shade: pd.Series | None = None,
    shade_label: str = "shaded",
    window: Window = None,
    timezone: str | None = None,
    label: str | None = None,
    color: str | None = None,
    ylabel: str | Mapping[str, str] | None = None,
    title: str | None = None,
    ax: Any = None,
    figsize: tuple[float, float] | None = None,
    save: SaveAs = None,
    show: bool = False,
) -> Any:
    """Draw a SignalFrame (see :meth:`flexsignal.SignalFrame.plot`)."""
    streams = _streams(sf, streams)
    window = resolve_window(window, sf.index)
    layers: list[Layer] = []
    limits = {}
    for stream in streams:
        if shade is not None:
            layers.append(
                Layer(
                    stream,
                    shade.astype(bool),
                    label=shade_label,
                    kind="span",
                    color=COLORS["excluded"],
                )
            )
        ref = _truth(truth, stream, [sf])
        if ref is not None:
            layers.append(Layer(stream, ref, label="truth", **TRUTH))
        layers += frame_layers(
            sf,
            stream,
            label=label,
            color=color,
            window=window,
            timezone=timezone,
            many=len(streams) > 1,
        )
        limits[stream] = [s for s in (sf.stream(stream), ref) if s is not None] + [
            sf.stream(q) for q in _quantiles(sf, stream)
        ]
    return draw_streams(
        streams,
        layers,
        limits=limits,
        units=sf.units,
        window=window,
        timezone=timezone,
        title_text=title,
        ylabel=ylabel,
        ax=ax,
        figsize=figsize,
        save=save,
        show=show,
        name=name_of("frame", *streams),
    )


def _legend_look(
    regrid: bool, counts: Mapping[str, int] | None, look, drawn: set[str]
) -> dict:
    """A step's legend marker, as the step is drawn.

    A line for a regrid, a dashed line for a step drawn as its output line,
    and otherwise its marker, hollow if it only removed values.
    """
    if regrid:
        return {}
    if "line" in drawn:
        return {"ls": "--", "lw": 1.0}
    only_gone = counts is not None and set(counts) <= {"removed", "excluded"}
    return {
        "marker": look["marker"],
        "ls": "none",
        **({"mfc": "none", "mew": 1.2} if only_gone else {}),
    }


def _step_head(record: Mapping[str, Any], number: int) -> str:
    kind = record.get("kind", "step")
    name = record.get("name")
    return f"{number}. {kind}" + (f" ({name})" if name and name != kind else "")


def _maker(
    stream: str, frames: Sequence[SignalFrame], steps: Sequence[Any]
) -> tuple[SignalFrame, Any] | None:
    """The frame before, and the step, that made ``stream`` (None if an input)."""
    for before, after, step in zip(frames, frames[1:], steps, strict=False):
        if stream not in before and stream in after:
            return before, step
    return None


def _fit_layers(
    stream: str,
    maker: tuple[SignalFrame, Any] | None,
    window: Window,
    timezone: str | None,
) -> list[Layer]:
    """The reference values a fitting step used, and the ones it left out."""
    if maker is None or not hasattr(maker[1], "trusted_rows"):
        return []
    before, step = maker
    reference = getattr(step, "reference", None)
    if reference not in before:
        return []
    values = before.stream(reference)
    trusted = step.trusted_rows(before).reindex(values.index, fill_value=False)
    used = values[trusted & values.notna()]
    left_out = values[~trusted & values.notna()]

    def seen(part: pd.Series) -> int:
        return int(len(cut(part, window, timezone)))

    layers = []
    if seen(used):
        layers.append(
            Layer(
                stream,
                used,
                label=f"{reference}: fit on ({seen(used)})",
                kind="marker",
                color=COLORS["filled"],
                options={"ms": 3.5, "zorder": 4},
            )
        )
    if seen(left_out):
        layers.append(
            Layer(
                stream,
                left_out,
                label=f"{reference}: left out of the fit ({seen(left_out)})",
                kind="marker",
                marker="x",
                color=COLORS["fault"],
                options={"ms": 4.5, "mew": 1.2, "zorder": 4},
            )
        )
    return layers


def plot_trace(
    frames: Sequence[SignalFrame],
    *,
    name: str,
    streams: str | Sequence[str] | None = None,
    truth: Any = None,
    window: Window = None,
    timezone: str | None = None,
    ylabel: str | Mapping[str, str] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    save: SaveAs = None,
    show: bool = False,
    steps: Sequence[Any] = (),
) -> Any:
    """Draw what each step of a pipeline run did (see ``FittedPipeline.plot_steps``).

    Each step has one legend entry for the whole figure, counting what it did
    in view, over every panel. Steps that did nothing in view are left out.

    Args:
        frames: The input, then the frame after each step
            (:meth:`~flexsignal.FittedPipeline.trace`).
        name: The pipeline's name.
        streams: Which streams (default: every stream a step changed).
        truth: A reference drawn underneath: a stream name, looked up in the
            result and then the input; ``{stream: reference}``; or a frame with
            the same stream names, or a Series.
        window: Draw only ``(start, end)``, or a duration such as ``"24h"``
            for the end of the data.
        timezone: Show the times in this zone.
        ylabel: The y label, or ``{stream: label}``.
        title: The figure's title.
        figsize: The figure's size.
        save: See :data:`~flexsignal.viz.draw.SaveAs`.
        show: Call ``plt.show()`` after drawing, so a script opens the figure
            in a window and waits until it is closed. A notebook shows the
            returned figure anyway, so there it does nothing.
        steps: The pipeline's steps, one per frame after the first. A stream
            a step made from another (a calibration's output from its
            ``target``) is drawn with that stream as its input, and a step
            that fits on some rows (``trusted_rows``, as ``Calibrate`` has)
            marks the reference values it used and the ones it left out.
    """
    first, result = frames[0], frames[-1]
    pipeline_steps = list(steps)  # `steps` is reused below
    window = resolve_window(window, first.index, result.index)
    empty = pd.Series(dtype=float)

    def series(frame: SignalFrame, stream: str) -> pd.Series:
        return frame.stream(stream) if stream in frame else empty

    if streams is None:
        streams = [
            s
            for s in _plain(result.columns)
            if any(
                changed(series(a, s), series(b, s)).any()
                for a, b in zip(frames, frames[1:], strict=False)
            )
        ] or _plain(result.columns)
    else:
        streams = _streams(result, streams)

    base: list[Layer] = []
    steps: dict[int, list[Layer]] = {}
    counts: dict[int, dict[str, int]] = {}
    regrids: set[int] = set()
    # How each step is drawn, over the panels: "line", "result" or "marker".
    drawn_as: dict[int, set[str]] = {}
    limits = {}
    for stream in streams:
        ref = _truth(truth, stream, [result, first])
        if ref is not None:
            base.append(Layer(stream, ref, label="truth", **TRUTH))
        # A stream a step made from another (a calibration's output from its
        # target) has that stream, before the step, as its input.
        maker = _maker(stream, frames, pipeline_steps)
        source = getattr(maker[1], "target", None) if maker else None
        made_from = None
        if maker and isinstance(source, str) and source in maker[0]:
            made_from = maker[0].stream(source)
        given = first.stream(stream) if stream in first else made_from
        # An input no step changed is the result line: don't draw it twice.
        if given is not None and changed(given, result.stream(stream)).any():
            base.append(
                Layer(
                    stream,
                    given,
                    label="input",
                    color=COLORS["text"],
                    options={"lw": 0.8, "alpha": 0.7},
                )
            )
        # The result on top of every mark, so it is never hidden.
        base.append(
            Layer(
                stream,
                result.stream(stream),
                label="result",
                color=COLORS["signal"],
                options={"lw": 1.2, "zorder": 6},
            )
        )
        fit_marks = _fit_layers(stream, maker, window, timezone)
        base += fit_marks
        for i, (before, after) in enumerate(zip(frames, frames[1:], strict=False)):
            if stream not in after:
                continue
            new_flags = after.has_flag(FILLED | Flag.EXCLUDED)
            old = (
                before.has_flag(FILLED | Flag.EXCLUDED)[stream]
                if stream in before
                else None
            )
            excluded = after.has_flag(Flag.EXCLUDED)[stream]
            filled = new_flags[stream] & ~excluded
            if old is not None:
                old = old.reindex(filled.index, fill_value=False)
                filled = filled & ~old
            drawn = step_layers(
                stream,
                series(before, stream),
                after.stream(stream),
                step_look(i),
                window=window,
                timezone=timezone,
                excluded=excluded,
                filled=filled,
                result=result.stream(stream),
            )
            if drawn.regrid:
                regrids.add(i)
                steps.setdefault(i, [])
                continue
            if not drawn.counts:
                continue
            steps.setdefault(i, []).extend(drawn.layers)
            kind = "result" if drawn.is_result else "line" if drawn.line else "marker"
            drawn_as.setdefault(i, set()).add(kind)
            total = counts.setdefault(i, {})
            for k, v in drawn.counts.items():
                total[k] = total.get(k, 0) + v
        limits[stream] = [s for s in (result.stream(stream), ref) if s is not None]
        if made_from is not None:
            limits[stream].append(near(made_from, result.stream(stream)))
        limits[stream] += [near(m.y, result.stream(stream)) for m in fit_marks]
        if stream in first:
            limits[stream].append(near(first.stream(stream), result.stream(stream)))

    layers = list(base)
    for i in sorted(steps):
        record = frames[i + 1].history[-1] if frames[i + 1].history else {}
        head = _step_head(record, i + 1)
        text = f"{head}: new time grid" if i in regrids else step_label(head, counts[i])
        look = step_look(i)
        drawn = drawn_as.get(i, set())
        if drawn == {"result"}:
            # Its output is the result line itself: "result" already names it.
            continue
        # The legend entry, once for the figure, then the step's marks unlabelled.
        layers.append(
            Layer(
                streams[0],
                empty,
                label=text,
                kind="legend",
                color=look["color"],
                options=_legend_look(i in regrids, counts.get(i), look, drawn),
            )
        )
        layers += steps[i]
    return draw_streams(
        streams,
        layers,
        limits=limits,
        units=result.units,
        window=window,
        timezone=timezone,
        title_text=title or f"{name}: what each step did",
        ylabel=ylabel,
        figsize=figsize,
        save=save,
        show=show,
        name=name_of("steps", name),
    )
