"""Seeded, plant-like synthetic data with known injected faults.

This is flex-signal's main source of test, example and benchmark data. Every
case keeps three things:

- the underlying noise-free signal (``underlying``);
- the fault-free measurement (``clean``: the signal plus sensor noise);
- the observed data with faults injected (``observed``), together with an exact
  boolean mask of where each fault was injected.

Because the ground truth is known, tests can assert that a cleaner flags
*exactly* the injected faults, and that an imputer recovers values to a known
accuracy.

Example:
    >>> from flexsignal.testing import synthetic
    >>> case = synthetic.plant(seed=1).with_spikes("flow", count=5)
    >>> int(case.fault_mask("spike", "flow").sum())
    5
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from flexsignal.core.flags import QUALITY_FLAGS, Flag
from flexsignal.core.frame import SignalFrame

__all__ = ["STREAMS", "CaseStep", "SyntheticCase", "abcd", "digester", "plant"]

STREAMS: dict[str, dict[str, object]] = {
    "flow": {"units": "m^3/hr", "noise": 1.0},
    "pressure": {"units": "bar", "noise": 0.02},
    "temperature": {"units": "degC", "noise": 0.1},
    "pump_on": {"units": None, "noise": 0.0},
    "reference_flow": {"units": "m^3/hr", "noise": 0.2},
}
"""Streams :func:`plant` generates, with units and sensor-noise standard deviation."""


_SHIFT_FAULTS = frozenset({"calibration", "drift", "step"})
"""Fault kinds that shift values over a long stretch, rather than spoil samples."""


_SCORED_FAULTS = ("spike", "stuck", "out_of_range")
"""Fault kinds a cleaner is expected to flag, sample by sample."""


@dataclass(frozen=True)
class CaseStep:
    """One ``with_*`` call on a :class:`SyntheticCase`: what it did to one stream."""

    call: str
    """The call, e.g. ``with_spikes('flow', count=6, size=40)``."""
    stream: str
    """The stream it changed."""
    mask: pd.Series
    """True at the samples it injected a fault into."""
    values: pd.Series
    """The values it left there (NaN for a gap)."""


def _recorded(method: Callable[..., SyntheticCase]) -> Callable[..., SyntheticCase]:
    """Record a ``with_*`` call in the new case's ``steps``."""

    @functools.wraps(method)
    def wrapper(self: SyntheticCase, stream: str, **options: Any) -> SyntheticCase:
        case = method(self, stream, **options)
        mask = pd.Series(False, index=case.observed.index)
        for kind, now in case.faults.items():
            mask |= now[stream] & ~self.fault_mask(kind, stream)
        args = ", ".join([repr(stream)] + [f"{k}={v!r}" for k, v in options.items()])
        step = CaseStep(
            call=f"{method.__name__}({args})",
            stream=stream,
            mask=mask,
            values=case.observed[stream][mask],
        )
        return replace(case, steps=(*self.steps, step))

    return wrapper


@dataclass(frozen=True)
class SyntheticCase:
    """A synthetic dataset with known faults; ``with_*`` methods return a new case."""

    underlying: pd.DataFrame
    """The noise-free signal."""
    clean: pd.DataFrame
    """The fault-free measurement, i.e. the signal plus sensor noise."""
    observed: pd.DataFrame
    """The measurement with every injected fault applied."""
    units: dict[str, str | None]
    """Units per stream."""
    noise: dict[str, float]
    """Sensor-noise standard deviation per stream."""
    seed: int
    """Base seed. Each injection draws from its own stream derived from it."""
    faults: dict[str, pd.DataFrame] = field(default_factory=dict)
    """Fault kind → boolean frame that is True where that fault was injected."""
    steps: tuple[CaseStep, ...] = ()
    """Every ``with_*`` call, in order (what :meth:`plot_steps` draws)."""

    # -- access --------------------------------------------------------------------

    def signal(self) -> SignalFrame:
        """Return the observed data as a SignalFrame, with units."""
        return SignalFrame.from_frame(
            self.observed, units={k: v for k, v in self.units.items() if v}
        )

    def fault_mask(
        self, kind: str, stream: str | None = None
    ) -> pd.DataFrame | pd.Series:
        """Return where a fault kind was injected.

        Args:
            kind: e.g. ``"spike"``, ``"stuck"``, ``"gap"``, ``"out_of_range"``.
            stream: One stream, or None for all streams.

        Returns:
            A boolean Series (one stream) or DataFrame. All False if the fault was
            never injected.
        """
        mask = self.faults.get(kind)
        if mask is None:
            mask = pd.DataFrame(
                False, index=self.observed.index, columns=self.observed.columns
            )
        return mask[stream] if stream is not None else mask

    def any_fault(self, stream: str) -> pd.Series:
        """Return where any fault was injected into ``stream``."""
        out = pd.Series(False, index=self.observed.index)
        for mask in self.faults.values():
            out |= mask[stream]
        return out

    # -- figures -----------------------------------------------------------------------

    def _plot_streams(
        self, streams: str | Sequence[str] | None, touched: list[str]
    ) -> list[str]:
        if streams is None:
            return touched or list(self.observed.columns)
        streams = [streams] if isinstance(streams, str) else list(streams)
        for stream in streams:
            self._check_stream(stream)
        return streams

    def _limits(self, stream: str) -> list[pd.Series]:
        """The clean data, and observed values near it (not error codes)."""
        clean = self.clean[stream]
        spread = float(clean.max() - clean.min()) or 1.0
        observed = self.observed[stream]
        near = observed.between(clean.min() - 2 * spread, clean.max() + 2 * spread)
        return [clean, observed[near]]

    def plot_steps(
        self,
        streams: str | Sequence[str] | None = None,
        *,
        window: Any = None,
        timezone: str | None = None,
        title: str | None = None,
        figsize: Any = None,
        save: Any = None,
        show: bool = False,
    ) -> Any:
        """Draw every ``with_*`` call: one panel per stream it changed.

        The fault-free data is a thick grey line and the observed data a blue
        one; every call has its own colour and marker at the samples it changed
        (hollow, on the fault-free value, where it removed them). A fault that
        shifts a long stretch (drift, step) is drawn as a line. Values off the
        scale, like error codes, are drawn at its edge. Needs matplotlib
        (``pip install flex-signal[viz]``).

        Args:
            streams: One stream, several, or None for every stream a call
                changed.
            window: Draw only ``(start, end)``, or a duration such as ``"24h"``
                for the end of the data.
            timezone: Show the times in this zone (default: UTC).
            title: The figure's title.
            figsize: The figure's size.
            save: ``"name"`` saves into the figure directory
                (:func:`flexsignal.viz.configure`), True under ``case_steps``;
                None saves only with autosave on.
            show: Call ``plt.show()`` after drawing, so a script opens the figure
                in a window and waits until it is closed. A notebook shows the
                returned figure anyway, so there it does nothing.

        Returns:
            The matplotlib figure.

        Example:
            >>> from flexsignal.testing import synthetic
            >>> case = synthetic.plant().with_spikes("flow").with_gaps("flow")
            >>> fig = case.plot_steps()
        """
        from flexsignal.viz.draw import (  # noqa: PLC0415
            LINE_SHARE,
            Layer,
            draw_streams,
            resolve_window,
            step_look,
        )
        from flexsignal.viz.style import COLORS  # noqa: PLC0415

        window = resolve_window(window, self.observed.index)

        touched = list(dict.fromkeys(step.stream for step in self.steps))
        streams = self._plot_streams(streams, touched)
        layers = []
        for stream in streams:
            layers.append(
                Layer(
                    stream,
                    self.clean[stream],
                    label="fault-free",
                    color=COLORS["truth"],
                    options={"lw": 2.2},
                )
            )
            layers.append(
                Layer(
                    stream,
                    self.observed[stream],
                    label="observed",
                    color=COLORS["signal"],
                    options={"lw": 0.9},
                )
            )
        for i, step in enumerate(self.steps):
            if step.stream not in streams:
                continue
            look = step_look(i)
            values = step.values
            if len(values) > LINE_SHARE * len(self.observed):
                layers.append(
                    Layer(
                        step.stream,
                        values.reindex(self.observed.index),
                        label=step.call,
                        color=look["color"],
                        options={"lw": 1.2},
                    )
                )
                continue
            kept, gone = values.dropna(), values[values.isna()]
            label = step.call
            if len(kept):
                layers.append(
                    Layer(step.stream, kept, label=label, kind="marker", **look)
                )
                label = None
            if len(gone):
                at = self.clean[step.stream].reindex(gone.index)
                layers.append(
                    Layer(
                        step.stream, at, label=label, kind="marker", hollow=True, **look
                    )
                )
        return draw_streams(
            streams,
            layers,
            limits={s: self._limits(s) for s in streams},
            units=self.units,
            window=window,
            timezone=timezone,
            title_text=title or "What each with_* call did",
            figsize=figsize,
            save=save,
            show=show,
            name="case_steps",
        )

    def plot_detection(
        self,
        result: Any,
        streams: str | Sequence[str] | None = None,
        *,
        flag: Flag | int = QUALITY_FLAGS,
        kinds: Sequence[str] = _SCORED_FAULTS,
        window: Any = None,
        timezone: str | None = None,
        title: str | None = None,
        figsize: Any = None,
        save: Any = None,
        show: bool = False,
    ) -> Any:
        """Score a cleaner's flags against the faults this case injected.

        On the observed data, a flagged fault is *caught* (green dot), a flagged
        good value a *false alarm* (orange x), and an unflagged fault *missed*
        (orange square). Each panel's title counts them.

        Args:
            result: The cleaned data: a SignalFrame, or what
                :func:`flexsignal.run` returned.
            streams: One stream, several, or None for every stream with faults
                of ``kinds``.
            flag: The flags that count as flagged (default: every cleaner's).
            kinds: The fault kinds to score. Gaps aren't flagged by cleaners,
                and drift and steps are corrected rather than removed.
            window: Draw only ``(start, end)``, or a duration such as ``"24h"``
                for the end of the data; the counts are of what is in it.
            timezone: Show the times in this zone.
            title: The figure's title (default, for one stream: the counts).
            figsize: The figure's size.
            save: As in :meth:`plot_steps`; True saves under ``case_detection``.
            show: Call ``plt.show()`` after drawing, so a script opens the figure
                in a window and waits until it is closed. A notebook shows the
                returned figure anyway, so there it does nothing.

        Returns:
            The matplotlib figure.
        """
        from flexsignal.viz.draw import (  # noqa: PLC0415
            Layer,
            cut,
            draw_streams,
            resolve_window,
        )
        from flexsignal.viz.style import COLORS  # noqa: PLC0415

        window = resolve_window(window, self.observed.index)

        sf = getattr(result, "signal", result)
        faulty = {s: self._faults_of(s, kinds) for s in self.observed.columns}
        streams = self._plot_streams(
            streams, [s for s, m in faulty.items() if m.any() and s in sf]
        )
        layers, titles = [], {}
        for stream in streams:
            observed = self.observed[stream]
            fault = faulty[stream]
            flagged = sf.has_flag(Flag(int(flag)))[stream].reindex(
                observed.index, fill_value=False
            )
            groups = {
                "caught": (flagged & fault, {"marker": "o", "color": COLORS["filled"]}),
                "false alarm": (
                    flagged & ~fault,
                    {"marker": "x", "color": COLORS["fault"]},
                ),
                "missed": (
                    ~flagged & fault,
                    {"marker": "s", "color": COLORS["fault"], "hollow": True},
                ),
            }
            layers.append(
                Layer(
                    stream,
                    observed,
                    label="observed",
                    color=COLORS["truth"],
                    options={"lw": 0.9},
                )
            )
            counts = []
            for name, (where, look) in groups.items():
                n = int(cut(where, window, timezone).sum())
                word = "false alarms" if name == "false alarm" and n != 1 else name
                counts.append(f"{n} {word}")
                if n:
                    layers.append(
                        Layer(
                            stream, observed[where], label=name, kind="marker", **look
                        )
                    )
            titles[stream] = f"{stream}: " + ", ".join(counts)
        if len(streams) == 1 and title is None:
            title = titles[streams[0]]
        return draw_streams(
            streams,
            layers,
            limits={s: self._limits(s) for s in streams},
            units=self.units,
            window=window,
            timezone=timezone,
            title_text=title,
            panel_titles=titles,
            figsize=figsize,
            save=save,
            show=show,
            name="case_detection",
        )

    def _faults_of(self, stream: str, kinds: Sequence[str]) -> pd.Series:
        out = pd.Series(False, index=self.observed.index)
        for kind in kinds:
            if kind in self.faults:
                out |= self.faults[kind][stream]
        return out

    # -- injection helpers -----------------------------------------------------------

    def _rng(self, salt: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, len(self.faults), salt])

    def _free_starts(self, stream: str, length: int, margin: int) -> np.ndarray:
        """Start positions where a run of ``length`` fits clear of earlier faults.

        Faults that only shift values over a long stretch (calibration, drift,
        step) don't block a new fault; anything else does.
        """
        busy = np.zeros(len(self.observed), dtype=bool)
        for kind, mask in self.faults.items():
            if kind not in _SHIFT_FAULTS:
                busy |= mask[stream].to_numpy()
        n = len(busy)
        padded = (
            np.convolve(
                busy.astype(int), np.ones(2 * margin + 1, dtype=int), mode="same"
            )
            > 0
        )
        starts = []
        for start in range(margin, n - length - margin):
            if not padded[start : start + length].any():
                starts.append(start)
        return np.array(starts, dtype=int)

    def _pick_runs(
        self, stream: str, count: int, length: int, spacing: int, salt: int
    ) -> list[int]:
        rng = self._rng(salt)
        chosen: list[int] = []
        candidates = self._free_starts(stream, length, spacing)
        rng.shuffle(candidates)
        for start in candidates:
            if all(abs(start - c) > length + spacing for c in chosen):
                chosen.append(int(start))
                if len(chosen) == count:
                    break
        if len(chosen) < count:
            raise ValueError(
                f"only room for {len(chosen)} of {count} {length}-sample faults in "
                f"{stream!r} with spacing {spacing}; use fewer or a longer dataset."
            )
        return sorted(chosen)

    def _with_fault(
        self, kind: str, stream: str, positions: np.ndarray, new_values: np.ndarray
    ) -> SyntheticCase:
        observed = self.observed.copy()
        column = observed[stream].to_numpy(copy=True)
        column[positions] = new_values
        observed[stream] = column
        faults = dict(self.faults)
        mask = self.fault_mask(kind).copy()
        col_mask = mask[stream].to_numpy(copy=True)
        col_mask[positions] = True
        mask[stream] = col_mask
        faults[kind] = mask
        return replace(self, observed=observed, faults=faults)

    def _check_stream(self, stream: str) -> None:
        if stream not in self.observed.columns:
            raise ValueError(
                f"no stream {stream!r}; streams are {list(self.observed.columns)}"
            )

    # -- faults ------------------------------------------------------------------------

    @_recorded
    def with_spikes(
        self, stream: str, *, count: int = 5, size: float = 40.0, spacing: int = 30
    ) -> SyntheticCase:
        """Add isolated one-sample spikes, ``size`` noise standard deviations high.

        Spikes alternate up and down, and are at least ``spacing`` samples from
        each other and from earlier faults. Fault kind: ``"spike"``.
        """
        self._check_stream(stream)
        starts = np.array(self._pick_runs(stream, count, 1, spacing, salt=1))
        sigma = self.noise[stream] or 1.0
        signs = np.where(np.arange(count) % 2 == 0, 1.0, -1.0)
        values = self.observed[stream].to_numpy()[starts] + signs * size * sigma
        return self._with_fault("spike", stream, starts, values)

    @_recorded
    def with_stuck(
        self, stream: str, *, count: int = 1, length: int = 36, spacing: int = 30
    ) -> SyntheticCase:
        """Freeze the sensor: hold the first value of a run for ``length`` samples.

        Fault kind: ``"stuck"``. The mask covers the whole run, including its
        first sample, which keeps its true value but is part of the flat line.
        """
        self._check_stream(stream)
        starts = self._pick_runs(stream, count, length, spacing, salt=2)
        case = self
        for start in starts:
            positions = np.arange(start, start + length)
            held = np.full(length, case.observed[stream].iloc[start])
            case = case._with_fault("stuck", stream, positions, held)
        return case

    @_recorded
    def with_gaps(
        self, stream: str, *, count: int = 3, length: int = 2, spacing: int = 30
    ) -> SyntheticCase:
        """Remove ``count`` runs of ``length`` consecutive samples (set them to NaN).

        Fault kind: ``"gap"``.
        """
        self._check_stream(stream)
        starts = self._pick_runs(stream, count, length, spacing, salt=3)
        positions = np.concatenate([np.arange(s, s + length) for s in starts])
        return self._with_fault(
            "gap", stream, positions, np.full(len(positions), np.nan)
        )

    @_recorded
    def with_out_of_range(
        self, stream: str, *, count: int = 5, value: float = -999.0, spacing: int = 30
    ) -> SyntheticCase:
        """Replace ``count`` samples with a sentinel such as an error code.

        Fault kind: ``"out_of_range"``.
        """
        self._check_stream(stream)
        starts = np.array(self._pick_runs(stream, count, 1, spacing, salt=4))
        return self._with_fault("out_of_range", stream, starts, np.full(count, value))

    @_recorded
    def with_drift(
        self, stream: str, *, start: int, rate_per_day: float
    ) -> SyntheticCase:
        """Add a linear calibration drift from sample ``start`` onward.

        Fault kind: ``"drift"``. The mask covers every drifted sample.
        """
        self._check_stream(stream)
        index = self.observed.index
        elapsed_days = (
            index[start:] - index[start]
        ).total_seconds().to_numpy() / 86400.0
        positions = np.arange(start, len(index))
        values = self.observed[stream].to_numpy()[start:] + rate_per_day * elapsed_days
        return self._with_fault("drift", stream, positions, values)

    @_recorded
    def with_step(self, stream: str, *, start: int, size: float) -> SyntheticCase:
        """Add a constant offset from sample ``start`` on, like a bad recalibration.

        Fault kind: ``"step"``.
        """
        self._check_stream(stream)
        positions = np.arange(start, len(self.observed))
        values = self.observed[stream].to_numpy()[start:] + size
        return self._with_fault("step", stream, positions, values)


def plant(
    *,
    start: str = "2025-01-06",
    periods: int = 7 * 288,
    freq: str = "5min",
    seed: int = 0,
    pump_off_periods: int = 0,
    reference_hours: tuple[int, int] = (9, 11),
    noise: Mapping[str, float] | None = None,
) -> SyntheticCase:
    """Generate a plant-like dataset with no faults yet.

    The streams:

    - ``flow`` (m^3/hr): around 100, with a daily cycle (±30, peaking in the
      afternoon) and a weekly cycle (±5). It is 0 whenever the pump is off.
    - ``pressure`` (bar): 4 + 0.01 × flow, so it correlates with flow.
    - ``temperature`` (degC): 15, with a daily cycle of ±3.
    - ``pump_on`` (0/1): 1, except in ``pump_off_periods`` random blocks of 2–6 h.
    - ``reference_flow`` (m^3/hr): a trusted, precise meter for the same flow. It
      reports only between ``reference_hours`` each day, and is NaN otherwise.
      ``calibrate`` can use it to correct ``flow``.

    Args:
        start: First timestamp (UTC).
        periods: Number of samples.
        freq: Sample spacing.
        seed: Seed for the noise, pump-off blocks and every later fault injection.
        pump_off_periods: How many pump-off blocks to add.
        reference_hours: ``(first_hour, end_hour)``, in UTC, of the reference
            meter's daily reporting window.
        noise: Override the sensor-noise standard deviation per stream.

    Returns:
        A :class:`SyntheticCase` with ``observed == clean``.
    """
    rng = np.random.default_rng([seed, 0])
    index = pd.date_range(start, periods=periods, freq=freq, tz="UTC", name="time")
    hours = (index - index[0]).total_seconds().to_numpy() / 3600.0
    hour_of_day = index.hour.to_numpy() + index.minute.to_numpy() / 60.0

    step_hours = pd.Timedelta(freq).total_seconds() / 3600.0
    pump_on = 1.0 - _blocks(rng, periods, pump_off_periods, (2, 6), step_hours)

    daily = np.sin(2 * np.pi * (hour_of_day - 9.0) / 24.0)
    weekly = np.sin(2 * np.pi * hours / (24.0 * 7))
    flow = (100.0 + 30.0 * daily + 5.0 * weekly) * pump_on
    underlying = pd.DataFrame(
        {
            "flow": flow,
            "pressure": 4.0 + 0.01 * flow,
            "temperature": 15.0 + 3.0 * daily,
            "pump_on": pump_on,
            "reference_flow": flow,
        },
        index=index,
    )
    sigma = {name: float(info["noise"]) for name, info in STREAMS.items()}
    sigma.update(noise or {})
    clean = underlying.copy()
    for name in clean.columns:
        if sigma[name]:
            clean[name] = clean[name] + rng.normal(0.0, sigma[name], periods)
    in_window = (hour_of_day >= reference_hours[0]) & (hour_of_day < reference_hours[1])
    clean.loc[~in_window, "reference_flow"] = np.nan
    underlying.loc[~in_window, "reference_flow"] = np.nan
    units = {name: info["units"] for name, info in STREAMS.items()}
    return SyntheticCase(
        underlying=underlying,
        clean=clean,
        observed=clean.copy(),
        units=units,  # type: ignore[arg-type]
        noise=sigma,
        seed=seed,
    )


def _blocks(
    rng: np.random.Generator,
    periods: int,
    count: int,
    hours: tuple[float, float],
    step_hours: float,
) -> np.ndarray:
    on = np.zeros(periods)
    for _ in range(count):
        length = int(rng.uniform(*hours) / step_hours)
        begin = int(rng.integers(0, max(periods - length, 1)))
        on[begin : begin + length] = 1.0
    return on


def abcd(
    *,
    start: str = "2025-01-06",
    periods: int = 14 * 288,
    freq: str = "5min",
    seed: int = 0,
    gain: float = 0.85,
    offset: float = 6.0,
    drift_per_day: float = 0.0,
    reference_every: str = "6h",
    reference_length: str = "1h",
    c_blocks: int = 14,
    d_blocks: int = 14,
    reference_bias: float = 20.0,
) -> SyntheticCase:
    """Generate the A/B/C/D calibration problem.

    The streams:

    - ``A`` (m^3/hr): a meter that always reports but is miscalibrated. It reads
      ``gain × true + offset``, plus ``drift_per_day`` per day since the start,
      plus noise (standard deviation 1).
    - ``B`` (m^3/hr): a precise reference meter for the same quantity (noise
      0.3). It reports only for ``reference_length`` every ``reference_every``,
      and is NaN otherwise. It can't be trusted while C or D is on: it reads
      ``reference_bias`` too high while C is 1, and 0 while D is 1.
    - ``C`` and ``D`` (0/1): two on/off regimes, each in random blocks of 1-4 h.

    ``underlying["A"]`` is the true value that a corrected A should match.
    Fault kinds: ``"calibration"`` (all of A), ``"drift"`` (A, if
    ``drift_per_day``), ``"reference_bias"`` and ``"reference_off"`` (B).

    Args:
        start: First timestamp (UTC).
        periods: Number of samples.
        freq: Sample spacing.
        seed: Seed for noise and the C and D blocks.
        gain: A's gain error.
        offset: A's offset error, in m^3/hr.
        drift_per_day: How much A's offset grows per day.
        reference_every: How often B starts reporting.
        reference_length: How long B reports each time.
        c_blocks: How many blocks C is on for.
        d_blocks: How many blocks D is on for.
        reference_bias: How far B reads too high while C is on.

    Returns:
        A :class:`SyntheticCase`. ``clean`` holds a correctly calibrated A and an
        unbiased B.

    Example:
        >>> from flexsignal.testing import synthetic
        >>> case = synthetic.abcd(seed=1)
        >>> sorted(case.observed.columns)
        ['A', 'B', 'C', 'D']
    """
    rng = np.random.default_rng([seed, 7])
    index = pd.date_range(start, periods=periods, freq=freq, tz="UTC", name="time")
    hours = (index - index[0]).total_seconds().to_numpy() / 3600.0
    hour_of_day = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    step_hours = pd.Timedelta(freq).total_seconds() / 3600.0

    daily = np.sin(2 * np.pi * (hour_of_day - 9.0) / 24.0)
    weekly = np.sin(2 * np.pi * hours / (24.0 * 7))
    true = 100.0 + 30.0 * daily + 5.0 * weekly
    c = _blocks(rng, periods, c_blocks, (1.0, 4.0), step_hours)
    d = _blocks(rng, periods, d_blocks, (1.0, 4.0), step_hours)
    every_h = pd.Timedelta(reference_every).total_seconds() / 3600.0
    length_h = pd.Timedelta(reference_length).total_seconds() / 3600.0
    reporting = np.mod(hours, every_h) < length_h - 1e-9

    a_noise = rng.normal(0.0, 1.0, periods)
    b_noise = rng.normal(0.0, 0.3, periods)
    a_clean = true + a_noise
    b_clean = np.where(reporting, true + b_noise, np.nan)
    drift = drift_per_day * hours / 24.0
    a_observed = gain * true + offset + drift + a_noise
    b_observed = b_clean.copy()
    biased = reporting & (c == 1)
    off = reporting & (d == 1)
    b_observed[biased] += reference_bias
    b_observed[off] = 0.0

    underlying = pd.DataFrame(
        {"A": true, "B": np.where(reporting, true, np.nan), "C": c, "D": d},
        index=index,
    )
    clean = pd.DataFrame({"A": a_clean, "B": b_clean, "C": c, "D": d}, index=index)
    observed = pd.DataFrame(
        {"A": a_observed, "B": b_observed, "C": c, "D": d}, index=index
    )
    none = np.zeros(periods, dtype=bool)

    def mask(a: np.ndarray = none, b: np.ndarray = none) -> pd.DataFrame:
        return pd.DataFrame({"A": a, "B": b, "C": none, "D": none}, index=index)

    faults = {
        "calibration": mask(a=np.ones(periods, dtype=bool)),
        "reference_bias": mask(b=biased),
        "reference_off": mask(b=off),
    }
    if drift_per_day:
        faults["drift"] = mask(a=np.ones(periods, dtype=bool))
    return SyntheticCase(
        underlying=underlying,
        clean=clean,
        observed=observed,
        units={"A": "m^3/hr", "B": "m^3/hr", "C": None, "D": None},
        noise={"A": 1.0, "B": 0.3, "C": 0.0, "D": 0.0},
        seed=seed,
        faults=faults,
    )


def digester(
    *,
    start: str = "2025-01-01",
    periods: int = 28 * 24,
    freq: str = "1h",
    seed: int = 0,
    feed_mean: float = 8.0,
    no_feed_blocks: int = 3,
    fast_yield: float = 12.0,
    slow_yield: float = 8.0,
    fast_hours: float = 2.0,
    slow_hours: float = 72.0,
    meter_offset: float = 15.0,
    lab_hours: tuple[int, ...] = (8, 12, 16),
) -> SyntheticCase:
    """Generate an anaerobic digester: feed in, biogas out, and a lab check.

    The biogas comes from two pools of digestible feed:

    - a **fast** pool that turns feed into gas within hours (time constant
      ``fast_hours``), so gas follows the feed rate closely;
    - a **slow** pool (``slow_hours``) that gives a nearly constant baseline,
      which decays slowly when feeding stops.

    At a steady feed rate ``q`` the gas rate is ``(fast_yield + slow_yield) × q``.
    The process also has its own day-to-day variability (autocorrelated noise).

    The streams:

    - ``feed`` (m^3/hr): a daily feeding pattern (highest in the early afternoon)
      whose level changes from day to day, with noise; 0 during
      ``no_feed_blocks`` random outages of 4–12 h.
    - ``biogas`` (m^3/hr): the online gas meter. It always reports, but reads
      ``meter_offset`` too high, with noise (standard deviation 2).
    - ``biogas_lab`` (m^3/hr): a precise lab measurement of the same gas rate
      (noise 0.5), taken at ``lab_hours`` each day (UTC) and NaN otherwise.

    ``underlying["biogas"]`` is the true gas rate that a corrected meter should
    match. Fault kind: ``"calibration"`` (all of ``biogas``). Other faults can be
    added with the ``with_*`` methods.

    Args:
        start: First timestamp (UTC).
        periods: Number of samples.
        freq: Sample spacing.
        seed: Seed for the feed pattern, the outages and the noise.
        feed_mean: Mean feed rate while feeding, in m^3/hr.
        no_feed_blocks: How many feed outages to add.
        fast_yield: m^3 of gas per m^3 of feed from the fast pool.
        slow_yield: m^3 of gas per m^3 of feed from the slow pool.
        fast_hours: Time constant of the fast pool.
        slow_hours: Time constant of the slow pool.
        meter_offset: How far the online meter reads too high, in m^3/hr.
        lab_hours: Hours of the day (UTC) at which the lab samples.

    Returns:
        A :class:`SyntheticCase`. ``clean`` holds a correctly calibrated meter.

    Example:
        >>> from flexsignal.testing import synthetic
        >>> case = synthetic.digester(seed=1)
        >>> sorted(case.observed.columns)
        ['biogas', 'biogas_lab', 'feed']
    """
    rng = np.random.default_rng([seed, 11])
    index = pd.date_range(start, periods=periods, freq=freq, tz="UTC", name="time")
    step_hours = pd.Timedelta(freq).total_seconds() / 3600.0
    hour_of_day = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    day = ((index - index[0]) // pd.Timedelta("1D")).to_numpy()

    daily = 1.0 + 0.35 * np.sin(2 * np.pi * (hour_of_day - 8.0) / 24.0)
    day_level = 1.0 + rng.normal(0.0, 0.12, day.max() + 1)[day]
    feed_true = feed_mean * daily * day_level
    outage = _blocks(rng, periods, no_feed_blocks, (4.0, 12.0), step_hours)
    feed_true = np.where(outage == 1, 0.0, feed_true)

    fast_keep = np.exp(-step_hours / fast_hours)
    slow_keep = np.exp(-step_hours / slow_hours)
    fast = fast_yield * feed_true[0]
    slow = slow_yield * feed_mean  # start at the slow pool's steady state
    gas = np.empty(periods)
    process = 0.0
    shocks = rng.normal(0.0, 1.5, periods)
    for t in range(periods):
        fast = fast_keep * fast + (1 - fast_keep) * fast_yield * feed_true[t]
        slow = slow_keep * slow + (1 - slow_keep) * slow_yield * feed_true[t]
        process = 0.9 * process + shocks[t]  # the digester's own variability
        gas[t] = max(fast + slow + process, 0.0)

    lab = np.isin(index.hour.to_numpy(), lab_hours) & (index.minute.to_numpy() == 0)
    feed_noise = rng.normal(0.0, 0.1, periods) * (feed_true > 0)
    meter_noise = rng.normal(0.0, 2.0, periods)
    lab_noise = rng.normal(0.0, 0.5, periods)

    underlying = pd.DataFrame(
        {"feed": feed_true, "biogas": gas, "biogas_lab": np.where(lab, gas, np.nan)},
        index=index,
    )
    clean = pd.DataFrame(
        {
            "feed": feed_true + feed_noise,
            "biogas": gas + meter_noise,
            "biogas_lab": np.where(lab, gas + lab_noise, np.nan),
        },
        index=index,
    )
    observed = clean.copy()
    observed["biogas"] = clean["biogas"] + meter_offset
    none = np.zeros(periods, dtype=bool)
    faults = {
        "calibration": pd.DataFrame(
            {"feed": none, "biogas": ~none, "biogas_lab": none}, index=index
        )
    }
    return SyntheticCase(
        underlying=underlying,
        clean=clean,
        observed=observed,
        units={"feed": "m^3/hr", "biogas": "m^3/hr", "biogas_lab": "m^3/hr"},
        noise={"feed": 0.1, "biogas": 2.0, "biogas_lab": 0.5},
        seed=seed,
        faults=faults,
    )
