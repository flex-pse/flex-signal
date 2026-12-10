"""A stream's timestamp mark ("start" or "end") is honoured across the suite.

The same measurements, stamped at the start of each period or at its end, are
the same data. Whatever a user does with them, every output that describes
periods must then agree: the same model time steps from ``to_grid``, the same
fit rows from ``fit_data``, the same bins from ``resample``. And every step,
run and file format that keeps metadata must keep the mark, so a stream that
was loaded as ``"start"`` is never silently treated as ``"end"`` later.

All data here is synthetic. Period ``p`` (the ``p``-th hour from ``D``) has the
value ``p**2 + 1``: distinct, non-linear values, so a value landing in the wrong
period changes a mean, a sum or an interpolation.
"""

import numpy as np
import pandas as pd
import pytest

import flexsignal as fs
from flexsignal.core import DEFAULT_TIMESTAMP, SignalConfigError
from flexsignal.handoff import FitPrep, GridOptions, fit_data, to_grid

D = pd.Timestamp("2025-01-10", tz="UTC")
MARKS = ("start", "end")


def _periods(freq="1h", count=72, first=-24):
    """Start times of ``count`` periods of ``freq`` from ``D + first * freq``."""
    step = pd.Timedelta(freq)
    return pd.date_range(D + first * step, periods=count, freq=freq), step


def _stamped(mark, *, freq="1h", count=72, first=-24, names=("x",), units="kW"):
    """The same periods' values, stamped at each period's start or its end."""
    starts, step = _periods(freq, count, first)
    p = ((starts - D) / step).to_numpy(dtype=float)
    index = starts if mark == "start" else starts + step
    frame = pd.DataFrame(
        {name: (k + 1) * (p**2 + 1) for k, name in enumerate(names)}, index=index
    )
    return fs.SignalFrame.from_frame(
        frame, units=dict.fromkeys(names, units), timestamp=mark
    )


def _marks(sf):
    return {c: m.timestamp or DEFAULT_TIMESTAMP for c, m in sf.meta.items()}


def _apply(sf, *steps):
    return fs.Pipeline(list(steps), name="check").fit(sf).apply_to(sf)


# -- every step keeps the mark ------------------------------------------------

# One instance of each built-in step that can run on hourly kW data, with the
# streams it makes. Steps are applied to streams "x" and "y" (and a total "t").
STEPS = {
    "align": fs.select.Align(freq="30min", tolerance="1min"),
    "calibrate": fs.correct.Calibrate(target="x", reference="y"),
    "combine": fs.select.Combine(output="xy", streams=["x", "y"], how="mean"),
    "convert_units": fs.select.ConvertUnits("x", to="W"),
    "detotalize": fs.clean.Detotalize("t"),
    "expression": fs.clean.Expression("x", invalid_when="x > 1000"),
    "filter": fs.clean.Filter("x", method="median", window="3h"),
    "forecast_persistence": fs.forecast.Persistence("x", horizon="3h"),
    "hampel": fs.clean.Hampel("x", window="5h"),
    "interpolate": fs.impute.Interpolate("x", max_gap="2h"),
    "range": fs.clean.Range("x", min=0),
    "rate_of_change": fs.clean.RateOfChange("x", max_rate=1e6),
    "rename": fs.select.Rename(mapping={"x": "x_renamed"}),
    "resample": fs.select.Resample(freq="2h"),
    "scale": fs.select.Scale("x", factor=2.0, units="kW"),
    "shift": fs.select.Shift("x", by="1h"),
    "stuck": fs.clean.Stuck("x", min_duration="3h"),
    "tukey": fs.clean.Tukey("x"),
    "window": fs.select.Window(last="2D"),
}
NEEDS_PINT = {"convert_units"}  # an optional extra, missing on the core-only CI job


def _merge(*frames):
    """One SignalFrame holding the streams (and their metadata) of several."""
    values = pd.concat([f.values for f in frames], axis=1)
    return fs.SignalFrame(
        values, meta={k: v for f in frames for k, v in f.meta.items()}
    )


def _three_streams(mark):
    sf = _stamped(mark, names=("x", "y"))
    total = sf.values["x"].cumsum().rename("t").to_frame()
    return _merge(
        sf, fs.SignalFrame.from_frame(total, units={"t": "kWh"}, timestamp=mark)
    )


@pytest.mark.unit
@pytest.mark.parametrize("mark", MARKS)
@pytest.mark.parametrize("kind", sorted(STEPS))
def test_every_step_keeps_each_streams_mark(kind, mark):
    if kind in NEEDS_PINT:
        pytest.importorskip("pint")
    out = _apply(_three_streams(mark), STEPS[kind])
    assert set(_marks(out).values()) == {mark}, _marks(out)


@pytest.mark.unit
def test_combine_refuses_streams_stamped_differently():
    start = _stamped("start", names=("x",))
    end = _stamped("end", names=("y",))
    with pytest.raises(SignalConfigError, match="different ends of their periods"):
        _apply(_merge(start, end), fs.select.Combine(output="xy", streams=["x", "y"]))


@pytest.mark.unit
def test_combine_of_unmarked_and_end_marked_streams_is_end():
    x = fs.SignalFrame.from_frame(_stamped("end").values, units={"x": "kW"})
    y = _stamped("end", names=("y",))
    out = _apply(_merge(x, y), fs.select.Combine(output="xy", streams=["x", "y"]))
    assert out.meta["xy"].timestamp == "end"


# -- the mark survives runs and files -------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("mark", MARKS)
def test_run_keeps_each_inputs_mark(mark):
    other = "end" if mark == "start" else "start"
    spec = fs.Pipeline(
        [fs.select.Resample(freq="2h")],
        name="two_sources",
        inputs=[{"kind": "frame", "name": "a"}, {"kind": "frame", "name": "b"}],
    ).spec
    data = {"a": _stamped(mark, names=("x",)), "b": _stamped(other, names=("y",))}
    result = fs.run(spec, data, write_outputs=False)
    assert _marks(result.signal) == {"x": mark, "y": other}
    fitted = fs.fit(spec, data)
    assert _marks(fitted.apply_to(data)) == {"x": mark, "y": other}


@pytest.mark.unit
@pytest.mark.parametrize("mark", MARKS)
def test_parquet_keeps_the_mark_and_csv_needs_it_again(tmp_path, mark):
    sf = _stamped(mark)
    fs.io.write_parquet(sf, tmp_path / "x.parquet")
    assert _marks(fs.io.read_parquet(tmp_path / "x.parquet")) == {"x": mark}
    # CSV has no metadata: the mark is read back as the default unless given.
    fs.io.write_csv(sf, tmp_path / "x.csv")
    assert _marks(fs.io.read_csv(tmp_path / "x.csv")) == {"x": DEFAULT_TIMESTAMP}
    assert _marks(fs.io.read_csv(tmp_path / "x.csv", timestamp=mark)) == {"x": mark}


# -- the same periods give the same outputs, however they are stamped -----------


@pytest.mark.unit
@pytest.mark.parametrize("agg", ["mean", "sum", "max", "first", "last"])
@pytest.mark.parametrize(("data_freq", "freq"), [("15min", "1h"), ("1h", "3h")])
def test_resample_bins_the_same_periods_either_way(data_freq, freq, agg):
    start = _apply(
        _stamped("start", freq=data_freq, count=96),
        fs.select.Resample(freq=freq, agg=agg),
    )
    end = _apply(
        _stamped("end", freq=data_freq, count=96),
        fs.select.Resample(freq=freq, agg=agg),
    )
    # Each bin keeps its stream's convention: labelled by its start or its end.
    assert (end.index - pd.Timedelta(freq)).equals(start.index)
    np.testing.assert_array_equal(end.values["x"], start.values["x"])
    assert _marks(start) == {"x": "start"}
    assert _marks(end) == {"x": "end"}


GRIDS = [
    # (model step, data spacing, resample, gaps). Hourly means on 15-minute
    # steps leave steps between samples, so that case interpolates.
    pytest.param("15min", "1h", None, "interpolate", id="hourly-mean-on-15min"),
    pytest.param("1h", "1h", None, "error", id="hourly-mean-on-hourly"),
    pytest.param("2h", "15min", None, "error", id="15min-mean-on-2h"),
    pytest.param("1h", "1h", {"agg": "sum"}, "error", id="hourly-sum-on-hourly"),
    pytest.param("15min", "1h", {"agg": "sum"}, "error", id="hourly-sum-on-15min"),
    pytest.param("1h", "15min", {"agg": "sum"}, "error", id="15min-sum-on-hourly"),
]


@pytest.mark.unit
@pytest.mark.parametrize("timezone", ["UTC", "America/Los_Angeles"])
@pytest.mark.parametrize(("step", "data_freq", "resample", "gaps"), GRIDS)
def test_to_grid_gives_the_same_steps_either_way(
    step, data_freq, resample, gaps, timezone
):
    hour = pd.Timedelta("1h")
    spacing = pd.Timedelta(data_freq)
    grid = pd.date_range(
        "2025-01-10", periods=24 * hour // pd.Timedelta(step), freq=step
    )
    options = GridOptions(timezone=timezone, resample=resample, gaps=gaps)
    out = {
        mark: to_grid(
            _stamped(
                mark,
                freq=data_freq,
                count=72 * hour // spacing,
                first=-24 * hour // spacing,
            ),
            grid,
            options,
        )
        for mark in MARKS
    }
    assert out["start"].values == out["end"].values
    assert out["start"].timestamp == {"x": "start"}
    assert out["end"].timestamp == {"x": "end"}


@pytest.mark.unit
def test_to_grid_puts_each_period_on_the_step_it_starts():
    """flex-pse stamps a step by its start: period p lands on step p, either way."""
    grid = pd.date_range("2025-01-10", periods=24, freq="1h")
    for mark in MARKS:
        values = to_grid(_stamped(mark), grid).values["x"]
        assert values == [p**2 + 1.0 for p in range(24)], mark


@pytest.mark.unit
@pytest.mark.parametrize("reduce", ["mean", "first", "last", "max"])
def test_to_grid_reduce_reads_the_same_periods_either_way(reduce):
    grid = pd.date_range("2025-01-10", periods=24, freq="1h")
    out = [to_grid(_stamped(mark), grid, {"reduce": reduce}).values for mark in MARKS]
    assert out[0] == out[1]


@pytest.mark.unit
@pytest.mark.parametrize(
    "prep",
    [
        pytest.param({}, id="as-is"),
        pytest.param({"resample": {"freq": "3h", "agg": "mean"}}, id="resampled"),
        pytest.param({"end": D.isoformat()}, id="up-to-D"),
        pytest.param(
            {"start": D.isoformat(), "end": (D + pd.Timedelta("1D")).isoformat()},
            id="one-day",
        ),
    ],
)
def test_fit_data_gives_the_same_rows_either_way(prep):
    fits = {
        mark: fit_data(
            _stamped(mark, names=("x",)), _stamped(mark, names=("y",)), FitPrep(**prep)
        )
        for mark in MARKS
    }
    pd.testing.assert_frame_equal(fits["start"].X, fits["end"].X)
    pd.testing.assert_frame_equal(fits["start"].y, fits["end"].y)
    assert fits["start"].X.index[0] == fits["start"].X.index[0].floor("1h")


@pytest.mark.unit
def test_fit_rows_and_model_steps_share_one_labelling():
    """A fit row and a model step for the same period are labelled the same."""
    grid = pd.date_range("2025-01-10", periods=24, freq="1h")
    window = {"start": D.isoformat(), "end": (D + pd.Timedelta("1D")).isoformat()}
    for mark in MARKS:
        fit = fit_data(
            _stamped(mark, names=("x",)), _stamped(mark, names=("y",)), window
        )
        steps = to_grid(_stamped(mark), grid).values["x"]
        on_grid = fit.X["x"].reindex(grid.tz_localize("UTC"))
        assert on_grid.tolist() == steps, mark


@pytest.mark.unit
@pytest.mark.parametrize("mark", MARKS)
def test_a_cleaning_pipeline_then_to_grid_matches_the_raw_periods(mark):
    """Cleaning, combining and resampling don't move any value to another period."""
    raw = _stamped(mark, freq="15min", count=288, first=-96, names=("x", "y"))
    cleaned = _apply(
        raw,
        fs.clean.Range("x", min=0),
        fs.impute.Interpolate("x", max_gap="1h"),
        fs.select.Combine(output="xy", streams=["x", "y"], how="sum"),
        fs.select.Resample(freq="1h", agg="mean"),
    )
    assert set(_marks(cleaned).values()) == {mark}
    grid = pd.date_range("2025-01-10", periods=24, freq="1h")
    got = to_grid(cleaned, grid, {"gaps": "error"}, columns=["xy"]).values["xy"]
    # Expected: each hour's mean of its four 15-minute periods, x + y = 3x.
    quarter = np.arange(96, dtype=float)
    want = (3 * (quarter**2 + 1)).reshape(24, 4).mean(axis=1)
    np.testing.assert_allclose(got, want)
