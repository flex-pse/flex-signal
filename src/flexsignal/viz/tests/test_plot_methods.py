"""The plot methods draw what each object recorded, and save where they're told."""

import pandas as pd
import pytest

import flexsignal as fs
from flexsignal import viz
from flexsignal.testing import synthetic

pytest.importorskip("matplotlib")

from matplotlib.figure import Figure  # noqa: E402

pytestmark = pytest.mark.component


@pytest.fixture(autouse=True)
def _figures_in(tmp_path):
    """Every test saves into its own directory, with autosave off."""
    old = viz.configure(tmp_path / "figures", formats="png", autosave=False, dpi=40)
    yield tmp_path / "figures"
    viz.configure(**vars(old))


@pytest.fixture(scope="module")
def case():
    return (
        synthetic.plant(seed=7, periods=3 * 288)
        .with_out_of_range("flow", count=4)
        .with_stuck("flow", length=36)
        .with_spikes("flow", count=6, size=40)
        .with_gaps("flow", count=4, length=2)
        .with_gaps("flow", count=1, length=12)
    )


@pytest.fixture(scope="module")
def raw(case):
    return case.signal()


@pytest.fixture(scope="module")
def pipe():
    return fs.Pipeline(
        [
            fs.clean.Range("flow", min=0, max=500),
            fs.clean.Range("pressure", min=-1e6),  # removes nothing
            fs.clean.Stuck("flow", min_duration="1h"),
            fs.clean.Hampel("flow", window="1h", n_sigma=6, min_scale=1.0),
            fs.impute.Interpolate("flow", max_gap="30min"),
        ],
        name="flow cleanup",
    )


@pytest.fixture(scope="module")
def fitted(pipe, raw):
    return pipe.fit(raw)


@pytest.fixture(scope="module")
def clean(fitted, raw):
    return fitted.apply_to(raw)


def _legend(fig):
    """The figure's legend labels (one legend for the figure, or the axes')."""
    legends = fig.legends or [ax.get_legend() for ax in fig.axes if ax.get_legend()]
    return [t.get_text() for lg in legends for t in lg.get_texts()]


def _title(fig, i=0):
    return fig.axes[i].get_title(loc="left")


# -- a synthetic case's with_* calls ----


def test_a_case_records_every_with_call(case):
    assert [s.call for s in case.steps] == [
        "with_out_of_range('flow', count=4)",
        "with_stuck('flow', length=36)",
        "with_spikes('flow', count=6, size=40)",
        "with_gaps('flow', count=4, length=2)",
        "with_gaps('flow', count=1, length=12)",
    ]
    assert [int(s.mask.sum()) for s in case.steps] == [4, 36, 6, 8, 12]
    gaps = case.steps[3]
    assert gaps.values.isna().all()
    assert (case.steps[0].values == -999).all()


def test_case_plot_steps_has_one_entry_per_call(case):
    fig = case.plot_steps()
    assert isinstance(fig, Figure)
    assert [ax.get_ylabel() for ax in fig.axes] == ["flow [m^3/hr]"]
    assert _legend(fig) == ["fault-free", "observed"] + [s.call for s in case.steps]


def test_case_plot_steps_keeps_error_codes_on_the_scale(case):
    fig = case.plot_steps()
    low, high = fig.axes[0].get_ylim()
    assert low > -100  # the -999 codes are drawn at the edge, not scaled to
    codes = [ln for ln in fig.axes[0].lines if ln.get_label().startswith("with_out")]
    assert all(y == pytest.approx(low) for y in codes[0].get_ydata())


def test_case_plot_steps_one_panel_per_stream_and_window(case):
    two = case.with_spikes("pressure", count=2)
    fig = two.plot_steps()
    assert [ax.get_ylabel() for ax in fig.axes] == ["flow [m^3/hr]", "pressure [bar]"]
    day = two.plot_steps("pressure", window=("2025-01-07", "2025-01-08"))
    x = day.axes[0].lines[0].get_xdata()
    assert pd.Timestamp(x[0]) >= pd.Timestamp("2025-01-07")
    assert pd.Timestamp(x[-1]) <= pd.Timestamp("2025-01-08")


def test_a_shift_fault_is_drawn_as_a_line():
    case = synthetic.plant(periods=288).with_drift("flow", start=100, rate_per_day=5)
    fig = case.plot_steps()
    drift = next(ln for ln in fig.axes[0].lines if ln.get_label().startswith("with_"))
    assert drift.get_linestyle() == "-"


def test_a_case_without_faults_draws_every_stream():
    fig = synthetic.plant(periods=288).plot_steps()
    assert len(fig.axes) == len(synthetic.STREAMS)


def test_plot_detection_scores_a_cleaner(case, clean):
    fig = case.plot_detection(clean)
    faults = case._faults_of("flow", ("spike", "stuck", "out_of_range"))
    flagged = clean.has_flag(fs.Flag.OUTLIER | fs.Flag.STUCK | fs.Flag.OUT_OF_RANGE)
    caught = int((flagged["flow"] & faults).sum())
    assert _title(fig).startswith(f"flow: {caught} caught")
    assert caught == int(faults.sum())


def test_plot_detection_of_one_flag_misses_the_rest(case, raw):
    only_range = fs.run(fs.Pipeline([fs.clean.Range("flow", min=0)]).spec, raw)
    fig = case.plot_detection(only_range, flag=fs.Flag.OUT_OF_RANGE)
    assert _title(fig) == "flow: 4 caught, 0 false alarms, 42 missed"


# -- a pipeline's steps ----


def test_trace_keeps_the_input_and_every_steps_output(fitted, raw, clean):
    frames = fitted.trace(raw)
    assert len(frames) == len(fitted.spec.steps) + 1
    assert frames[0].equals(raw)
    assert frames[-1].equals(clean)


def test_fitted_plot_steps_labels_each_step_by_what_it_did(fitted, raw):
    fig = fitted.plot_steps(raw)
    assert fig.axes[0].get_title(loc="left") == "flow cleanup: what each step did"
    labels = _legend(fig)
    assert labels[:2] == ["input", "result"]
    assert labels[2:] == [
        "1. range: 4 removed",
        "3. stuck: 36 removed",
        "4. hampel: 6 removed",
        "5. interpolate: 18 filled",
    ]
    # Step 2 changed nothing, and pressure no step changed: one panel, flow.
    assert [ax.get_ylabel() for ax in fig.axes] == ["flow [m^3/hr]"]


def test_a_steps_colour_is_the_same_in_every_panel(raw):
    pipe = fs.Pipeline(
        [
            fs.clean.Range("flow", min=0),
            fs.clean.Hampel(["flow", "pressure"], window="1h", n_sigma=3),
        ]
    )
    fig = pipe.plot_steps(raw)
    assert len(fig.axes) == 2
    colours = {
        ln.get_color()
        for ax in fig.axes
        for ln in ax.lines
        if ln.get_label().startswith("2. hampel")
    }
    assert len(colours) == 1


def test_plot_steps_from_a_pipeline_a_fit_and_a_run_agree(pipe, fitted, raw):
    run = fs.run(pipe.spec, raw)
    labels = [
        _legend(f)
        for f in (pipe.plot_steps(raw), fitted.plot_steps(raw), run.plot_steps())
    ]
    assert labels[0] == labels[1] == labels[2]


def test_plot_steps_of_chosen_streams_with_truth(fitted, raw, case):
    fig = fitted.plot_steps(raw, ["flow", "pressure"], truth=case.clean)
    assert len(fig.axes) == 2
    assert "truth" in _legend(fig)


def _truth_lines(ax):
    """The reference lines ``truth=`` drew (thick and pale, see frames.TRUTH)."""
    return [ln for ln in ax.lines if ln.get_linewidth() == 2.8]


def test_truth_can_name_a_stream_in_the_data():
    sf = synthetic.abcd().signal()
    pipe = fs.Pipeline([fs.correct.Calibrate(target="A", reference="B")])
    b = sf.values["B"].dropna()
    for truth in ("B", {"A_clean": "B"}, {"A_clean": sf.values["B"]}):
        fig = pipe.plot_steps(sf, "A_clean", truth=truth)
        (line,) = _truth_lines(fig.axes[0])
        assert "truth" in _legend(fig), truth
        assert len(line.get_ydata()) == len(sf)
        assert pd.Series(line.get_ydata()).dropna().tolist() == b.tolist()
    # A mapping draws only under the panels it names.
    fig = pipe.fit(sf).apply_to(sf).plot(["A", "A_clean"], truth={"A_clean": "B"})
    assert [len(_truth_lines(ax)) for ax in fig.axes] == [0, 1]
    with pytest.raises(fs.SignalConfigError, match="'nope'") as error:
        pipe.plot_steps(sf, truth="nope")
    assert error.value.field == "truth"


def _handle(fig, label):
    """The legend handle drawn for ``label``."""
    (legend,) = fig.legends or [ax.get_legend() for ax in fig.axes if ax.get_legend()]
    texts = [t.get_text() for t in legend.get_texts()]
    return legend.legend_handles[texts.index(label)]


def test_a_calibration_is_drawn_as_its_output_line():
    case = synthetic.abcd()
    sf = case.signal()
    calibrate = fs.correct.Calibrate(target="A", reference="B")
    # Alone, its output is the result: drawn once, under one legend entry, and
    # on top of every mark.
    fig = fs.Pipeline([calibrate]).plot_steps(sf)
    assert [ax.get_ylabel() for ax in fig.axes] == ["A_clean [m^3/hr]"]
    labels = _legend(fig)
    assert "result" in labels and not [lab for lab in labels if "calibrate" in lab]
    lines = fig.axes[0].lines
    assert not [
        ln for ln in lines if ln.get_linestyle() == "--" and len(ln.get_xdata())
    ]
    (result,) = [ln for ln in lines if ln.get_label() == "result"]
    assert result.get_zorder() > max(
        ln.get_zorder() for ln in lines if ln is not result
    )
    # Filled afterwards, its own output line is drawn dashed, as in the legend.
    gappy = case.with_gaps("A", count=2, length=6).signal()
    fill = fs.impute.Interpolate("A_clean", max_gap="1h")
    fig = fs.Pipeline([calibrate, fill]).plot_steps(gappy)
    dashed = [
        ln
        for ln in fig.axes[0].lines
        if ln.get_linestyle() == "--" and len(ln.get_xdata())
    ]
    assert len(dashed) == 1 and len(dashed[0].get_xdata()) > 100
    assert _handle(fig, "1. calibrate: new stream").get_linestyle() == "--"
    assert any(label.startswith("2. interpolate: ") for label in _legend(fig))


def test_a_calibration_shows_its_input_and_the_rows_it_fitted_on():
    case = synthetic.abcd(seed=0)
    raw = case.signal()
    trusted = "C == 0 and D == 0 and B > 0"
    step = fs.correct.Calibrate(target="A", reference="B", fit_when=trusted)
    day = ("2025-01-12", "2025-01-13")
    fig = fs.Pipeline([step]).plot_steps(raw, "A_clean", window=day)
    b = raw.values["B"].loc[
        pd.Timestamp(day[0], tz="UTC") : pd.Timestamp(day[1], tz="UTC")
    ]
    used = fs.core.evaluate_condition(raw, trusted).reindex(b.index) & b.notna()
    labels = _legend(fig)
    assert labels.count("input") == 1  # A, before calibrating
    assert f"B: fit on ({int(used.sum())})" in labels
    assert f"B: left out of the fit ({int((b.notna() & ~used).sum())})" in labels
    # Without fit_when, every reference value is used, and none is left out.
    fig = fs.Pipeline([fs.correct.Calibrate(target="A", reference="B")]).plot_steps(
        raw, "A_clean", window=day
    )
    assert not [lab for lab in _legend(fig) if "left out" in lab]


def test_plot_steps_takes_a_result_that_already_has_the_made_streams():
    raw = synthetic.abcd(seed=0).signal()
    step = fs.correct.Calibrate(target="A", reference="B")
    fitted, out = fs.Pipeline([step]).run_on(raw)
    day = ("2025-01-12", "2025-01-13")
    from_out = fitted.plot_steps(out, ["A_clean", "B", "C"], window=day)
    from_raw = fitted.plot_steps(raw, ["A_clean", "B", "C"], window=day)
    assert _legend(from_out) == _legend(from_raw)
    # apply_to still refuses to overwrite a stream that already exists.
    with pytest.raises(fs.SignalConfigError, match="already exists"):
        fitted.apply_to(out)


def test_counts_are_of_what_is_in_view(fitted, raw, clean, case):
    day = ("2025-01-07", "2025-01-08")
    fig = fitted.plot_steps(raw, window=day)
    start, end = (pd.Timestamp(t, tz="UTC") for t in day)
    in_day = clean.values["flow"].loc[start:end]
    flagged = clean.has_flag(fs.Flag.IMPUTED_SHORT)["flow"].loc[in_day.index]
    filled = [lab for lab in _legend(fig) if "interpolate" in lab]
    assert filled == [f"5. interpolate: {int(flagged.sum())} filled"]
    frame = clean.plot("flow", window=day)
    assert f"filled ({int(flagged.sum())})" in _legend(frame)


def test_one_legend_entry_per_step_over_every_panel(raw):
    pipe = fs.Pipeline(
        [
            fs.select.Mask(keep_when="pump_on == 1", streams=["flow", "pressure"]),
            fs.impute.Interpolate(["flow", "pressure"], max_gap="30min"),
        ]
    )
    case = synthetic.plant(periods=288, pump_off_periods=2)
    sf = case.signal()
    fig = pipe.plot_steps(sf, ["flow", "pressure"])
    labels = _legend(fig)
    masked = int(
        pipe.fit(sf)
        .apply_to(sf)
        .has_flag(fs.Flag.EXCLUDED)[["flow", "pressure"]]
        .to_numpy()
        .sum()
    )
    assert [lab for lab in labels if lab.startswith("1.")] == [
        f"1. mask: {masked} excluded"
    ]


def test_a_regrid_step_is_only_a_legend_entry(raw):
    pipe = fs.Pipeline([fs.select.Resample(freq="1h")], name="hourly")
    fig = pipe.plot_steps(raw, "flow")
    assert "1. resample: new time grid" in _legend(fig)


def test_an_overlay_keeps_the_scale_and_label(raw, clean):
    fig = clean.plot("flow", ylabel="my flow")
    low, high = fig.axes[0].get_ylim()
    small = clean.evolve(values=clean.values / 10)
    small.plot("flow", ax=fig.axes[0], label="tenth")
    assert fig.axes[0].get_ylim()[1] >= high
    assert fig.axes[0].get_ylabel() == "my flow"


def test_frame_plot_shades_a_condition():
    sf = synthetic.plant(periods=288, pump_off_periods=2).signal()
    fig = sf.plot("flow", shade=sf.values["pump_on"] == 0, shade_label="pump off")
    assert "pump off" in _legend(fig)


def test_figure_legend_after_adding_own_lines(clean):
    fig = clean.plot("flow")
    fig.axes[0].plot(viz.wall_clock(clean.index[:3]), [80, 90, 100], "D", label="lab")
    viz.figure_legend(fig)
    assert len(fig.legends) == 1 and "lab" in _legend(fig)


def test_a_forecasts_new_rows_dont_count_as_changes(clean):
    out = fs.Pipeline([fs.forecast.Persistence("flow", horizon="6h")])
    fig = out.plot_steps(clean)
    assert [ax.get_ylabel() for ax in fig.axes] == ["flow [m^3/hr]"]


def test_a_duration_window_is_the_end_of_the_data(fitted, raw, clean, case):
    end = raw.index[-1]
    last_day = (end - pd.Timedelta("1D"), end)
    for draw in (
        lambda w: fitted.plot_steps(raw, window=w),
        lambda w: clean.plot("flow", window=w),
        lambda w: case.plot_steps(window=w),
    ):
        by_duration, by_times = draw("1D"), draw(last_day)
        assert _legend(by_duration) == _legend(by_times)
        assert by_duration.axes[0].get_xlim() == by_times.axes[0].get_xlim()
    with pytest.raises(fs.SignalConfigError, match="positive duration") as error:
        clean.plot("flow", window="yesterday")
    assert error.value.field == "window"


def test_an_unknown_stream_is_refused(fitted, raw):
    with pytest.raises(fs.SignalConfigError, match="nope"):
        fitted.plot_steps(raw, "nope")


# -- a SignalFrame ----


def test_frame_plot_marks_removed_filled_and_missing(clean):
    fig = clean.plot("flow")
    labels = _legend(fig)
    removed = int(
        (
            clean.has_flag(fs.Flag.STUCK | fs.Flag.OUTLIER | fs.Flag.OUT_OF_RANGE)[
                "flow"
            ]
            & clean.values["flow"].isna()
        ).sum()
    )
    filled = int(clean.has_flag(fs.Flag.IMPUTED_SHORT)["flow"].sum())
    assert f"removed ({removed})" in labels
    assert f"filled ({filled})" in labels
    assert "missing" in labels


def test_frame_plot_draws_every_stream_but_quantiles(clean):
    out = fs.Pipeline(
        [fs.forecast.Persistence("flow", horizon="6h", quantiles=[0.1, 0.9])]
    )
    forecast = out.fit(clean).apply_to(clean)
    fig = forecast.plot()
    assert len(fig.axes) == len(clean.columns)
    assert {"forecast", "q10-q90"} <= set(_legend(fig))


def test_frames_overlay_into_one_axes_with_one_legend(clean, raw):
    fig = raw.plot("flow", label="raw", color=viz.COLORS["fault"])
    clean.plot("flow", ax=fig.axes[0], label="cleaned")
    assert len(fig.legends) == 1
    assert {"raw", "cleaned"} <= set(_legend(fig))
    with pytest.raises(fs.SignalConfigError, match="one stream"):
        clean.plot(["flow", "pressure"], ax=fig.axes[0])


def test_frame_plot_in_another_timezone(clean):
    fig = clean.plot(
        "flow",
        window=("2025-01-06 06:00", "2025-01-06 12:00"),
        timezone="America/Los_Angeles",
    )
    flow = next(ln for ln in fig.axes[0].lines if ln.get_label() == "flow")
    x = flow.get_xdata()
    assert pd.Timestamp(x[0]) == pd.Timestamp("2025-01-05 22:00")


# -- backtests and grids ----


@pytest.fixture(scope="module")
def backtest():
    week = synthetic.plant(periods=6 * 288).signal()
    step = fs.forecast.Persistence("flow", horizon="1D", quantiles=[0.1, 0.9])
    return fs.backtest(
        fs.Pipeline([step]).spec,
        week,
        folds=3,
        compare=[fs.forecast.SeasonalNaive("flow", horizon="1D", season="1D")],
    )


def test_backtest_plot_scores_each_method_in_the_legend(backtest):
    fig = backtest.plot()
    summary = backtest.summary().set_index("method")
    labels = _legend(fig)
    for method in summary.index:
        assert any(
            lab.startswith(f"{method} (rmse {summary.loc[method, 'rmse']:.3g}")
            for lab in labels
        )


def test_backtest_plot_last_fold_with_errors_and_no_interval(backtest):
    fig = backtest.plot(folds="last", errors=True)
    assert len(fig.axes) == 2 and fig.axes[1].collections
    plain = backtest.plot(folds="last", interval=False)
    assert not plain.axes[0].collections
    with pytest.raises(fs.SignalConfigError, match="no methods"):
        backtest.plot(methods=["nope"])


def test_grid_plot_steps_and_overlays(clean):
    grid = pd.date_range("2025-01-07", periods=24, freq="1h")
    utc = fs.handoff.to_grid(clean, grid, {"timezone": "UTC"}, columns=["flow"])
    la = fs.handoff.to_grid(
        clean, grid, {"timezone": "America/Los_Angeles"}, columns=["flow"]
    )
    fig = utc.plot("flow", times=grid, label="UTC")
    la.plot("flow", times=grid, ax=fig.axes[0], label="LA")
    assert _legend(fig) == ["UTC", "LA"]
    line = fig.axes[0].lines[0]
    assert line.get_drawstyle() == "steps-post"
    assert list(line.get_ydata()) == utc.values["flow"]
    plain = utc.plot()
    assert plain.axes[0].get_xlabel() == "time step"
    reduced = fs.handoff.to_grid(clean, grid, {"reduce": "mean"}, columns=["flow"])
    with pytest.raises(fs.SignalConfigError, match="reduce"):
        reduced.plot()


# -- saving ----


def test_every_plot_saves_by_name_or_its_own_name(
    case, fitted, raw, clean, backtest, _figures_in
):
    case.plot_steps(save=True)
    fitted.plot_steps(raw, save=True)
    clean.plot("flow", save="sub/flow.svg")
    backtest.plot(save="bt")
    assert sorted(
        p.relative_to(_figures_in).as_posix() for p in _figures_in.rglob("*.*")
    ) == ["bt.png", "case_steps.png", "steps_flow-cleanup.png", "sub/flow.svg"]


def test_autosave_saves_every_figure_unless_told_not_to(case, clean, _figures_in):
    viz.configure(autosave=True, formats=["png", "svg"])
    case.plot_steps()
    clean.plot("pressure", save=False)
    assert sorted(p.name for p in _figures_in.iterdir()) == [
        "case_steps.png",
        "case_steps.svg",
    ]


def test_save_returns_the_paths(clean, tmp_path):
    paths = viz.save(
        clean.plot("flow"), "x", directory=tmp_path / "e", formats=["png", "pdf"]
    )
    assert [p.name for p in paths] == ["x.png", "x.pdf"]


def _backend(monkeypatch, name):
    """Make the figure maker see ``name`` as matplotlib's backend."""
    import matplotlib

    monkeypatch.setattr(matplotlib, "get_backend", lambda: name)


def test_figures_are_not_left_open_in_pyplot_headless(case, monkeypatch):
    import matplotlib.pyplot as plt

    for backend in ("agg", "module://matplotlib_inline.backend_inline"):
        _backend(monkeypatch, backend)
        before = len(plt.get_fignums())
        case.plot_steps()
        assert len(plt.get_fignums()) == before, backend


def test_a_script_gets_a_figure_plt_show_opens(case, monkeypatch):
    import matplotlib.pyplot as plt

    _backend(monkeypatch, "TkAgg")
    fig = case.plot_steps()
    try:
        assert fig.number in plt.get_fignums()
    finally:
        plt.close(fig)


def test_a_notebook_shows_the_returned_figure_only_once(case, monkeypatch):
    import sys
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    _backend(monkeypatch, "TkAgg")
    kernel = SimpleNamespace(kernel=object())
    monkeypatch.setitem(
        sys.modules, "IPython", SimpleNamespace(get_ipython=lambda: kernel)
    )
    before = len(plt.get_fignums())
    case.plot_steps()
    assert len(plt.get_fignums()) == before


def test_own_figures_get_the_same_look(clean):
    fig, ax = viz.new_figure()
    x = viz.wall_clock(clean.index, "America/Los_Angeles")
    assert x.tz is None and x[0] == pd.Timestamp("2025-01-05 16:00")
    ax.plot(x, clean.values["flow"])
    assert viz.time_axis(ax) is ax


def test_a_broken_window_backend_still_draws(case, monkeypatch):
    import matplotlib.pyplot as plt

    def no_window(*args, **kwargs):
        raise RuntimeError("Tcl wasn't installed properly")

    _backend(monkeypatch, "TkAgg")
    monkeypatch.setattr(plt, "figure", no_window)
    before = len(plt.get_fignums())
    fig = case.plot_steps(save="still_saved")
    assert isinstance(fig, Figure) and len(plt.get_fignums()) == before


def test_show_opens_the_figure_in_a_script_only(
    case, raw, pipe, fitted, clean, backtest, monkeypatch
):
    import matplotlib.pyplot as plt

    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(True))
    grid = fs.handoff.to_grid(
        clean, pd.date_range("2025-01-07", periods=24, freq="1h"), columns=["flow"]
    )
    draws = {
        "SignalFrame.plot": lambda **k: clean.plot("flow", **k),
        "Pipeline.plot_steps": lambda **k: pipe.plot_steps(raw, **k),
        "FittedPipeline.plot_steps": lambda **k: fitted.plot_steps(raw, **k),
        "RunResult.plot_steps": lambda **k: fs.run(pipe.spec, raw).plot_steps(**k),
        "SyntheticCase.plot_steps": lambda **k: case.plot_steps(**k),
        "SyntheticCase.plot_detection": lambda **k: case.plot_detection(clean, **k),
        "BacktestResult.plot": lambda **k: backtest.plot(**k),
        "GridValues.plot": lambda **k: grid.plot("flow", **k),
    }
    _backend(monkeypatch, "TkAgg")  # a script: pyplot figures, shown on request
    for name, draw in draws.items():
        shown.clear()
        draw()
        assert shown == [], name  # never without show=True
        fig = draw(show=True)
        assert shown == [True], name
        plt.close(fig)
    _backend(monkeypatch, "agg")  # headless (or a notebook): nothing to open
    shown.clear()
    clean.plot("flow", show=True)
    assert shown == []
