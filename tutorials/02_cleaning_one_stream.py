import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    # marimo (`mo`) is only for the notebook: prose, layout and interactive
    # controls. Lines marked "Display only" or "Notebook control" are not
    # flex-signal; in your own script, print the result or leave them out.
    import marimo as mo
    import pandas as pd

    import flexsignal as fs
    from flexsignal import viz
    from flexsignal.core import QUALITY_FLAGS, Flag
    from flexsignal.testing import synthetic

    return Flag, QUALITY_FLAGS, fs, mo, pd, synthetic, viz


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2. Cleaning one stream

    A flow meter on the synthetic plant has four problems: `-999` error codes,
    a sensor that froze for three hours, spikes, and short dropouts. Here we
    apply flex-signal's cleaning steps one at a time and score each one against
    the faults we injected:

    - **caught**: injected faults the step removed;
    - **missed**: injected faults it left in;
    - **false alarms**: good values it removed.

    Then we put the steps together, and see why their order matters.
    """)
    return


@app.cell
def _(synthetic):
    case = (
        synthetic.plant(seed=7)
        .with_out_of_range("flow", count=4)
        .with_stuck("flow", length=36)
        .with_spikes("flow", count=6, size=40)
        .with_gaps("flow", count=4, length=2)
        .with_gaps("flow", count=1, length=12)  # one long, 1-hour dropout
    )
    raw = case.signal()
    return case, raw


@app.cell
def _(pd):
    def score(result, flag, truth, stream="flow"):
        """Compare the values a step flagged with where faults were injected."""
        flagged = result.has_flag(flag)[stream]
        return {
            "caught": int((flagged & truth).sum()),
            "missed": int((~flagged & truth).sum()),
            "false alarms": int((flagged & ~truth).sum()),
        }

    def score_table(rows):
        return pd.DataFrame(rows).set_index("step")

    return score, score_table


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1: `Range` removes impossible values

    A meter can't read below 0 or far above its span, so anything outside
    the physical range is an error code or a fault. `Range` takes the limits
    in the stream's own units:
    """)
    return


@app.cell
def _(Flag, case, fs, raw, score, score_table):
    # Run the step on the data. `_` is the fitted pipeline, not needed here.
    _, in_range = fs.Pipeline([fs.clean.Range("flow", min=0, max=500)]).run_on(raw)
    score_table(
        [
            {
                "step": "range",
                **score(
                    in_range, Flag.OUT_OF_RANGE, case.fault_mask("out_of_range", "flow")
                ),
            }
        ]
    )
    return (in_range,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A pipeline draws what each of its steps did with `plot_steps`: the input
    in grey, the result in blue, and one colour and marker per step. A value
    a step removed is a hollow marker at its value before the step. The -999
    codes are far below the scale, so they sit on the bottom edge, and the
    legend counts them:
    """)
    return


@app.cell
def _(fs, raw):
    range_figure = fs.Pipeline(
        [fs.clean.Range("flow", min=0, max=500)], name="range"
    ).plot_steps(raw, figsize=(9, 3))
    range_figure
    return (range_figure,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2: `Stuck` finds a frozen sensor

    A frozen sensor repeats its last reading. Real flow always has some noise,
    so a run of identical values lasting longer than `min_duration` is a fault.
    `tolerance` sets how close values must be to count as identical. The
    default, 0, means exactly equal.
    """)
    return


@app.cell
def _(Flag, case, fs, raw, score, score_table):
    _, stuck_removed = fs.Pipeline(
        [
            fs.clean.Range("flow", min=0, max=500),
            fs.clean.Stuck("flow", min_duration="1h"),
        ]
    ).run_on(raw)
    score_table(
        [
            {
                "step": "stuck",
                **score(stuck_removed, Flag.STUCK, case.fault_mask("stuck", "flow")),
            }
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3: `RateOfChange`, and why order matters

    `RateOfChange` removes values that jump faster than the process can
    change. Here `max_rate=100` m³/h per hour, which is about 8 m³/h per
    5-minute sample. The real flow changes by at most about 1 per sample, and
    a spike by 40.

    Each value is compared with the **last accepted** value. So if
    `RateOfChange` runs **before** `Stuck`, it compares the first good samples
    after the frozen run with the frozen value. The real flow has drifted by
    then, so the good samples look like a jump and are removed. Run `Stuck`
    first and those samples are kept:
    """)
    return


@app.cell
def _(Flag, case, fs, pd, raw, score):
    _range = fs.clean.Range("flow", min=0, max=500)
    _stuck = fs.clean.Stuck("flow", min_duration="1h")
    _rate = fs.clean.RateOfChange("flow", max_rate=100, per="1h")
    _, rate_first = fs.Pipeline([_range, _rate, _stuck]).run_on(raw)
    _, stuck_first = fs.Pipeline([_range, _stuck, _rate]).run_on(raw)
    _spikes = case.fault_mask("spike", "flow")
    order_scores = pd.DataFrame(
        [
            {
                "order": "range, rate_of_change, stuck",
                **score(rate_first, Flag.RATE_OF_CHANGE, _spikes),
            },
            {
                "order": "range, stuck, rate_of_change",
                **score(stuck_first, Flag.RATE_OF_CHANGE, _spikes),
            },
        ]
    ).set_index("order")
    order_scores
    return order_scores, rate_first, stuck_first


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `case.plot_detection(result)` scores a result against the faults the case
    injected: a flagged fault is a green dot (*caught*), a flagged good value
    an orange cross (*false alarm*), and an unflagged fault a hollow orange
    square (*missed*), and the title counts them in view. `flag=` picks whose
    flags count (here only `RateOfChange`'s), `kinds=` which injected faults
    it should have caught (the spikes), and `window=` zooms in on the end of
    the frozen run, where the two orders differ:
    """)
    return


@app.cell
def _(Flag, case, mo, pd, rate_first, stuck_first):
    _stuck_mask = case.fault_mask("stuck", "flow")
    _end = _stuck_mask[_stuck_mask].index[-1]
    order_figures = {
        _order: case.plot_detection(
            _result,
            flag=Flag.RATE_OF_CHANGE,
            kinds=["spike"],
            window=(_end - pd.Timedelta("1h"), _end + pd.Timedelta("1h")),
            figsize=(9, 2.6),
        )
        for _order, _result in (
            ("rate_of_change before stuck", rate_first),
            ("stuck before rate_of_change", stuck_first),
        )
    }
    # Display only (marimo): stack these outputs one above the other.
    mo.vstack(
        [
            _item
            for _o, _f in order_figures.items()
            for _item in (mo.md(f"**{_o}**"), _f)
        ]
    )
    return (order_figures,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 4: `Hampel` catches what's left

    A Hampel filter compares each value with the **median** of a window
    centred on it, and removes it if it is more than `n_sigma` robust standard
    deviations away. The robust standard deviation is 1.4826 × the median
    absolute deviation. Medians ignore the spikes themselves, so the filter
    isn't pulled off by the faults it is looking for.

    On a flat stretch, a short window can underestimate the noise, and then
    ordinary noise gets flagged. `min_scale` puts a floor under the spread.
    Set it to the meter's noise level, which is 1 m³/h here.

    Below, Hampel runs on its own after `Range` and `Stuck`, so it has to find
    the spikes by itself. Move the controls and watch the score:
    """)
    return


@app.cell
def _(mo):
    # Notebook control (marimo): moving it reruns every cell that uses it.
    n_sigma = mo.ui.slider(2, 10, step=0.5, value=3, label="n_sigma", show_value=True)
    window = mo.ui.dropdown(["30min", "1h", "2h", "4h"], value="1h", label="window")
    use_floor = mo.ui.switch(value=False, label="min_scale = 1.0 (the noise level)")
    mo.hstack([n_sigma, window, use_floor], justify="start", gap=2)
    return n_sigma, use_floor, window


@app.cell
def _(Flag, case, fs, n_sigma, raw, score, use_floor, window):
    hampel_step = fs.clean.Hampel(
        "flow",
        window=window.value,
        n_sigma=n_sigma.value,
        min_scale=1.0 if use_floor.value else 0.0,
    )
    _, hampel_result = fs.Pipeline(
        [
            fs.clean.Range("flow", min=0, max=500),
            fs.clean.Stuck("flow", min_duration="1h"),
            hampel_step,
        ]
    ).run_on(raw)
    hampel_score = score(hampel_result, Flag.OUTLIER, case.fault_mask("spike", "flow"))
    return hampel_result, hampel_score


@app.cell
def _(Flag, case, hampel_result):
    # Score only Hampel's flags (OUTLIER) against the spikes.
    hampel_figure = case.plot_detection(
        hampel_result, flag=Flag.OUTLIER, kinds=["spike"], figsize=(9, 2.8)
    )
    hampel_figure
    return (hampel_figure,)


@app.cell
def _(Flag, case, fs, pd, raw, score):
    # The same comparison as a table, for a few settings.
    _rows = []
    for _sigma in (3, 4, 6):
        for _floor in (0.0, 1.0):
            _, _result = fs.Pipeline(
                [
                    fs.clean.Range("flow", min=0, max=500),
                    fs.clean.Stuck("flow", min_duration="1h"),
                    fs.clean.Hampel(
                        "flow", window="1h", n_sigma=_sigma, min_scale=_floor
                    ),
                ]
            ).run_on(raw)
            _rows.append(
                {
                    "n_sigma": _sigma,
                    "min_scale": _floor,
                    **score(_result, Flag.OUTLIER, case.fault_mask("spike", "flow")),
                }
            )
    hampel_sweep = pd.DataFrame(_rows)
    hampel_sweep
    return (hampel_sweep,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Every setting catches all six spikes, which are 40 noise levels high.
    What changes is the false alarms. A smaller `n_sigma` or no floor removes
    good data. `n_sigma=6` with `min_scale=1.0` removes nothing it shouldn't.
    With real data you don't have the answer key, so start strict, like this,
    and loosen it only if you can see faults getting through.

    ## Step 5: `Interpolate` fills short gaps, and only short ones

    After cleaning, the removed values and the original dropouts are all
    NaN. `Interpolate` fills a gap only if it is no longer than `max_gap`,
    measured between the good samples either side. Filling a long gap with a
    straight line would invent data. Filled values are flagged
    `IMPUTED_SHORT`, so they're never mistaken for measurements.
    """)
    return


@app.cell
def _(mo):
    # Notebook control (marimo): moving it reruns every cell that uses it.
    max_gap = mo.ui.dropdown(
        ["10min", "15min", "30min", "1h", "2h"], value="15min", label="max_gap"
    )
    max_gap
    return (max_gap,)


@app.cell
def _(Flag, case, fs, max_gap, mo, raw):
    _, filled = fs.Pipeline(
        [
            fs.clean.Range("flow", min=0, max=500),
            fs.clean.Stuck("flow", min_duration="1h"),
            fs.clean.RateOfChange("flow", max_rate=100, per="1h"),
            fs.clean.Hampel("flow", window="1h", n_sigma=6, min_scale=1.0),
            fs.impute.Interpolate("flow", max_gap=max_gap.value),
        ]
    ).run_on(raw)
    _was_filled = filled.has_flag(Flag.IMPUTED_SHORT)["flow"]
    _still_missing = filled.values["flow"].isna()
    _error = fs.eval.metrics(
        case.clean["flow"][_was_filled], filled.values["flow"][_was_filled]
    )
    # Display only (marimo): render the result as formatted text.
    mo.md(f"""
    With `max_gap="{max_gap.value}"`: **{int(_was_filled.sum())}** values filled,
    **{int(_still_missing.sum())}** left as NaN. The filled values differ from the
    fault-free measurement by {_error["rmse"]:.2f} m³/h (RMS); the
    meter's own noise is 1.0.
    """)
    return (filled,)


@app.cell
def _(case, filled, pd, viz):
    # Label each run of injected gap samples, and find a short one and the long one.
    _gaps = case.fault_mask("gap", "flow")
    _run_id = (~_gaps).cumsum()[_gaps]
    _run_starts = _run_id.groupby(_run_id).apply(lambda run: run.index[0])
    _run_lengths = _run_id.value_counts().sort_index()
    _short = _run_starts[_run_lengths.index[_run_lengths == 2][0]]
    _long = _run_starts[_run_lengths.idxmax()]
    _fig, _axes = viz.new_figure(1, 2, figsize=(10, 2.8))
    for _ax, _start, _title in (
        (_axes[0], _short, "a 10-minute dropout: filled"),
        (_axes[1], _long, "the 1-hour dropout: left as NaN"),
    ):
        # Filled values are green dots; what is still NaN is shaded orange.
        filled.plot(
            "flow",
            truth=case.clean,
            window=(_start - pd.Timedelta("1h"), _start + pd.Timedelta("2h")),
            label="cleaned",
            title=_title,
            ax=_ax,
        )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## All together

    The full chain, in the order that works:

    1. `Range` first, so error codes can't distort the statistics later steps compute;
    2. `Stuck` before `RateOfChange`, so the end of a frozen run isn't taken for a jump;
    3. `RateOfChange` and `Hampel` for spikes. They overlap, which is fine: a
       value removed by one isn't seen by the next;
    4. `Interpolate` last, once every bad value is gone.
    """)
    return


@app.cell
def _(QUALITY_FLAGS, case, fs, pd, raw):
    cleanup = fs.Pipeline(
        [
            fs.clean.Range("flow", min=0, max=500),
            fs.clean.Stuck("flow", min_duration="1h"),
            fs.clean.RateOfChange("flow", max_rate=100, per="1h"),
            fs.clean.Hampel("flow", window="1h", n_sigma=6, min_scale=1.0),
            fs.impute.Interpolate("flow", max_gap="15min"),
        ],
        name="flow_cleanup",
    )
    final_run = fs.run(cleanup.spec, raw)
    final = final_run.signal
    removed = final.has_flag(QUALITY_FLAGS)["flow"]
    injected = (
        case.fault_mask("out_of_range", "flow")
        | case.fault_mask("stuck", "flow")
        | case.fault_mask("spike", "flow")
    )
    pd.Series(final.flag_counts()["flow"]["flags"], name="values").to_frame()
    return final, final_run, injected, removed


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `fs.run` returns the result and remembers its input, so it can draw what
    each step did, here over the fault-free data (`truth=`). Removed values
    are hollow markers at their value before the step; the values
    `Interpolate` filled are solid, at their new value, and the gaps too long
    to fill stay open in the blue result. A step that changed nothing (here
    `Hampel`: `RateOfChange` already took every spike) has no entry in the
    legend:
    """)
    return


@app.cell
def _(case, final_run):
    steps_figure = final_run.plot_steps(truth=case.clean)
    steps_figure
    return (steps_figure,)


@app.cell
def _(Flag, final, mo):
    _missing = final.values["flow"].isna()
    _runs = (_missing != _missing.shift()).cumsum()[_missing]
    _gaps = [
        f"{len(_run) * 5} minutes from {_run.index[0]:%a %H:%M}"
        for _, _run in _runs.groupby(_runs)
    ]
    _stuck = int(final.has_flag(Flag.STUCK)["flow"].sum())
    # Display only (marimo): render the result as formatted text.
    mo.md(f"""
    The green dots are the values `Interpolate` filled: the error codes, the
    spikes and the short dropouts, each one or two samples long. Two gaps
    stay empty on purpose, because they are longer than `max_gap="15min"`:
    {" and ".join(_gaps)}. One is the 1-hour dropout; the other is the
    {_stuck}-sample frozen run that `Stuck` removed. Guessing across hours of
    flow is not a job for interpolation. The imputers in a later tutorial fill
    long gaps from the other streams and the daily pattern.
    """)
    return


@app.cell
def _(
    Flag,
    QUALITY_FLAGS,
    case,
    final,
    hampel_figure,
    hampel_score,
    hampel_sweep,
    injected,
    order_figures,
    order_scores,
    range_figure,
    removed,
    steps_figure,
):
    # These checks run when CI runs the tutorial as a script.
    assert removed.equals(injected), "removed exactly the injected faults"
    # Only the stuck run and the 1-hour dropout stay empty; everything else is filled.
    _left = final.values["flow"].isna()
    assert _left[case.fault_mask("stuck", "flow")].all()  # the 3-hour frozen run
    assert not (_left & ~case.any_fault("flow")).any()  # no good value left empty
    assert int(_left.sum()) == 36 + 12  # plus the 1-hour dropout, nothing else
    _filled = int(final.has_flag(Flag.IMPUTED_SHORT)["flow"].sum())
    assert _filled == 4 + 6 + 8
    assert order_scores["false alarms"].tolist()[0] > 0
    assert order_scores["false alarms"].tolist()[1] == 0
    _strict = hampel_sweep.query("n_sigma == 6 and min_scale == 1.0")
    assert _strict["false alarms"].item() == 0 and _strict["caught"].item() == 6
    assert (hampel_sweep["caught"] == 6).all()

    # The figures count what the tables count.
    def _counts(score):
        _alarms = score["false alarms"]
        return (
            f"flow: {score['caught']} caught, "
            f"{_alarms} false alarm{'' if _alarms == 1 else 's'}, "
            f"{score['missed']} missed"
        )

    # At the end of the frozen run, only rate_of_change-first raises alarms.
    _rate_title, _stuck_title = (
        _f.axes[0].get_title(loc="left") for _f in order_figures.values()
    )
    assert "flow: 0 caught, 0 false alarms" not in _rate_title
    assert ", 0 false alarms," in _stuck_title
    assert hampel_figure.axes[0].get_title(loc="left") == _counts(hampel_score)

    def _legend(fig):
        return [t.get_text() for t in fig.legends[0].get_texts()]

    assert _legend(range_figure) == ["input", "result", "1. range: 4 removed"]
    # Every step that did something is in the legend, with its count; Hampel,
    # which found nothing left to remove, is not.
    _flagged = final.flag_counts()["flow"]["flags"]
    assert _legend(steps_figure) == [
        "truth",
        "input",
        "result",
        f"1. range: {_flagged['OUT_OF_RANGE']} removed",
        f"2. stuck: {_flagged['STUCK']} removed",
        f"3. rate_of_change: {_flagged['RATE_OF_CHANGE']} removed",
        f"5. interpolate: {_filled} filled",
    ]
    assert "OUTLIER" not in _flagged
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Next

    The steps above are already a recipe. **Tutorial 3** turns it into a
    pipeline you can save as JSON, rerun anywhere, and fit on training data.
    """)
    return


if __name__ == "__main__":
    app.run()
