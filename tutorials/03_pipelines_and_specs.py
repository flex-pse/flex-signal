import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import tempfile
    from pathlib import Path

    # marimo (`mo`) is only for the notebook: prose, layout and interactive
    # controls. Lines marked "Display only" or "Notebook control" are not
    # flex-signal; in your own script, print the result or leave them out.
    import marimo as mo
    import pandas as pd

    import flexsignal as fs
    from flexsignal import viz
    from flexsignal.core import Flag
    from flexsignal.io import read_parquet
    from flexsignal.testing import synthetic

    return Flag, Path, fs, json, mo, pd, read_parquet, synthetic, tempfile, viz


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 3. Pipelines, specs and fitted state

    In tutorial 2 we ran cleaning steps by hand. A **pipeline** is the same
    steps written down once, as data. That gives you:

    - a **spec**: plain JSON you can save, review in a pull request, or hand
      to flex-orchestrator to run;
    - a **hash** of the spec, so every result says exactly which recipe made it;
    - **provenance**: a record of what each step changed;
    - **fitted state** for steps that learn from training data, saved and
      reloaded without pickle.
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
    )
    raw = case.signal()
    return case, raw


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A pipeline is an ordered list of steps

    These are the steps tutorial 2 ended with. Create the pipeline, then add
    the steps with `add_step`; they run in the order you add them. Each step
    has a `kind`, and you can also give it a `name`, which shows up in the
    provenance.
    """)
    return


@app.cell
def _(fs):
    pipe = fs.Pipeline(
        name="flow_cleanup",
        description="Remove error codes, frozen runs and spikes; fill short gaps.",
    )
    pipe.add_step(fs.clean.Range("flow", min=0, max=500, name="sentinels"))
    pipe.add_step(fs.clean.Stuck("flow", min_duration="1h"))
    pipe.add_step(fs.clean.RateOfChange("flow", max_rate=100, per="1h"))
    pipe.add_step(fs.clean.Hampel("flow", window="1h", n_sigma=6, min_scale=1.0))
    pipe.add_step(fs.impute.Interpolate("flow", max_gap="15min"))
    pipe
    return (pipe,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    You can also pass the steps as a list, which builds exactly the same
    pipeline. Later tutorials use that form for short pipelines:

    ```python
    pipe = fs.Pipeline(
        [fs.clean.Range("flow", min=0, max=500), fs.impute.Interpolate("flow", max_gap="15min")],
        name="flow_cleanup",
    )
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The spec is JSON

    `fs.dump_spec` turns the pipeline into a plain dict. Options left at
    their defaults are omitted, so the JSON shows only the choices you made.
    `schema_version` says which spec format it is written in, so a future
    flex-signal can upgrade an old file.
    """)
    return


@app.cell
def _(fs, json, mo, pipe):
    spec_json = json.dumps(fs.dump_spec(pipe.spec), indent=2)
    # Display only (marimo): render the result as formatted text.
    mo.md(f"```json\n{spec_json}\n```")
    return (spec_json,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The JSON is the pipeline: loading it back and running it gives
    **bit-identical** results, flags and all.
    """)
    return


@app.cell
def _(fs, mo, pipe, raw, spec_json):
    result = fs.run(pipe.spec, raw)
    from_json = fs.run(spec_json, raw)
    identical = result.signal.equals(from_json.signal)
    # Display only (marimo): render the result as formatted text.
    mo.md(f"Python pipeline and JSON spec give identical output: **{identical}**")
    return identical, result


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The spec hash names the recipe

    `spec_hash` is a SHA-256 of the spec's canonical JSON. The same recipe
    always has the same hash, and any change to it, even one parameter,
    gives a new hash. Every result carries it.
    """)
    return


@app.cell
def _(fs, pd, pipe, result):
    _looser = fs.Pipeline(
        [
            *pipe.spec.steps[:3],
            fs.clean.Hampel("flow", window="1h", n_sigma=4),
            *pipe.spec.steps[4:],
        ],
        name="flow_cleanup",
    )
    hash_table = pd.DataFrame(
        [
            {"spec": "flow_cleanup", "spec_hash": fs.spec_hash(pipe.spec)[:16] + "…"},
            {
                "spec": "the result of running it",
                "spec_hash": result.spec_hash[:16] + "…",
            },
            {
                "spec": "same, but Hampel n_sigma=4",
                "spec_hash": fs.spec_hash(_looser.spec)[:16] + "…",
            },
        ]
    )
    hash_table
    return (hash_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Provenance: what each step did

    Every result keeps one record per step. The pipeline writes these
    records by comparing each step's input and output, so a step can't
    forget to report what it changed.
    """)
    return


@app.cell
def _(pd, result):
    pd.DataFrame(result.provenance)[
        ["index", "kind", "name", "samples_changed", "rows_before", "rows_after"]
    ]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Seeing what each step did

    The provenance counts what each step changed; `plot_steps` draws it. A
    run remembers its input, so `result.plot_steps()` replays the pipeline
    one step at a time and draws one panel per stream a step changed: the
    input in grey, the result in blue, and one colour and marker per step,
    with the legend counting what each did. A value a step removed is a
    hollow marker at its value before the step (the -999 codes sit on the
    bottom edge); a value it filled is solid, at its new value. `truth`, the
    synthetic data before the faults went in, is optional; with real data
    you leave it out. `window=` zooms in.

    The same figure comes from `pipe.plot_steps(raw)`, which fits the
    pipeline on the data it draws, and from `fitted.plot_steps(new_data)`,
    which draws a fitted pipeline on new data without refitting. Every one
    returns a matplotlib figure, so a notebook shows it and a script can
    save it.
    """)
    return


@app.cell
def _(case, result):
    steps_figure = result.plot_steps(truth=case.clean)
    steps_figure
    return (steps_figure,)


@app.cell
def _(case, result):
    zoom_figure = result.plot_steps(
        truth=case.clean,
        window=("2025-01-08 20:00", "2025-01-09 04:00"),
        title="The frozen run, up close",
        figsize=(9, 3),
    )
    zoom_figure
    return (zoom_figure,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Saving the figures in one place

    `viz.configure` sets the directory every figure is saved into (by default
    `$FLEXSIGNAL_FIGURE_DIR`, or else `./figures`), and the formats. Then
    `save="name"` on any plot method saves its figure there as it draws it,
    once per format, and `viz.save(figure, "name")` saves one already drawn,
    like the two above. A name with folders (`"flow_cleanup/steps"`) makes
    them, and `save=True` uses a name made from what the figure shows. The run's
    `report` (the spec hash, flag counts and step history) is plain JSON, so
    it can go next to them.

    While you explore, `viz.configure(autosave=True)` saves every figure you
    draw, without `save=`, under a name made from what it shows. A figure
    drawn again overwrites its file, so the folder always holds the latest
    of each.
    """)
    return


@app.cell
def _(json, mo, result, steps_figure, viz, zoom_figure):
    viz.configure("figures/03_pipelines")
    viz.save(steps_figure, "flow_cleanup/steps")
    viz.save(zoom_figure, "flow_cleanup/frozen_run")
    figure_dir = viz.figure_settings().resolved_directory / "flow_cleanup"
    (figure_dir / "report.json").write_text(json.dumps(result.report, indent=2))
    saved_files = sorted(figure_dir.iterdir())
    # Display only (marimo): render the result as formatted text.
    mo.md(
        f"Saved into `{figure_dir.as_posix()}`:\n\n"
        + "\n".join(f"- `{path.name}`" for path in saved_files)
    )
    return figure_dir, saved_files


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Mistakes are caught when the spec is loaded

    A spec is checked before any data is touched. An error names the exact
    field, like `steps.3.n_sigma`, and says what's wrong, so an orchestrator
    or a form can point at it:
    """)
    return


@app.cell
def _(fs, mo):
    _bad_specs = {
        "a negative threshold": {
            "schema_version": fs.SCHEMA_VERSION,
            "name": "typo",
            "steps": [
                {"kind": "hampel", "streams": ["flow"], "window": "1h", "n_sigma": -1}
            ],
        },
        "a misspelled step kind": {
            "schema_version": fs.SCHEMA_VERSION,
            "name": "typo",
            "steps": [{"kind": "hampl", "streams": ["flow"], "window": "1h"}],
        },
        "a duration that isn't one": {
            "schema_version": fs.SCHEMA_VERSION,
            "name": "typo",
            "steps": [
                {"kind": "stuck", "streams": ["flow"], "min_duration": "an hour"}
            ],
        },
    }
    _messages = []
    for _what, _spec in _bad_specs.items():
        try:
            fs.load_spec(_spec)
        except fs.SignalConfigError as _error:
            _messages.append(f"**{_what}**\n\n> {_error}")
    spec_errors = _messages
    # Display only (marimo): render the result as formatted text.
    mo.md("\n\n".join(spec_errors))
    return (spec_errors,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Steps that learn: fit on training data, apply to new data

    Most cleaning steps are rules. A few **learn** from data. `Tukey` sets
    its limits from the spread of the training data: anything more than
    `k` interquartile ranges outside the middle half is an outlier. This is
    useful when you don't know a meter's physical limits.

    What matters is **which** data it learns from. Below, a meter is
    recalibrated badly halfway through the test week, and reads 70 m³/h too
    high from then on:

    - **fitted on a clean training week**, the limits come from normal
      operation, and the offset readings fall outside them;
    - **fitted on the faulty test week itself**, the bad data widens the
      limits and hides itself.
    """)
    return


@app.cell
def _(synthetic):
    train = synthetic.plant(seed=1).signal().select(["flow"])
    test_case = synthetic.plant(seed=2, start="2025-01-13").with_step(
        "flow", start=1008, size=70.0
    )
    test = test_case.signal().select(["flow"])
    return test, test_case, train


@app.cell
def _(Flag, fs, pd, test, test_case, train):
    tukey = fs.Pipeline([fs.clean.Tukey("flow", k=1.5)], name="tukey_flow")
    fitted = tukey.fit(train)
    on_new_data = fitted.transform(test)
    refitted = tukey.fit(test)
    on_itself = refitted.transform(test)

    _offset = test_case.fault_mask("step", "flow")
    tukey_comparison = pd.DataFrame(
        [
            {
                "fitted on": _label,
                "lower limit": _fit.states[0]["fences"]["flow"][0],
                "upper limit": _fit.states[0]["fences"]["flow"][1],
                "offset readings removed": int(
                    (_out.has_flag(Flag.OUTLIER)["flow"] & _offset).sum()
                ),
                "good readings removed": int(
                    (_out.has_flag(Flag.OUTLIER)["flow"] & ~_offset).sum()
                ),
            }
            for _label, _fit, _out in (
                ("clean training week", fitted, on_new_data),
                ("the faulty week itself", refitted, on_itself),
            )
        ]
    ).round(1)
    tukey_comparison
    return fitted, tukey_comparison


@app.cell
def _(fitted, test, test_case, viz):
    # The fitted pipeline draws the new week without refitting; the
    # fault-free week goes underneath.
    tukey_figure = fitted.plot_steps(test, truth=test_case.clean, figsize=(9, 2.8))
    # It is a matplotlib figure: add the upper limit Tukey learned.
    _high = fitted.states[0]["fences"]["flow"][1]
    _ax = tukey_figure.axes[0]
    _ax.axhline(_high, color=viz.COLORS["text"], ls="--", lw=1)
    _ax.text(
        _ax.get_xlim()[0],
        _high + 3,
        " upper limit fitted on the training week",
        fontsize=8,
        color=viz.COLORS["text"],
    )
    tukey_figure
    return (tukey_figure,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Tukey removes only the offset readings above its upper limit (the
    hollow orange markers, at their measured value). The
    offset readings near the bottom of the daily cycle still look plausible.
    A rule that only looks at single values can't tell those are wrong. The
    calibration tutorial (coming with the next release) deals with them by
    comparing against a trusted reference meter.

    The learned limits are the step's **state**: plain JSON, kept apart from
    the spec.
    """)
    return


@app.cell
def _(fitted, mo):
    # Display only (marimo): render the result as formatted text.
    mo.md(f"`fitted.states` → `{fitted.states}`")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Saving a fitted pipeline

    `save` writes the spec and each step's state as JSON files, with no
    pickle, so a saved pipeline is safe to load and easy to read. `load`
    checks the spec hash, so a state can't be paired with the wrong recipe.
    For passing a fitted pipeline between processes, `to_payload` gives the
    same content as one JSON-able dict.
    """)
    return


@app.cell
def _(Path, fitted, fs, json, mo, tempfile, test):
    workdir = Path(tempfile.mkdtemp(prefix="flexsignal-tutorial-"))
    saved_to = fitted.save(workdir / "tukey_flow")
    reloaded = fs.FittedPipeline.load(saved_to)
    same_after_reload = reloaded.transform(test).equals(fitted.transform(test))
    _payload = fitted.to_payload()
    same_after_payload = (
        fs.FittedPipeline.from_payload(json.loads(json.dumps(_payload)))
        .transform(test)
        .equals(fitted.transform(test))
    )
    _files = sorted(
        p.relative_to(saved_to).as_posix() for p in saved_to.rglob("*.json")
    )
    # Display only (marimo): render the result as formatted text.
    mo.md(
        "Files written:\n\n"
        + "\n".join(f"- `{name}`" for name in _files)
        + f"\n\nSame result after `load`: **{same_after_reload}**; "
        f"after a JSON round-trip of `to_payload()`: **{same_after_payload}**."
    )
    return same_after_payload, same_after_reload, workdir


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Inputs and outputs in the spec

    A spec can also say where data comes from and where results go. A
    `frame` input is a named slot that the caller fills at run time. A
    `parquet` output keeps values, flags, units and provenance together in
    one file. Relative paths resolve against the spec file's folder, so a
    folder holding a spec and its data can be moved as a whole.
    """)
    return


@app.cell
def _(fs, json, mo, pipe, raw, read_parquet, workdir):
    _spec = fs.dump_spec(pipe.spec)
    _spec["inputs"] = [{"kind": "frame", "name": "historian"}]
    _spec["outputs"] = [{"kind": "parquet", "path": "flow_clean.parquet"}]
    _spec_file = workdir / "flow_cleanup.json"
    _spec_file.write_text(json.dumps(_spec, indent=2))

    file_run = fs.run(_spec_file, {"historian": raw})
    from_disk = read_parquet(workdir / "flow_clean.parquet")
    disk_round_trip = from_disk.equals(file_run.signal)
    # Display only (marimo): render the result as formatted text.
    mo.md(
        f"Wrote `{file_run.outputs[0]}`. Read back with `read_parquet`, it is "
        f"identical to the result, flags and history included: **{disk_round_trip}**"
    )
    return (disk_round_trip,)


@app.cell
def _(
    disk_round_trip,
    figure_dir,
    hash_table,
    identical,
    result,
    same_after_payload,
    same_after_reload,
    saved_files,
    spec_errors,
    steps_figure,
    tukey_comparison,
    tukey_figure,
    zoom_figure,
):
    # These checks run when CI runs the tutorial as a script.
    assert identical and same_after_reload and same_after_payload and disk_round_trip
    assert hash_table["spec_hash"][0] == hash_table["spec_hash"][1]
    assert hash_table["spec_hash"][0] != hash_table["spec_hash"][2]
    assert len(spec_errors) == 3
    assert "steps.0.n_sigma" in spec_errors[0]
    _trained, _self = tukey_comparison.to_dict("records")
    assert _trained["offset readings removed"] > _self["offset readings removed"]
    assert _trained["good readings removed"] == 0
    assert [r["kind"] for r in result.provenance][0] == "range"

    def _legend(fig):
        return [t.get_text() for t in fig.legends[0].get_texts()]

    # One legend entry per step that changed flow, numbered as in the pipeline.
    _changed = [r for r in result.provenance if r["samples_changed"].get("flow")]
    _steps = _legend(steps_figure)[3:]  # after truth, input and result
    assert len(_steps) == len(_changed)
    assert _steps[0] == "1. range (sentinels): 4 removed"
    assert _steps[-1].startswith(f"{len(result.provenance)}. interpolate: ")
    assert len(_legend(zoom_figure)) < len(_legend(steps_figure))  # in view only
    # Every figure, and the report, is on disk.
    assert figure_dir.as_posix().endswith("figures/03_pipelines/flow_cleanup")
    assert [path.name for path in saved_files] == [
        "frozen_run.png",
        "report.json",
        "steps.png",
    ]
    _removed = _trained["offset readings removed"] + _trained["good readings removed"]
    assert f"1. tukey: {_removed} removed" in _legend(tukey_figure)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Next

    So far there has been one stream. **Tutorial 4** works with several:
    lining up sources with different clocks, cleaning only while the pump
    runs, and rules that involve more than one stream.
    """)
    return


if __name__ == "__main__":
    app.run()
