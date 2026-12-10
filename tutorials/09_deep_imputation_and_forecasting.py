import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    # This tutorial needs the [pypots] and [foundation] extras:
    #   pip install "flex-signal[pypots,foundation]"
    # needs-module: pypots
    # needs-module: chronos
    #
    # marimo (`mo`) is only for the notebook: prose, layout and interactive
    # controls. Lines marked "Display only" are not flex-signal; in your own
    # script, print the result or leave them out.
    import marimo as mo
    import numpy as np

    import flexsignal as fs
    from flexsignal import viz
    from flexsignal.eval import benchmark_imputers, summarize
    from flexsignal.testing import synthetic

    return benchmark_imputers, fs, mo, np, summarize, synthetic, viz


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 9. Deep imputation and forecasting

    Deep-learning methods fill gaps and forecast from patterns they learn, and
    foundation models forecast series they have never seen. flex-signal
    reaches them through adapters that are steps like any other:

    - `fs.impute.PypotsImpute` trains a PyPOTS network (SAITS by default) on
      the data it fills;
    - `fs.forecast.ChronosForecast` forecasts with Amazon's pretrained
      Chronos-2, with no training at all;
    - `fs.forecast.PypotsForecast` trains a PyPOTS forecasting network.

    This tutorial compares them with the core methods, using the same
    benchmark and backtest as tutorials 6 and 8. It needs the `[pypots]` and
    `[foundation]` extras; the first run downloads the Chronos-2 weights
    (Apache-2.0) at a pinned revision.
    """)
    return


@app.cell
def _(fs, synthetic):
    # Two weeks of a plant, from 6 January 2025 (UTC): flow and pressure, with
    # daily and weekly cycles.
    case = synthetic.plant(seed=11, periods=14 * 288)
    _, quarter_hourly = fs.Pipeline([fs.select.Resample(freq="15min")]).run_on(
        case.signal()
    )
    quarter_hourly = quarter_hourly.select(["flow", "pressure"])
    _, hourly = fs.Pipeline([fs.select.Resample(freq="1h")]).run_on(case.signal())
    hourly = hourly.select(["flow"])
    return hourly, quarter_hourly


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Imputation: SAITS against the tiered imputer

    `PypotsImpute` cuts the data into windows (here one day, every two hours),
    trains SAITS to reconstruct values it hides from itself, and fills the
    gaps; `pressure` goes in as a second channel. The trained weights can't be
    stored as JSON, so the network is trained on the data each time it runs
    and the fitted pipeline stores nothing, like the built-in `knn` imputer.

    `benchmark_imputers` hides one-hour and six-hour stretches of flow and
    scores each imputer on them:
    """)
    return


@app.cell
def _(benchmark_imputers, fs, quarter_hourly, summarize):
    DAILY = [{"period": "1D", "harmonics": 3}]
    imputers = {
        "PypotsImpute (SAITS)": fs.impute.PypotsImpute(
            "flow",
            model="SAITS",
            features=["pressure"],
            window="1D",
            stride="2h",
            epochs=40,
            batch_size=8,
            max_gap="1D",
        ),
        "tiered (built in)": fs.impute.Tiered(
            "flow",
            tiers=[
                {"max_gap": "30min", "method": "interpolate"},
                {"max_gap": None, "method": "kalman", "options": {"seasonal": DAILY}},
            ],
        ),
        "linear (built in)": fs.impute.Interpolate("flow", max_gap="1D"),
    }
    imputation = benchmark_imputers(
        quarter_hourly, imputers, streams=["flow"], gaps=["1h", "6h"], count=4
    )
    imputation_rmse = summarize(imputation)
    imputation_rmse.round(2)
    return (imputation_rmse,)


@app.cell
def _(imputation_rmse, viz):
    # A benchmark table has no plot method of its own: pandas draws it, on a
    # figure with the shared look. One bar per imputer, grouped by the length
    # of the hidden gaps.
    _fig, _ax = viz.new_figure(figsize=(9, 2.6))
    imputation_rmse.T.plot.bar(
        ax=_ax,
        rot=0,
        width=0.75,
        color=[viz.COLORS["fault"], viz.COLORS["signal"], viz.COLORS["truth"]],
    )
    viz.style(_ax, "RMSE [m³/h]").set_title(
        "Hidden flow filled back: lower is better", loc="left", fontsize=10
    )
    _ax.set_xlabel("length of the hidden gaps", color=viz.COLORS["text"])
    _ax.legend(frameon=False, fontsize=8)
    _fig
    return


@app.cell(hide_code=True)
def _(imputation_rmse, mo):
    _saits = imputation_rmse.loc["PypotsImpute (SAITS)", "6h"]
    _tiered = imputation_rmse.loc["tiered (built in)", "6h"]
    _linear = imputation_rmse.loc["linear (built in)", "6h"]
    mo.md(f"""
    On six-hour gaps SAITS (RMSE {_saits:.2f} m³/h) beats a straight line
    ({_linear:.2f}), but not the tiered imputer ({_tiered:.2f}), whose Kalman
    tier models this plant's daily cycle directly. That is typical of a single
    smooth, regular stream: a model of the structure you know wins with little
    data. Deep imputers pay off with many related streams, patterns too
    irregular to write down, and months of data to learn from. The benchmark
    tells you which case you are in.

    ## Forecasting: Chronos-2 against the core methods

    `ChronosForecast` forecasts zero-shot: the pretrained model reads the
    history and returns quantiles directly, so `quantiles=[0.1, 0.9]` come
    from the model itself. The backtest scores it against seasonal-naive, the
    structural model of tutorial 8, and a PyPOTS DLinear network trained on
    the history, on three past days:
    """)
    return


@app.cell
def _(fs, hourly):
    SEASONS = [{"period": "1D", "harmonics": 2}, {"period": "7D", "harmonics": 1}]
    chronos = fs.forecast.ChronosForecast("flow", horizon="1D", quantiles=[0.1, 0.9])
    forecasting = fs.backtest(
        fs.Pipeline([chronos]).spec,
        hourly,
        folds=3,
        compare=[
            fs.forecast.SeasonalNaive("flow", horizon="1D", season="1D"),
            fs.forecast.Structural(
                "flow", horizon="1D", seasonal=SEASONS, quantiles=[0.1, 0.9]
            ),
            fs.forecast.PypotsForecast(
                "flow", horizon="1D", model="DLinear", lookback="3D", epochs=30
            ),
        ],
    )
    forecast_summary = forecasting.summary()
    forecast_summary[["method", "rmse", "coverage", "skill"]].round(3)
    return forecast_summary, forecasting


@app.cell
def _(forecasting, viz):
    # The last backtest day. The errors are a few m³/h on a 60 m³/h swing, so
    # they get their own panel; Chronos-2's interval, too narrow to see on the
    # flow's scale, is shaded there too, relative to what happened.
    _fig = forecasting.plot(
        methods=["ChronosForecast", "forecast_structural", "PypotsForecast"],
        folds="last",
        interval="ChronosForecast",
        errors=True,
        colors={
            "ChronosForecast": viz.COLORS["fault"],
            "forecast_structural": viz.COLORS["signal"],
            "PypotsForecast": viz.COLORS["forecast"],
        },
        ylabel="flow [m³/h]",
        title="The last backtest day: forecasts against what happened",
        figsize=(9, 4.4),
    )
    _fig
    return


@app.cell(hide_code=True)
def _(forecast_summary, mo):
    _skill = forecast_summary.set_index("method")["skill"]
    mo.md(f"""
    With no training on this plant at all, Chronos-2 has skill
    {_skill["ChronosForecast"]:.2f} against seasonal-naive. The structural
    model does better ({_skill["forecast_structural"]:.2f}), because it is told
    the daily and weekly cycles, and this synthetic flow follows them almost
    exactly. The DLinear network, trained on two weeks of hours, doesn't beat
    seasonal-naive ({_skill["PypotsForecast"]:.2f}): a deep forecaster needs far
    more history than this. Chronos-2 is the method to try when you can't
    write the structure down, or need a reasonable forecast of a new stream
    today.

    ## Licences

    Foundation models are named by Hugging Face id and pinned revision, so a
    spec gives the same forecast everywhere. flex-signal only ships adapters
    to models with open weights: Chronos-2 (Apache-2.0), and
    `fs.forecast.T0Forecast` for The Forecasting Company's t0-alpha
    (Apache-2.0, the `[t0]` extra, which can't be installed alongside
    `[pypots]`). Models whose licences restrict commercial use are yours to
    add, with `fs.register_forecaster` (tutorial 10), once you have checked
    the licence allows your use.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What's next

    - The adapters are registered methods, like the ones you write yourself
      in tutorial 10. The step table in the reference lists them all, with the
      extra each needs: pyod, ruptures and stumpy cleaners (`[anomaly]`),
      neuralforecast (`[deep]`), darts and sktime forecasters.
    - Any of them can be a `tiered` tier or a `backtest` method, and their
      fitted pipelines save as JSON like any other.
    """)
    return


@app.cell
def _(forecast_summary, imputation_rmse, np):
    # The tutorial's claims, checked.
    assert np.isfinite(imputation_rmse.to_numpy()).all()
    assert (
        imputation_rmse.loc["PypotsImpute (SAITS)", "6h"]
        < imputation_rmse.loc["linear (built in)", "6h"]
    )
    _skill = forecast_summary.set_index("method")["skill"]
    assert _skill["ChronosForecast"] > 0.5
    assert _skill["forecast_structural"] > _skill["ChronosForecast"]
    return


if __name__ == "__main__":
    app.run()
