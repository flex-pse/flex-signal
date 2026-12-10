# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/). What stays stable between releases, and how features are deprecated,
is described in [Stability and deprecation](https://flex-pse.github.io/flex-signal/explanation/stability.html).

## [Unreleased]

### Added

- **Plot methods: every object draws what was done to the data** (extra `[viz]`: matplotlib, imported only when a
  figure is drawn). Each returns a matplotlib figure, which a notebook shows as is. All of them share one layout: a
  panel per stream, a colour and marker for each step, and one legend.
  - `SyntheticCase.plot_steps()`: every `with_*` call, now recorded in `case.steps`, drawn on the fault-free and
    observed data. Error codes far off the scale are drawn at the panel's edge. `case.plot_detection(result)`
    scores a cleaner's flags against the injected faults (caught, false alarms, missed).
  - `Pipeline.plot_steps(data)`, `FittedPipeline.plot_steps(data)` and `RunResult.plot_steps()`: what each step
    removed (hollow markers at the value before), filled or changed (solid markers at the new value), labelled
    `"3. stuck: 36 removed"`. A step that rewrote most of a stream, such as a calibration or a resample, is drawn as
    its output line.
  - `SignalFrame.plot()`: streams with their flags (removed, filled, excluded, still missing, forecast with its
    quantile band). Frames overlay into one axes with `ax=` and `label=`, under one legend.
  - `BacktestResult.plot()`: every fold's forecasts against what happened, each method's RMSE and skill in the
    legend, optionally with an error panel. `GridValues.plot()`: `to_grid` values as the model's time steps.
  - `save="name"` saves into one directory, set by `viz.configure(directory, formats=, dpi=)`, the
    `FLEXSIGNAL_FIGURE_DIR` environment variable, or `./figures`. `viz.configure(autosave=True)` saves every figure
    under a name made from what it shows.
  - `viz.COLORS`, `viz.style`, `viz.new_figure`, `viz.time_axis` and `viz.wall_clock` give figures you draw
    yourself the same look.
- **`FittedPipeline.trace(data)`**: `apply_to`, keeping the frame after every step.
- **`plot_steps` shows what a calibration was made from.** Its output's panel draws the target before calibrating as
  the input, marks the reference values the fit used and the ones `fit_when` left out (new `Calibrate.trusted_rows`),
  and no longer draws a second, dashed copy of the result, nor a legend entry for it. The result is drawn on top of
  every mark, an input no step changed isn't drawn, and a step drawn as a line has a line in the legend.
- **Plots open in a script: `show=True`, or `plt.show()`.** Every `plot` and `plot_steps` takes `show=True`, which calls
  `plt.show()` for you. In a script with a window backend, figures are pyplot figures, so `plt.show()` shows them; in a notebook or with `Agg` they stay plain figures, shown once and never left open. If the
  window backend is broken (e.g. Tk), plots fall back to plain figures, so `save=` still works.
- **Condition errors say how to write a stream name with spaces**: in backticks, e.g. `` `Total flow` > 0 ``.
- **Plot `truth=` can name a stream, and `window=` can be a duration.** `truth="B"` draws stream B of the data
  under every panel, and `truth={"A_clean": "B"}` under the panels it names. `window="24h"` draws the last 24
  hours of the data, as `fs.select.Window(last=...)` keeps them. Both work in every `plot` and `plot_steps`.
- **`fitted.plot_steps(out, ...)` takes the result of a run.** The streams the steps made (e.g. `A_clean`)
  are left out of the data and made again, instead of failing with "already exists". `apply_to` still
  refuses to overwrite them.

### Changed

- Tested against flex-pse **0.4.1** (was 0.3.1): `environment.yml`, CI and the docs build pin its git tag. Its ARIMA
  surrogate means tutorial 12 now runs in CI instead of being allowed to skip.
- Renamed `Pipeline.fit_transform(data)` to `Pipeline.run_on(data)` and `FittedPipeline.transform(data)` to
  `FittedPipeline.apply_to(data)`, so each name says what the call does to the data it is given. Progress
  messages from `apply_to` now read `"apply <kind>"`. Steps keep `fit` and `transform`.

### Deprecated

- `Pipeline.fit_transform` and `FittedPipeline.transform` still work and give the same results, but warn with a
  `DeprecationWarning`. They will be removed in 0.2.0; use `run_on` and `apply_to`.

### Removed

- The `flexsignal.integrations.acquirium` placeholder. flex-orchestrator reads and stores Acquirium data and passes
  flex-signal pandas data or SignalFrames, so flex-signal will not get its own Acquirium integration. `lint-imports`
  now forbids importing `acquirium` or `polars` anywhere in the package.

## [0.1.0] - unreleased

The first release. Pipelines select, clean, calibrate, impute and forecast plant timeseries data, from Python or
from JSON specs, and hand the result to flex-pse models and flex-orchestrator studies.

### Spec and stability

- **`SignalSpec`, schema `0.1.0`, frozen.** Strict pydantic models with `kind`-discriminated steps, named input
  slots (`frame`, `parquet`, `csv`) and outputs (`parquet`, `csv`). `load_spec` / `dump_spec`, `$source` file
  references, and `spec_hash` over canonical JSON (the same whatever the key order or written defaults).
  - A step *is* its spec: the object built in Python is what JSON loads into, so both give bit-identical output.
    Fitted state is a separate JSON dict.
  - Errors name the exact field, e.g. `steps.2.window: '1 hour' is not a duration ...`, and carry it in
    `error.field`.
  - The JSON Schema is committed at `src/flexsignal/spec/schemas/signal_spec.schema.json`, and
    `flexsignal.spec.build_json_schema()` returns it.
  - Specs and fitted pipelines saved by this release will keep loading in later ones: later schema versions
    upgrade them through `MIGRATIONS`. The test suite holds a frozen copy of the 0.1.0 schema, a spec with every
    step kind and a fitted payload, and fails if the schema changes without a new version and a migration.
  - A spec validated directly, such as one embedded in a caller's pydantic model, has its version checked and is
    migrated as `load_spec` does.
- **Conditions can't run code.** `keep_when`, `fit_when`, `invalid_when` and the other conditions are parsed and
  checked against an allowlist (stream names, numbers, arithmetic, comparisons, boolean operators and the
  functions in `CONDITION_FUNCTIONS`) when a spec loads, then evaluated by flex-signal with numpy. Helpers:
  `held(C == 0, "30min")`, `valid(B)`, `is_raw(B)`, `flagged(A, "OUTLIER")`. Every comparison with a missing value
  is False, `!=` included.
- **Specs never import code.** Models and methods are named by registered keys, never `"package.module:Class"`
  paths.
- A deprecation policy: deprecated features warn for at least one minor release before they are removed.

### Data model

- `SignalFrame`: values, a per-sample `uint16` quality-flag bitmask, per-stream `StreamMeta` (units, quantity
  kind, source, forecast issue time, and `timestamp`: whether each stamp marks the `end` or the `start` of the
  period its value describes) and provenance `history`. The index is tz-aware UTC, and frames are
  immutable.
- `Flag` bits: `MISSING`, `OUT_OF_RANGE`, `RATE_OF_CHANGE`, `OUTLIER`, `STUCK`, `MANUAL`, `EXCLUDED`, `CORRECTED`,
  `IMPUTED_SHORT`, `IMPUTED_MODEL`, `FORECAST`, `DERIVED`, `RESAMPLED`, `NO_SAMPLE`, `FILTERED`. Cleaning sets a
  value to NaN and a flag; it never deletes data. Rows a stream gets only from joining inputs are `NO_SAMPLE`.
- Timestamps without a time zone are taken as the machine's local time, with a `NaiveTimestampWarning`;
  `timezone=` sets it. Timestamps written in a spec mean UTC.
- `time_format=` on `from_frame`, `read_csv`, `read_parquet` and a spec's `csv` input reads timestamps in any
  `pandas.to_datetime` format, such as `%d/%m/%Y %H:%M`. Without it, `read_csv` expects ISO 8601 and `from_frame`
  infers the format, warning (`SignalWarning`) when text read month first could be day first.
- `timestamp=` (`"end"` or `"start"`) on the same functions and inputs sets every stream's `StreamMeta.timestamp`.
  A stream without one is taken as `end`, as measured data is stamped.
- The `SignalError` hierarchy (`SignalConfigError`, `SignalDataError`, `SignalBackendError`), with dotted `field`
  paths, surviving pickling.
- Parquet I/O that keeps flags, units and provenance in the Arrow metadata, and CSV with exact float round trips.
- `[units]`: `convert_units` converts streams with pint, and a `range` bound may be given in other units.

### Steps

- **select:** `align`, `resample` (bins each stream by its `timestamp` mark: `(t - freq, t]` labelled `t` for
  `end`, `[t, t + freq)` labelled `t` for `start`), `window`, `mask`, `rename`, `combine`, `shift`, `convert_units`, and `scale`
  (multiply by a constant and set new units, e.g. through a density). `combine(how="sum")` is missing wherever an
  input is missing, unless `missing_as_zero=True`.
- **clean:** `range`, `rate_of_change` (with `reset_after`, so a bad first value or a genuine fast step doesn't
  reject everything after it), `stuck`, `hampel`, `tukey` (fences learned in `fit`), `expression`,
  `filter` (Savitzky-Golay, Butterworth, moving median), `detotalize` (running total to rate, with rollovers).
- **correct:** `calibrate` fits a stream to a trusted, intermittent reference where `fit_when` holds and applies
  it where `apply_when` holds, prefers the reference where it is trusted, and can refit on a rolling window to
  follow drift. Models: scikit-learn's `LinearRegression`, `Ridge`, `HuberRegressor`, `TheilSenRegressor`,
  statsmodels' `OLS` and `RLM`, and `scipy:curve_fit` with a formula. Fitted models are JSON coefficients.
- **impute:** `interpolate` (linear, nearest, previous, PCHIP, Akima), `kalman`, `regression` (other streams,
  lags, Fourier terms), `knn`, `iterative`, and `tiered`, which routes each gap to a method by its length. Every
  imputer takes `max_gap` and never fills `EXCLUDED` or `NO_SAMPLE` values. Daily or weekly cycles are one
  `CycleTerm` (`period`, `harmonics`) wherever a step takes them.
- **forecast:** `persistence` and `seasonal_naive` baselines, `structural` (statsmodels' `UnobservedComponents`)
  and `regression`. A forecast writes the frame's future rows, flagged `FORECAST`, from an `issue_time`; `exog`
  streams are known ahead, and `quantiles` add `<stream>__q10`-style streams.

### Your own methods and adapters

- `fs.register_cleaner`, `fs.register_imputer` and `fs.register_forecaster` turn a function into a step that runs
  from Python and JSON, in `tiered` and in backtests, and saves with a fitted pipeline. Its keyword-only
  parameters become validated options. `fs.register_model` adds a regressor for `calibrate` and `regression`.
  Only registered methods run; `fs.load_plugins`, `plugins=` and the `flexsignal.steps` entry-point group
  register them.
- Adapters, registered the same way and imported only when a step runs:
  - `[anomaly]`: `PyodDetector`, `RupturesChangepoint`, `StumpyDiscord`;
  - `[pypots]`: `PypotsImpute` and `PypotsForecast`, with windowing that restores the index;
  - `[foundation]`: `ChronosForecast` (Chronos-2, and TimesFM 2.5 if installed); `[t0]`: `T0Forecast` (t0-alpha).
    Pinned revisions, open (Apache-2.0) weights only. `[t0]` can't be installed alongside `[pypots]`, so `[all]`
    leaves it out;
  - `[deep]`: `NeuralforecastForecast`; `[darts]`: `DartsForecast`; `[sktime]`: `SktimeForecast`.
  - An adapter's `model` takes any model class of its library by name; untested ones take their settings from
    `params`. Learned models train on the data they are given and store nothing.

### Pipelines, evaluation and hand-off

- `Pipeline` (with `add_step`) and `FittedPipeline`: `fit`, `transform`, `report`, `to_payload` /
  `from_payload`, and `save` / `load` as plain JSON files, no pickle. Each step's effect is recorded in the
  provenance history.
- `fs.run`, `fs.fit` and `fs.backtest` keep the orchestrator contract: spec in, JSON-able results out, no I/O when
  data is passed, `(df, units)` input slots, progress callbacks, picklable results and errors. Tested in
  `src/flexsignal/tests/contract/`.
- `fs.backtest`: blocked, time-ordered folds that hide everything except `exog` after each issue time, with other
  forecasters swapped in for comparison and skill against a baseline.
- `flexsignal.eval`: `benchmark_imputers` (hidden gaps of given lengths, scored by RMSE, MAE, bias and coverage),
  and `metrics` (RMSE, MAE, MAPE).
- `flexsignal.handoff`: `to_grid` (one value per model time step, with a facility time zone, gap rules, and
  flex-orchestrator's `timestamp` convention: the step stamped `t` takes the samples stamped in `(t, t + dt]` for
  `end`, the default, and `[t, t + dt)` for `start`, from `GridOptions.timestamp` or else each stream's
  `StreamMeta.timestamp`; `GridValues.resampled` counts steps resting on resampled or upsampled samples, and
  `to_overrides(strict=True)` requires a model path for every column), `data_window`, `fit_data` (with a
  `start`/`end` window, a `rename` to the regressor's names, and a `timezone` for the model's wall clock) and
  `split_holdout` for surrogate fits, and `grids_of` / `scope_of` /
  `targets` for models with several time blocks. They carry flex-orchestrator's own behaviour and tests.
- `fit_data` follows the same `timestamp` convention as `to_grid`: each row is labelled by the start of the period
  it describes, as flex-pse stamps a step. End-stamped samples move one sample spacing earlier (irregular ones need
  `resample`), and `resample` bins them as `(t, t + freq]` on epoch-anchored edges; `FitPrep.timestamp` overrides
  each stream's mark, and `FitData.timestamp` records it. Relabelling comes first, then `align`, the `start`/`end`
  window (on the new labels), `max_rows` and `gaps`. So a fitted ARIMA history ends where the model day's first step
  begins, without skipping or reusing a sample. Fits of end-stamped data get new labels, and so a new `data_hash`,
  than the code moved from flex-orchestrator gave.
- `flexsignal.integrations.flexpse`: `time_grid`, `time_scopes` and `apply_values` for flex-pse specs and built
  models, against the latest flex-pse release (0.3.1). `import flexsignal` never imports flex-pse, pyomo, idaes or
  torch.
- `flexsignal.testing.synthetic`: seeded plant-like data, the A/B/C/D calibration problem, and an anaerobic digester
  (biogas from a fast and a slowly decaying pool of feed, an offset gas meter and a few lab checks a day), with
  injected faults and exact ground truth.

### Docs and tutorials

- Getting started, explanation pages (including the orchestrator contract and stability), how-to guides
  (including upgrading a spec), an included-methods page and a full API reference with tables generated from the
  code. Every code block on these pages runs in CI.
- Eleven marimo tutorials, from a first look at the data to running a spec as a flex-orchestrator study. Each
  asserts what it claims; CI runs them, and the site publishes them as static pages.

### Not included

- skforecast, statsforecast and mlforecast adapters: they require `pandas<3`, and flex-signal and flex-pse require
  pandas 3.
- Acquirium sources, sinks and apps: flex-orchestrator handles Acquirium data.
