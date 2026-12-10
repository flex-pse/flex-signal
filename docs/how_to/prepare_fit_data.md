# Prepare fit data for a flex-pse regressor

This guide prepares cleaned plant data for fitting a surrogate, fits flex-pse's linear regressor, and scores it on
held-out data. It needs flex-pse (see [Installation](../getting_started/installation.md)).

## 1. Clean the data

```python
import flexsignal as fs
from flexsignal import handoff
from flexsignal.testing import synthetic

case = synthetic.plant(seed=2).with_spikes("flow", count=5).with_spikes("pressure", count=5)
pipe = fs.Pipeline(name="cleanup")
pipe.add_step(fs.clean.Hampel(["flow", "pressure"], window="1h", n_sigma=6))
_, clean = pipe.run_on(case.signal())
```

## 2. Prepare `X` and `y`

Pick the inputs and the one output. `fit_data` resamples them, joins them on time, and applies a gap rule. The
spikes the cleaning removed are gaps now. Hourly means average over them, and `gaps="drop"` leaves out any hour that
is still empty. Each row is labelled by the start of its hour, as flex-pse stamps a time step: the synthetic data is
stamped at the end of each sample, so the row labelled 09:00 averages the samples stamped after 09:00, up to and
including 10:00:

```python
fit = handoff.fit_data(
    clean.select(["flow"]),        # X: one or more inputs
    clean.select(["pressure"]),    # y: one output
    {"resample": {"freq": "1h"}, "gaps": "drop"},
)
print(fit.X.shape, fit.units, fit.timestamp, fit.steps[-1])
print(fit.data_hash)             # the same data always gives the same hash
```

## 3. Hold out the end, fit, and score

```python
from flexparameterize import LinearRegressor

X_train, y_train, X_test, y_test = handoff.split_holdout(fit.X, fit.y, "1D")
regressor = LinearRegressor().fit(
    X_train, y_train, input_units=fit.input_units, output_units=fit.output_units
)
coefficients = regressor.to_fit_result().coefficients
predicted = coefficients["intercept"] + coefficients["flow"] * X_test["flow"]
print(coefficients, fs.eval.metrics(y_test["pressure"], predicted))
surrogate = regressor.to_surrogate_spec()   # for the flex-pse model
```

## Gap rules

| `gaps` | Effect |
|---|---|
| `error` (default) | Refuse missing values, naming the first |
| `drop` | Leave out every row with a missing value |
| `interpolate` | Fill in time, up to `limit` rows in a row; never past the ends |
| `longest_segment` | Keep only the longest run of complete rows, for regressors that need an unbroken series |

`align="outer"` keeps every timestamp any input has, which leaves gaps for the rule to handle; `"inner"` (the default)
keeps only the timestamps all of them share.

## Window, names and clock

Three more options shape the result for the regressor and the model it feeds:

```python
fit = handoff.fit_data(
    clean.select(["flow"]),
    clean.select(["pressure"]),
    {
        "resample": {"freq": "1h"},
        "gaps": "drop",
        "start": "2025-01-07",                  # keep rows labelled from here (UTC without a zone)
        "end": "2025-01-09",                    # ... up to, not including, here
        "rename": {"flow": "flow_in", "pressure": "pressure_out"},  # the model's names
        "timezone": "America/Los_Angeles",      # naive wall-clock times, as the model runs
    },
)
assert list(fit.X.columns) == ["flow_in"] and fit.X.index.tz is None
```

`timezone` matters for time-series surrogates such as flex-pse's ARIMA, whose fitted history is dated by the index:
it must be on the same naive clock as the model's time steps, as `to_grid` gives them with
`GridOptions(timezone=...)`.

## Data stamped at the start of each period

Rows are labelled by their period's start whichever way the data is stamped, so the `end` window above means the
same hours for both. Data stamped at the *end* of each period (the default, as meters and historians stamp it)
moves one sample spacing earlier, or with `resample` the hour labelled `t` takes the samples stamped in
`(t, t + 1h]`. Data stamped at the *start* keeps its stamps. Say which with each stream's `timestamp`
(`SignalFrame.from_frame(df, timestamp="start")`), or for every stream with `"timestamp": "start"` in the options.
`fit.timestamp` records what was used ([What a timestamp marks](../explanation/flexpse_integration.md#fit-data)).
