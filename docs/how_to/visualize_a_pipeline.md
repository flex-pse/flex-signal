# Visualize what was done to the data

The objects that change your data also draw what they did. A synthetic case draws the faults you injected, a pipeline
draws what each of its steps removed, filled or changed, and a `SignalFrame` draws its streams with their flags. They
all use one layout: a panel per stream, with a colour and marker for each step, and one legend.

Every figure is a matplotlib figure, which a notebook shows as is. You need matplotlib for them:
`pip install flex-signal[viz]` (the `tutorials` extra includes it).

Every plot method returns a matplotlib figure. A notebook (Jupyter, marimo) shows it when it is a cell's result. In a
script, pass `show=True`, or call `plt.show()` after drawing as with any matplotlib figure, or save it with `save=`
(section 5):

```python
import matplotlib.pyplot as plt

import flexsignal as fs
from flexsignal.testing import synthetic

raw = synthetic.plant().with_spikes("flow").signal()
despike = fs.Pipeline([fs.clean.Hampel("flow", window="1h", n_sigma=6, min_scale=1.0)])
despike.plot_steps(raw, show=True)  # opens a window; the script waits until you close it

despike.plot_steps(raw)  # or draw several figures ...
plt.show()  # ... and open them all at once
```

## 1. See the faults you injected

Each `with_*` call on a synthetic case is recorded, and `plot_steps` draws them. The fault-free data is grey, the
observed data blue, and each call has its own colour and marker. A removed sample (a gap) is a hollow marker on the
fault-free value. An error code far off the scale is drawn at the panel's edge:

```python
import flexsignal as fs
from flexsignal.testing import synthetic

case = (
    synthetic.plant(seed=7)
    .with_out_of_range("flow", count=4)
    .with_stuck("flow", length=36)
    .with_spikes("flow", count=6, size=40)
    .with_gaps("flow", count=4, length=2)
    .with_gaps("flow", count=1, length=12)  # one long, 1-hour dropout
)
case.plot_steps()
print([step.call for step in case.steps])
```

## 2. See what each cleaning step did

`plot_steps` on a pipeline runs it and draws the same picture for the cleaning. The input is grey and the result blue.
Each step gets its own colour and marker, and the legend counts what it did. Values it removed are hollow, at their
value before the step; values it filled are solid, at their new value:

```python
raw = case.signal()
pipe = fs.Pipeline(
    [
        fs.clean.Range("flow", min=0, max=500),
        fs.clean.Stuck("flow", min_duration="1h"),
        fs.clean.Hampel("flow", window="1h", n_sigma=6, min_scale=1.0),
        fs.impute.Interpolate("flow", max_gap="30min"),
    ],
    name="flow_cleanup",
)
pipe.plot_steps(raw)  # legend: "1. range: 4 removed", ..., "4. interpolate: 18 filled"
```

A `Pipeline` is fitted on the data it draws. A fitted pipeline draws new data without refitting:
`fitted.plot_steps(new_data)`. A run draws its own data: `fs.run(spec, raw).plot_steps()`.

To see one stretch in detail, pass a `window`: `(start, end)`, or a duration such as `"24h"` for the end of the data.
With synthetic data, the ground truth can go underneath:

```python
pipe.plot_steps(raw, "flow", truth=case.clean, window=("2025-01-08 18:00", "2025-01-09 06:00"))
pipe.plot_steps(raw, "flow", window="24h")  # the last 24 hours
```

On real data, the reference is usually another stream in the same data, such as a trusted meter. Name it, and it is
drawn under every panel; `{panel: stream}` draws it under the panels you name only:

```python
abcd = synthetic.abcd().signal()
calibrate = fs.Pipeline([fs.correct.Calibrate(target="A", reference="B")])
calibrate.plot_steps(abcd, "A_clean", truth="B", window="2D")
_, corrected = calibrate.run_on(abcd)
corrected.plot(["A", "A_clean"], truth={"A_clean": "B"})
```

A calibration's panel also shows what it was made from: its target before calibrating as the input, the reference
values it fitted on (green dots), and the ones `fit_when` left out (orange crosses), each counted in the legend. When
no later step changes the output, the calibration's line is the result line, so the legend has only `result`. The
result is drawn on top of every mark, and an input that no step changed isn't drawn under it.

`case.plot_detection(result)` scores the cleaner against the faults the case injected. A caught fault is a green dot, a
false alarm an orange cross, and a missed fault an orange square:

```python
_, clean = pipe.run_on(raw)
case.plot_detection(clean)  # "flow: 46 caught, 0 false alarms, 0 missed"
```

## 3. Look at a result

`SignalFrame.plot` draws streams with their flags. Removed values are ticks along the bottom, filled values green dots,
excluded periods grey and values still missing orange. A forecast is dashed, with its quantile band:

```python
clean.plot(["flow", "pressure"])

step = fs.forecast.Persistence("flow", horizon="1D", quantiles=[0.1, 0.9])
_, forecast = fs.Pipeline([step]).run_on(clean)
forecast.plot("flow", window=("2025-01-11", None))
```

To compare results, such as two options or two methods, draw them into one axes. Give each a `label`, and the
figure keeps one legend:

```python
day = ("2025-01-09", "2025-01-10")
_, strict = fs.Pipeline([fs.clean.Hampel("flow", window="1h", n_sigma=3, min_scale=1.0)]).run_on(raw)
_, loose = fs.Pipeline([fs.clean.Hampel("flow", window="1h", n_sigma=12, min_scale=1.0)]).run_on(raw)
fig = strict.plot("flow", label="n_sigma=3", window=day)
loose.plot("flow", ax=fig.axes[0], label="n_sigma=12", color="#dd6b20", window=day)
```

## 4. Backtests and model time steps

```python
backtest = fs.backtest(
    fs.Pipeline([step]).spec,
    clean,
    folds=2,
    compare=[fs.forecast.SeasonalNaive("flow", horizon="1D", season="1D")],
)
backtest.plot(folds="last", errors=True)  # each method's RMSE and skill in the legend
```

`to_grid` values draw as steps, the way the model holds each value over its time step:

```python
import pandas as pd

from flexsignal import handoff

grid = pd.date_range("2025-01-07", periods=24, freq="1h")
utc = handoff.to_grid(clean, grid, {"timezone": "UTC"}, columns=["flow"])
local = handoff.to_grid(clean, grid, {"timezone": "America/Los_Angeles"}, columns=["flow"])
fig = utc.plot("flow", times=grid, label="UTC")
local.plot("flow", times=grid, ax=fig.axes[0], label="Los Angeles", color="#dd6b20")
```

## 5. Save figures in one place

Set the directory once. Every figure saved afterwards goes there, in the formats you give:

```python
from flexsignal import viz

viz.configure("figures/flow_study", formats=["png", "svg"])
pipe.plot_steps(raw, save="cleaning")  # figures/flow_study/cleaning.png and .svg
case.plot_steps(save=True)  # under a name of its own: case_steps.png and .svg
```

Without `configure`, figures go to `$FLEXSIGNAL_FIGURE_DIR`, or else `./figures`. While you explore,
`viz.configure(autosave=True)` saves every figure you draw, under a name made from what it shows. A figure drawn
again overwrites its file, so the directory always holds the latest of each.

## Your own figures

`viz.new_figure` makes a figure with the same look, `viz.style(ax)` styles an axes you made yourself, and
`viz.COLORS` holds the colours every figure uses. `viz.wall_clock(index)` gives the times as the figures draw them,
and `viz.time_axis(ax)` gives the same date ticks. Save your figures with `viz.save(fig, "name")`.
