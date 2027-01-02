# Plotting

`startorch.plot` draws series and features with `matplotlib`, an optional dependency:

```shell
pip install 'startorch[matplotlib]'
```

Each function returns a `matplotlib.figure.Figure`.

## Sequences

`plot_sequence` draws some sequences of an expression with a time axis:

```python
from startorch.plot import plot_sequence
from startorch.processes import Wiener

fig = plot_sequence(Wiener(std=0.1), num_examples=4, sizes={"time": 128}, rng=1)
fig.savefig("wiener.png")
```

## Distribution of the values

`hist_sequence` draws the histogram of the values of many sequences:

```python
from startorch.laws import Normal
from startorch.plot import hist_sequence

fig = hist_sequence(Normal(axes="time"), num_examples=1000, sizes={"time": 100}, rng=1)
fig.savefig("normal.png")
```

## Features

`hist_feature` draws one histogram for each column of a tensor or an array:

```python
from startorch.datasets.tabular import swiss_roll
from startorch.plot import hist_feature

batch = swiss_roll().sample(1000, rng=1)
fig = hist_feature(batch["feature"], feature_names=["x", "y", "z"])
fig.savefig("swiss_roll.png")
```
