# Distribution shift and drift

A shift is a pair of models: a dataset, and the same dataset changed with `update`. With the same
`rng`, the two share their noise, so the examples are paired. A variable that reads an updated
variable sees its new value, so what is changed decides which kind of shift it is.

## Covariate shift

The features change, and the target follows them with the same relation:

```pycon
>>> import torch
>>> from startorch.core import Ref
>>> from startorch.datasets.tabular import linear_regression
>>> source = linear_regression(weights=[1.0, 2.0])
>>> shifted = source.update(feature=Ref("feature") + 2.0)
>>> before, after = source.sample(1000, rng=1), shifted.sample(1000, rng=1)
>>> torch.allclose(after["target"] - before["target"], torch.tensor(6.0))
True

```

## Label shift

The frequencies of the classes change, and the features of a class do not. In `classification` the
features are drawn from the target, so a new target is enough:

```pycon
>>> from startorch.datasets.tabular import classification
>>> from startorch.laws import Categorical
>>> source = classification()
>>> shifted = source.update(target=Categorical([0.9, 0.1]))
>>> bool(shifted.sample(1000, rng=1)["target"].float().mean() < 0.2)
True

```

## Concept shift

The features do not change, but their relation with the target does:

```pycon
>>> source = linear_regression(weights=[1.0, 2.0])
>>> shifted = source.update(target=Ref("target") - 2.0 * Ref("feature") @ torch.tensor([1.0, 0.0]))
>>> before, after = source.sample(1000, rng=1), shifted.sample(1000, rng=1)
>>> torch.equal(before["feature"], after["feature"])
True

```

## Drift over time

A value with a time axis can change with the time, here a level that increases at each step:

```pycon
>>> from startorch.datasets.timeseries import vector_auto_regressive
>>> from startorch.processes import Arange
>>> source = vector_auto_regressive([[0.5]])
>>> drifting = source.update(value=Ref("value") + (0.1 * Arange(shape=(1,))))
>>> change = drifting.sample(2, sizes={"time": 50}, rng=1)["value"] - source.sample(2, sizes={"time": 50}, rng=1)["value"]
>>> torch.allclose(change[:, -1], torch.tensor(4.9))
True

```

A sudden or a periodic change is the same update with `processes.Segments` or `processes.Periodic`
instead of `Arange`.
