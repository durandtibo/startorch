# Quickstart

`startorch` describes data with expressions and samples them with PyTorch.

## Laws and expressions

A law declares the shape of one value. The caller gives the number of examples.

```pycon
>>> from startorch.laws import Normal, Uniform
>>> values = Normal(mean=0.0, std=1.0, shape=(8,)).sample(4, rng=1)
>>> values.shape
torch.Size([4, 8])

```

A parameter of a law can be another expression, and expressions support the arithmetic
operators.

```pycon
>>> values = (Normal(mean=Uniform(-1.0, 1.0)) * 2.0).sample(3, rng=1)
>>> values.shape
torch.Size([3])

```

An expression with a time axis also needs its size, `sizes={"time": length}`.

```pycon
>>> from startorch.processes import Wiener
>>> Wiener(std=0.1).sample(4, sizes={"time": 16}, rng=1).shape
torch.Size([4, 16])

```

## Models

A `Model` names the variables of a batch. A variable reads another one by its name.

```pycon
>>> from startorch import Model, ref, shared
>>> model = Model(
...     {
...         "z": Normal(shape=(4,)),
...         "w": shared(Normal(shape=(4, 8))),
...         "x": ref("z") @ ref("w") + Normal(std=0.1, shape=(8,)),
...     }
... )
>>> batch = model.sample(128, rng=1)
>>> {name: tuple(value.shape) for name, value in batch.items()}
{'z': (128, 4), 'w': (4, 8), 'x': (128, 8)}

```

The model describes its data before any sampling.

```pycon
>>> model.schema["x"]
Var(kind='float', shape=(8,), axes=(), categories=None, random=True, shared=False, role=None)

```

## Datasets

The ready-made datasets are models, in the sub-packages of `startorch.datasets`: `tabular`,
`sequence`, `timeseries`, `causal`, `events`, `graphs`, `decision` and `relational`. The
[catalogue](catalogue.md) shows all of them.

```pycon
>>> from startorch.datasets.tabular import swiss_roll
>>> batch = swiss_roll().sample(16, rng=1)
>>> batch["feature"].shape
torch.Size([16, 3])

```

`startorch.data.Dataset` reads the examples of a model by index, for a
`torch.utils.data.DataLoader`.

```pycon
>>> from startorch.data import Dataset
>>> dataset = Dataset(swiss_roll(), num_examples=1_000_000, seed=42)
>>> dataset[500_000]["feature"].shape
torch.Size([3])

```

## Configurations

Every object can be written as plain data and built back.

```pycon
>>> Uniform(high=2.0).to_config()
{'_target_': 'startorch.laws.Uniform', 'low': 0.0, 'high': 2.0, 'shape': None, 'axes': []}

```

## Next

- [Expressions and models](models.md): shapes, time, randomness.
- [Laws](laws.md): every law.
- [Time series](time_series.md) and recurrences.
- [Operations](operations.md), corruptions and how to write an operation or a law.
- [Querying a model](queries.md): interventions, updates, densities, posteriors and conditioning.
- [Datasets](datasets.md): ready-made datasets, data loading and priors.
- [Recipes](recipes.md), [configurations](configurations.md) and [plotting](plot.md).
