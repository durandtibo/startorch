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

An expression with a time axis also needs a `length`.

```pycon
>>> from startorch.temporal import Wiener
>>> Wiener(std=0.1).sample(4, length=16, rng=1).shape
torch.Size([4, 16])

```

## Models

A `Model` names the variables of a batch. A variable reads another one by its name.

```pycon
>>> from startorch import Model
>>> from startorch.op import Affine
>>> model = Model(
...     {
...         "z": Normal(shape=(4,)),
...         "x": Affine(4, 8, seed=1)("z") + Normal(std=0.1, shape=(8,)),
...     }
... )
>>> batch = model.sample(128, rng=1)
>>> {name: tuple(value.shape) for name, value in batch.items()}
{'z': (128, 4), 'x': (128, 8)}

```

The model describes its data before any sampling.

```pycon
>>> model.schema["x"]
Var(kind='float', shape=(8,), time=False, categories=None)

```

## Querying a model

`do` sets variables and `update` changes them after they are computed, for example to corrupt
them. With the same `rng`, the models share the noise, so they give paired data.

```pycon
>>> from startorch.op import Quantize
>>> model = Model({"x": Normal(), "y": Normal(mean="x", std=0.1)})
>>> factual = model.sample(256, rng=7)
>>> counterfactual = model.do(x=1.0).sample(256, rng=7)
>>> noisy = model.update(x=Quantize(step=0.5)("x")).sample(256, rng=7)

```

`log_prob` gives the log density of examples when the random variables are laws, and
`keep="all"` returns the latent variables too.

```pycon
>>> model.log_prob(model.sample(4, rng=1, keep="all")).shape
torch.Size([4])

```

## Datasets

The ready-made datasets are models, in `startorch.datasets.tabular`,
`startorch.datasets.sequence` and `startorch.datasets.timeseries`.

```pycon
>>> from startorch.datasets.tabular import SwissRoll
>>> batch = SwissRoll().sample(16, rng=1)
>>> batch["feature"].shape
torch.Size([16, 3])

```

`startorch.data.Dataset` reads the examples of a model by index, for a
`torch.utils.data.DataLoader`.

```pycon
>>> from startorch.data import Dataset
>>> dataset = Dataset(SwissRoll(), num_examples=1_000_000, seed=42)
>>> dataset[500_000]["feature"].shape
torch.Size([3])

```

`split` gives independent examples of the same model, and `IterableDataset` gives batches
without end, which never repeat between processes and workers.

```pycon
>>> from startorch.data import IterableDataset
>>> test = Dataset(SwissRoll(), num_examples=1000, seed=42, split="test")
>>> batches = IterableDataset(SwissRoll(), batch_size=256, seed=42)
>>> next(iter(batches))["feature"].shape
torch.Size([256, 3])

```

## Configurations

Every object can be written as plain data and built back.

```pycon
>>> Uniform(high=2.0).to_config()
{'_target_': 'startorch.laws.Uniform', 'low': 0.0, 'high': 2.0, 'shape': None, 'time': False}

```
