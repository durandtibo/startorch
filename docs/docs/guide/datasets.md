# Datasets

## Datasets with random weights

The weights of the tabular datasets such as `Classification` or `Hierarchical` are
[shared variables](models.md#shared-values): `rng` draws them, with the examples.

- The same `rng` gives the same weights. Two seeds are two different problems, so do not use one
  seed to train and another one to test: use `split`, or `Dataset` with `split=`.
- `keep="all"` returns the weights. A query, such as `log_prob` or `posterior`, needs them.

```pycon
>>> from startorch.datasets.tabular import Hierarchical
>>> model = Hierarchical(num_groups=3, feature_size=2)
>>> train = model.sample(4, rng=1, split="train", keep="all")
>>> test = model.sample(4, rng=1, split="test", keep="all")
>>> bool((train["weights"] == test["weights"]).all())
True
>>> model.log_prob(train).shape
torch.Size([4])

```

## Ready-made datasets

The datasets are models, in the sub-packages `tabular`, `sequence`, `timeseries`, `causal`,
`events`, `graphs`, `decision` and `relational` of `startorch.datasets`, so they can be sampled
and queried like any model. A dataset with random weights requires a `seed`. The
[catalogue](catalogue.md) shows all of them.

```pycon
>>> from startorch.datasets.sequence import Copy
>>> from startorch.datasets.tabular import LinearRegression
>>> from startorch.datasets.timeseries import Lorenz
>>> sorted(LinearRegression(weights=[1.0, 2.0]).sample(4, rng=1))
['feature', 'target']
>>> sorted(Copy().sample(4, sizes={"time": 10}, rng=1))
['input', 'target']
>>> sorted(Lorenz().sample(2, sizes={"time": 20}, rng=1))
['value']

```

## Tabular data

`MixedTable` has numerical and categorical features. Many categories with a positive `exponent`
give high-cardinality features with a long tail of rare categories:

```pycon
>>> from startorch.datasets.tabular import MixedTable
>>> table = MixedTable(num_categories=10000, exponent=1.0)
>>> table.schema["categorical"].categories
10000
>>> table.sample(8, rng=1)["categorical"].shape
torch.Size([8, 3])

```

Imbalanced data is a `Classification` with class weights:

```pycon
>>> from startorch.datasets.tabular import Classification
>>> rare = Classification(weights=[0.99, 0.01])
>>> target = rare.sample(10000, rng=1)["target"]
>>> bool(target.float().mean() < 0.02)
True

```

## Relational data

`UserItemEvents` gives a database for each example: a table of users, a table of items and the
events that link them by foreign keys, with the latent factors behind the ratings. The events are
the axis `event`, and `ops.TakeRows` reads the rows that the keys point to:

```pycon
>>> from startorch.datasets.relational import UserItemEvents
>>> database = UserItemEvents(num_users=20, num_items=10, seed=1).sample(2, sizes={"event": 50}, rng=1)
>>> database["user"].shape, database["item_feature"].shape
(torch.Size([2, 50]), torch.Size([2, 10, 4]))

```

## Processes on graphs

`NetworkSIR` runs an epidemic and `NetworkDiffusion` a diffusion on a random graph per example,
and `NetworkSCM` computes a structural causal model by message passing on a random directed
acyclic graph, which takes interventions with `do(intervened=..., setting=...)`:

```pycon
>>> from startorch.datasets.graphs import NetworkSIR
>>> epidemic = NetworkSIR(num_nodes=30).sample(4, sizes={"time": 25}, rng=1)
>>> epidemic["adjacency"].shape, epidemic["state"].shape
(torch.Size([4, 30, 30]), torch.Size([4, 25, 30]))

```

## Decision problems

`Bandit`, `RandomMDP` and `GridWorld` give one task per example, as a trajectory of actions and
rewards with the optimal action at each step, for in-context reinforcement learning. `epsilon` goes
from the optimal policy (0) to a uniform one (1):

```pycon
>>> from startorch.datasets.decision import GridWorld
>>> episodes = GridWorld(size=4, epsilon=0.5).sample(8, sizes={"time": 30}, rng=1)
>>> episodes["state"].shape, episodes["optimal_action"].shape
(torch.Size([8, 30]), torch.Size([8, 30]))

```

## Reading examples by index

`Dataset` samples examples on demand. An example only depends on the model, the sizes, the
seed, the split and its index.

```pycon
>>> from torch.utils.data import DataLoader
>>> from startorch.data import Dataset
>>> train = Dataset(LinearRegression(weights=[1.0]), num_examples=1000, seed=1)
>>> test = Dataset(LinearRegression(weights=[1.0]), num_examples=100, seed=1, split="test")
>>> loader = DataLoader(train, batch_size=100, shuffle=True)
>>> len(loader)
10

```

`write_shards` saves a dataset in files with its configuration, in several processes with
`num_workers`.

## Endless streams

`IterableDataset` gives the examples of a `Dataset` without end. The processes and the workers of a
loader share the batches, so together they give the examples of a single process. It has no state:
to resume, give the index of the next example as `start`.

```pycon
>>> import torch
>>> from startorch.data import IterableDataset
>>> stream = IterableDataset(LinearRegression(weights=[1.0]), batch_size=32, seed=1)
>>> loader = DataLoader(stream, batch_size=None)
>>> batch = next(iter(loader))
>>> torch.equal(batch["feature"], train.generate(range(32))["feature"])
True

```

For in-context learning and meta-learning, `num_tasks` gives batches of new tasks of `batch_size`
examples, see [shared values](models.md#shared-values):

```pycon
>>> from startorch import Model, shared
>>> from startorch.laws import Normal
>>> model = Model({"w": shared(Normal()), "y": Normal(mean="w")})
>>> tasks = IterableDataset(model, batch_size=8, num_tasks=4, seed=1)
>>> next(iter(DataLoader(tasks, batch_size=None)))["y"].shape
torch.Size([4, 8])

```

## Recipes

A configuration is plain data, and `sample_recipe` replaces its random values, to make many
variants of a dataset.

```pycon
>>> from startorch import Model
>>> from startorch.core import sample_recipe
>>> template = {
...     "_target_": "startorch.datasets.tabular.Friedman1Regression",
...     "feature_size": {"_sample_": "int", "low": 5, "high": 20},
...     "noise_std": {"_sample_": "log_uniform", "low": 0.01, "high": 1.0},
... }
>>> config = sample_recipe(template, rng=3)
>>> Model.resolve(config).sample(8, rng=1)["target"].shape
torch.Size([8])

```

## Priors

A prior samples a model, for in-context learning, meta-learning and the pre-training of foundation
models. `CausalGraphPrior` gives tabular regression tasks and `TimeSeriesPrior` gives time series.
`TabularPrior` gives tables with mixed types and missing values, `GaussianProcessPrior` Gaussian
processes with random kernels, `HierarchicalPanelPrior` panels of related series and
`DecisionProcessPrior` Markov decision processes.
The model only depends on the seed, and can be saved and queried like any model.

```pycon
>>> from startorch.priors import CausalGraphPrior, TimeSeriesPrior
>>> task = CausalGraphPrior(num_features=(5, 50), max_parents=3).sample(seed=12)
>>> table = task.sample(1024, rng=0)
>>> table["feature"].shape[0]
1024
>>> TimeSeriesPrior().sample(seed=12).sample(8, sizes={"time": 128}, rng=0)["value"].shape
torch.Size([8, 128])

```
