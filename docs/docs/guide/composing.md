# Composing generators and configurations

## Parameters can be generators

A parameter of a generator is a number (a Python or NumPy real number), another generator or
the configuration of one.

```pycon
>>> from startorch.tensor import Normal, Uniform
>>> generator = Normal(mean=Uniform(-1.0, 1.0), std=0.5)
>>> generator.generate((2, 3)).shape
torch.Size([2, 3])

```

A value parameter is drawn for each element. Use `Constant` to draw it once per sequence:

```pycon
>>> from startorch.sequence import Constant
>>> from startorch.tensor import Uniform
>>> values = Constant(Uniform()).generate((2, 4))
>>> bool((values == values[:, :1]).all())
True

```

A wrong argument raises when the object is built: `TypeError` for a type, `ValueError` for a
value. Parameters have to be finite, truncation bounds can be infinite, and nothing is silently
truncated or clamped. A parameter that is a generator is checked when it is sampled.

## Combine and transform

The combinators of `startorch.compose` work on any generator. `Map` applies an
[operation](operations.md) to the tensors of several generators, `Choice` draws one generator for
each row, `Cat` concatenates segments over time, `Graph` computes keys from other keys, and `Periodic`, `VariableLength`, `Vanilla` and
`Merge` are described in [Examples and time series](examples.md).

```pycon
>>> from startorch.compose import Map
>>> from startorch.op import Abs, Add
>>> Map(Abs(), [Map(Add(), [-3.0, 1.0])]).generate((3,))
tensor([2., 2., 2.])

```

## Keys that depend on each other

`compose.Graph` creates the keys of a batch. A node is a tensor generator (a root), which draws its
key independently of the others, or a `Node`, which computes its key from other keys: it gives the
values of its parents to an [operation](operations.md), then adds an optional noise. A causal
intervention is the same graph with one node replaced. A node that creates a key reads parents of
shape `(*size, d)`; a parent of shape `size` counts as one feature.

```pycon
>>> from startorch.compose import Graph, Node
>>> from startorch.op import Affine
>>> from startorch.tensor import Normal, Shaped
>>> generator = Graph(
...     {
...         "z": Shaped(Normal(), 4),
...         "x": Node(["z"], Affine(4, 8, seed=1), noise=Normal(std=0.1)),
...         "y": Node(["x", "z"], Affine(12, 1, seed=2)),
...     }
... )
>>> sorted(generator.generate((128,)))
['x', 'y', 'z']

```

## Start from a dataset

`sources` are generators of batches that give the first keys of a graph, so any dataset can be the
start of one. `outputs` keeps some keys, in this order.

```pycon
>>> from startorch.example.tabular import Friedman1Regression
>>> generator = Graph(
...     {"cost": Node(["target"], Affine(1, 1, seed=2), noise=Normal(std=0.1))},
...     sources=[Friedman1Regression()],
...     outputs=["feature", "cost"],
... )
>>> {key: tuple(value.shape) for key, value in generator.generate((8,)).items()}
{'feature': (8, 10), 'cost': (8, 1)}

```

A node that has its own name as parent **overwrites** the key of a source: the other nodes read the
new value. If the batch has a padding `mask`, only the real steps change. An operation with several
outputs names the other ones with `extra`.

```pycon
>>> from startorch.example.task import Copy
>>> from startorch.op import Clamp
>>> source = Copy(min_length=1)
>>> generator = Graph({"input": Node(["input"], Clamp(min_value=5))}, sources=[source])
>>> batch = generator.generate((2, 9), rng=1)
>>> bool((batch["input"][~batch["mask"]] == 0).all())
True

```

## Build from a configuration

A dictionary with the key `_target_` builds an object, so a recipe can be a YAML file.

```pycon
>>> from startorch.core import Generator
>>> generator = Generator.resolve_tensor(
...     {
...         "_target_": "startorch.tensor.Normal",
...         "std": {"_target_": "startorch.tensor.Uniform", "low": 0.5, "high": 1.5},
...     }
... )
>>> generator.generate((2,)).shape
torch.Size([2])

```

The kind of the object is checked:

```pycon
>>> from startorch.core import Generator
>>> Generator.resolve_tensor({"_target_": "startorch.op.Round"})
Traceback (most recent call last):
...
TypeError: ...

```

## Save a configuration

`to_config` returns the configuration of an object, so a dataset can be saved with its data and
rebuilt with `resolve`. Tensors are written with their data type and shape, so the configuration of
a generator with a large tensor, such as `Vanilla`, is large.

```pycon
>>> from startorch.core import Generator
>>> from startorch.example.tabular import Friedman1Regression
>>> generator = Friedman1Regression(feature_size=6)
>>> config = generator.to_config()
>>> config
{'_target_': 'startorch.example.tabular.Friedman1Regression', 'feature_size': 6, 'noise_std': 0.0}
>>> repr(Generator.resolve_batch(config)) == repr(generator)
True

```

## Random recipes

To get many datasets from one definition, sample the recipe itself. `sample_recipe` returns a
plain configuration in which each dictionary with the key `_sample_` is replaced by a random value:
`int`, `uniform`, `log_uniform` or `choice`. A `choice` can hold whole configurations, so the
structure varies too. It is not a generator, because two recipes can give different keys and shapes.

```pycon
>>> from coola.random import make_torch_generator
>>> from startorch.core import Generator
>>> from startorch.core import sample_recipe
>>> template = {
...     "_target_": "startorch.example.tabular.Friedman1Regression",
...     "feature_size": {"_sample_": "int", "low": 5, "high": 100},
...     "noise_std": {"_sample_": "log_uniform", "low": 0.01, "high": 1.0},
... }
>>> config = sample_recipe(template, rng=make_torch_generator(1))
>>> generator = Generator.resolve_batch(config)
>>> generator.generate((4,))["feature"].shape[0]
4

```

## Recipe: the same generator in Python and as a configuration

```pycon
>>> from startorch.compose import Map
>>> from startorch.op import Cumsum
>>> from startorch.core import Generator
>>> from startorch.tensor import Exponential
>>> from coola.random import make_torch_generator
>>> built = Map(Cumsum(), [Exponential(rate=2.0)])
>>> configured = Generator.resolve_tensor(
...     {
...         "_target_": "startorch.compose.Map",
...         "op": {"_target_": "startorch.op.Cumsum"},
...         "generators": [{"_target_": "startorch.tensor.Exponential", "rate": 2.0}],
...     }
... )
>>> repr(built) == repr(configured)
True
>>> bool(
...     (
...         built.generate((2, 4), rng=make_torch_generator(1))
...         == configured.generate((2, 4), rng=make_torch_generator(1))
...     ).all()
... )
True

```
