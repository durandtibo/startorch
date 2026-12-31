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

`Add`, `Mul`, `Sub`, `Div` and `Fmod` combine generators, `Transform` applies a tensor
transformer, which has to keep the shape, and `Choice` draws one generator for each row.

```pycon
>>> from startorch.tensor import Add, Transform
>>> from startorch.transformer import Unary
>>> Transform(Add([-3.0, 1.0]), Unary("abs")).generate((3,))
tensor([2., 2., 2.])

```

## Keys that depend on each other

`example.Fields` draws each key independently. In `example.DAG`, a key can be computed from other
keys: a root is a tensor generator, and a `Node` gives the concatenated values of its parents to a
mechanism, then adds an optional noise. A causal intervention is the same graph with one node
replaced.

```pycon
>>> from startorch.example import DAG, Node
>>> from startorch.mechanism import Linear
>>> from startorch.tensor import Normal, Shaped
>>> generator = DAG(
...     {
...         "z": Shaped(Normal(), 4),
...         "x": Node(["z"], Linear(4, 8, seed=1), noise=Normal(std=0.1)),
...         "y": Node(["x", "z"], Linear(12, 1, seed=2)),
...     }
... )
>>> sorted(generator.generate((128,)))
['x', 'y', 'z']

```

## Build from a configuration

A dictionary with the key `_target_` builds an object, so a recipe can be a YAML file.

```pycon
>>> from startorch.tensor import TensorGenerator
>>> generator = TensorGenerator.resolve(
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
>>> from startorch.tensor import TensorGenerator
>>> TensorGenerator.resolve({"_target_": "startorch.transformer.Round"})
Traceback (most recent call last):
...
TypeError: ...

```

## Save a configuration

`to_config` returns the configuration of an object, so a dataset can be saved with its data and
rebuilt with `resolve`. Tensors are written with their data type and shape, so the configuration of
a generator with a large tensor, such as `Vanilla`, is large.

```pycon
>>> from startorch.example import ExampleGenerator, Friedman1Regression
>>> generator = Friedman1Regression(feature_size=6)
>>> config = generator.to_config()
>>> config
{'_target_': 'startorch.example.Friedman1Regression', 'feature_size': 6, 'noise_std': 0.0}
>>> repr(ExampleGenerator.resolve(config)) == repr(generator)
True

```

## Recipe: the same generator in Python and as a configuration

```pycon
>>> from startorch.sequence import Cumsum
>>> from startorch.tensor import Exponential, TensorGenerator
>>> from coola.random import make_torch_generator
>>> built = Cumsum(Exponential(rate=2.0))
>>> configured = TensorGenerator.resolve(
...     {
...         "_target_": "startorch.sequence.Cumsum",
...         "generator": {"_target_": "startorch.tensor.Exponential", "rate": 2.0},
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
