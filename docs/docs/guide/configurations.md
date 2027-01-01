# Configurations

## Objects as plain data

Every law, operation, expression and model is a `startorch.core.Component`. `to_config` gives it as
standard JSON data, and `resolve` builds it back. `_target_` names the class.

```pycon
>>> import json
>>> from startorch import Model
>>> from startorch.laws import Normal
>>> model = Model({"x": Normal(shape=(3,)), "y": Normal(mean="x", std=0.1)})
>>> config = json.loads(json.dumps(model.to_config()))
>>> config["_target_"]
'startorch.Model'
>>> copy = Model.resolve(config)
>>> bool((copy.sample(4, rng=1)["y"] == model.sample(4, rng=1)["y"]).all())
True

```

Only build configurations from a trusted source: `_target_` can name any importable class or
function of the expected kind.

## Random configurations

In a template, a dictionary with a `_sample_` key is replaced by a random value. See
[Datasets](datasets.md#recipes) for an example with `startorch.core.sample_recipe`.

## Building blocks

The operators and the operations build these expressions for you:

- `Ref(name)` reads a variable of a model.
- `Constant(value)` is the same value for all the examples.
- `Apply(op, inputs)` applies an operation to expressions, which `op(*inputs)` also does.

```pycon
>>> from startorch.core import Apply, Constant, Ref
>>> from startorch.ops import Add
>>> model = Model({"a": Constant(2.0), "b": Apply(Add(), [Ref("a"), 1.0])})
>>> model.sample(3)["b"]
tensor([3., 3., 3.])

```

## Random streams

`rng` accepts a `startorch.core.Stream`, a random stream named by a seed and a path of names.

```pycon
>>> import torch
>>> from startorch.core import Stream
>>> first = Normal().sample(3, rng=Stream(1, ("train",)))
>>> second = Normal().sample(3, rng=Stream(1, ("test",)))
>>> torch.equal(first, second)
False

```
