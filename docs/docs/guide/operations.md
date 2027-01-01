# Operations and extensions

## Operations

An operation of `startorch.ops` changes values. Calling it on expressions gives an expression, and
`apply` computes it on tensors.

```pycon
>>> import torch
>>> from startorch.ops import Abs
>>> Abs().apply(torch.tensor([-1.0, 2.0]))
tensor([1., 2.])

```

The operators of the expressions are operations too: `+`, `-`, `*`, `/`, `**`, `@`, `abs`, the
comparisons `<`, `<=`, `>` and `>=`, which give 0 and 1, and `[...]`, which indexes the event
dimensions. `==` keeps its meaning for Python objects. An expression has no truth value, so
`0 < x < 1` raises; write `(0 < x) * (x < 1)`.

```pycon
>>> from startorch import Model
>>> from startorch.core import Ref
>>> from startorch.laws import Uniform
>>> x = Ref("x")
>>> model = Model({"x": Uniform(-1.0, 1.0, shape=(3,)), "y": abs(x[..., :2]) > 0.5})
>>> model.sample(4, rng=1)["y"].shape
torch.Size([4, 2])

```

## Corruptions

The corruptions add defects to clean data. An operation with several outputs, such as the flags of
the changed values, gives a tuple of expressions.

```pycon
>>> from startorch import Model
>>> from startorch.laws import Normal
>>> from startorch.ops import MissingValues
>>> values, flags = MissingValues(rate=0.2)("clean")
>>> model = Model({"clean": Normal(shape=(8,)), "x": values, "missing": flags})
>>> batch = model.sample(16, rng=1)
>>> torch.equal(batch["x"].isnan(), batch["missing"])
True

```

## Write an operation

An operation implements `forward`, which computes the values, and `infer`, which describes them.
It draws random numbers from `stream` only, and never changes its inputs.
`infer` raises a `TypeError` for a kind that `forward` does not support, so a model with a wrong
kind cannot be built.

```pycon
>>> from startorch.core import Op, Var
>>> class Double(Op):
...     def forward(self, *inputs, stream):
...         return inputs[0] * 2
...     def infer(self, *variables):
...         (var,) = variables
...         return Var(var.kind, var.shape)
...
>>> Double().apply(torch.ones(2))
tensor([2., 2.])

```

## Write a law

A law implements `noise`, which does not depend on the parameters, and `transform`. `domains`
gives the allowed values of each parameter, and the constructor passes the parameters to the base
class. `log_prob` is optional.

```pycon
>>> from typing import ClassVar
>>> from startorch.core import Law
>>> from startorch.utils.domain import REAL
>>> class Shift(Law):
...     domains: ClassVar = {"loc": REAL}
...     def __init__(self, loc=0.0, *, shape=None, time=False):
...         super().__init__(shape=shape, time=time, loc=loc)
...     def noise(self, shape, *, generator, device):
...         return torch.rand(shape, generator=generator, device=device)
...     def transform(self, noise, loc):
...         return loc + noise
...
>>> bool((Shift(loc=10.0).sample(5, rng=1) >= 10).all())
True

```

To save an operation or a law as a configuration, define it in an importable module and keep each
constructor argument in an attribute of the same name with a leading underscore.

## Irregular sampling

`IrregularSampling` observes a random subset of the steps of any series. It gives the observed
values, the index of their step and the mask of the observations, all padded at the end:

```pycon
>>> from startorch import Model
>>> from startorch.ops import IrregularSampling
>>> from startorch.temporal import Wiener
>>> values, steps, observed = IrregularSampling(prob=0.3)("series")
>>> model = Model({"series": Wiener(), "values": values, "steps": steps, "observed": observed})
>>> batch = model.sample(4, length=20, rng=1)
>>> batch["values"].shape, batch["observed"].dtype
(torch.Size([4, 20]), torch.bool)

```
