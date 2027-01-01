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

## Catalogue

The [reference](../refs/ops.md) documents every argument.

### Arithmetic

`Add`, `Sub`, `Mul`, `Div`, `Neg`, `Abs`, `Pow`, `Fmod`, `MatMul`, `Linear`, `Sum`.

### Elementwise functions

`Exp`, `Expm1`, `Log`, `Log1p`, `Sqrt`, `Rsqrt`, `Sigmoid`, `Logit`, `Ndtr`, `Sinc`, `Sin`, `Cos`,
`Tan`, `Atan`, `Sinh`, `Cosh`, `Tanh`, `Asinh`, `Acosh`, `Atanh`, `SineWave`.

### Rounding and comparisons

`Round`, `Floor`, `Ceil`, `Frac`, `Quantize`, `Clamp`, `Less`, `LessEqual`, `Threshold`, `Where`.

### Shapes, indexing and types

`Index`, `Select`, `Concat`, `Stack`, `FullLike`, `Cast`, `Lut`, `Lookup`, `TakeRows`, `Argmax`,
`Normalize`, `Sequential`.

### Random projections and networks

`Affine`, `MLP`.

### Operations over time

`Cumsum`, `Sort`, `FractionalIntegration`, `ObservedValues`, `ObservedSteps`, `ObservedMask`.

### Building blocks of the corruptions

`AddOutliers`, `BlockMask`, `CleanLabels`, `MaskSquare`, `SetMissing`, `ShiftLabels`.

`BroadcastOp` is the base class of the elementwise operations on several inputs.

```pycon
>>> import torch
>>> from startorch.ops import MLP, Affine, Clamp, Concat, Lut, Sequential, Sigmoid, Threshold, Where
>>> x = torch.tensor([[-1.0, 0.5], [2.0, -3.0]])
>>> Clamp(min_value=0.0).apply(x)
tensor([[0.0000, 0.5000],
        [2.0000, 0.0000]])
>>> Threshold(0.0).apply(x)
tensor([[0, 1],
        [1, 0]])
>>> Where().apply(x > 0, x, torch.zeros(2, 2))
tensor([[0.0000, 0.5000],
        [2.0000, 0.0000]])
>>> Lut([10.0, 20.0, 30.0]).apply(torch.tensor([2, 0]))
tensor([30., 10.])
>>> Concat().apply(x, x).shape
torch.Size([2, 4])
>>> Sequential([Affine(2, 3, seed=1), Sigmoid()]).apply(x).shape
torch.Size([2, 3])
>>> MLP(2, 8, 1, seed=1).apply(x).shape
torch.Size([2, 1])

```

## Corruptions

The functions of `startorch.corruptions` add defects to clean data: `missing_values`,
`missing_at_random`,
`missing_not_at_random`, `block_missing`, `outliers`, `label_noise`, `class_conditional_label_noise`,
`mask_square` and `irregular_sampling`. Each one is a
few laws, which draw, and operations, which apply the draws. A function that also tells which
values changed gives a tuple of expressions, which read the same draws.

```pycon
>>> from startorch import Model
>>> from startorch.corruptions import missing_values
>>> from startorch.laws import Normal
>>> values, flags = missing_values("clean", rate=0.2)
>>> model = Model({"clean": Normal(shape=(8,)), "x": values, "missing": flags})
>>> batch = model.sample(16, rng=1)
>>> torch.equal(batch["x"].isnan(), batch["missing"])
True

```

## Write an operation

An operation implements `forward`, which computes the values, and `infer`, which describes them.
It is a function of its inputs: it draws no random number, and never changes its inputs. A random
transformation takes the draws of a law as an input, as the corruptions do.
`infer` raises a `TypeError` for a kind that `forward` does not support, so a model with a wrong
kind cannot be built.

```pycon
>>> from startorch.core import Op, Var
>>> class Double(Op):
...     def forward(self, *inputs):
...         return inputs[0] * 2
...
...     def infer(self, *variables):
...         (var,) = variables
...         return Var(var.kind, var.shape)
>>> Double().apply(torch.ones(2))
tensor([2., 2.])

```

## Write a law

A law implements `noise`, which does not depend on the parameters, and `transform`. `keys` gives
uniform and normal values that only depend on the seed, the law, the index of the example and the
position of the value. A law that draws several times in `noise` takes `keys.fork(name)` for each part. `domains`
gives the allowed values of each parameter, and the constructor passes the parameters to the base
class. `log_prob` is optional.

```pycon
>>> from typing import ClassVar
>>> from startorch.core import Law
>>> from startorch.utils.domain import REAL
>>> class Shift(Law):
...     domains: ClassVar = {"loc": REAL}
...
...     def __init__(self, loc=0.0, *, shape=None, axes=()):
...         super().__init__(shape=shape, axes=axes, loc=loc)
...
...     def noise(self, shape, *, keys):
...         return keys.uniform(shape)
...
...     def transform(self, noise, loc):
...         return loc + noise
>>> bool((Shift(loc=10.0).sample(5, rng=1) >= 10).all())
True

```

To save an operation or a law as a configuration, define it in an importable module and keep each
constructor argument in an attribute of the same name with a leading underscore.

## Irregular sampling

`irregular_sampling` observes a random subset of the steps of any series. It gives the observed
values, the index of their step and the mask of the observations, all padded at the end:

```pycon
>>> from startorch import Model
>>> from startorch.corruptions import irregular_sampling
>>> from startorch.processes import Wiener
>>> values, steps, observed = irregular_sampling("series", prob=0.3)
>>> model = Model({"series": Wiener(), "values": values, "steps": steps, "observed": observed})
>>> batch = model.sample(4, sizes={"time": 20}, rng=1)
>>> batch["values"].shape, batch["observed"].dtype
(torch.Size([4, 20]), torch.bool)

```
