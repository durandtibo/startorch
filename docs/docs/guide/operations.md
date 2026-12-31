# Operations

An operation of `startorch.op` computes a new tensor from one or several tensors:
`apply(*inputs, rng=None)`. The inputs are not modified. One object works everywhere:

```pycon
>>> from startorch.compose import Map
>>> from startorch.compose import Graph, Node
>>> from startorch.op import Abs, Add, Affine
>>> from startorch.tensor import Normal, Shaped
>>> # on the values of a generator of tensors
>>> values = Map(Abs(), [Normal()]).generate((4,))
>>> # on the values of several generators
>>> total = Map(Add(), [Normal(), 1.0]).generate((4,))
>>> # on the keys of a batch
>>> batch = Graph({"b": Node(["a"], Abs())}, sources=[Graph({"a": Normal()})]).generate((4,))
>>> # in a graph of variables
>>> generator = Graph(
...     {"z": Shaped(Normal(), 4), "x": Node(["z"], Affine(4, 8, seed=1), noise=Normal(std=0.1))}
... )

```

## Number of inputs

`num_inputs` is the number of inputs of an operation, or `None` for any positive number (`Add` and
`Mul`). A wrong number raises when the object that uses the operation is built. In a `Node` with
several parents, an operation of one input receives their concatenation on the last dimension, and
an operation of several inputs one tensor for each parent.

## Number of outputs

`num_outputs` is the number of tensors that `apply` returns, a tuple if there are several.
`MissingValues`, `BlockMissing` and `Outliers` also return the flags of the changed values, and
`LabelNoise` the clean labels. A `Node` names these outputs with `extra`. `Map` and `Sequential`
need operations with one output.

## The operations

| Family      | Operations                                                                   |
| ----------- | ---------------------------------------------------------------------------- |
| Arithmetic  | `Add`, `Sub`, `Mul`, `Div`, `Fmod`, `Linear`, `SineWave`                     |
| Elementwise | `Abs`, `Exp`, `Log`, `Sin`, ... and `Clamp`, `Pow`, `Round`, `Logit`, `Cast` |
| Matrices    | `Normalize`, `MaskSquare`                                                    |
| Models      | `Affine`, `MLP`, `Lookup`, `Argmax`, `Threshold`                             |
| Values      | `Lut`, `SampleExponential`, `SamplePoisson`                                  |
| Over time   | `Cumsum`, `Sort`                                                             |
| Corruptions | `BlockMissing`, `LabelNoise`, `MissingValues`, `Outliers`, `Quantize`        |
| Composition | `Sequential`                                                                 |

## Write an operation

An operation of your own subclasses `startorch.core.Op` and implements `_apply`. It can then be
used everywhere an operation is expected, a configuration included. A stochastic operation draws
with `stream.torch(inputs[0].device)`, see [random streams](reproducibility.md#random-streams).

```pycon
>>> import torch
>>> from startorch.core import Op
>>> class Square(Op):
...     def _apply(self, *inputs, stream):
...         (value,) = inputs
...         return value**2
>>> Square().apply(torch.tensor([3.0]))
tensor([9.])

```
