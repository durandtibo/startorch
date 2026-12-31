# Shapes and the size contract

Every generator is called with a `size` and fills it. A generator does not own a feature size.
`size` is a tuple or a list of non-negative integers. A dimension of length 0 is valid, and a
negative or non-integer dimension raises.

A generator is a `startorch.core.Generator`, and `generate(size, *, rng=None, device=None)` returns a tensor or
a batch:

| The generator has | `generate` returns                                           |
| ----------------- | ------------------------------------------------------------ |
| no `keys`         | a tensor of shape `size`                                     |
| `keys`            | a dictionary with these keys; every value starts with `size` |

`min_ndim` and `max_ndim` give the numbers of dimensions of `size` that are supported. A sequence is
`(batch_size, seq_len, *features)`: the sequence generators need at least 2 dimensions. The tensor
generators accept any number of dimensions, except `Vanilla`, `Eye` and `Permutation`.

```pycon
>>> from startorch.tensor import Normal
>>> Normal().generate((4,)).shape
torch.Size([4])
>>> Normal().generate((4, 128, 3)).shape
torch.Size([4, 128, 3])

```

```pycon
>>> from startorch.compose import Map
>>> from startorch.op import Cumsum
>>> Map(Cumsum(), [1.0]).generate((2, 4))
tensor([[1., 2., 3., 4.],
        [1., 2., 3., 4.]])
>>> Map(Cumsum(), [1.0]).generate((4,))
Traceback (most recent call last):
...
ValueError: The values have to have the shape (batch, seq, *feature) (received (4,))

```

For an example generator, `size` is `(batch_size,)` for tabular data and
`(batch_size, seq_len)` for time series.
`Shaped` adds feature dimensions to the values of a key of `Graph`.

## Recipe: a time series with features

```pycon
>>> from startorch.compose import Graph
>>> from startorch.compose import Map
>>> from startorch.op import Sort
>>> from startorch.tensor import Normal, Shaped, Uniform
>>> series = Graph({"value": Shaped(Normal(), 3), "time": Shaped(Map(Sort(), [Uniform()]), 1)})
>>> batch = series.generate((4, 16))
>>> {key: tuple(value.shape) for key, value in batch.items()}
{'value': (4, 16, 3), 'time': (4, 16, 1)}

```

## Variable lengths

Sequences of different lengths are padded to the length of `size`. A `mask` key of shape
`(batch_size, seq_len)` is `True` on the real steps, which come first. `Merge` puts the padded
steps after the real ones, and a node that overwrites a key neither changes nor flags them. It raises
if a value with 2 dimensions or more does not start with the shape of the mask. `compose.Periodic`
raises on a batch with a mask, because repeating it would put real steps after padding steps.

```pycon
>>> import torch
>>> from startorch.compose import Graph, Node, Vanilla
>>> from startorch.op import MissingValues
>>> from startorch.utils.mask import make_mask
>>> data = {"x": torch.ones(2, 3), "mask": make_mask(torch.tensor([1, 3]), 3)}
>>> generator = Graph(
...     {"x": Node(["x"], MissingValues(rate=1.0), extra=["missing"])}, sources=[Vanilla(data)]
... )
>>> generator.generate((2, 3))["x"]
tensor([[nan, 1., 1.],
        [nan, nan, nan]])

```
