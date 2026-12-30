# Shapes and the size contract

Every generator is called with a `size` and fills it. A generator does not own a feature size.
`size` is a tuple or a list of non-negative integers. A dimension of length 0 is valid, and a
negative or non-integer dimension raises.

| Kind               | Call                          | Returns                                      |
| ------------------ | ----------------------------- | -------------------------------------------- |
| `TensorGenerator`  | `generate(size, *, rng=None)` | a tensor of shape `size`                     |
| `ExampleGenerator` | `generate(size, *, rng=None)` | a dictionary; every value starts with `size` |

A _sequence generator_ is a tensor generator that needs a time axis: its size is
`(batch_size, seq_len, *features)` and it needs at least 2 dimensions.
The sequence generators subclass `startorch.sequence.SequenceGenerator`. The tensor generators
accept any size, so they also create sequences.

```pycon
>>> from startorch.tensor import Normal
>>> Normal().generate((4,)).shape
torch.Size([4])
>>> Normal().generate((4, 128, 3)).shape
torch.Size([4, 128, 3])

```

```pycon
>>> from startorch.sequence import Cumsum
>>> Cumsum(1.0).generate((2, 4))
tensor([[1., 2., 3., 4.],
        [1., 2., 3., 4.]])
>>> Cumsum(1.0).generate((4,))
Traceback (most recent call last):
...
ValueError: `size` has to have at least 2 dimension(s) ...

```

For an example generator, `size` is `(batch_size,)` for tabular data and
`(batch_size, seq_len)` for time series.
`Fields` adds the feature dimensions of each key.

## Recipe: a time series with features

```pycon
>>> from startorch.example import Fields
>>> from startorch.sequence import Sort
>>> from startorch.tensor import Normal, Uniform
>>> series = Fields(
...     {"value": Normal(), "time": Sort(Uniform())},
...     feature_size={"value": (3,), "time": (1,)},
... )
>>> batch = series.generate((4, 16))
>>> {key: tuple(value.shape) for key, value in batch.items()}
{'value': (4, 16, 3), 'time': (4, 16, 1)}

```
