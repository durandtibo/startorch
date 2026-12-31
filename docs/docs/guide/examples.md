# Examples and time series

A time series is an example whose size is `(batch_size, seq_len)`.

## Build from tensor generators

```pycon
>>> from startorch.compose import Graph
>>> from startorch.sequence import Arange
>>> from startorch.tensor import Uniform
>>> series = Graph({"value": Uniform(), "time": Arange()})
>>> batch = series.generate((2, 5))
>>> {key: tuple(value.shape) for key, value in batch.items()}
{'value': (2, 5), 'time': (2, 5)}

```

A [graph](composing.md) also reads the keys of other generators of batches, given as `sources`.

## Sequence length, periodicity and merging

```pycon
>>> from startorch.compose import Merge, Periodic, VariableLength
>>> from startorch.compose import Graph
>>> from startorch.compose import Map
>>> from startorch.op import Sort
>>> from startorch.tensor import Integer, Shaped, Uniform
>>> series = Graph({"value": Shaped(Uniform(), 1), "time": Shaped(Map(Sort(), [Uniform()]), 1)})
>>> VariableLength(series, seq_len=Integer(8, 16)).generate((2,))["value"].ndim
3
>>> Periodic(series, period=4).generate((2, 10))["value"].shape
torch.Size([2, 10, 1])
>>> Merge([series, series]).generate((2, 10))["time"].shape
torch.Size([2, 10, 1])

```

## Compute keys from other keys

A [`Graph`](composing.md) computes a key from other keys with an operation.

```pycon
>>> from startorch.compose import Graph, Node
>>> from startorch.sequence import Markov
>>> from startorch.tensor import Eye
>>> from startorch.op import Lut, SampleExponential
>>> events = Graph(
...     {
...         "action": Markov(Eye(), num_states=3),
...         "rate": Node(["action"], Lut([1.0, 2.0, 3.0])),
...         "time": Node(["rate"], SampleExponential()),
...     }
... )
>>> sorted(events.generate((2, 6)))
['action', 'rate', 'time']

```

## Corrupt the data

The corruptions are [operations](operations.md), so each one applies to every dataset. A node of a
graph that has its own name as parent overwrites the key. `MissingValues` sets random values to
`nan` and has a second output, the mask of the missing values, named by `extra`.

```pycon
>>> from startorch.compose import Graph, Node
>>> from startorch.example.tabular import Friedman1Regression
>>> from startorch.op import MissingValues
>>> generator = Graph(
...     {"feature": Node(["feature"], MissingValues(rate=0.1), extra=["feature_missing"])},
...     sources=[Friedman1Regression()],
... )
>>> sorted(generator.generate((8,)))
['feature', 'feature_missing', 'target']

```

The other corruptions are `BlockMissing` (intervals of a time series), `Outliers`, `LabelNoise` and
`Quantize` (a sensor of finite resolution). Noise is added with `Add` and the `noise` of a node:
the values of any tensor generator, or their cumulative sum over time for a slow drift.

```pycon
>>> from startorch.compose import Graph, Map, Node
>>> from startorch.op import Add, Cumsum, Outliers, Quantize
>>> from startorch.sequence import Arange
>>> from startorch.tensor import Uniform
>>> drifted = Graph(
...     {"value": Node(["value"], Add(), noise=Map(Cumsum(), [0.01]))},
...     sources=[Graph({"value": Uniform(), "time": Arange()})],
... )
>>> corrupted = Graph(
...     {"value": Node(["value"], Outliers(rate=0.05, scale=5.0), extra=["value_outlier"])},
...     sources=[drifted],
... )
>>> sensor = Graph({"value": Node(["value"], Quantize(0.1))}, sources=[corrupted])
>>> sorted(sensor.generate((4, 100)))
['time', 'value', 'value_outlier']

```

A graph overwrites a key once, so successive corruptions of one key are graphs that read each
other, or an `op.Sequential` of operations with one output.

## Datasets

The datasets create independent examples, so `generate` accepts any leading dimensions:

| Problem                    | Generators                                                                                                                                                                |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Classification             | `BlobsClassification`, `CheckerboardClassification`, `CirclesClassification`, `Classification`, `HypercubeClassification`, `MoonsClassification`, `SpiralsClassification` |
| Multi-label classification | `MultiLabel`                                                                                                                                                              |
| Regression                 | `Friedman1Regression`, `Friedman2Regression`, `Friedman3Regression`, `LinearRegression`, `SparseUncorrelated`                                                             |
| Manifolds                  | `SCurve`, `SwissRoll`                                                                                                                                                     |
| Others                     | `Anomaly`, `Interactions`, `Ranking`, `Survival`                                                                                                                          |

```pycon
>>> from startorch.example.tabular import SwissRoll
>>> SwissRoll().generate((2, 5))["feature"].shape
torch.Size([2, 5, 3])

```

## Sequence tasks

These generators create time series, so their `size` is `(batch_size, seq_len)`:

| Task                   | Generators                                                |
| ---------------------- | --------------------------------------------------------- |
| Memory and reasoning   | `Adding`, `Copy`, `Reverse`, `SortTask`, `KeyValueRecall` |
| Formal languages       | `Arithmetic`, `Parentheses`, `NGram`                      |
| Dynamical systems      | `Lorenz`, `VectorAutoRegressive`                          |
| Change point detection | `ChangePoints`                                            |

```pycon
>>> from startorch.example.task import Copy
>>> batch = Copy(num_symbols=8, min_length=2).generate((4, 11))
>>> {key: tuple(value.shape) for key, value in batch.items()}
{'input': (4, 11), 'target': (4, 11), 'mask': (4, 11)}

```
