# Examples and time series

A time series is an example whose size is `(batch_size, seq_len)`.

## Build from tensor generators

```pycon
>>> from startorch.compose import Union
>>> from startorch.example import Graph
>>> from startorch.sequence import Arange
>>> from startorch.tensor import Uniform
>>> series = Union([Graph({"value": Uniform()}), Graph({"time": Arange()})])
>>> batch = series.generate((2, 5))
>>> {key: tuple(value.shape) for key, value in batch.items()}
{'value': (2, 5), 'time': (2, 5)}

```

`Union` raises a `KeyError` if two generators create the same key.

## Sequence length, periodicity and merging

```pycon
>>> from startorch.compose import Merge, Periodic, VariableLength
>>> from startorch.example import Graph
>>> from startorch.sequence import Sort
>>> from startorch.tensor import Integer, Shaped, Uniform
>>> series = Graph({"value": Shaped(Uniform(), 1), "time": Shaped(Sort(Uniform()), 1)})
>>> VariableLength(series, seq_len=Integer(8, 16)).generate((2,))["value"].ndim
3
>>> Periodic(series, period=4).generate((2, 10))["value"].shape
torch.Size([2, 10, 1])
>>> Merge([series, series]).generate((2, 10))["time"].shape
torch.Size([2, 10, 1])

```

## Transform the examples

The transformers of `startorch.transformer` work on the keys of a batch.

```pycon
>>> import torch
>>> from startorch.compose import Transform
>>> from startorch.example import Graph
>>> from startorch.sequence import Markov
>>> from startorch.tensor import Eye
>>> from startorch.op import Lut, SampleExponential
>>> from startorch.transformer import Apply, Sequential
>>> events = Transform(
...     Graph({"action": Markov(Eye(), num_states=3)}),
...     Sequential(
...         [
...             Apply(Lut([1.0, 2.0, 3.0]), ["action"], "rate"),
...             Apply(SampleExponential(), ["rate"], "time"),
...         ]
...     ),
... )
>>> sorted(events.generate((2, 6)))
['action', 'rate', 'time']

```

## Corrupt the data

The corruptions are transformers of batches, so each one applies to every dataset. `MissingValues`
sets random values to `nan` and adds the mask of the missing values.

```pycon
>>> from startorch.compose import Transform
>>> from startorch.example.tabular import Friedman1Regression
>>> from startorch.transformer import MissingValues
>>> generator = Transform(Friedman1Regression(), MissingValues("feature", rate=0.1))
>>> sorted(generator.generate((8,)))
['feature', 'feature_missing', 'target']

```

The other corruptions are `BlockMissing` (intervals of a time series), `Outliers`, `LabelNoise`,
`AdditiveNoise` (noise of any tensor generator), `Quantize` (a sensor of finite resolution) and
`Drift` (a slow change over time). Chain them with `Sequential`.

```pycon
>>> from startorch.compose import Transform
>>> from startorch.example import Graph
>>> from startorch.sequence import Arange
>>> from startorch.tensor import Uniform
>>> from startorch.transformer import Drift, Outliers, Quantize, Sequential
>>> sensor = Transform(
...     Graph({"value": Uniform(), "time": Arange()}),
...     Sequential(
...         [Drift("value", 0.01), Outliers("value", rate=0.05, scale=5.0), Quantize("value", 0.1)]
...     ),
... )
>>> sorted(sensor.generate((4, 100)))
['time', 'value', 'value_outlier']

```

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
