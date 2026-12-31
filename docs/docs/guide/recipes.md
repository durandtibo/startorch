# Recipes of datasets

Some datasets do not need a class of their own: they are a short composition of the existing ones.
Each recipe below runs as a test.

## Trend and seasonality

A linear trend, a seasonal sine wave and some noise. The size is `(batch_size, seq_len)`.

```pycon
>>> from startorch.sequence import Arange
>>> from startorch.tensor import Add, Linear, Normal, SineWave, Uniform
>>> series = Add(
...     [
...         Linear(Arange(), slope=0.1, intercept=1.0),
...         SineWave(Arange(), frequency=1 / 12, phase=Uniform(0.0, 6.28), amplitude=2.0),
...         Normal(std=0.2),
...     ]
... )
>>> series.generate((4, 48)).shape
torch.Size([4, 48])

```

The phase above is drawn for each step. Wrap it in `sequence.Constant` to draw one phase for
each sequence:

```pycon
>>> from startorch.sequence import Arange, Constant
>>> from startorch.tensor import SineWave, Uniform
>>> phase = Constant(Uniform(0.0, 6.28))
>>> SineWave(Arange(), frequency=1 / 12, phase=phase, amplitude=2.0).generate((4, 48)).shape
torch.Size([4, 48])

```

## Geometric Brownian motion

The exponential of the cumulative sum of Normal increments. The mean of an increment is the drift
minus half of the variance.

```pycon
>>> from startorch.sequence import Cumsum
>>> from startorch.tensor import Normal, Transform
>>> from startorch.transformer import Unary
>>> prices = Transform(Cumsum(Normal(mean=0.0005, std=0.02)), Unary("exp"))
>>> bool((prices.generate((4, 100)) > 0).all())
True

```

## Regime switching

A Markov chain gives the regime of each step, and each regime has its own mean and standard
deviation. `Lut` looks them up, and `Combine` computes `std * noise + mean`.

```pycon
>>> from startorch.example import Fields, Transform
>>> from startorch.sequence import Markov
>>> from startorch.tensor import Normal
>>> from startorch.transformer import Lut
>>> from startorch.transformer.example import Apply, Combine, Sequential
>>> series = Transform(
...     Fields({"regime": Markov([[0.95, 0.05], [0.10, 0.90]]), "noise": Normal()}),
...     Sequential(
...         [
...             Apply(Lut([0.0, 3.0]), input_key="regime", output_key="mean"),
...             Apply(Lut([0.5, 2.0]), input_key="regime", output_key="std"),
...             Combine("linear", input_keys=["noise", "std", "mean"], output_key="value"),
...         ]
...     ),
... )
>>> batch = series.generate((4, 100))
>>> batch["value"].shape
torch.Size([4, 100])

```

## Hidden Markov model

The states are hidden and the observations depend only on the current state. Here each state emits
Gaussian values around its own level. Remove the `state` key to hide it from a model.

```pycon
>>> from startorch.example import Fields, Transform
>>> from startorch.sequence import Markov
>>> from startorch.tensor import Normal
>>> from startorch.transformer import Lut
>>> from startorch.transformer.example import AdditiveNoise, Apply, Sequential
>>> series = Transform(
...     Fields({"state": Markov([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])}),
...     Sequential(
...         [
...             Apply(Lut([-4.0, 0.0, 4.0]), input_key="state", output_key="observation"),
...             AdditiveNoise("observation", Normal(std=0.5)),
...         ]
...     ),
... )
>>> sorted(series.generate((4, 100)))
['observation', 'state']

```

## Regimes with a mechanism for each state

In a `DAG`, a root can be a Markov chain and the next nodes can read a table for each state. The
states need a feature dimension, which `Shaped` adds.

```pycon
>>> from startorch.example import DAG, Node
>>> from startorch.mechanism import Lookup
>>> from startorch.sequence import Markov
>>> from startorch.tensor import Normal, Shaped
>>> series = DAG(
...     {
...         "state": Shaped(Markov([[0.9, 0.1], [0.1, 0.9]]), 1),
...         "value": Node(["state"], Lookup([[-1.0], [1.0]]), noise=Normal(std=0.1)),
...     }
... )
>>> {key: tuple(value.shape) for key, value in series.generate((4, 100)).items()}
{'state': (4, 100, 1), 'value': (4, 100, 1)}

```

## XOR

Four clusters on the corners of a square, where two opposite corners are in the same class. `Lut`
maps the cluster to the class.

```pycon
>>> from startorch.example import BlobsClassification, Transform
>>> from startorch.transformer import Lut
>>> from startorch.transformer.example import Apply
>>> blobs = BlobsClassification([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], cluster_std=0.1)
>>> xor = Transform(
...     blobs, Apply(Lut([0, 1, 1, 0]), input_key="target", output_key="target", exist_ok=True)
... )
>>> xor.generate((8,))["target"].unique().tolist()
[0, 1]

```

## Gaussian mixtures

`Choice` draws one component for each example. The weights give the proportions.

```pycon
>>> from startorch.example import Choice, Fields
>>> from startorch.core import Full
>>> from startorch.tensor import Normal
>>> mixture = Choice(
...     [
...         Fields({"value": Normal(mean=-2.0, std=0.5), "component": Full(0)}),
...         Fields({"value": Normal(mean=3.0, std=1.0), "component": Full(1)}),
...     ],
...     weights=[1.0, 3.0],
... )
>>> sorted(mixture.generate((100,)))
['component', 'value']

```
