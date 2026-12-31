# Recipes of datasets

Some datasets do not need a class of their own: they are a short composition of the existing ones.
Each recipe below runs as a test.

## Trend and seasonality

A linear trend, a seasonal sine wave and some noise. The size is `(batch_size, seq_len)`.

```pycon
>>> from startorch.compose import Map
>>> from startorch.op import Add, Linear, SineWave
>>> from startorch.sequence import Arange
>>> from startorch.tensor import Normal, Uniform
>>> series = Map(
...     Add(),
...     [
...         Map(Linear(), [Arange(), 0.1, 1.0]),  # value, slope, intercept
...         Map(SineWave(), [Arange(), 1 / 12, Uniform(0.0, 6.28), 2.0]),
...         Normal(std=0.2),
...     ],
... )
>>> series.generate((4, 48)).shape
torch.Size([4, 48])

```

The phase above is drawn for each step. Wrap it in `sequence.Constant` to draw one phase for
each sequence:

```pycon
>>> from startorch.compose import Map
>>> from startorch.op import SineWave
>>> from startorch.sequence import Arange, Constant
>>> from startorch.tensor import Uniform
>>> phase = Constant(Uniform(0.0, 6.28))
>>> Map(SineWave(), [Arange(), 1 / 12, phase, 2.0]).generate((4, 48)).shape
torch.Size([4, 48])

```

## Geometric Brownian motion

The exponential of the cumulative sum of Normal increments. The mean of an increment is the drift
minus half of the variance.

```pycon
>>> from startorch.sequence import Cumsum
>>> from startorch.compose import Transform
>>> from startorch.tensor import Normal
>>> from startorch.op import Exp
>>> prices = Transform(Cumsum(Normal(mean=0.0005, std=0.02)), Exp())
>>> bool((prices.generate((4, 100)) > 0).all())
True

```

## Regime switching

A Markov chain gives the regime of each step, and each regime has its own mean and standard
deviation. `Lut` looks them up, and the `Linear` operation computes `std * noise + mean`.

```pycon
>>> from startorch.compose import Transform
>>> from startorch.example import Graph
>>> from startorch.sequence import Markov
>>> from startorch.tensor import Normal
>>> from startorch.op import Linear, Lut
>>> from startorch.transformer import Apply, Sequential
>>> series = Transform(
...     Graph({"regime": Markov([[0.95, 0.05], [0.10, 0.90]]), "noise": Normal()}),
...     Sequential(
...         [
...             Apply(Lut([0.0, 3.0]), ["regime"], "mean"),
...             Apply(Lut([0.5, 2.0]), ["regime"], "std"),
...             Apply(Linear(), ["noise", "std", "mean"], "value"),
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
>>> from startorch.compose import Transform
>>> from startorch.example import Graph
>>> from startorch.sequence import Markov
>>> from startorch.tensor import Normal
>>> from startorch.op import Lut
>>> from startorch.transformer import AdditiveNoise, Apply, Sequential
>>> series = Transform(
...     Graph({"state": Markov([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])}),
...     Sequential(
...         [
...             Apply(Lut([-4.0, 0.0, 4.0]), ["state"], "observation"),
...             AdditiveNoise("observation", Normal(std=0.5)),
...         ]
...     ),
... )
>>> sorted(series.generate((4, 100)))
['observation', 'state']

```

## Regimes with a table for each state

In a `Graph`, a root can be a Markov chain and the next nodes can read a table for each state. The
states need a feature dimension, which `Shaped` adds.

```pycon
>>> from startorch.example import Graph, Node
>>> from startorch.op import Lookup
>>> from startorch.sequence import Markov
>>> from startorch.tensor import Normal, Shaped
>>> series = Graph(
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
>>> from startorch.compose import Transform
>>> from startorch.example.tabular import BlobsClassification
>>> from startorch.op import Lut
>>> from startorch.transformer import Apply
>>> blobs = BlobsClassification([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], cluster_std=0.1)
>>> xor = Transform(
...     blobs, Apply(Lut([0, 1, 1, 0]), ["target"], "target", exist_ok=True)
... )
>>> xor.generate((8,))["target"].unique().tolist()
[0, 1]

```

## Gaussian mixtures

`Choice` draws one component for each example. The weights give the proportions.

```pycon
>>> from startorch.compose import Choice
>>> from startorch.example import Graph
>>> from startorch.core import Full
>>> from startorch.tensor import Normal
>>> mixture = Choice(
...     [
...         Graph({"value": Normal(mean=-2.0, std=0.5), "component": Full(0)}),
...         Graph({"value": Normal(mean=3.0, std=1.0), "component": Full(1)}),
...     ],
...     weights=[1.0, 3.0],
... )
>>> sorted(mixture.generate((100,)))
['component', 'value']

```
