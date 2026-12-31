# Time series

`startorch.temporal` has the expressions with a time axis.

```pycon
>>> from startorch.temporal import Arange, Garch, Markov, Wiener
>>> Arange().sample(2, length=4)
tensor([[0, 1, 2, 3],
        [0, 1, 2, 3]])
>>> Garch().sample(8, length=100, rng=1).shape
torch.Size([8, 100])
>>> Markov([[9, 1], [1, 9]]).sample(8, length=100, rng=1).dtype
torch.int64

```

## Recurrences

`Scan` describes any dependency on the past. In a step, `prev(name)` is the value of the previous
step and `lags(name, p)` the last `p` values. Each variable of `init` has a past, and `output` is
the variable to return.

```pycon
>>> from startorch.laws import Normal
>>> from startorch.op import Sqrt
>>> from startorch.temporal import Scan, prev
>>> garch = Scan(
...     init={"var": 1.0, "value": 0.0},
...     step={
...         "var": 0.1 + 0.1 * prev("value") ** 2 + 0.8 * prev("var"),
...         "value": Sqrt()("var") * Normal(),
...     },
...     output="value",
...     warmup=100,
... )
>>> garch.sample(4, length=50, rng=0).shape
torch.Size([4, 50])

```

The value of a step only depends on the noise of that step and of the earlier ones, so a shorter
series is the start of a longer one.

```pycon
>>> import torch
>>> walk = Scan({"x": 0.0}, {"x": prev("x") + Normal()}, output="x")
>>> torch.equal(walk.sample(2, length=10, rng=1)[:, :5], walk.sample(2, length=5, rng=1))
True

```

## Combining series

`Periodic` repeats a series, `Segments` changes the component at change points, and `Interleave`
merges the series of several models, ordered by time.

```pycon
>>> from startorch.temporal import Periodic, Segments
>>> Periodic(Arange(), period=3).sample(1, length=7)
tensor([[0, 1, 2, 0, 1, 2, 0]])
>>> Segments([0.0, 1.0], changepoints=[3]).sample(1, length=5)
tensor([[0., 0., 0., 1., 1.]])

```
