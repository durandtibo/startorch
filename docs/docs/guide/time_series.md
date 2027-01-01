# Time series

`startorch.processes` has the expressions with a time axis.

```pycon
>>> from startorch.processes import Arange, Garch, Markov, Wiener
>>> Arange().sample(2, sizes={"time": 4})
tensor([[0, 1, 2, 3],
        [0, 1, 2, 3]])
>>> Garch().sample(8, sizes={"time": 100}, rng=1).shape
torch.Size([8, 100])
>>> Markov([[9, 1], [1, 9]]).sample(8, sizes={"time": 100}, rng=1).dtype
torch.int64

```

## Recurrences

`Scan` describes any dependency on the past. In a step, `prev(name)` is the value of the previous
step and `lags(name, p)` the last `p` values. Each variable of `init` has a past, and `output` is
the variable to return.

```pycon
>>> from startorch.laws import Normal
>>> from startorch.ops import Sqrt
>>> from startorch.processes import Scan, prev
>>> garch = Scan(
...     init={"var": 1.0, "value": 0.0},
...     step={
...         "var": 0.1 + 0.1 * prev("value") ** 2 + 0.8 * prev("var"),
...         "value": Sqrt()("var") * Normal(),
...     },
...     output="value",
...     warmup=100,
... )
>>> garch.sample(4, sizes={"time": 50}, rng=0).shape
torch.Size([4, 50])

```

The value of a step only depends on the noise of that step and of the earlier ones, so a shorter
series is the start of a longer one.

```pycon
>>> import torch
>>> walk = Scan({"x": 0.0}, {"x": prev("x") + Normal()}, output="x")
>>> torch.equal(
...     walk.sample(2, sizes={"time": 10}, rng=1)[:, :5], walk.sample(2, sizes={"time": 5}, rng=1)
... )
True

```

## Stochastic differential equations

`SDE` solves `dx = drift * dt + diffusion * dW` with the Euler-Maruyama scheme. The drift and the
diffusion read the previous value with `prev("x")`.

The usual models are recipes. A geometric Brownian motion, and a Cox-Ingersoll-Ross process whose
square root ignores the negative values that the scheme can give:

```pycon
>>> from startorch.ops import Clamp, Sqrt
>>> from startorch.processes import SDE, prev
>>> gbm = SDE(drift=0.05 * prev("x"), diffusion=0.2 * prev("x"), init=1.0, dt=1 / 252)
>>> gbm.sample(4, sizes={"time": 252}, rng=1).shape
torch.Size([4, 252])
>>> cir = SDE(
...     drift=2.0 * (0.04 - prev("x")),
...     diffusion=0.3 * Sqrt()(Clamp(min_value=0.0)(prev("x"))),
...     init=0.04,
...     dt=1 / 252,
... )
>>> cir.sample(4, sizes={"time": 252}, rng=1).shape
torch.Size([4, 252])

```

A Heston model has two states, so it is a `Scan`. The two noises have a correlation of -0.7:

```pycon
>>> import math
>>> from startorch.laws import Normal
>>> from startorch.core import Ref
>>> from startorch.processes import Scan
>>> dt, rho = 1 / 252, -0.7
>>> volatility = Sqrt()(Clamp(min_value=0.0)(prev("var")))
>>> heston = Scan(
...     init={"var": 0.04, "price": 1.0},
...     step={
...         "z": Normal(),
...         "var": prev("var")
...         + 2.0 * (0.04 - prev("var")) * dt
...         + 0.3 * math.sqrt(dt) * volatility * Ref("z"),
...         "price": prev("price")
...         * (
...             1.0
...             + 0.05 * dt
...             + math.sqrt(dt) * volatility * (Ref("z") * rho + math.sqrt(1 - rho**2) * Normal())
...         ),
...     },
...     output="price",
... )
>>> heston.sample(4, sizes={"time": 252}, rng=1).shape
torch.Size([4, 252])

```

A jump diffusion adds to a geometric Brownian motion a Poisson number of Normal jumps of the
log price:

```pycon
>>> from startorch.laws import Poisson
>>> from startorch.ops import Cast, Exp
>>> number = Cast("float")(Poisson(rate=5.0 * dt))
>>> jump = Exp()(-0.05 * number + 0.1 * Sqrt()(number) * Normal())
>>> jumps = Scan(
...     init={"price": 1.0},
...     step={"price": prev("price") * (1.0 + 0.05 * dt + 0.2 * math.sqrt(dt) * Normal()) * jump},
...     output="price",
... )
>>> jumps.sample(4, sizes={"time": 252}, rng=1).shape
torch.Size([4, 252])

```

## Renewal processes

A renewal process has independent and identically distributed times between its events, so the
times of the events are the running sum of a law with a time axis. A law that is not exponential
gives a process that is not a Poisson process:

```pycon
>>> from startorch.laws import Gamma, Weibull
>>> from startorch.ops import Cumsum
>>> regular = Cumsum()(Gamma(concentration=5.0, rate=5.0, axes="time"))
>>> bursty = Cumsum()(Weibull(concentration=0.5, axes="time"))
>>> times = bursty.sample(4, sizes={"time": 10}, rng=1)
>>> bool((times[:, 1:] >= times[:, :-1]).all())
True

```

## Combining series

`Periodic` repeats a series, `Segments` changes the component at change points, and `Interleave`
merges the series of several models, ordered by time.

```pycon
>>> from startorch.processes import Periodic, Segments
>>> Periodic(Arange(), period=3).sample(1, sizes={"time": 7})
tensor([[0, 1, 2, 0, 1, 2, 0]])
>>> Segments([0.0, 1.0], changepoints=[3]).sample(1, sizes={"time": 5})
tensor([[0., 0., 0., 1., 1.]])

```

## Autoregressive and moving average processes

`Arma` has fixed coefficients. `AutoRegressive` also accepts coefficients that are an
expression, such as a law.

```pycon
>>> from startorch.processes import Arma, AutoRegressive
>>> Arma(ar=[0.5], ma=[0.2]).sample(4, sizes={"time": 20}, rng=1).shape
torch.Size([4, 20])
>>> AutoRegressive([0.5, -0.2]).sample(4, sizes={"time": 20}, rng=1).shape
torch.Size([4, 20])

```

## Other processes

```pycon
>>> from startorch.processes import (
...     ColoredNoise,
...     Constant,
...     LogisticMap,
...     OrnsteinUhlenbeck,
...     Wiener,
... )
>>> ColoredNoise(exponent=1.0).sample(4, sizes={"time": 64}, rng=1).shape
torch.Size([4, 64])
>>> LogisticMap(r=4.0).sample(4, sizes={"time": 20}, rng=1).shape
torch.Size([4, 20])
>>> OrnsteinUhlenbeck(theta=1.0, sigma=0.5).sample(4, sizes={"time": 20}, rng=1).shape
torch.Size([4, 20])
>>> level = Constant(Normal())  # one value for each example, repeated over time
>>> values = level.sample(2, sizes={"time": 5}, rng=1)
>>> bool((values == values[:, :1]).all())
True

```

## Event times

`PoissonProcess` and `HawkesProcess` give the increasing times of events. In a Hawkes process,
each event raises the rate of the next ones.

```pycon
>>> from startorch.processes import HawkesProcess, PoissonProcess
>>> times = PoissonProcess(rate=2.0).sample(4, sizes={"time": 10}, rng=1)
>>> bool((times[:, 1:] >= times[:, :-1]).all())
True
>>> HawkesProcess(baseline=1.0, branching=0.5).sample(4, sizes={"time": 10}, rng=1).shape
torch.Size([4, 10])

```

## Longer memory in a recurrence

`lags(name, p)` gives the last `p` values of a variable, as an event dimension:

```pycon
>>> from startorch.ops import Sum
>>> from startorch.processes import Scan, lags
>>> fibonacci = Scan(init={"x": 1.0}, step={"x": Sum()(lags("x", 2))}, output="x")
>>> fibonacci.sample(1, sizes={"time": 5}).shape
torch.Size([1, 5])

```

`prev` and `lags` build the expressions `Prev` and `Lags`. `Arma`, `Garch` and the other
recurrences derive from `Process`, and the series computed for all the steps at once, such as
`Arange` or `Wiener`, from `Signal`.

## Change points

`SegmentIndex` gives the index of the segment of each step, the companion of `Segments`:

```pycon
>>> from startorch.processes import SegmentIndex
>>> SegmentIndex([2, 4]).sample(1, sizes={"time": 6})
tensor([[0, 0, 1, 1, 2, 2]])

```
