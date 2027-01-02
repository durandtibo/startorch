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

The value of a step only depends on the noise of that step and of the earlier ones, up to rounding.
Another length can give other values.

```pycon
>>> import torch
>>> walk = Scan({"x": 0.0}, {"x": prev("x") + Normal()}, output="x")
>>> torch.allclose(
...     walk.sample(2, sizes={"time": 10}, rng=1)[:, :5], walk.sample(2, sizes={"time": 5}, rng=1)
... )
True

```

## Stochastic differential equations

`SDE` solves `dx = drift * dt + diffusion * dW` with the Euler-Maruyama scheme. The drift and the
diffusion read the previous value with `prev("x")`.

A geometric Brownian motion is such a recipe:

```pycon
>>> from startorch.processes import SDE, prev
>>> gbm = SDE(drift=0.05 * prev("x"), diffusion=0.2 * prev("x"), init=1.0, dt=1 / 252)
>>> gbm.sample(4, sizes={"time": 252}, rng=1).shape
torch.Size([4, 252])

```

## Financial and long memory processes

`CoxIngersollRoss` is a positive process that returns to its mean, such as an interest rate.
`Heston` is a price with a stochastic volatility, `MertonJumpDiffusion` a price with jumps, and
`FractionalBrownianMotion` a process whose increments are correlated.

```pycon
>>> from startorch.processes import (
...     CoxIngersollRoss,
...     FractionalBrownianMotion,
...     Heston,
...     MertonJumpDiffusion,
... )
>>> processes = [
...     CoxIngersollRoss(mean=0.04, theta=2.0, sigma=0.3, dt=1 / 252),
...     Heston(mean=0.04, theta=2.0, xi=0.3, rho=-0.7, dt=1 / 252),
...     MertonJumpDiffusion(jump_rate=5.0, jump_mean=-0.05, jump_std=0.1, dt=1 / 252),
...     FractionalBrownianMotion(hurst=0.7),
... ]
>>> all(process.sample(4, sizes={"time": 252}, rng=1).shape == (4, 252) for process in processes)
True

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
...     Hold,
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
>>> level = Hold(Normal())  # one value for each example, repeated over time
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

`InhomogeneousPoissonProcess` has a rate that changes with the time, given by an operation.

```pycon
>>> from startorch.ops import Sigmoid
>>> from startorch.processes import InhomogeneousPoissonProcess
>>> warming_up = InhomogeneousPoissonProcess(Sigmoid(), max_rate=1.0)
>>> warming_up.sample(4, sizes={"time": 10}, rng=1).shape
torch.Size([4, 10])

```

## Continuous-time chains and queues

`ContinuousTimeMarkov` is a Markov chain in continuous time observed at regular times, and
`BirthDeathProcess` the one that moves to the next or the previous state. `QueueNetwork` gives
the number of customers of the queues of a network.

```pycon
>>> from startorch.processes import BirthDeathProcess, ContinuousTimeMarkov, QueueNetwork
>>> machine = ContinuousTimeMarkov([[0.0, 0.1], [1.0, 0.0]], dt=0.5)
>>> machine.sample(4, sizes={"time": 10}, rng=1).shape
torch.Size([4, 10])
>>> population = BirthDeathProcess(birth_rates=[1.0] * 9, death_rates=[2.0] * 9)
>>> population.sample(4, sizes={"time": 10}, rng=1).shape
torch.Size([4, 10])
>>> tandem = QueueNetwork([1.0, 0.0], [2.0, 2.0], routing=[[0.0, 1.0], [0.0, 0.0]])
>>> tandem.sample(4, sizes={"time": 10}, rng=1).shape
torch.Size([4, 10, 2])

```

## Differential equations

`ODE` solves `dx/dt = f(x)`, where `f` is an operation. `processes.pde` has the time steps of the
heat, wave and Burgers equations on a periodic line, to use in a `Scan`: the space is the last
dimension of the states.

```pycon
>>> from startorch.laws import Normal
>>> from startorch.ops import Neg
>>> from startorch.processes import ODE, Scan, prev
>>> from startorch.processes.pde import HeatStep
>>> ODE(Neg(), init=[1.0, 2.0], dt=0.1).sample(4, sizes={"time": 10}).shape
torch.Size([4, 10, 2])
>>> heat = Scan(
...     init={"u": Normal(shape=(32,))},
...     step={"u": HeatStep(diffusivity=0.01, dt=0.1)(prev("u"))},
...     output="u",
... )
>>> heat.sample(4, sizes={"time": 10}, rng=1).shape
torch.Size([4, 10, 32])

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

`position("time")` is the index of the step, 0 at the first value of the output:

```pycon
>>> from startorch.processes import Scan, position, prev
>>> total = Scan(init={"x": 0}, step={"x": prev("x") + position("time")}, output="x")
>>> total.sample(1, sizes={"time": 5})
tensor([[ 0,  1,  3,  6, 10]])

```

The recurrence loops over the time by default. `over` names another dimension of the output,
such as the nodes of a graph in topological order.

`prev`, `lags` and `position` build the expressions `Prev`, `Lags` and `Position`. `Arma`, `Garch` and the other
recurrences derive from `Process`, and the series computed for all the steps at once, such as
`Arange` or `Wiener`, from `Signal`.

## Change points

`SegmentIndex` gives the index of the segment of each step, the companion of `Segments`:

```pycon
>>> from startorch.processes import SegmentIndex
>>> SegmentIndex([2, 4]).sample(1, sizes={"time": 6})
tensor([[0, 0, 1, 1, 2, 2]])

```
