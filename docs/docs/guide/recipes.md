# Recipes

A generator that is a short composition of existing pieces has no class of its own. These recipes
are ordinary models, so they can be sampled, changed and queried.

## Hidden Markov model

The states are a Markov chain, and each state gives the mean and the spread of the observations:

```pycon
>>> from startorch import Model
>>> from startorch.laws import Normal
>>> from startorch.ops import Lookup, Stack
>>> from startorch.processes import Markov
>>> means, stds = [[-2.0], [3.0]], [[0.5], [1.0]]
>>> model = Model(
...     {
...         "state": Markov([[0.95, 0.05], [0.1, 0.9]]),
...         "value": Lookup(means)(Stack()("state"))
...         + Lookup(stds)(Stack()("state")) * Normal(shape=(1,), axes="time"),
...     }
... )
>>> model.sample(4, sizes={"time": 50}, rng=1)["value"].shape
torch.Size([4, 50, 1])

```

## Switching linear dynamics

The coefficient of a recurrence follows the chain:

```pycon
>>> from startorch.ops import Lut
>>> from startorch.processes import Scan, prev
>>> coefficient = Lut([0.9, -0.5])("state")
>>> model = Model(
...     {
...         "state": Markov([[0.95, 0.05], [0.1, 0.9]]),
...         "value": Scan(init={"x": 0.0}, step={"x": coefficient * prev("x") + Normal()}, output="x"),
...     }
... )
>>> model.sample(4, sizes={"time": 50}, rng=1)["value"].shape
torch.Size([4, 50])

```

## Cointegrated series

Two random walks are cointegrated if a linear combination of them is stationary:

```pycon
>>> from startorch.core import Ref
>>> from startorch.ops import Cumsum
>>> from startorch.processes import Arma
>>> model = Model(
...     {
...         "trend": Cumsum()(Normal(axes="time")),
...         "x": Ref("trend") + Arma(ar=[0.5]),
...         "y": 2.0 * Ref("trend") + Arma(ar=[0.5]),
...     }
... )
>>> model.sample(4, sizes={"time": 50}, rng=1)["y"].shape
torch.Size([4, 50])

```

## Lévy flight and long memory

```pycon
>>> from startorch.laws import AlphaStable
>>> from startorch.ops import FractionalIntegration
>>> model = Model(
...     {
...         "flight": Cumsum()(AlphaStable(1.5, axes="time")),
...         "arfima": FractionalIntegration(0.3)(Arma(ar=[0.5])),
...     }
... )
>>> model.sample(4, sizes={"time": 50}, rng=1)["arfima"].shape
torch.Size([4, 50])

```

## Intermittent demand

A demand occurs at random steps, and its size is a positive count:

```pycon
>>> from startorch.laws import Bernoulli, Poisson
>>> model = Model(
...     {
...         "occurs": Bernoulli(0.2, axes="time"),
...         "size": 1 + Poisson(4.0, axes="time"),
...         "demand": Ref("occurs") * Ref("size"),
...     }
... )
>>> model.sample(4, sizes={"time": 50}, rng=1)["demand"].shape
torch.Size([4, 50])

```

## Calendar seasonality with holidays and promotions

Weekly effects, rare holidays and promotions that each change the level:

```pycon
>>> from startorch.ops import Cast, Exp, Fmod
>>> from startorch.processes import Arange
>>> week = [0.0, 0.0, 0.0, 0.1, 0.3, 0.6, 0.2]
>>> model = Model(
...     {
...         "day": Arange(),
...         "holiday": Bernoulli(0.03, axes="time"),
...         "promotion": Bernoulli(0.1, axes="time"),
...         "sales": Exp()(
...             3.0
...             + Lut(week)(Cast("long")(Fmod()("day", 7.0)))
...             - 1.0 * Ref("holiday")
...             + 0.5 * Ref("promotion")
...             + 0.1 * Normal(axes="time")
...         ),
...     }
... )
>>> model.sample(4, sizes={"time": 28}, rng=1)["sales"].shape
torch.Size([4, 28])

```

## Click-stream sessions

A session is a walk over the pages of a site that ends with an exit. The exit is a state of the
Markov chain that cannot be left, so the steps of a session are the ones before it:

```pycon
>>> from startorch.ops import Less
>>> # home, search, product and exit
>>> transition = [
...     [0.1, 0.6, 0.2, 0.1],
...     [0.1, 0.3, 0.4, 0.2],
...     [0.2, 0.2, 0.3, 0.3],
...     [0.0, 0.0, 0.0, 1.0],
... ]
>>> model = Model(
...     {
...         "page": Markov(transition, init=[1.0, 0.0, 0.0, 0.0]),
...         "in_session": Less()("page", 3),
...     }
... )
>>> batch = model.sample(4, sizes={"time": 20}, rng=1)
>>> batch["page"].shape
torch.Size([4, 20])

```

`init` gives the probabilities of the first page, here always the home page.

## Marked event logs

Events with a time, a type and a value. The times are the running sum of exponential gaps, the
types follow a Markov chain and each type has its mean amount:

```pycon
>>> from startorch.laws import Exponential, LogNormal
>>> model = Model(
...     {
...         "time": Cumsum()(Exponential(rate=2.0, axes="time")),
...         "type": Markov([[0.8, 0.2], [0.5, 0.5]]),
...         "amount": LogNormal(mean=Lut([1.0, 3.0])("type"), std=0.2),
...     }
... )
>>> batch = model.sample(4, sizes={"time": (5, 20)}, rng=1)
>>> sorted(batch)
['amount', 'time', 'time_mask', 'type']

```

Use `datasets.events.marked_hawkes` if an event changes the rate of the next ones.

## Selection bias and collider bias

`condition` samples the variables given observed values. Observing a common effect of two
independent causes, or being selected on them, makes them dependent. Here the sum of `x` and `y` is
observed, so a large `x` means a small `y`:

```pycon
>>> model = Model({"x": Normal(), "y": Normal(), "total": Normal(Ref("x") + Ref("y"), 0.1)})
>>> particles = model.condition({"total": 1.0}, rng=1)
>>> x, y = particles.values["x"], particles.values["y"]
>>> mean_x = (particles.weights * x).sum()
>>> mean_y = (particles.weights * y).sum()
>>> bool((particles.weights * (x - mean_x) * (y - mean_y)).sum() < -0.4)
True

```

For a selection, add the variable that says which units are in the study and observe it, for
example `"selected": Bernoulli(Sigmoid()(Ref("x") + Ref("y")))` then
`model.condition({"selected": 1})`. The particles are weighted: check
`particles.effective_sample_size` before using them.

## The scores of an oracle

An oracle knows the model and the latent variables of each example, so its scores are the best
ones that a prediction of the target can reach on average. With `roles`, `oracle_log_score` and
`oracle_crps` need no variable names:

```pycon
>>> from startorch.queries import oracle_crps, oracle_log_score
>>> model = Model({"x": Normal(), "y": Normal(Ref("x"), 0.5)}, roles={"x": "input", "y": "target"})
>>> round(oracle_log_score(model, rng=1), 1)
0.7
>>> round(oracle_crps(model, rng=1), 1)
0.3

```

## Severity ladders of shift

A ladder is the same model with one change of increasing strength, such as a shift of the mean of a
feature. With the same `rng`, the steps share their noise, so only the shift differs:

```pycon
>>> model = Model({"x": Normal(), "y": Normal(Ref("x"), 0.5)})
>>> ladder = [model.update(x=Ref("x") + shift) for shift in (0.0, 0.5, 1.0, 2.0)]
>>> [round(step.sample(1000, rng=1)["x"].mean().item(), 1) for step in ladder]
[0.1, 0.6, 1.1, 2.1]

```

## Curricula

The docstring of each task says which argument makes it harder. A `ramp` value of a template
follows a difficulty between 0 and 1, so a curriculum is a list of recipes of increasing levels:

```pycon
>>> from startorch.core import sample_recipe
>>> template = {
...     "_target_": "startorch.datasets.sequence.state_tracking",
...     "num_swaps": {"_sample_": "ramp", "low": 2, "high": 10},
... }
>>> [sample_recipe(template, level=level)["num_swaps"] for level in (0.0, 0.5, 1.0)]
[2, 6, 10]

```
