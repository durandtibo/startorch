# Querying a model

A model is immutable: each method returns a new model or a value.

```pycon
>>> from startorch import Model
>>> from startorch.laws import Normal
>>> model = Model({"x": Normal(), "y": Normal(mean="x", std=0.1)})

```

## Interventions

`do` sets variables, which no longer depend on what they were reading. With the same `rng`, the two
models share the noise of all the other variables, so the examples are paired and the effect of the
intervention is exact.

```pycon
>>> factual = model.sample(256, rng=7)
>>> treated = model.do(x=1.0).sample(256, rng=7)
>>> effect = treated["y"] - factual["y"]
>>> bool(((effect - (1.0 - factual["x"])).abs() < 1e-5).all())
True

```

## Updates

`update` changes variables after they are computed: corruptions, distribution shifts and drift. In
the new expressions, a name reads the value before the update. The variables that read an updated
variable see its new value.

```pycon
>>> from startorch.ops import Quantize
>>> noisy = model.update(x=Quantize(step=0.5)("x")).sample(256, rng=7)
>>> bool((noisy["x"] % 0.5 == 0).all())
True
>>> shifted = model.update(x=Normal(mean=2.0)).sample(4, rng=7)  # covariate shift

```

## Latent variables and densities

`keep="all"` returns all the variables, the latent ones included. `log_prob` sums the log densities
of the variables that are laws or transformed laws; deterministic variables add nothing. It raises if a random variable
is missing or has no density, and for a model with updates.

```pycon
>>> batch = model.sample(4, rng=1, keep="all")
>>> model.log_prob(batch).shape
torch.Size([4])

```

## Gradients

The log densities and the samples of the reparameterized laws are differentiable, so a model can be
fitted to data, see [Gradients](gradients.md).

## Density of a mixture

`log_prob` sums out the component of a `Mixture`, so the density of its values is exact:

```pycon
>>> from startorch import Model
>>> from startorch.laws import Mixture, Normal
>>> model = Model({"x": Mixture([Normal(-5.0), Normal(5.0)], weights=[1.0, 3.0])})
>>> model.log_prob(model.sample(3, rng=1)).shape
torch.Size([3])

```

## Density of a transformed law

A law whose values go through operations that can be inverted, such as `+`, `-`, `*`, `/` by a
divisor, `Exp` and `Log`, keeps its density, if each operation has one random input:

```pycon
>>> from startorch.core import Ref
>>> model = Model({"mean": Normal(), "y": Ref("mean") + 0.1 * Normal()})
>>> model.log_prob(model.sample(3, rng=1, keep="all")).shape
torch.Size([3])

```

An operation declares its inverse with `Op.invert`.

## Density of a recurrence

A recurrence (`Scan`, and the processes built with it) has a density when the random values of each
step can be found from its output and the earlier steps, by inverting operations. So do `Markov`,
`Wiener`, `OrnsteinUhlenbeck`, `PoissonProcess` and `Cumsum` of a law:

```pycon
>>> from startorch.processes import Arma
>>> model = Model({"x": Arma(ar=[0.5], ma=[0.3], warmup=0)})
>>> batch = model.sample(3, sizes={"time": 10}, rng=1)
>>> model.log_prob(batch).shape
torch.Size([3])

```

There is no exact density, and `log_prob` raises with the reason, when:

- the recurrence has a `warmup`, which is not observed (`AutoRegressive`, `Arma` and `Garch` have
  one by default);
- the past before the first step is random, as the one of `Garch`, of the state of
  `linear_gaussian_state_space` and of `lorenz`;
- a random value of a step cannot be found from the output: an operation cannot be inverted, such as
  the clamp of `max_abs_value`, or a part of the past is hidden;
- the series has another law, such as `ColoredNoise`, `HawkesProcess` or `network_sir`.

## Posterior of a variable with categories

`posterior` gives the exact probabilities of the categories of a variable, given observed values. It
raises if a latent variable that is needed is not given:

```pycon
>>> from startorch.datasets.tabular import blobs_classification
>>> dataset = blobs_classification([[0.0], [2.0]])
>>> batch = dataset.sample(3, rng=1)
>>> dataset.posterior("target", {"feature": batch["feature"]}).shape
torch.Size([3, 2])

```

## Roles and generic scores

The `roles` of a model say which variables are the inputs and the targets of its task. The datasets
declare them, so they are evaluated without any name:

```pycon
>>> from startorch.queries import bayes_accuracy
>>> round(bayes_accuracy(dataset, num_examples=1000, rng=1), 1)
0.8

```

`bayes_accuracy` is the best accuracy of a classifier that reads the inputs. `oracle_log_score` and
`oracle_crps` are the scores of an oracle that also knows the latent variables of each example.

## Conditioning on observed values

`condition` samples the variables given observed values, by likelihood weighting. It is an estimate,
so check the effective sample size:

```pycon
>>> model = Model({"x": Normal(), "y": Normal(mean="x")})
>>> particles = model.condition({"y": 2.0}, num_particles=1000, rng=1)
>>> particles.values["x"].shape, particles.weights.shape
(torch.Size([1000]), torch.Size([1000]))
>>> particles.effective_sample_size > 100
True

```

## Log score of some variables and new draws

`log_prob` with `names` sums the log densities of these variables only. `resample` draws new values
of a variable from its law, given the values of what it reads:

```pycon
>>> model = Model({"x": Normal(), "y": Normal(mean="x", std=0.5)})
>>> batch = model.sample(100, rng=1, keep="all")
>>> model.log_prob(batch, names=["y"]).shape
torch.Size([100])
>>> model.resample("y", batch, num_samples=20, rng=2).shape
torch.Size([20, 100])

```

The [recipes](recipes.md#the-scores-of-an-oracle) use both to compute the scores of an oracle.

## Effects of interventions

`effect` gives the effect of an intervention on each example: the value of a variable with `do`
minus its value with `versus`, with the same noise. Its mean estimates the average treatment effect.

```pycon
>>> from startorch.datasets.causal import treatment_effect
>>> model = treatment_effect()
>>> effects = model.effect(
...     "target", do={"treatment": 1}, versus={"treatment": 0}, num_examples=1000, rng=1
... )
>>> effects.shape
torch.Size([1000])

```

## States of a Markov chain

When the states of a `Markov` chain are hidden, `posterior` gives the probabilities of the state of
each step given all the values (the forward-backward algorithm), and `filter` gives them given the
values up to this step. The density of the observed values of a step has to depend only on the
state of this step, as in a hidden Markov model or a regime switching series.

```pycon
>>> from startorch.datasets.timeseries import regime_switching
>>> model = regime_switching([[9, 1], [1, 9]], means=[-1.0, 1.0], stds=[0.5, 0.5])
>>> batch = model.sample(4, sizes={"time": 50}, rng=1)
>>> model.posterior("state", {"value": batch["value"]}).shape
torch.Size([4, 50, 2])
>>> model.filter("state", {"value": batch["value"]}).shape
torch.Size([4, 50, 2])

```

## Hidden states of a recurrence

For a `Scan` of floats that reads its previous value only, `filter` estimates the mean and the
standard deviation of the state of each step with a particle filter, with its effective sample
size. For a linear Gaussian state space, `queries.kalman_filter` gives them exactly.

```pycon
>>> from startorch.datasets.timeseries import linear_gaussian_state_space
>>> from startorch.queries import kalman_filter
>>> matrices = {"transition": [[0.9]], "observation": [[1.0]]}
>>> model = linear_gaussian_state_space(**matrices)
>>> value = model.sample(2, sizes={"time": 10}, rng=1)["value"]
>>> model.filter("state", {"value": value}, num_particles=100, rng=1).mean.shape
torch.Size([2, 10, 1])
>>> kalman_filter(value, **matrices).mean.shape
torch.Size([2, 10, 1])

```
