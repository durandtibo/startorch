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
of the variables that are laws; deterministic variables add nothing. It raises if a random variable
is missing or has no density, and for a model with updates.

```pycon
>>> batch = model.sample(4, rng=1, keep="all")
>>> model.log_prob(batch).shape
torch.Size([4])

```

## Density of a mixture

`log_prob` sums out the component of a `Mixture`, so the density of its values is exact:

```pycon
>>> from startorch import Model
>>> from startorch.laws import Mixture, Normal
>>> model = Model({"x": Mixture([Normal(-5.0), Normal(5.0)], weights=[1.0, 3.0])})
>>> model.log_prob(model.sample(3, rng=1)).shape
torch.Size([3])

```
