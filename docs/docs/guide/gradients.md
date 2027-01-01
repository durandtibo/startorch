# Gradients

A model is differentiable: a gradient flows from a tensor that requires a gradient to the samples of
the reparameterized laws and to the log densities.

## Why it matters

You do not need gradients to generate a dataset. With parameters that you choose, call `sample` and
ignore this page.

You need them when you do not know which parameters to choose, and you want the synthetic data to
resemble data that you have. Gradients let an optimizer find the parameters, such as a mean, a noise
level or the weight of an effect, instead of tuning them by hand. The fitted model then generates as
many examples as you want, and it still answers the same questions: its latent variables,
interventions and densities.

| You have                                 | Fit with                                |
| ---------------------------------------- | --------------------------------------- |
| A model whose variables have a density   | The likelihood of the data, `log_prob`  |
| A model without a density, or statistics | A loss between real and sampled data    |
| Parameters that you choose yourself      | Nothing: no gradient is needed          |

## Fit with the likelihood

Give a tensor that requires a gradient as a parameter, and minimize the negative log density of the
data. Use it when [`log_prob`](queries.md) works for the model, because it does not depend on the
noise of samples.

The model reads the value that a tensor has when the model is built, so **build the model inside the
training loop**. A model built before the loop keeps the first values.

```pycon
>>> import torch
>>> from startorch import Model
>>> from startorch.laws import Normal
>>> data = Model({"x": Normal(mean=3.0, std=0.5)}).sample(1000, rng=1)
>>> mean = torch.zeros((), requires_grad=True)
>>> log_std = torch.zeros((), requires_grad=True)
>>> optimizer = torch.optim.Adam([mean, log_std], lr=0.1)
>>> for _ in range(200):
...     model = Model({"x": Normal(mean=mean, std=log_std.exp())})
...     optimizer.zero_grad()
...     (-model.log_prob(data).mean()).backward()
...     optimizer.step()
...
>>> round(mean.item(), 1), round(log_std.exp().item(), 1)
(3.0, 0.5)

```

The standard deviation is learned through its logarithm, so it stays positive.

## Fit with samples

A sample of a reparameterized law is a function of its parameters and of a noise that does not depend
on them, such as `mean + std * noise`. So a loss computed on samples has a gradient. Use it to match
statistics, or when the model has no density.

```pycon
>>> mean = torch.zeros((), requires_grad=True)
>>> optimizer = torch.optim.Adam([mean], lr=0.1)
>>> for _ in range(200):
...     batch = Model({"x": Normal(mean=mean)}).sample(1000, rng=2)
...     optimizer.zero_grad()
...     (batch["x"].mean() - 3.0).square().backward()
...     optimizer.step()
...
>>> round(mean.item(), 1)
3.0

```

With the same `rng` at each step, the noise is fixed, so the loss only changes with the parameters,
but they fit this one draw of the noise. To fit the law itself, use a large batch, or a new seed at
each step, such as `rng=step`.

## Generate the dataset

Detach the fitted values before you generate, so that the samples do not require a gradient:

```pycon
>>> model = Model({"x": Normal(mean=mean.detach())})
>>> model.sample(3, rng=1)["x"].requires_grad
False

```

## Limits

- The samples of the laws drawn by rejection (`law.reparameterized` is `False`, such as `Gamma`,
  `Poisson` and `Beta`) and discrete samples give no reliable gradient. Fit them with `log_prob`.
- A gradient does not flow through every argument. An argument that has to be a number, such as the
  ones of `Wiener` and `OrnsteinUhlenbeck`, rejects a tensor. The coefficients of `AutoRegressive`
  and `Arma` are read as numbers, so their gradient is lost without an error: write the recurrence
  with `Scan` to fit them.
- Check that `parameter.grad` is not `None` after the first `backward()`.
