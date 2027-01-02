# Laws

A law of `startorch.laws` is a random expression. Its parameters are numbers, tensors, other
expressions or, in a model, names of variables. `shape` is the event shape and `axes` the named
axes of a value. See [Expressions and models](models.md) for both.

```pycon
>>> from startorch.laws import Normal
>>> Normal(mean=1.0, std=2.0, shape=(3,)).sample(4, rng=1).shape
torch.Size([4, 3])

```

## Continuous laws

| Law                       | Values                                     |
| ------------------------- | ------------------------------------------ |
| `Uniform`                 | uniform on `[low, high)`                   |
| `LogUniform`              | the logarithm is uniform, on `[low, high]` |
| `AsinhUniform`            | the inverse hyperbolic sine is uniform     |
| `Normal`                  | Normal                                     |
| `HalfNormal`              | absolute value of a centered Normal        |
| `LogNormal`               | exponential of a Normal                    |
| `SkewNormal`              | skew normal                                |
| `Cauchy`                  | Cauchy                                     |
| `HalfCauchy`              | absolute value of a centered Cauchy        |
| `StudentT`                | Student's t                                |
| `Laplace`                 | Laplace                                    |
| `Logistic`                | logistic                                   |
| `Exponential`             | exponential                                |
| `Gamma`                   | gamma                                      |
| `InverseGamma`            | inverse of a gamma                         |
| `Beta`                    | beta                                       |
| `Weibull`                 | Weibull                                    |
| `Triangular`              | triangular                                 |
| `ChiSquare`               | chi-square                                 |
| `BetaPrime`               | beta prime, or inverted beta               |
| `Pareto`                  | Pareto                                     |
| `Gumbel`                  | Gumbel law of the maximum                  |
| `GeneralizedExtremeValue` | generalized extreme value                  |
| `AlphaStable`             | stable law of Lévy                         |
| `VonMises`                | angles                                     |

```pycon
>>> from startorch.laws import (
...     AlphaStable,
...     AsinhUniform,
...     Beta,
...     BetaPrime,
...     Cauchy,
...     ChiSquare,
...     Exponential,
...     Gamma,
...     GeneralizedExtremeValue,
...     Gumbel,
...     HalfCauchy,
...     HalfNormal,
...     InverseGamma,
...     Laplace,
...     LogNormal,
...     Logistic,
...     LogUniform,
...     Pareto,
...     SkewNormal,
...     StudentT,
...     Triangular,
...     Uniform,
...     VonMises,
...     Weibull,
... )
>>> laws = [
...     Uniform(-1.0, 1.0),
...     LogUniform(0.1, 10.0),
...     AsinhUniform(-10.0, 10.0),
...     HalfNormal(std=2.0),
...     LogNormal(mean=0.0, std=0.5),
...     SkewNormal(skewness=4.0),
...     Cauchy(loc=0.0, scale=1.0),
...     HalfCauchy(scale=1.0),
...     StudentT(df=3.0),
...     Laplace(scale=0.5),
...     Logistic(scale=0.5),
...     Exponential(rate=2.0),
...     Gamma(concentration=2.0, rate=1.0),
...     InverseGamma(concentration=3.0, rate=1.0),
...     Beta(alpha=2.0, beta=5.0),
...     Weibull(concentration=1.5),
...     Triangular(low=-1.0, high=1.0, mode=0.0),
...     ChiSquare(df=3.0),
...     BetaPrime(alpha=2.0, beta=3.0),
...     Pareto(concentration=3.0),
...     Gumbel(),
...     GeneralizedExtremeValue(concentration=0.1),
...     AlphaStable(alpha=1.5),
...     VonMises(concentration=4.0),
... ]
>>> all(law.sample(5, rng=1).shape == (5,) for law in laws)
True

```

## Laws of vectors and matrices

`MultivariateStudentT` gives vectors with heavy tails. `Wishart` and `InverseWishart` give
symmetric positive definite matrices, such as random covariance matrices.

```pycon
>>> from startorch.laws import InverseWishart, MultivariateStudentT, Wishart
>>> scale = [[1.0, 0.5], [0.5, 2.0]]
>>> MultivariateStudentT(df=3.0, loc=[0.0, 1.0], scale_matrix=scale).sample(5, rng=1).shape
torch.Size([5, 2])
>>> Wishart(df=4.0, scale_matrix=scale).sample(5, rng=1).shape
torch.Size([5, 2, 2])
>>> InverseWishart(df=4.0, scale_matrix=scale).sample(5, rng=1).shape
torch.Size([5, 2, 2])

```

`StickBreaking` gives the weights of a Dirichlet or Pitman-Yor process, truncated to a number of
weights, so a `Categorical` of these weights clusters with an unknown number of clusters, see
`datasets.tabular.dirichlet_process_mixture`.

```pycon
>>> from startorch.laws import StickBreaking
>>> StickBreaking(num_sticks=10, concentration=2.0, discount=0.25).sample(5, rng=1).shape
torch.Size([5, 10])

```

`laws.fit` fits a Gaussian copula with empirical margins to a table, to make data like real data:

```pycon
>>> import torch
>>> from startorch.laws import fit
>>> table = torch.tensor([[25.0, 0.0], [32.0, 1.0], [47.0, 1.0], [51.0, 1.0]])
>>> fit(table).sample(5, rng=1).shape
torch.Size([5, 2])

```

`PlackettLuce` and `Mallows` give rankings of items, and `Geometric` is the number of failures
before the first success.

```pycon
>>> from startorch.laws import Mallows, PlackettLuce
>>> PlackettLuce(weights=[3.0, 2.0, 1.0]).sample(5, rng=1).shape
torch.Size([5, 3])
>>> Mallows(center=[0, 1, 2], dispersion=1.0).sample(5, rng=1).shape
torch.Size([5, 3])

```

## Discrete laws

The values are `int64`.

```pycon
>>> import torch
>>> from startorch.laws import (
...     Bernoulli,
...     BetaBinomial,
...     Binomial,
...     Categorical,
...     Integer,
...     NegativeBinomial,
...     Poisson,
...     Zipf,
... )
>>> laws = [
...     Bernoulli(prob=0.3),
...     Binomial(num_trials=10, prob=0.5),
...     BetaBinomial(num_trials=10, alpha=2.0, beta=3.0),
...     NegativeBinomial(num_successes=3.0, prob=0.5),
...     Poisson(rate=4.0),
...     Integer(low=0, high=10),
...     Zipf(exponent=2.0),
...     Categorical([0.2, 0.3, 0.5]),
... ]
>>> all(law.sample(5, rng=1).dtype == torch.int64 for law in laws)
True

```

## Vectors and matrices

Each value of these laws is a vector or a matrix.

```pycon
>>> from startorch.laws import (
...     Dirichlet,
...     GaussianCopula,
...     LKJCorrelation,
...     Multinomial,
...     MultivariateNormal,
...     Permutation,
... )
>>> correlation = [[1.0, 0.8], [0.8, 1.0]]
>>> Dirichlet([1.0, 1.0, 1.0]).sample(4, rng=1).shape
torch.Size([4, 3])
>>> Multinomial(num_trials=10, weights=[0.5, 0.5]).sample(4, rng=1).shape
torch.Size([4, 2])
>>> MultivariateNormal(mean=[0.0, 1.0], covariance=correlation).sample(4, rng=1).shape
torch.Size([4, 2])
>>> GaussianCopula(correlation).sample(4, rng=1).shape
torch.Size([4, 2])
>>> LKJCorrelation(3, concentration=2.0).sample(4, rng=1).shape
torch.Size([4, 3, 3])
>>> Permutation(3).sample(4, rng=1).shape
torch.Size([4, 3, 3])

```

## Gaussian processes

A `GaussianProcess` is observed at regular times, so it needs the size of the time axis. Its
kernel comes from `startorch.laws.kernels`: `RBF`, `Matern` and `Periodic`, combined with
`SumKernel` and `ProductKernel`.

```pycon
>>> from startorch.laws import GaussianProcess
>>> from startorch.laws.kernels import RBF, Periodic, SumKernel
>>> process = GaussianProcess(SumKernel(RBF(length_scale=5.0), Periodic(period=12.0)))
>>> process.sample(4, sizes={"time": 48}, rng=1).shape
torch.Size([4, 48])

```

## Resampling a table

`Empirical` draws rows of a table with replacement, as in a bootstrap.

```pycon
>>> from startorch.laws import Empirical
>>> Empirical([[1.0, 2.0], [3.0, 4.0]]).sample(5, rng=1).shape
torch.Size([5, 2])

```

## Composing laws

`Truncated` restricts a law to an interval, `ZeroInflated` adds zeros and `Mixture` picks one
component for each example.

```pycon
>>> from startorch.laws import Mixture, Normal, Poisson, Truncated, ZeroInflated
>>> bool((Truncated(Normal(), low=0.0).sample(100, rng=1) >= 0).all())
True
>>> counts = ZeroInflated(Poisson(rate=5.0), zero_prob=0.7).sample(1000, rng=1)
>>> bool((counts == 0).float().mean() > 0.6)
True
>>> Mixture([Normal(-3.0), Normal(3.0)]).sample(4, rng=1).shape
torch.Size([4])

```

To write your own law, see [Operations and extensions](operations.md).
