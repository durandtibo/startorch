# Reproducibility and the random number generator contract

Every random call takes an optional keyword argument `rng`, a `torch.Generator`.
The same generator, size and seed give the same values.

```pycon
>>> import torch
>>> from startorch.tensor import Normal
>>> from coola.random import make_torch_generator
>>> generator = Normal()
>>> first = generator.generate((4,), rng=make_torch_generator(42))
>>> second = generator.generate((4,), rng=make_torch_generator(42))
>>> torch.equal(first, second)
True

```

## Rules

- A generator never seeds, stores or replaces `rng`.
- A generator returns values on the device of `rng`, or on the default device of `torch` if `rng`
  is `None`. This includes stored data (`Vanilla`), which is moved there.
- A transformer returns values on the device of its input. A stochastic one draws on the device of
  `rng` (the device of the input if `rng` is `None`).
- The seeded factories (`make_uniform_blobs`, `make_uniform_linear_regression`)
  draw on the CPU, so they give the same data whatever the default device is.
- `Integer` and the truncated laws (`min_value` or `max_value`) use `float64`, which `torch` does
  not support on MPS, so they do not run there.
- A composite generator draws its children in a fixed order, and uses the same `rng` for all of
  them. Changing the order, or adding a random child, changes the following draws.
- The outputs are stable for a given release of `startorch` and of `torch`, not across releases.

## Order of the draws

| Generator                    | Order                                                         |
| ---------------------------- | ------------------------------------------------------------- |
| `Normal`, ...                | the parameters in the order of the signature, then the values |
| Truncated laws               | the parameters, `min_value`, `max_value`, then the values     |
| `Dirichlet`                  | the concentrations, then the values                           |
| `LowRank`                    | the factor, the mean, the latent values, the noise            |
| `Classification`             | the classes, the informative features, the useless features   |
| `Copy`                       | the symbols, then the lengths                                 |
| `SineWave`                   | the value, the frequency, the phase, the amplitude            |
| `tensor.Linear`              | the value, the slope, the intercept                           |
| `Markov`                     | the transition, the initial weights, the chains               |
| `HypercubeClassification`    | the classes, then the noise                                   |
| Regression datasets          | the features, then the noise                                  |
| `CirclesClassification`, ... | the noise, then the permutation                               |
| `Survival`                   | the features, the event times, the censoring times            |
| `PoissonProcess`             | the times between the events                                  |
| `Parentheses`                | the lengths, the arrangements, the types                      |
| `Garch`                      | the noise                                                     |
| `CheckerboardClassification` | the features, then the noise                                  |
| `OrnsteinUhlenbeck`          | the noise                                                     |
| `SCurve`                     | the positions, then the noise                                 |
| `ColoredNoise`               | the white noise                                               |
| `Adding`                     | the values, then the marked steps                             |
| `MultiLabel`                 | the features, then the labels                                 |
| `LogisticMap`                | the initial values                                            |
| `Arithmetic`                 | the digits, then the lengths                                  |
| `HawkesProcess`              | the uniform values of each event                              |
| `Ranking`                    | the features, then the noise of the scores                    |
| `Lorenz`                     | the initial states                                            |
| `NGram`                      | the initial context, then the tokens                          |
| `Interactions`               | the users, the items, the noise                               |
| `VectorAutoRegressive`       | the noise                                                     |
| `KeyValueRecall`             | the keys, the values, the query                               |
| `Anomaly`                    | the labels, the normal data, the anomalies                    |
| `ChangePoints`               | the changes, the levels, the noise                            |
| `DAG`                        | the nodes in topological order: the mechanism, then the noise |
| `MultivariateNormal`         | the mean, the covariance, the values                          |
| `Add`, `Sub`, ...            | the operands from left to right                               |
| `AutoRegressive`             | the order, the values, the noise, the coefficients            |
| `Arma`                       | the noise                                                     |
| `Cat`                        | the change points, then the segments from left to right       |
| `Periodic`                   | the period, then the values of one period                     |
| `Choice`                     | the index of each row, then the generators from left to right |
| `BlobsClassification`        | the cluster of each example, then the noise                   |
| `SwissRoll(hole=True)`       | the corner of each example, the position, the noise           |

## Recipe: a reproducible dataset

```pycon
>>> from startorch.example import HypercubeClassification
>>> from coola.random import make_torch_generator
>>> dataset = HypercubeClassification(num_classes=4, feature_size=8)
>>> batch = dataset.generate((100,), rng=make_torch_generator(1))
>>> again = dataset.generate((100,), rng=make_torch_generator(1))
>>> bool((batch["feature"] == again["feature"]).all())
True

```

## Examples by index

A batch is drawn from one `rng`, so an example depends on the size of its batch.
`data.BlockDataset` generates fixed blocks, each with a seed derived from `(seed, block_index)`, so
an example does not depend on the batch size of the loader or on the number of workers. The block
size and the seed are part of the identity of a dataset. `data.write_shards(dataset, path)` saves a
large dataset in several files without holding it in memory.

```pycon
>>> from startorch.data import BlockDataset
>>> from startorch.example import Friedman1Regression
>>> dataset = BlockDataset(Friedman1Regression(), num_examples=10_000_000, seed=42)
>>> bool((dataset[5_000_000]["feature"] == dataset[5_000_000]["feature"]).all())
True

```
