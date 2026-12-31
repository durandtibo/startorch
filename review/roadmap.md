# `startorch`: roadmap to generate more synthetic datasets

The goal is to generate as many synthetic datasets as possible, for tabular data, time series and
sequences. This document proposes how to get there. All its phases are merged (section 7).
The design was then changed by a previous version of [`target_state.md`](target_state.md)
(pull requests 1147 to 1156), and the sketches below use the names of that design. The status table
keeps the names of the time.
The next version (pull requests 1160 to 1169) replaced transformers of batches by nodes of
`compose.Graph` and operations of `op`. The current [`target_state.md`](target_state.md) (pull request 1170)
proposes expressions and models, and its section 5 lists the next generators.

The API sketches are proposals. **None of them exists or has been prototyped.**

## 1. Principle: add and multiply

The number of datasets grows with both the pieces and the ways to combine them:

```text
datasets = (generators + structures) x corruptions x random options
```

- **Add** new generators for data that the current pieces cannot express (a Hawkes process, a
  chaotic system, a sequence task) or express only with a long recipe that is easy to get wrong.
- **Multiply** with pieces that apply to many generators: the dependency DAG, the corruptions and
  the random recipes.

Both are needed. A new generator gives more when the multipliers apply to it, and a multiplier gives
more when there are more generators. So the work alternates between the two (section 5). A dataset
that is a short composition of existing classes gets a documented recipe instead of a class (4.5).

Every addition keeps the properties of the package: the caller gives the size, randomness comes only
from `rng`, objects are stateless and built from plain data, and the device and dtype rules hold.

## 2. Flexibility

### 2.1 Keys that depend on each other

`example.Graph` creates the keys of a directed acyclic graph: a node draws its key on its own, or
each node can use the keys of its parents.

```python
from startorch import example, op, tensor

generator = example.Graph(
    {
        "z": tensor.Shaped(tensor.Normal(), 4),
        "x": example.Node(
            parents=["z"],
            op=op.Affine(in_size=4, out_size=8, seed=1),
            noise=tensor.Normal(std=0.1),
        ),
        "y": example.Node(
            parents=["x", "z"],
            op=op.MLP(in_size=12, hidden_size=16, out_size=1, seed=2),
        ),
    }
)
batch = generator.generate((128,))
```

- A node is a tensor generator (a root) or a `Node`.
- Trees and chains are special cases. A node can have several children and several parents, so two
  keys can share a cause (here `z` is a parent of both `x` and `y`).
- The parents are generated first. Each node has its own random stream, named by its key, so the
  order of the mapping does not change the values, and a configuration whose keys were sorted by a
  YAML or JSON tool gives the same data.
- A cycle or an unknown parent raises `ValueError` at construction. A feedback over time
  (`x[t-1]` to `y[t]` to `x[t+1]`) is not supported: it would need a separate sequence generator.
- A parent value has the shape `(*size, d)`. The inputs are concatenated on the last dimension.
- An `Op` has one method, `apply(*inputs, rng=None)`: `Affine`, `MLP`, `Argmax` (classes from
  scores), `Threshold`, `Lookup` (a table per state), ...
- The weights of an operation are drawn from its `seed` at construction. They describe the dataset,
  so they do not change between calls.
- A latent key is removed with `transformer.Remove`.
- A causal intervention is the same graph with one node replaced.

This covers regression, classification, latent-variable and causal datasets with one class. It does
not cover a dependency on the previous time step: that stays in the sequence generators.

### 2.2 Corruptions

Example transformers, so that each one applies to every dataset:

| Transformer                             | Effect                               | Adds a key  |
| --------------------------------------- | ------------------------------------ | ----------- |
| `MissingValues(key, rate)`              | sets random values to `nan`          | mask        |
| `BlockMissing(key, num_blocks, length)` | removes intervals of a time series   | mask        |
| `Outliers(key, rate, scale)`            | adds large errors                    | mask        |
| `LabelNoise(key, num_classes, rate)`    | changes some labels                  | clean label |
| `AdditiveNoise(key, generator)`         | adds noise from any tensor generator | no          |
| `Quantize(key, step)`                   | rounds to a grid, like a sensor      | no          |
| `Drift(key, generator)`                 | adds a slow change over time         | no          |

```python
generator = compose.Transform(
    example.tabular.Friedman1Regression(),
    transformer.MissingValues("feature", rate=0.1),
)
```

Class imbalance is **not** a transformer: dropping examples would break the size contract. It is a
`weights` option of the classification datasets.

### 2.3 Random recipes

To get many datasets from one definition, sample the recipe itself. This also reaches the options
that are plain numbers, such as `feature_size` and `noise_std`.

```python
template = {
    "_target_": "startorch.example.tabular.Friedman1Regression",
    "feature_size": {"_sample_": "int", "low": 5, "high": 100},
    "noise_std": {"_sample_": "log_uniform", "low": 0.01, "high": 1.0},
}
config = sample_recipe(template, rng=rng)  # a plain configuration
generator = core.Generator.resolve(config)
```

- `sample_recipe` is a pure function from a template to a configuration. It is not a generator,
  because two recipes can give different keys and shapes.
- Kinds of `_sample_`: `int`, `uniform`, `log_uniform`, `choice`. A `choice` can hold whole
  configurations, so the structure varies too.

### 2.4 Export to a configuration

`Component.to_config()` returns the plain configuration of an object, so that a dataset can be
saved with its data and rebuilt:

```python
config = generator.to_config()
assert repr(Generator.resolve(config)) == repr(generator)
```

It uses the arguments that `repr` already collects. Stored tensors become nested lists, which is
large for `Vanilla` and loses a non-default dtype: the dtype has to be written too.

## 3. Scalability

### 3.1 Examples by index

Today a batch is drawn from one `rng`, so an example depends on the size of its batch. A new
`startorch.data` subpackage, above `example`, generates fixed blocks, each with a seed derived from
`(seed, block_index)`:

```python
dataset = data.BlockDataset(generator, num_examples=10_000_000, block_size=1024, seed=42)
dataset[5_000_000]  # generates one block, not the five million examples before it
```

- The data do not depend on the batch size of the loader or on the number of workers.
- The block size and the seed are part of the identity of a dataset: structural parameters are
  shared by a block.
- `data.write_shards(dataset, path)` saves a large dataset without holding it in memory.
- A GPU `rng` already creates the values on the GPU. It gives other values than a CPU `rng`.

### 3.2 Speed

Add benchmarks first. `Markov` and `AutoRegressive` loop over time in Python (18 ms and 11 ms for
`(64, 1000)` on CPU, against 0.7 ms for `Wiener`).

### 3.3 Variable lengths

Event data and sequence tasks need one convention before the first generator: values are padded, and
a `mask` key of shape `(batch, seq)` is `True` on real steps. `Merge` and the corruptions have to
respect it.

## 4. New generators

### 4.1 Laws (used by all data types)

| Kind         | Generators                                                  |
| ------------ | ----------------------------------------------------------- |
| Discrete     | `Bernoulli`, `Binomial`, `NegativeBinomial`                 |
| Continuous   | `Beta`, `Gamma`, `StudentT`, `Laplace`, `Weibull`, `Pareto` |
| Multivariate | `MultivariateNormal`, `Dirichlet`, `LowRank`                |

### 4.2 Tabular

| Generator                 | What it gives                                              |
| ------------------------- | ---------------------------------------------------------- |
| `Classification`          | informative, redundant and useless features, class weights |
| `Spirals`, `Checkerboard` | non-linear boundaries                                      |
| `SCurve`                  | a second manifold, next to `SwissRoll`                     |
| `MultiLabel`              | several labels per example                                 |
| `Survival`                | event times with censoring                                 |
| `Ranking`                 | queries, items and relevance                               |
| `Interactions`            | users, items and ratings from latent factors               |
| `Anomaly`                 | normal data and labelled anomalies                         |

### 4.3 Time series

| Generator                         | What it gives                          |
| --------------------------------- | -------------------------------------- |
| `Arma`, `Garch`                   | moving average, changing volatility    |
| `OrnsteinUhlenbeck`               | mean reversion                         |
| `ColoredNoise`                    | pink and brown noise                   |
| `Lorenz`, `LogisticMap`           | chaotic systems                        |
| `VectorAutoRegressive`            | features that drive each other         |
| `PoissonProcess`, `HawkesProcess` | irregular and self-exciting events     |
| `ChangePoints`                    | segments and the labels of the changes |

### 4.4 Sequences (tasks with a known answer)

| Generator                     | Tests                             |
| ----------------------------- | --------------------------------- |
| `Copy`, `Reverse`, `SortTask` | memory and order                  |
| `Adding`                      | long-range dependencies           |
| `Parentheses`                 | nested structure (Dyck languages) |
| `Arithmetic`                  | operations on digits              |
| `NGram`                       | token sequences with a known law  |
| `KeyValueRecall`              | association                       |

Each one returns `input`, `target` and, if lengths vary, `mask`.

### 4.5 Already possible: document as recipes, do not add classes

| Dataset                   | Composition                                               |
| ------------------------- | --------------------------------------------------------- |
| Trend and seasonality     | `Map(Add(), ...)` of a trend, a sine wave and noise       |
| Geometric Brownian motion | `Transform(Cumsum(Normal(...)), Exp())`                   |
| Regime switching          | `Markov` for the state, an operation for each state (2.1) |
| Hidden Markov model       | `Markov` for the state, then `Lookup` (2.1)               |
| XOR, Gaussian mixtures    | `Graph`, or `Choice` of two `Graph`                       |

A gallery page with one tested recipe for each helps users more than more classes.

## 5. Order of the work

One pull request per generator or feature.

| Phase | Content                                                                           | Needs  |
| ----- | --------------------------------------------------------------------------------- | ------ |
| 0     | Wrong results of `target_state.md`                                                |        |
| 1     | Laws of 4.1, corruptions of 2.2, recipe gallery of 4.5                            | 0      |
| 2     | `DAG` and mechanisms (2.1)                                                        | design |
| 3     | Mask convention (3.3), then tabular, time series and sequence generators, in turn | 1      |
| 4     | `to_config` (2.4), then random recipes (2.3)                                      | 2      |
| 5     | `startorch.data` (3.1), benchmarks and speed (3.2)                                | 1      |

In phase 3, alternate the three data types so that all of them progress. A first batch:
`Classification`, `Arma`, `Copy`; then `Survival`, `PoissonProcess`, `Parentheses`.

## 6. Decisions for the maintainers

| #   | Decision                               | Recommendation                                                                         |
| --- | -------------------------------------- | -------------------------------------------------------------------------------------- |
| D1  | `DAG`, or more operations in `Combine` | **`DAG`.** `Combine` cannot express weights or noise without intermediate keys.        |
| D2  | Weights of a mechanism                 | **A `seed` argument.** They stay fixed for a dataset and are short in a configuration. |
| D3  | Corruptions and the clean values       | **Return the mask or the clean label**, so a model can be evaluated.                   |
| D4  | New dependencies                       | **None.** All of the above is written with `torch`.                                    |
| D5  | Images, text corpora and graphs        | **Later.** The goal covers tabular data, time series and sequences.                    |

## 7. Status

| Item                 | PR    |
| -------------------- | ----- |
| Bernoulli            | #1071 |
| Binomial             | #1072 |
| NegativeBinomial     | #1073 |
| Beta                 | #1074 |
| Gamma                | #1075 |
| StudentT             | #1076 |
| Laplace              | #1077 |
| Weibull              | #1078 |
| Pareto               | #1079 |
| MultivariateNormal   | #1081 |
| Dirichlet            | #1082 |
| LowRank              | #1083 |
| MissingValues        | #1084 |
| BlockMissing         | #1085 |
| Outliers             | #1086 |
| LabelNoise           | #1087 |
| AdditiveNoise        | #1088 |
| Quantize             | #1089 |
| Drift                | #1090 |
| Recipe gallery       | #1091 |
| Linear mechanism     | #1092 |
| DAG                  | #1093 |
| MLP mechanism        | #1094 |
| Argmax mechanism     | #1095 |
| Threshold mechanism  | #1096 |
| Lookup mechanism     | #1098 |
| Mask convention      | #1099 |
| Classification       | #1100 |
| Arma                 | #1101 |
| Copy task            | #1102 |
| Survival             | #1103 |
| PoissonProcess       | #1104 |
| Parentheses          | #1105 |
| Spirals              | #1107 |
| Garch                | #1108 |
| Reverse task         | #1109 |
| Checkerboard         | #1110 |
| OrnsteinUhlenbeck    | #1111 |
| SortTask             | #1112 |
| SCurve               | #1113 |
| ColoredNoise         | #1114 |
| Adding task          | #1115 |
| MultiLabel           | #1116 |
| LogisticMap          | #1117 |
| Arithmetic task      | #1118 |
| HawkesProcess        | #1119 |
| Ranking              | #1120 |
| Lorenz               | #1121 |
| NGram                | #1122 |
| Interactions         | #1123 |
| VectorAutoRegressive | #1124 |
| KeyValueRecall       | #1125 |
| Anomaly              | #1126 |
| ChangePoints         | #1127 |
| to_config            | #1128 |
| Random recipes       | #1129 |
| BlockDataset         | #1131 |
| write_shards         | #1132 |
| Benchmarks           | #1133 |
| Markov speed         | #1134 |
