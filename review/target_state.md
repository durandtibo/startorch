# `startorch`: target state and the changes to reach it

`startorch` should be the library where a user **writes a data-generating process once** and gets
everything that follows from it: samples at any scale, any example by its index, interventions, the
true answers of a task, and distributions over processes to pre-train models. This document gives
the **properties** the package must have, what limits it today (`main`, `de4d9950`), the target
design, the new generators and functionalities, and the changes to make.

It replaces the previous version, whose steps are merged (pull requests 1171 to 1246; the text and
its status tables stay in the git history). That redesign made a model a graph of random variables.
What limits the package now is how the graph is **executed**:

- Noise is read in sequence from a generator, so the value of an example depends on how many
  examples and steps are asked.
- Randomness can come from any operation, so the library cannot always tell what is random, and
  loses the density.
- There are several evaluators over a tree of objects, so each new kind of expression repeats the
  handling of time, and models cannot be nested or compiled.

The design below is: **random values come only from laws, each value has an address, and a model is
a flat plan that one executor runs**.

Items marked **[verified]** were reproduced with throw-away scripts kept outside the repository
(Python 3.14, torch 2.16.0, Apple M1, CPU); **[reading]** comes from the code. Nothing in `src`,
`tests` or `docs` is changed by this document.

## Constraints

1. **Simple and easy to maintain.** One evaluator, one place for each rule. A step of the plan has to
   remove special cases, not add one beside them.
2. **Breaking changes are accepted.** `0.3.0` is not released. No alias and no deprecation period.
   The future state matters more than the past one.
3. **No new required dependency**: `torch`, `coola`, `batchtensor` and `typing-extensions`, with
   `matplotlib` and `numpy` optional.
4. **Speed is a gate.** A step that changes how values are computed is compared with `main` and has a
   stated budget (section 9).
5. **The follow-up rules of the repository** (`CLAUDE.md`) apply to every step.

## 1. Properties of the package

_(new)_ is not in [the user guide](../docs/docs/guide/properties.md) today, _(changed)_ replaces or
extends a statement of the guide. The others are kept.

| Property                              | Statement                                                                                                                                                                                   | Enforced by                 |
|---------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------|
| Declared shape _(changed)_            | A value is `(num_examples, *axes, *event)`. The object declares its named axes (`time`, `node`, `row`, ...) and its event shape; the caller gives `num_examples` and the size of each axis. | `Var`, executor             |
| Batch-independent                     | No object fixes a number of examples or a size of an axis, except stored data, which bounds them.                                                                                           | contract tests              |
| Fully described _(changed)_           | Before any sampling, a model gives for each variable its kind, event shape, axes, number of categories and whether it is random.                                                            | `Schema`                    |
| Checked at construction               | A missing name, a cycle, a wrong kind, event shape, number of categories or axis raises when the model is built.                                                                            | `Model`                     |
| Addressable examples _(new)_          | Example `i` depends only on the model, the seed and `i`. It does not depend on `num_examples`, the batch, the worker or the order of the calls.                                             | keyed noise                 |
| Prefix-stable _(new)_                 | A longer size of an axis extends the noise and does not change its start. A value that reads only the past (a recurrence, a static law) keeps its first steps.                              | keyed noise, contract tests |
| Stable under composition              | The values of a variable depend only on the seed, its path of names and the values of what it reads. Adding, removing or reordering other variables does not change them.                   | `Stream`                    |
| Shared means equal _(new)_            | One expression object used twice is one value. Two objects are two independent values.                                                                                                      | plan                        |
| One source of randomness _(new)_      | Only a law draws. An operation is a pure function of its inputs.                                                                                                                            | `Op.forward` signature      |
| Reproducible _(changed)_              | The same seed, sizes and release give the same values. The noise is also the same on every device and `torch` version; values can differ by rounding.                                       | integer noise, golden tests |
| Counterfactual-consistent _(changed)_ | A model and its intervention share the noise of every variable, including the laws sampled by rejection.                                                                                    | keyed noise                 |
| Causal in time                        | In a recurrence, a value depends only on the noise of its step and of the earlier steps.                                                                                                    | `Scan`, contract test       |
| Independent weights                   | Two objects with random weights are independent unless they are given the same `seed`, which is required.                                                                                   | `seed` is required          |
| Composable _(new)_                    | A model can be a variable of another model, under a namespace.                                                                                                                              | plan                        |
| Pure                                  | No call changes an object, its arguments or its input. No object is stateful and there is no mutable global registry. A returned tensor belongs to the caller.                              | contract tests              |
| One device rule                       | Values are on `device`, else on the device of a `torch.Generator`, else on the default device. An operation keeps the device of its inputs.                                                 | executor                    |
| Predictable dtype                     | Floating values have `torch.get_default_dtype()`; categories, states and tokens are `int64`; the dtype never depends on the draws.                                                          | `Schema`, contract tests    |
| Correct                               | A law returns samples of the documented law within its bounds, and its `log_prob` agrees with them. A dataset matches its definition. A process that diverges raises.                       | law and dataset tests       |
| Honest ground truth _(new)_           | A density or a posterior is exact, or is a named estimate with the number of particles, or raises. It is never silently approximate.                                                        | query passes                |
| One padding rule _(changed)_          | Each axis of variable size is padded at the end, and the model creates its mask. No other object has to keep it. A non-causal operation receives it.                                        | executor                    |
| Strict                                | A wrong argument raises at construction with its name. Nothing is silently truncated, wrapped, ignored or skipped. Values align by axis name.                                               | `Domain`, `Var`             |
| Configurable _(changed)_              | Every object is built from `{"_target_": ...}` with plain data, `to_config` gives it back as standard JSON, shared expressions included, and it can be pickled.                             | `Component`                 |
| Scalable _(changed)_                  | Any range of examples is computed alone, so a dataset is indexed, streamed and sharded on any number of processes without repeating or holding examples.                                    | keyed noise                 |
| Few concepts _(changed)_              | Two things to implement: a `Law` (noise to values) and an `Op` (values to values). One object composes them: `Model`.                                                                       | review rule                 |
| Extensible with one or two methods    | A new operation implements `forward` and `infer`; a new law implements `noise` and `transform`, and `log_prob` if it has one. Sampling, checks, configuration and queries come for free.    | base classes                |
| Lazy optional libraries               | Only `plot` uses `matplotlib` and `numpy`. Data is a `torch.Tensor`, a number or a nested list.                                                                                             | integration test            |

Not guaranteed, and documented as such: identical values across releases; identical rounding across
devices and `torch` versions; full MPS support; the exclusive upper bound to the last bit; the
domain of an elementwise operation; and the safety of a configuration from an untrusted source.

## 2. What limits `main` today

`main` is healthy: 5,753 tests pass and 263 are skipped (`pytest tests`), and `ruff`, `ty` and the
3 `import-linter` contracts are clean **[verified]**. The limits below are in the design.

| #   | Area         | Today                                                                                                                                                                                                                                                            | Evidence       |
|-----|--------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------|
| F1  | Addressing   | `Normal().sample(1000, rng=1)` is not the start of `sample(2000, rng=1)`, and neither is `Normal(shape=(3,))` for 4 and 8 examples. `Normal(time=True)` and `Wiener` of length 20 are not the start of length 40.                                                | **[verified]** |
| F2  | Data         | To fix F1 for datasets, `data.Dataset` samples blocks: it has a cache, a `BlockSampler`, and `block_size` is part of the values. The endless stream names its batches by rank and worker, so the data changes with the number of processes.                      | **[reading]**  |
| F3  | Ground truth | 23 of the 49 datasets that can be built with default arguments (7 others need arguments and were not checked) have no `log_prob`. `Classification` is one: its features are `Lookup(...)(...) + Normal(...)`, which is not a `Law`.                              | **[verified]** |
| F4  | Ground truth | A `Mixture` and a `Scan` variable have no density.                                                                                                                                                                                                               | **[verified]** |
| F5  | Ground truth | The true probabilities are a method of 4 dataset classes. `update` or `do` returns a plain `Model`, and `bayes_accuracy` then raises `TypeError`, so a shifted dataset has no reference. There is no conditioning or posterior.                                  | **[verified]** |
| F6  | Composition  | `Model({"a": Model(...)})` raises `TypeError`.                                                                                                                                                                                                                   | **[verified]** |
| F7  | Expressions  | With `u = Uniform()`, `u - u` is not zero (documented, but a trap). `x > 0`, `x[0]` and `abs(x)` raise `TypeError`.                                                                                                                                              | **[verified]** |
| F8  | Execution    | `Expr` has `compute`, `compute_over_time`, `prepare` and `input_context`, and two walkers (`evaluate`, `compile_tree`). 6 `compute` methods only raise "computed with compute_over_time". `log_prob` detects randomness with a stream that raises when it draws. | **[reading]**  |
| F9  | Layering     | `temporal/scan.py` imports the private `_find_references` and `_sort_variables` of `core.model`, against `CLAUDE.md`.                                                                                                                                            | **[verified]** |
| F10 | Randomness   | An `Op` receives a stream. An operation with several outputs names its stream with `repr((op, inputs))`, so a change of a `repr` changes the values.                                                                                                             | **[reading]**  |
| F11 | Axes         | Only `time` is a variable axis. Graphs, in-context tables, panels and relational data need a fixed event shape and their own padding.                                                                                                                            | **[reading]**  |
| F12 | Datasets     | A dataset logic that the expressions cannot say is a custom `Op`: `datasets` defines 24 `forward` methods. The copy tasks draw the length of a sequence from the first column of a uniform value of the full length.                                             | **[reading]**  |
| F13 | Speed        | For `(64, 1000)`: `Wiener` 0.7 ms, `Markov` 6 ms, Ornstein-Uhlenbeck 17 ms, AR(2) 25 ms, `Garch` 26 ms, `Lorenz` (500 warmup steps) 97 ms.                                                                                                                       | **[verified]** |

What works and must not regress: path-named streams, noise then transform, `do` and `update`, the
checks at construction, the configuration format, the contract tests over every public class and the
lazy optional libraries.

## 3. Target architecture

```text
  Law (noise, transform, log_prob)         Op (forward, infer, inverse?)
                \                              /
                 +-------- Expr --------------+     Ref, Constant, Draw, Call, Scan
                              |
                            Model  { name: Expr | Model }
                              |  compile (once): checks, schema, names, order
                            Plan   flat list of nodes
                              |
        executor (sample)   density (log_prob)   inference (posterior)   rewrite (do, update)
                              |
                  datasets    priors    data    plot
```

### 3.1 Keyed noise: every value has an address

The noise of a law is a pure function of `(seed, path, example, step of each axis, element, draw)`.
It is computed with integer tensor operations by a counter-based generator (Threefry, which needs
only add, shift and xor), in one function of `core`:

```python
noise = keys.uniform(shape)  # keys: seed, path and example indices; no torch.Generator
```

```python
batch = model.sample(128, rng=0)
same = model.sample(index=range(64, 128), rng=0)  # equals batch[64:128]
```

What follows:

- F1 and F2 disappear. `data.Dataset.__getitems__(indices)` is `model.sample(index=indices)`. The
  block cache, `block_size`, `BlockSampler`, and the rank and worker names are removed.
- A law sampled by rejection draws attempt `k` of one element with the key `(..., k)`, so its result
  does not depend on the other elements. `RejectionLaw` can keep the noise under `do`.
- No `torch.Generator` inside the plan, so a plan is a pure tensor program that `torch.compile` can
  take.
- The cost: `startorch` owns the samplers that `torch` gives today (`Gamma`, `Poisson`, `Binomial`).
  This is the main maintenance cost of the design (decision D1).

A prototype (`splitmix64` mixing in `int64`, prefix property checked over examples and columns)
against `torch` on the CPU **[verified]**:

| Values of shape `(num, 32)` | `torch` | Keyed   |
|-----------------------------|---------|---------|
| uniform, `num` = 1,024      | 0.08 ms | 0.15 ms |
| uniform, `num` = 100,000    | 8.1 ms  | 15.9 ms |
| normal, `num` = 1,024       | 0.34 ms | 0.81 ms |
| normal, `num` = 100,000     | 31.4 ms | 22.8 ms |

The prototype has mean 0.4999 and variance 0.0833, and no visible correlation between two rows or two
columns over 2,000 values. This is **not** a proof of quality: step 4 needs the published test
vectors of Threefry and an external statistical battery. Equality between CPU and accelerators, the
tails of a normal made from a uniform, and `float64` on MPS were not checked.

### 3.2 Laws draw, operations do not

- `Op.forward(*inputs)` loses `stream`. An operation is a function.
- A stochastic operation becomes a short composition of laws and pure operations:

```python
def missing_values(value, prob):
    flags = laws.Bernoulli(prob=ops.FullLike(prob)(value))
    return ops.Where()(flags, float("nan"), value), flags
```

  Both outputs read the same `flags` object, so they are consistent by the rule "shared means
  equal". `num_outputs`, `key`, `stream_key` and the `outputs` branch of the streams are removed.
- `LabelNoise`, `Outliers`, `IrregularSampling` and the random parts of the dataset operations are
  written the same way.
- "Is this variable random?" is read from the plan, which removes the raising stream of `log_prob`.

### 3.3 One plan, one executor

`Model` compiles its expressions once into a flat list of nodes, each with its name, inputs, `Var`
and path. Sharing is the identity of the expression object; an anonymous node takes the name of its
first use. The executor is one loop over the list.

- `Expr` has two methods to describe itself (`infer`, `inputs`). `compute`, `compute_over_time`,
  `prepare`, `input_context`, `compile_tree` and `evaluate` are replaced by the loop.
- A nested model is inlined with its namespace (`"user/age"`), so nothing else has to know it.
- The step of a `Scan` is a `Model`, compiled by the same code (F9).
- `to_config` writes shared nodes once, by name.

```python
user = st.Model({"age": laws.Uniform(18.0, 80.0)})
user = user.update(income=laws.LogNormal(mean=0.02 * st.ref("age") + 9.0, std=0.3))
model = st.Model({"user": user, "buys": laws.Bernoulli(prob=ops.Sigmoid()("user/age"))})
```

Expressions get the missing operators: `<`, `<=`, `>`, `>=`, `abs`, `x[...]` on the event
dimensions. `==` keeps its Python meaning.

### 3.4 Named axes

`Var.time: bool` becomes `Var.axes: tuple[str, ...]`, and `length`, `min_length` and `mask` become
one argument:

```python
batch = model.sample(128, sizes={"time": 100}, rng=0)
padded = model.sample(128, sizes={"node": (5, 50)}, rng=0)  # adds "node_mask"
```

- Values align by axis name, then event shapes broadcast. A value without an axis is repeated.
- `Scan` runs over one named axis, `time` by default.
- Graphs use `node`, in-context tables `row`, panels `series`, relational data one axis per table.
  Their own padding code is removed (F11).
- Only laws, reductions and order operations (`Sum`, `Cumsum`, `Sort`) know about axes.

### 3.5 Querying the process

All queries are passes over the plan, so they work for every model, nested and updated ones
included.

```python
treated = model.do(x=1.0)  # kept
shifted = model.update(x=ops.Quantize(step=0.1)("x"))  # kept
log_density = model.log_prob(batch)  # of the observed and latent variables
probs = model.posterior("target", batch)  # exact, by enumeration of the categories
particles = model.condition({"y": y}, num_particles=10_000, rng=0)  # weighted samples
```

- **Densities.** An `Op` can declare `inverse` and `log_abs_det` for one input. A node with exactly
  one random input through such operations has a density, so `mean + std * noise` keeps it. A
  `Mixture` is a log-sum-exp over its components. A `Scan` whose state can be computed from the
  observed values sums the densities of its steps. This covers the causes of F3 and F4; datasets
  with latent continuous states still need `condition`.
- **Posterior.** For a variable with categories, evaluate the joint density for each category and
  normalize. It replaces the 4 `class_probabilities` methods and works after `update` (F5). It
  raises if another latent variable is not observed.
- **Condition.** Likelihood weighting on the observed variables, which returns values and weights.
  It is an estimate, and its effective sample size is returned.
- `bayes_accuracy(model, "target", observed=("feature",))` is then generic.

### 3.6 Recurrences and speed

`Scan` stays the one primitive for the past. With a pure step and keyed noise, `model.compile()`
can apply `torch.compile` to the step. This was **not measured**, so step 9 starts with a
measurement and is dropped if the gain is small. No closed-form special case is added for linear
recurrences.

**Measured for step 9** (CPU, macOS, torch 2.16.0, 256 examples of 500 steps, seconds per call of
`sample`; GPUs were not measured):

| Recurrence            | Eager | `inductor`, warm | `inductor`, first call | `aot_eager`, warm |
|-----------------------|-------|------------------|------------------------|-------------------|
| AR(1)                 | 0.013 | 0.019            | 20.0                   | 0.035             |
| AR(1), more operators | 0.019 | 0.028            | 10.5                   | 0.050             |

The compiled step is slower, so `Model` has no `compile` method.

### 3.7 Data

```python
train = data.Dataset(model, num_examples=1_000_000, seed=1, split="train")
endless = data.IterableDataset(model, batch_size=256, seed=1, device="cuda")
data.write_shards(train, path, shard_size=10_000, num_workers=8)
```

Every class reads a range of indices. The stream of `k` processes gives the same examples as one
process, in an order that depends on `k`. A restart is the index of the next example.

### 3.8 Priors

A prior stays "a distribution over models". It becomes a model itself where it can: the structure
is drawn from a seed, and the numbers (weights, coefficients, noise levels) are latent variables of
the model, so a task returns its ground truth with `keep="all"` and a batch can mix many tasks
without one Python object per task. A prior with a random structure (`CausalGraphPrior`) keeps
`sample(seed=...)`.

### 3.9 Layout

```text
startorch/
  core/       Component, Expr, Law, Op, Model, Plan, Var, Keys, executor
  laws/       one module per law
  ops/        pure operations
  processes/  Scan and the recurrences (today temporal/)
  queries/    log_prob, posterior, condition, rewrites
  datasets/   tabular/, sequence/, timeseries/, events/, causal/, graphs/, relational/
  priors/     distributions over models
  data/       Dataset, IterableDataset, write_shards
  plot/       matplotlib, and the graph of a model as text
  utils/      device, domain, mask, tensor, validation
```

Layers, from the top: `data | priors | plot`, `datasets`, `processes`, `queries`, `laws | ops`,
`core`, `utils`.

## 4. Public API after the change

| Today                                  | After                                          |
|----------------------------------------|------------------------------------------------|
| `sample(n, length=L, min_length=m)`    | `sample(n, sizes={"time": (m, L)}, index=...)` |
| batch key `mask`                       | `<axis>_mask`                                  |
| `Var.time`                             | `Var.axes`                                     |
| `Op.forward(*inputs, stream=...)`      | `Op.forward(*inputs)`                          |
| `op(x, key=...)`, tuple of `Apply`     | functions that return several expressions      |
| `Apply`, `compile_tree`, `evaluate`    | `Call`, `Draw`, `Plan`                         |
| `dataset.class_probabilities(feature)` | `model.posterior("target", batch)`             |
| `block_size`, `BlockSampler`           | removed                                        |
| `temporal`                             | `processes`                                    |
| values of a seed, saved configurations | all change once, no converter                  |

`Model`, `do`, `update`, `keep`, `log_prob`, the law names, the dataset names, the `_target_` format
and the optional `plot` package stay.

## 5. New generators and functionalities

Each item is one pull request after its prerequisite. A short composition of existing pieces is a
documented recipe, not a class. Priority 1 uses only what exists after step 3; priority 2 needs named
axes or queries; priority 3 is larger and should be confirmed by a user need.

| Priority | Family      | Add                                                                                                                                            |
|----------|-------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| 1        | Laws        | `Logistic`, `Gumbel`, `SkewNormal`, generalized extreme value, `Multinomial`, `BetaBinomial`, LKJ correlation, `Empirical` (bootstrap a table) |
| 1        | Processes   | hidden Markov and switching linear models, long memory (fractional noise, ARFIMA), cointegrated series, Lévy-stable walks                      |
| 1        | Time series | intermittent demand, calendar seasonality with holidays and promotions, labelled anomalies (spike, level shift, drift, sensor stuck)           |
| 1        | Tasks       | sparse parity, addition with carry, state tracking, associative recall with distractors, compositional train/test splits                       |
| 1        | Corruptions | missingness completely at random, at random and not at random; class-conditional label noise                                                   |
| 2        | Relational  | tables with foreign keys (users, items, events), with the true latent factors                                                                  |
| 2        | Interaction | recommender logs with exposure bias, click-stream sessions, marked event logs                                                                  |
| 2        | Graphs      | epidemics and diffusion on a graph, message-passing structural causal models                                                                   |
| 2        | Decision    | bandits, random Markov decision processes and grid worlds as trajectories with optimal actions (in-context reinforcement learning)             |
| 2        | Causal      | selection bias and collider bias through `condition`, panel data with staggered treatment, mediation                                           |
| 2        | Priors      | tabular prior with mixed types and missing values, kernel-grammar Gaussian process prior, hierarchical panel prior, decision process prior     |
| 2        | Evaluation  | oracle log score and CRPS, true treatment effects, severity ladders of shift                                                                   |
| 3        | Learning    | `Param` expressions with gradients, to fit a model to real data by maximizing `log_prob`                                                       |
| 3        | Physics     | random ordinary and partial differential equations, as tasks for operator learning                                                             |
| 3        | Tooling     | `python -m startorch config.json` to write shards, and a recipe to export them to Parquet                                                      |

## 6. Maintainability

- One law is one module and one test module. One operation is a pure function with a contract test.
- One walker over one structure: a new rule (an axis, a check, a query) is written once.
- Removed public concepts: `compute_over_time`, `prepare`, `input_context`, `compile_tree`,
  `num_outputs`, `key`, `block_size`, `BlockSampler`, `class_probabilities`, the stochastic
  operations, the `time` and `length` special case.
- Added: `Plan` (private), `Keys`, axis names, `posterior`, `condition`.
- The one real addition of code is the keyed samplers. The size of the result is not claimed.

## 7. Decisions for the maintainers

The design assumes each recommendation.

| #  | Decision                           | Recommendation                                                                   | Alternative and its cost                                                                                |
|----|------------------------------------|----------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------|
| D1 | Keyed noise or `torch.Generator`   | **Keyed**, if the gate of step 4 holds. It gives F1, F2, device and compile.     | Generators with fixed blocks: no new samplers, but `sample` still depends on `num_examples` and length. |
| D2 | Rejection laws with keyed noise    | **Own the samplers** (Marsaglia-Tsang, transformed rejection).                   | Keep `torch` samplers for these laws only: they are not addressable, and the property has exceptions.   |
| D3 | One expression object is one value | **Yes.** `u - u` is zero, and multi-output operations are no longer special.     | Keep the copies: safe against accidental sharing, but sharing needs a name.                             |
| D4 | Named axes                         | **Yes**, names only; sizes are given at `sample`.                                | Keep `time`: less work, and each new structured dataset pads itself.                                    |
| D5 | Own engine or a PPL (Pyro, ...)    | **Own.** Forward sampling, densities, enumeration and likelihood weighting only. | A PPL: general inference, a large dependency and another model of randomness.                           |
| D6 | Gradients and fitting              | **Later** (priority 3). Do not block them: do not detach in new code.            | In scope now: `Model` becomes an `nn.Module`, and "Pure" needs an exception.                            |
| D7 | Batch type                         | **Keep `dict`.**                                                                 | `TensorDict`: a new dependency for little gain.                                                         |
| D8 | Order with the release             | **Steps 1 to 6 before `0.3.0`**: all values and the main API change once.        | Release first: users break twice.                                                                       |
| D9 | `sequence.Cache` (PR 1043)         | **Close.** It is stateful and targets a removed API.                             | Exceptions to "Pure" and "Reproducible".                                                                |

## 8. Changes to reach the target state

One branch and one pull request per step, stacked. `main` works after each step.

| Step | Branch                          | Change                                                                                 | Fixes  | PR |
|------|---------------------------------|----------------------------------------------------------------------------------------|--------|----|
| 1    | `refactor/share-graph-helpers`  | Public graph helpers in `core`, used by `Model` and `Scan`.                            | F9     | 1248|
| 2    | `feat/add-expression-operators` | Comparisons, `abs` and indexing.                                                       | F7     | 1249|
| 3    | `refactor/add-plan-executor`    | `Plan`, one executor, shared objects, nested models, `to_config` of shared nodes.      | F6, F8 | 1250|
| 4    | `feat/add-keyed-noise`          | `Keys`, every law and sampler on keys, `sample(index=...)`. Starts with the gate.      | F1     | 1253|
| 5    | `refactor/make-ops-pure`        | `Op.forward` without stream; corruptions and dataset operations as compositions.       | F10    | 1252|
| 6    | `refactor/simplify-data`        | Datasets read indices; remove blocks and `BlockSampler`; parallel `write_shards`.      | F2     | 1254|
| 7    | `feat/add-named-axes`           | `Var.axes`, `sizes`, masks; graphs and in-context datasets on axes; rename `temporal`. | F11    | 1255, 1257, 1258 |
| 8a   | `feat/add-densities`            | Invertible operations, mixtures and observed recurrences.                              | F3, F4 | 1256 (mixtures), 1260 (transformations) |
| 8b   | `feat/add-posterior`            | `posterior`, `condition`, generic `bayes_accuracy`.                                    | F5     | 1261   |
| 9    | `perf/compile-scan-step`        | Dropped after the measurement: `torch.compile` does not pay (see 3.6).                 | F13    | 1262 |
| 10   | `refactor/simplify-datasets`    | Replace the custom operations that axes and operators make useless.                    | F12    | 1263 |
| 11   | `docs/update-user-guide`        | Properties of section 1, guides, references, README, notebooks.                        |        | 1264 |
| 12+  | `feat/add-<item>`               | The items of section 5, by priority.                                                   |        | 1265 to 1281, 1284 |

Priority 1 of section 5 is in 1265 to 1281 and 1284 (compositional train/test splits). Addition with
carry was already covered by `Arithmetic`. Of priority 2, the relational
tables are in 1285. Recommender logs with exposure bias are in 1286. Click-stream sessions and marked event logs are recipes, in 1287. Epidemics, diffusion and message-passing causal models on graphs are in 1289. The decision datasets are in 1290. The staggered adoption, mediation and selection bias are in 1291. The priors are in 1292. The evaluation items are in 1293. Priority 3 is not started.

Steps 1 and 2 are worth doing even if the rest is rejected. A density for `Mixture` (part of 8a) is
also independent. Step 11 is not a reason to leave the docs wrong before it: each step updates the
pages that it changes.

## 9. Tests and gates

The rules of `CLAUDE.md` apply. Each property gets a **contract test over every public class**, found
by walking the packages, as today.

- **Addressing**: `sample(index=range(a, b))` equals the slice of `sample(b)`; a longer axis keeps
  the noise of the shorter one.
- **Sharing and composition**: a shared object gives one value; a nested model gives the values of
  the flat one with the same paths.
- **Noise quality** (step 4): the test vectors of Threefry, moments and correlations across
  examples, steps, paths and seeds in `tests/integration`, and one run of an external battery
  recorded in the pull request.
- **Samplers**: moments, quantiles and a goodness-of-fit test against `torch.distributions`.
- **Densities**: against `torch.distributions` or a closed form; `posterior` against the
  `class_probabilities` that it replaces, before they are removed.
- **Speed gate** (steps 3, 4, 5 and 7): the benchmarks against `main`. Step 3 must not be slower.
  Step 4 may be at most 2 times slower on a batch of `(1024, 32)`, about what the prototype measured
  for a uniform; the normal law was 2.4 times slower there and needs a better transform than `ndtri`
  or an explicit acceptance.
- **Gates**: `ruff`, `ty`, `import-linter`, doctests and coverage.

## 10. Not covered

- General inference (MCMC, variational inference) and fitting models to data before priority 3.
- Images, audio and natural language.
- Multi-table output formats other than a `dict` of tensors.
- CUDA, Windows, free-threaded Python and `torch.compile` were not checked. CI and the release
  process were not reviewed.
