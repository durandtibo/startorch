# `startorch`: target state and the changes to reach it

`startorch` should be a library where a user **describes a data-generating process once** and then
samples it, intervenes on it, evaluates it and streams it. This document gives the **properties**
the package must have, what differs today on `main` (`4c197d46`), the target design, the new
generators and functionalities, and the changes to make.

It replaces the previous version, whose nine steps are merged (pull requests 1160 to 1169). That
redesign gave path-based random streams, described data (`Field`), one graph and no transformers.
What limits the package now is the base abstraction: **a generator fills a shape**.

- One `size` tuple mixes examples, time and features. The classes then guess which is which
  (`min_ndim`, `max_ndim`, `time: bool | None`, `keep_time`, `Shaped`).
- A parameter of a law cannot depend on another variable.
- A value cannot depend on the previous time step, so every process is a hand-written loop.
- The process that made a batch cannot be queried: no intervention, no likelihood.

The design below is: **a model is a graph of named random variables; a variable is an expression;
time is an axis of the model, not a part of the size.**

Items marked **[verified]** were reproduced with throw-away scripts (Python 3.14.11, torch 2.16.0,
coola 2.0.1, Apple M1, CPU); **[reading]** comes from the code. Nothing in `src`, `tests` or the
user guide is changed by this document.

## Constraints

1. **Simple and easy to maintain.** A rule is enforced in one place. The redesign has to remove
   more public concepts than it adds.
2. **Breaking changes are accepted.** `0.3.0` is not released and the API is not stable. No alias
   and no deprecation period. The future state matters more than the past one.
3. **No new dependency**: `torch`, `coola`, `batchtensor` and `typing-extensions`, with
   `matplotlib` and `numpy` optional.
4. **No slowdown** of the generation of a batch.

## 1. Properties of the package

_(new)_ is not in [the user guide](../docs/docs/guide/properties.md) today, _(changed)_ replaces or
extends a statement of the guide. The others are kept.

| Property                               | Statement                                                                                                                                                                                                    | Enforced by                     |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------- |
| Declared shape _(changed)_             | A value is `(num_examples, *event)`, or `(num_examples, length, *event)` if it has a time axis. The caller gives `num_examples` and `length`; the object declares `event`. Any of them can be 0.             | `Expr.sample`                   |
| Batch-independent                      | No object fixes a number of examples or a length, except stored data, which bounds them.                                                                                                                     | contract tests                  |
| Fully described _(changed)_            | Before any sampling, a model gives for each variable its kind, event shape, time axis and number of categories. There is no "unknown" shape or time axis.                                                    | `Schema`                        |
| Checked at construction _(changed)_    | A missing name, a cycle, a wrong kind, event shape, number of categories or time axis raises when the model is built.                                                                                        | `Model`                         |
| Everything is an expression _(new)_    | Every parameter of a law and every input of an operation accepts a number, a tensor, the name of a variable or another expression, when the domain allows it.                                                | `Expr`                          |
| Stable under composition               | The values of a variable depend only on the seed, its path of names and the values of what it reads. Adding, removing or reordering other variables does not change them.                                    | `Stream`                        |
| Reproducible                           | Randomness comes only from `rng`. The same seed, sizes, release, `torch` version and device give the same values. A saved dataset records these versions.                                                    | `Stream`, golden tests          |
| Counterfactual-consistent _(new)_      | With the same `rng`, a model and its intervention share the noise of every variable. For a law written as noise then transform, only the effect of the intervention changes.                                 | `Law.noise`, `Law.transform`    |
| Causal in time _(new)_                 | In a recurrence, a value depends only on the noise of its step and of the earlier steps.                                                                                                                     | `Scan`, contract test           |
| Independent weights                    | Two objects with random weights are independent unless they are given the same `seed`, which is required.                                                                                                    | `seed` is required              |
| Pure                                   | No call changes an object, its arguments or its input. No object is stateful (the block cache of a dataset excepted), and there is no mutable global registry. A returned tensor belongs to the caller.      | contract tests                  |
| One device rule                        | Values are on `device`, else on the device of a `torch.Generator`, else on the default device. An operation keeps the device of its inputs.                                                                  | `Expr.sample`                   |
| Predictable dtype                      | Floating values have `torch.get_default_dtype()`; categories, states and tokens are `int64`; the dtype never depends on the draws.                                                                           | `Schema`, contract tests        |
| Correct                                | A law returns samples of the documented law within its bounds, and its `log_prob` agrees with them. A dataset matches its definition. A process that diverges raises.                                        | law and dataset tests           |
| One padding rule _(changed)_           | Sequences of variable length are padded at the end. The model creates the `mask`; no other object has to keep it. A non-causal operation receives it.                                                        | `Model.sample`                  |
| Strict                                 | A wrong argument raises at construction with its name. Nothing is silently truncated, wrapped, ignored or skipped. Value and event dimensions align by the rule of section 3.3, never by accident.           | `Domain`, `coola.validation`    |
| Configurable                           | Every object is built from `{"_target_": ...}` with plain data, and `to_config` gives it back as standard JSON.                                                                                              | `Component`                     |
| Scalable _(changed)_                   | A dataset can be indexed or streamed without end, on any device and across workers and processes, without repeating or holding examples.                                                                     | `data`, benchmarks              |
| Few concepts _(changed)_               | **Two** things to implement: a `Law` (noise to values) and an `Op` (values to values). **One** object composes them: `Model`.                                                                                | review rule, layering contracts |
| Extensible with one or two methods     | A new op implements `forward` and `infer`; a new law implements `noise` and `transform`, and `log_prob` if it has one. Sampling, checks, `repr`, configuration, recurrences and interventions come for free. | the base classes                |
| Lazy optional libraries, PyTorch first | Only `plot` uses `matplotlib` and `numpy`. Data is a `torch.Tensor`, a number or a nested list. A helper of `coola` is used, not rewritten.                                                                  | integration test, review rule   |

Not guaranteed, and documented as such: identical values across releases, `torch` versions or
devices; an example that does not depend on `num_examples` (use a dataset for that); exact
counterfactuals for laws sampled by rejection; full MPS support; and safety of a configuration from
an untrusted source.

## 2. What differs today

`main` is healthy: 5,881 tests pass and 556 are skipped, and `ruff`, `ty` and the 3
`import-linter` contracts are clean **[verified]**. The limits below are in the design.

| #   | Area         | Today                                                                                                                                                                                                        | Evidence       |
| --- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------- |
| F1  | Shape        | `Graph({"x": Normal(), "y": Node(["x"], Affine(1, 1, seed=1))})` with `size=(4,)` gives `x` of shape `(4,)` and `y` of shape `(4, 1)`. The graph adds and removes the feature dimension by comparing shapes. | **[verified]** |
| F2  | Shape (bug)  | `Map(Exp(), [Shaped(Normal(), 3)])` is built, then raises "The operation changed the shape: expected (4,) but received (4, 3)" at generation.                                                                | **[verified]** |
| F3  | Conditional  | `Normal(mean="m")` raises `TypeError`. Only `SampleExponential` and `SamplePoisson` draw a law whose parameter is another key, so two laws are written twice and the others are not conditional.             | **[verified]** |
| F4  | Time         | A node that reads itself is a cycle. AR, ARMA, GARCH, OU, Hawkes, logistic, Lorenz, VAR, Markov, n-gram and parentheses each have their own loop over time.                                                  | **[verified]** |
| F5  | Description  | `Classification(num_classes=3).spec["target"]` is `int` with shape `()`: a model cannot be sized from the description. `shape=None` and `time=None` disable checks.                                          | **[verified]** |
| F6  | Padding      | The mask is handled in `Graph`, `Merge`, `Periodic`, `Cat`, `Sort` and `BlockMissing`, each with its own rule.                                                                                               | **[reading]**  |
| F7  | Ground truth | There is no likelihood and no intervention operator. Latent variables of a dataset class (the centers of `Classification`) cannot be returned.                                                               | **[reading]**  |
| F8  | Maintenance  | A law is spread over `random/kernels.py`, `random/functions.py`, `random/domains.py` and a class of `tensor`, about 4,700 lines for `random` and `tensor`.                                                   | **[reading]**  |
| F9  | Scale        | `startorch.data` has only a map-style dataset, generated on the CPU. There is no stream without end, no split and no sharding by process.                                                                    | **[reading]**  |
| F10 | Speed        | For `(64, 1000)`: `Wiener` 0.8 ms, `Markov` 6.6 ms, `OrnsteinUhlenbeck` 7.7 ms, `Garch` 11 ms, `HawkesProcess` 25 ms.                                                                                        | **[verified]** |

What works and must not regress: the path streams (the noise of a node is kept when a parent
changes **[verified]**), the configuration format, the checks at construction, the block datasets
and the lazy optional libraries.

## 3. Target architecture

```text
  Law (noise, transform, log_prob)      Op (forward, infer)
              \                           /
               +-------- Expr -----------+      Ref, Constant, Data, Scan
                           |
                        Model  { name: Expr }  --> schema, sample, do, update, log_prob
                        /  |  \
                datasets  priors  data (Dataset, IterableDataset, shards)
```

### 3.1 Expressions and models

An `Expr` is a value for each example. `sample` is defined once, on `Expr`: a lone expression gives
a tensor, a `Model` gives a `dict` of tensors.

```python
import startorch as st
from startorch import laws, ops

laws.Normal(shape=(8,)).sample(128, rng=0)  # tensor (128, 8)

model = st.Model(
    {
        "x": laws.Normal(shape=(8,)),
        "h": ops.Affine(8, 1, seed=1)("x"),
        "scale": ops.Softplus()("h"),
        "y": laws.Normal(mean="h", std="scale"),  # conditional and heteroscedastic
        "label": laws.Bernoulli(prob=ops.Sigmoid()("y")),
    },
    outputs=["x", "label"],  # None keeps every variable
)
batch = model.sample(128, rng=0)  # {"x": (128, 8), "label": (128, 1)}
```

- A string is a reference to a variable. A number or a tensor is a constant.
- Calling an `Op` on expressions gives an expression. `+ - * / ** @` are short for the arithmetic
  ops.
- An anonymous expression takes the stream of its variable and of its argument name, so
  `laws.Normal(mean=laws.Uniform(-1, 1))` needs no name.
- `Graph`, `Node`, `Map`, `noise=`, `Shaped`, `Full`, `Vanilla`, `SampleExponential` and
  `SamplePoisson` disappear: they are all cases of this.

### 3.2 Laws are noise then transform

```python
class Normal(Law):
    def __init__(self, mean=0.0, std=1.0, *, shape=None, time=False): ...
    def noise(self, shape, generator, device):
        return torch.randn(shape, generator=generator, device=device)

    def transform(self, noise, mean, std):
        return mean + std * noise

    def log_prob(self, value, mean, std): ...
```

- One class holds the sampling, the parameter domains and the likelihood of a law. The `random`
  and `tensor` packages become one `laws` package.
- Truncation is one wrapper, `laws.Truncated(law, low, high)`, instead of `min_value` and
  `max_value` on every class.
- Uniform, Normal, LogNormal, Exponential, Laplace, Cauchy, Weibull, Pareto, Bernoulli and
  Categorical can be written as noise then transform. Gamma, Beta, Student t, Poisson and Binomial
  use rejection sampling: they override `sample` and are not exactly counterfactual-consistent.
- `log_prob` uses `torch.distributions` where it has the law.

### 3.3 Shape, time and categories

`Schema` replaces `Field`:

```python
@dataclass(frozen=True)
class Var:
    kind: Literal["float", "int", "bool"]
    shape: tuple[int, ...]  # event shape
    time: bool
    categories: int | None = None  # for class labels, states and tokens
```

- `sample(num_examples, *, length=None, min_length=None, rng=None, device=None)`. `length` is
  required if, and only if, a variable has a time axis.
- Values align on the leading dimensions by name: examples with examples, time with time. A static
  value used with a temporal one is repeated over time. The event shapes broadcast. PyTorch
  broadcasting alone is not enough: the prototype of section 7 failed on it.
- A law declares `shape`, or takes the broadcast of the event shapes of its parameters. `time=True`
  draws one value per step.
- `min_length` draws a length per example, adds `mask` and zeroes the padding. It replaces
  `VariableLength`.

### 3.4 Recurrences: `Scan`

One primitive for every dependency on the past. In a step, `prev(name)` is the value of the
previous step, and `lags(name, p)` the last `p` values.

```python
from startorch.temporal import Scan, prev

garch = Scan(
    init={"var": 1.0, "value": 0.0},
    step={
        "var": 0.1 + 0.1 * prev("value") ** 2 + 0.8 * prev("var"),
        "value": ops.Sqrt()("var") * laws.Normal(),
    },
    output="value",
    warmup=100,
)
garch.sample(64, length=1000, rng=0)
```

- Each law of a step draws inside the loop from its own `torch.Generator`, which the steps share.
  This gives causality, counterfactuals and no stream per step.
- AR, ARMA, GARCH, OU, logistic, Lorenz, VAR, Markov, Hawkes, n-gram and any user state-space model
  become short factories over `Scan`. The public names stay.
- A recurrence is not faster than a hand-written loop (section 7). `torch.compile` of the step is a
  later option, not part of this plan.

### 3.5 Querying the process

A model is immutable; each method returns a new model or a value.

```python
treated = model.do(x=1.0)  # intervention: x no longer depends on its parents
noisy = model.update(x=ops.Quantize(step=0.1)("x"))  # "x" reads the previous value
factual = model.sample(256, rng=7)
counterfactual = treated.sample(256, rng=7)  # same noise, other x
nll = -model.log_prob(factual_all)  # factual_all = model.sample(..., keep="all")
```

- `update` replaces the overwrite rule of `Graph`, and covers corruptions, distribution shifts
  (covariate, label, concept) and drift. An op with several outputs, such as `MissingValues` and its
  flags, gives a tuple of expressions.
- `do` and a shared `rng` give paired data for causal inference, with the true effect.
- `log_prob` needs the values of all random variables; it raises if one is missing or a law has no
  density. It gives the Bayes-optimal reference of a benchmark.
- `keep="all"` returns the latent variables, so a dataset exposes its ground truth.

### 3.6 Combinators that stay

| Today              | After                                    | Note                                        |
| ------------------ | ---------------------------------------- | ------------------------------------------- |
| `compose.Choice`   | `laws.Mixture(components, weights)`      | can return the component index              |
| `compose.Periodic` | `temporal.Periodic(expr, period)`        |                                             |
| `compose.Cat`      | `temporal.Segments(exprs, changepoints)` | also gives the segment labels               |
| `compose.Merge`    | `temporal.Interleave(models, by="time")` | produces a mask and never reads a wrong one |

### 3.7 Datasets and streaming

```python
train = data.Dataset(model, num_examples=1_000_000, seed=1, split="train")
endless = data.IterableDataset(model, batch_size=256, seed=1, device="cuda")
```

- `split` is a name of the seed path, so splits never share a block.
- The iterable dataset takes its stream from `(seed, split, rank, worker, batch)`, so it never
  repeats between processes and can restart from a batch index.
- The block format, `BlockSampler` and `write_shards` are kept.

### 3.8 Priors: distributions over models

A prior samples a **model**, for in-context learning, meta-learning and the pre-training of
tabular or time series foundation models.

```python
prior = priors.CausalGraphPrior(num_features=(5, 50), max_parents=3)
task = prior.sample(seed=12)  # a Model, which can be saved with to_config
table = task.sample(1024, rng=0)
```

`priors` has a causal-graph prior, a time series prior (trend, seasonality, recurrence, noise) and
`sample_recipe` for a user template. A prior is a `Component` with one method.

### 3.9 Layout and layering

```text
startorch/
  core/      Component, Expr, Law, Op, Model, Schema, Stream
  laws/      one module per law: sampling, domain, likelihood
  ops/       arithmetic, elementwise, matrix, models, corruptions, time
  temporal/  Scan, processes, Periodic, Segments, Interleave
  datasets/  tabular/, sequence/, timeseries/, events/, causal/, graphs/
  priors/    distributions over models
  data/      Dataset, IterableDataset, BlockSampler, write_shards
  plot/      matplotlib
  utils/     device, domain, mask, tensor, validation
```

Layers, from the top: `data | priors | plot`, `datasets`, `temporal`, `laws | ops`, `core`,
`utils`. A dataset is a subclass of `Model`, so its `repr` and configuration stay short.

## 4. Public API after the change

| Today                                     | After                                               |
| ----------------------------------------- | --------------------------------------------------- |
| `generator.generate(size, rng=...)`       | `expr.sample(num_examples, length=..., rng=...)`    |
| `Generator`                               | `Expr` (use), `Law` or `Op` (extend)                |
| `Field`, `spec`, `keys`                   | `Var`, `schema`                                     |
| `compose.Graph`, `compose.Node`           | `Model`                                             |
| `tensor.*`, `random.*`                    | `laws.*`; the functional API of `random` is removed |
| `min_value`, `max_value`                  | `laws.Truncated`                                    |
| `sequence.*`                              | `temporal.*`                                        |
| `example.tabular`, `.task`, `.timeseries` | `datasets.tabular`, `.sequence`, `.timeseries`      |
| `data.BlockDataset`                       | `data.Dataset`                                      |
| saved configurations, values of a seed    | all change once, no converter                       |

`Component`, the configuration format, `Stream`, `seed` for weights, the `mask` convention, the key
names of the datasets and `plot` stay.

## 5. New generators and functionalities

Each item is one pull request after section 8. An item that is a short composition is a documented
recipe, not a class.

| Family         | Add                                                                                                                                            |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Laws           | `Mixture`, `Truncated`, `Categorical`, `ZeroInflated`, `VonMises`, `Zipf`, `InverseGamma`, `GaussianCopula`, `GaussianProcess` (kernels)       |
| Processes      | SDE (Euler-Maruyama) with GBM, CIR, Heston and jump-diffusion recipes; regime switching; linear Gaussian state space with the true states      |
| Dynamics       | Lotka-Volterra, SIR, Mackey-Glass, double pendulum, queues and inventory                                                                       |
| Events         | renewal and marked multivariate Hawkes processes, competing risks, irregular sampling of any series                                            |
| Tabular        | mixed numerical and categorical tables, high-cardinality features, imbalanced and hierarchical data                                            |
| Causal         | treatment effect and uplift with the true effect, confounders, instruments, sensitive attributes for fairness studies                          |
| Shift          | covariate, label and concept shift and drift of any dataset, as pairs of models made with `update`                                             |
| Sequence tasks | modular arithmetic, induction heads, palindromes, regular and context-free grammars, stack operations, multi-hop recall, in-context regression |
| Graphs         | Erdős-Rényi, stochastic block and preferential attachment models with node features, as padded adjacency matrices                              |
| Evaluation     | `log_prob`, Bayes-optimal accuracy of the classification datasets, dataset cards from `schema` and `to_config`                                 |

Status of the items:

| Family         | Item                                                   | PR    |
| -------------- | ------------------------------------------------------ | ----- |
| Laws           | `ZeroInflated`                                         | #1188 |
| Laws           | `VonMises`                                             | #1189 |
| Laws           | `Zipf`                                                 | #1190 |
| Laws           | `InverseGamma`                                         | #1192 |
| Laws           | `GaussianCopula`                                       | #1193 |
| Laws           | `GaussianProcess` and its kernels                      | #1194 |
| Processes      | SDE, GBM, CIR, Heston, jump-diffusion                  | #1195 |
| Processes      | regime switching                                       | #1196 |
| Processes      | linear Gaussian state space                            | #1197 |
| Dynamics       | Lotka-Volterra and SIR                                 | #1198 |
| Dynamics       | Mackey-Glass                                           | #1199 |
| Dynamics       | double pendulum                                        | #1200 |
| Dynamics       | queues and inventory                                   | #1201 |
| Events         | renewal processes                                      | #1202 |
| Events         | marked multivariate Hawkes process                     | #1203 |
| Events         | competing risks                                        | #1204 |
| Events         | irregular sampling of a series                         | #1205 |
| Tabular        | mixed numerical and categorical tables                 | #1206 |
| Tabular        | high-cardinality features                              | #1207 |
| Tabular        | imbalanced data                                        | #1208 |
| Tabular        | hierarchical data                                      | #1209 |
| Causal         | treatment effect, uplift, confounders                  | #1210 |
| Causal         | instruments                                            | #1211 |
| Causal         | sensitive attributes                                   | #1212 |
| Shift          | shift and drift, as pairs of models                    | #1213 |
| Sequence tasks | modular arithmetic                                     | #1214 |
| Sequence tasks | induction heads                                        | #1215 |
| Sequence tasks | palindromes                                            | #1216 |
| Sequence tasks | regular grammars                                       | #1217 |
| Sequence tasks | context-free grammars                                  | #1218 |
| Sequence tasks | stack operations                                       | #1219 |
| Sequence tasks | multi-hop recall                                       | #1220 |
| Sequence tasks | in-context regression                                  | #1221 |
| Graphs         | Erdős-Rényi, stochastic block, preferential attachment | #1222 |
| Evaluation     | Bayes-optimal accuracy                                 | #1223 |
| Evaluation     | dataset cards                                          | #1224 |

## 6. Maintainability

- One law is one module and one test module.
- A process is a `Scan` and a test against its closed-form moments, not a loop to review.
- Removed public concepts: `Graph`, `Node`, `Map`, `Full`, `Shaped`, `Vanilla`, `Choice`,
  `VariableLength`, `Field`, `min_ndim`, `max_ndim`, the sampling ops and the `random` functions.
  Added: `Expr`, `Model`, `Scan`, `Law`.
- The size of the result was not estimated by a port and is not claimed here.

## 7. Evidence: a prototype

A 60-line prototype of expressions, a model and a scan **[verified]**:

| Check                                                                | Result                                               |
| -------------------------------------------------------------------- | ---------------------------------------------------- |
| a law reads its mean and its standard deviation from other variables | yes                                                  |
| an intervention on a parent keeps the noise of the child             | yes                                                  |
| PyTorch broadcasting aligns parameters `(4, 3)` with examples `(4,)` | **no**, it raises: the rule of section 3.3 is needed |
| Ornstein-Uhlenbeck `(64, 1000)`, scan with noise drawn before        | 8.0 to 8.2 ms                                        |
| the same, `sequence.OrnsteinUhlenbeck` of `main`                     | 7.4 ms                                               |

Measured on the implementation of `Scan` (step 6), for `(64, 1000)`: Ornstein-Uhlenbeck 19 ms
against 7.5 ms for `sequence.OrnsteinUhlenbeck`, GARCH 26 ms against 11 ms for `sequence.Garch`. The
"no slowdown" constraint is **not met** for recurrences; step 7 has to decide whether this is
acceptable or whether the step has to be compiled.

Measured after the port (step 7), for `(64, 1000)`, new against old: AR(2) 24 / 12 ms, ARMA(2, 1)
44 / 14 ms, GARCH 27 / 11 ms, logistic 12 / 7 ms, Ornstein-Uhlenbeck 17 / 7 ms, Hawkes 52 / 24 ms,
Markov 6.5 / 6.4 ms, Poisson, Wiener and coloured noise unchanged. The recurrences over `Scan` are
kept: they are 2 to 3 times slower and much simpler to read. `Markov` has its own loop, because
over `Scan` it was 11 times slower. Compiling the step stays an option before `sequence` is removed.

The prototype does not prototype the schema, `log_prob`, configurations, a law sampled by rejection,
MPS or CUDA. The expression tree adds overhead in each step, so step 6 has a benchmark gate.

## 8. Changes to reach the target state

One branch and one pull request per step, stacked. The new packages are built beside the old ones,
which are removed once nothing uses them, so `main` works after each step.

| Step | Branch                                        | Change                                                                   | Fixes  | PR    |
| ---- | --------------------------------------------- | ------------------------------------------------------------------------ | ------ | ----- |
| 1    | `bugfix/fix-map-event-shape`                  | `Map` of generators with a feature shape. Stands alone.                  | F2     | #1171 |
| 2    | `feat/add-expressions`                        | `Expr`, `Law`, `Model`, `Var`, `Schema`; Uniform, Normal, Categorical.   | F1, F3 | #1172 |
| 3    | `feat/port-laws`                              | All laws with domains and `log_prob`; `Truncated`, `Mixture`.            | F8     | #1173 |
| 4    | `feat/port-ops`                               | Ops as expressions, operators, event shapes in `infer`.                  | F5     | #1174 |
| 5    | `feat/add-lengths`                            | `length`, `min_length`, the mask rule.                                   | F6     | #1176 |
| 6    | `feat/add-scan`                               | `Scan`, `prev`, `lags`; benchmark against the current processes.         | F4     | #1177 |
| 7    | `refactor/port-processes`                     | `temporal` over `Scan`, `Periodic`, `Segments`, `Interleave`.            | F4     | #1178 |
| 8a   | `refactor/port-datasets`                      | `datasets.tabular` as models.                                            | F5     | #1179 |
| 8b   | `refactor/port-sequences`                     | `datasets.sequence` and `datasets.timeseries` as models.                 | F5     | #1180 |
| 8c   | `refactor/remove-generators`                  | Remove `example`, `tensor`, `random`, `sequence`, `compose` and `Field`. | F5, F8 | #1181 |
| 9    | `feat/add-model-queries`                      | `do`, `update`, `keep`, `log_prob`.                                      | F7     | #1182 |
| 10   | `feat/add-streaming-data`                     | Splits, `IterableDataset`, device.                                       | F9     | #1183 |
| 11   | `docs/rewrite-user-guide`                     | Properties, guides, recipes, references, README, notebooks.              |        | #1184 |
| 12   | `feat/add-priors`                             | `priors`.                                                                |        | #1185 |
| 13   | `docs/remove-roadmap`                         | Move the lasting rules of `roadmap.md` to `docs/`, then delete it.       |        | #1186 |
| 14   | `bugfix/check-categories-at-construction`     | Categories of `Lut`, `Lookup` and `LabelNoise` checked at construction.  |        | #1226 |
| 15   | `bugfix/build-hawkes-on-meta-device`          | `HawkesProcess` can be built under the `meta` default device.            |        | #1227 |
| 16   | `bugfix/handle-empty-induction-heads`         | `InductionHeads` with a length of 0.                                     |        | #1229 |
| 17   | `refactor/rename-op-to-ops`                   | `startorch.op` renamed to `startorch.ops`.                               |        | #1230 |
| 18   | `refactor/split-law-modules`                  | One module and one test module per law.                                  |        | #1231 |
| 19   | `test/add-contract-tests`                     | Contract tests over every public class, found by walking the packages.   |        | #1232 |
| 20   | `docs/update-properties`                      | Properties of the user guide updated from section 1.                     |        | #1233 |
| 21   | `bugfix/check-op-kinds-at-construction`       | Kinds of the operations checked at construction.                         |        | #1234 |
| 22   | `bugfix/align-event-shapes`                   | Event shapes of `LessEqual` and `Where` aligned.                         |        | #1235 |
| 23   | `bugfix/keep-categories-of-interventions`     | Categories and time axis kept by `do`.                                   |        | #1237 |
| 24   | `bugfix/log-prob-outside-support`             | `log_prob` outside the support, and its checks.                          |        | #1238 |
| 25   | `feat/add-target-categories`                  | Categories of the labels, groups and identifiers.                        |        | #1239 |
| 26   | `bugfix/check-min-length-at-construction`     | `min_length` checked when a dataset is built.                            |        | #1240 |
| 27   | `bugfix/log-prob-of-mask-variable`            | `log_prob` of a model with a variable named `mask`.                      |        | #1242 |
| 28   | `bugfix/report-missing-density`               | Errors of `log_prob` for a variable without density and wrong values.    |        | #1243 |
| 29   | `bugfix/check-law-parameters-at-construction` | Constant law parameters checked at construction.                         |        | #1244 |
| 30   | `bugfix/name-non-list-arguments`              | Arguments that have to be iterable named in the errors.                  |        | #1246 |

Steps 1 and 13 are worth doing even if the redesign is rejected. Steps 3, 8 and 11 are large and are split
by family. The items of section 5 follow step 11. F10 has no step: speed is measured, not promised.

Steps 14 and later close the differences that an audit of `main` found after step 13 and the items of
section 5.

Step 13 can be done at any time. It moves to the user guide the rules that stay true: a short
composition is a recipe and not a class, a new generator should work with the corruptions, a
corruption returns its mask or the clean value, and images and text are out of scope for now. The
API sketches and the status table stay in the git history.

## 9. Tests and gates

The rules of `CLAUDE.md` apply. Each property gets a **contract test over every public class**,
found by walking the packages, so a new class cannot miss it:

- **Schema**: the sampled data matches it, also for 0 examples and a length of 0.
- **Streams and counterfactuals**: a sibling or an intervention leaves the noise equal.
- **Causality**: a recurrence of length `n` is the start of the one of length `2n` with the same
  noise.
- **Laws**: moments and quantiles; `log_prob` against `torch.distributions` or a closed form.
- **Port**: each ported law and process matches the old one in distribution before the old one is
  removed.
- **Device and dtype**: each class is built under the `meta` default device.
- **Configuration**: the JSON round trip gives the same `repr` and values.
- **Gates**: `ruff`, `ty`, `import-linter`, doctests, coverage, and the benchmarks compared with
  `main`.

## 10. Decisions for the maintainers

The design assumes each recommendation.

| #   | Decision                             | Recommendation                                                | Alternative and its cost                                                       |
| --- | ------------------------------------ | ------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| D1  | Replace `size` by expressions        | **Yes.** It removes F1 to F3 and several concepts.            | Keep generators: much smaller change, step 1 and a `Scan` only.                |
| D2  | Order of the two breaking axes       | **All before `0.3.0`.** One break for the users.              | Release `0.3.0` first: users break twice.                                      |
| D3  | Own expressions or a PPL (Pyro, ...) | **Own.** No dependency, only forward sampling and `log_prob`. | A PPL: inference for free, a large dependency and another model of randomness. |
| D4  | Public functional `random` API       | **Remove.** `law.sample` covers it.                           | Keep: two layers per law.                                                      |
| D5  | Batch type                           | **Keep `dict`.**                                              | `TensorDict`: a new dependency for little gain.                                |
| D6  | Number of batch dimensions           | **One**, `num_examples`. Reshape for more.                    | A tuple: brings back the ambiguity of F1 in the alignment rule.                |
| D7  | `sequence.Cache` (pull request 1043) | **Decline.** It is stateful and ignores `rng`.                | Exceptions to "Pure" and "Reproducible".                                       |
| D8  | Faker integration (issue 721)        | **Decline** in the core: strings are not tensors.             | A separate package.                                                            |

## 11. Not covered

- Inference: fitting a model to data.
- Images, audio and natural language text.
- Identical values across devices, `torch.compile` and `vmap`.
- Removing `typing-extensions` (issue #1146).
- CUDA, Windows and thread safety were not checked. CI and the release process were not reviewed.
