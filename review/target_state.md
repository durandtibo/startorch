# `startorch`: target state and the changes to reach it

`startorch` should be the library where a user **writes a data-generating process once** and gets
everything that follows from it: samples at any scale, any example by its index, many related tasks
in one call, interventions, the true answers of a task, and gradients to fit the process to data.

This document gives the **properties** the package must have, what differs today (`main`,
`74960a71`), the target design, the new generators and functionalities, and the changes to make.

It replaces the previous version, whose steps are merged (pull requests 1248 to 1293; its text
stays in the git history). That redesign gave the package a sound execution model: keyed noise, one
plan and one executor, laws that draw and pure operations, named axes. **This part stays.** What
limits the package now is what the plan does **not** know and does **not** do:

- A query finds out what is random by running code until it fails, and only knows laws, mixtures
  and invertible operations. No recurrence has a density, so the ground truth stops where the time
  series start.
- A prior is Python code that builds one `Model` for each task, and the random weights of a dataset
  are drawn outside the graph. The graph cannot say "this is drawn once per task".
- The noise of each law is computed by its own call, so a small batch is slow.
- `Model` is one class of about 1,250 lines that compiles, samples, intervenes and answers queries.

The design below is: **the plan is a static description of every random value (its shape, its
address and what it is shared across), and sampling, densities, inference and rewrites are separate
passes over it**.

Items marked **[verified]** were reproduced with throw-away scripts kept outside the repository
(Python 3.14.11, torch 2.16.0, Apple M1, CPU); **[reading]** comes from the code. Nothing in `src`,
`tests` or `docs` is changed by this document.

## 1. Properties of the package

_(new)_ is not in [the user guide](../docs/docs/guide/properties.md) today, _(changed)_ replaces or
extends a statement of the guide, _(fixed)_ is in the guide but does not hold today. The others are
kept as they are.

| Property                              | Statement                                                                                                                                                                                      | Enforced by                  |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| Declared shape _(changed)_            | A value is `(num_examples, *axes, *event)`, or `(*axes, *event)` per task if it is shared. The object declares its axes and event shape; the caller gives the number of examples and tasks and the sizes. | `Var`, executor              |
| Batch-independent                     | No object fixes a number of examples, tasks or a size of an axis, except stored data, which bounds them.                                                                                       | contract tests               |
| Addressable examples _(changed)_      | Example `i` of task `t` depends only on the model, the seed, the split, the sizes, `t` and `i`.                                                                                                | keyed noise                  |
| Tasks are explicit _(new)_            | A value is drawn once per example, or once per task and shared by its examples. The splits of a seed share the tasks and have independent examples.                                           | `Var.shared`, addresses      |
| Prefix-stable                         | A longer size of an axis extends the noise and keeps its start, so a value that reads only the past keeps its first steps.                                                                     | keyed noise, contract tests  |
| Fully described _(changed)_           | Before any sampling, a model gives for each variable its kind, event shape, axes, number of categories, whether it is random, whether it is shared and its role (input, target, latent).        | `Schema`                     |
| Checked at construction               | A missing name, a cycle, a wrong kind, shape, number of categories or axis raises when the model is built.                                                                                     | plan compiler                |
| Stable under composition              | The values of a variable depend only on the seed, its path of names and the values of what it reads. Adding, removing or reordering other variables does not change them.                        | `Stream`                     |
| Reproducible _(fixed)_                | Every random value comes from keyed noise, the weights of the models included. The same seed, sizes and release give the same values on every device and `torch` version, up to rounding.        | no `torch.Generator` in `src` |
| Counterfactual-consistent             | With the same `rng`, a model and its intervention share the noise of every variable.                                                                                                           | keyed noise                  |
| Causal in time                        | In a recurrence, a value depends only on the noise of its step and of the earlier steps.                                                                                                       | `Scan`, contract test        |
| Shared means equal _(fixed)_          | One random expression object is one value. Where this cannot hold (two model scopes, inside and outside a step), building the model raises.                                                    | plan compiler                |
| One source of randomness              | Only a law draws. An operation is a pure function of its inputs.                                                                                                                               | `Op.forward` signature       |
| Composable                            | A model can be a variable of another model, under a namespace.                                                                                                                                 | plan compiler                |
| Pure                                  | No call changes an object, its arguments or its input. No object is stateful and there is no mutable global registry. A returned tensor belongs to the caller.                                  | contract tests               |
| One device rule                       | Values are on `device`, else on the device of a `torch.Generator`, else on the default device. An operation keeps the device of its inputs.                                                     | executor                     |
| Predictable dtype                     | Floating values have `torch.get_default_dtype()`; categories, states and tokens are `int64`; the dtype never depends on the draws.                                                             | `Schema`, contract tests     |
| Differentiable _(new)_                | A gradient flows from a parameter to the reparameterized samples and to the log densities. Nothing detaches a tensor given by the caller.                                                      | contract tests               |
| Correct                               | A law returns samples of the documented law within its bounds and its `log_prob` agrees with them. A dataset matches its definition. A process that diverges raises.                            | law and dataset tests        |
| Ground truth by default _(new)_       | A law, a mixture, an invertible transformation, a recurrence and a dataset have a density when their random values are observed. An exception is listed with its reason.                        | contract test over the names |
| Honest ground truth                   | A density or a posterior is exact, or is a named estimate with its effective sample size, or raises. It is never silently approximate.                                                          | `queries`                    |
| One padding rule                      | Each axis of variable size is padded at the end, and the model creates its `<axis>_mask`. A non-causal operation receives it.                                                                  | executor                     |
| Strict                                | A wrong argument raises at construction with its name. Nothing is silently truncated, wrapped, ignored or skipped. Values align by axis name.                                                   | `Domain`, `Var`              |
| Any depth _(new)_                     | Building, sampling, printing and configuring an expression of any depth does not raise `RecursionError`.                                                                                       | one iterative graph walk     |
| Configurable _(changed)_              | Every object is built from `{"_target_": ...}` with plain data, and `to_config` gives back the recipe that built it, not its expansion.                                                        | `Component`, `recipe`        |
| Scalable                              | Any range of examples or tasks is computed alone, so a dataset is indexed, streamed and sharded on any number of processes without repeating or holding examples.                                | keyed noise                  |
| Fast _(new)_                          | The fixed cost of a law is small: the noise of the laws of a plan is computed together. A speed regression fails the benchmark gate.                                                            | executor, benchmarks         |
| Few concepts _(changed)_              | Two things to implement, a `Law` (noise to values) and an `Op` (values to values), and one object that composes them, `Model`. Sharing across examples is a property of a value, not a class.    | review rule                  |
| Extensible with one or two methods    | A new operation is a function and its output description; a new law implements `noise` and `transform`, and `log_prob` if it has one. Sampling, checks, configuration and queries come for free. | base classes, decorators     |
| Lazy optional libraries               | Only `plot` uses `matplotlib` and `numpy`. Data is a `torch.Tensor`, a number or a nested list.                                                                                                 | integration test             |

Not guaranteed, and documented as such: identical values across releases; identical rounding across
devices and `torch` versions; full MPS support; the exclusive upper bound to the last bit; the
domain of an elementwise operation; `torch.compile`; and the safety of a configuration from an
untrusted source.

## Constraints

1. **Simple and easy to maintain.** One place for each rule. A step of the plan has to remove
   special cases or enable several features, not add one beside them.
2. **Breaking changes are accepted.** `0.3.0` is not released. No alias and no deprecation period.
   The future state matters more than the past one.
3. **No new required dependency**: `torch`, `coola`, `batchtensor` and `typing-extensions`, with
   `matplotlib` and `numpy` optional.
4. **Speed is a gate** (section 8).
5. **The rules of `CLAUDE.md`** apply to every step.

## 2. What differs today

`main` is healthy: 7,421 tests pass and 326 are skipped (`pytest tests`), and `ruff`, `ty` and the 3
`import-linter` contracts are clean **[verified]**. The findings below are in the design.

| #   | Area          | Today                                                                                                                                                                                                                                                                                  | Status         |
| --- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | Ground truth  | `Wiener`, `Markov`, `AutoRegressive` and a random-walk `Scan` have no `log_prob`, and `condition` on them raises. A hidden Markov chain cannot be queried: `posterior` rejects a target with an axis. The previous plan announced densities of observed recurrences; they were not built. | **[verified]** |
| F2  | Ground truth  | Of the 63 datasets that can be built with default arguments (7 others need arguments and were not checked), 15 have no `log_prob`, among them `SwissRoll`, `Lorenz`, `InductionHeads`, `ModularArithmetic` and `NetworkSIR`.                                                           | **[verified]** |
| F3  | Queries       | Randomness is found by evaluating a node with a stream that raises (`_NoDraw`, `_DrawError`, `Model._is_random`). The densities of mixtures, transformations and selections are `Model` methods, so a new kind of expression means editing `Model`.                                      | **[reading]**  |
| F4  | Layout        | `core/model.py` is 1,937 lines. The `queries` package of the previous plan does not exist.                                                                                                                                                                                              | **[verified]** |
| F5  | Tasks         | A `Prior` returns one `Model` per task: 200 tasks of 16 examples cost 1.4 ms each, in a Python loop. The weights of datasets, priors and `Affine` come from `torch.Generator` (16 modules outside `core` draw with one), outside the graph: they cannot be returned, intervened on, fitted or batched.          | **[verified]** |
| F6  | Reproducible  | The guide says the noise does not depend on the `torch` version. The weights of F5 come from `torch.randn` and `torch.randperm`, which `torch` does not keep stable across releases.                                                                                                     | **[reading]**  |
| F7  | Shared values | One `Uniform()` object used in two nested models, or in a nested model and its parent, gives two different values. One object used outside a `Scan` and inside its step gives two different values.                                                                                      | **[verified]** |
| F8  | Gradients     | A tensor that requires a gradient is detached by `Constant`, so `Normal(mean=theta)` gives samples without gradient (`Law.draw` alone keeps it). The model cannot be fitted.                                                                                                             | **[verified]** |
| F9  | Speed         | A chain of 50 `Normal` takes 7.3 ms for **one** example, about 145 µs per law, about half of it in one Threefry call per law (section 6). `Gamma` and `Poisson` are 5 and 3 times slower than `torch`. `AR(2)` and `Garch` of `(64, 1000)` take 35 ms.                                                 | **[verified]** |
| F10 | Depth         | `x = x + 1.0` repeated 1,000 times raises `RecursionError` at `sample`, and 400 times at `repr` and `to_config`. Chains of 2,000 named variables are fine.                                                                                                                              | **[verified]** |
| F11 | Consistency   | `processes.Constant` and `core.Constant` are two classes. `Expr.sample` has neither `keep` nor the `(min, max)` sizes of `Model.sample`. `plot` takes `seq_len` and `batch_size` instead of `sizes` and `num_examples`.                                                                    | **[verified]** |
| F12 | Devices       | Each law with computed parameters reads a check back from the device, at each step of a recurrence, and `sample(device="meta")` raises. `torch.compile` of `sample` raises.                                                                                                              | **[verified]** |
| F13 | Task metadata | Nothing says which variables are inputs or targets, so `bayes_accuracy` and any generic evaluation need the names from the caller.                                                                                                                                                      | **[reading]**  |
| F14 | Boilerplate   | A dataset is a subclass with validation, `super().__init__(**args)` and `_define`; `datasets` defines 35 operation classes, 15 of them makers of tokens. `src` has 29 `_get_repr_args` overrides. An updated dataset becomes a plain `Model` whose configuration is its expansion. | **[reading]**  |

What works and must not regress: keyed noise and `sample(index=...)`, path-named streams, noise then
transform, `do` and `update`, named axes and masks, the checks at construction, nested models, the
contract tests over every public class and the lazy optional libraries.

## 3. Target architecture

```text
 laws (noise, transform, log_prob)      ops (forward, infer, invert?)
                 \                           /
                  +------- Expr ------------+     Ref, Constant, Law, Apply, Scan
                              |
                       Model { name: Expr | Model }, roles
                              |  compile once, no recursion
                            Graph   flat, immutable: node = (expr, inputs, Var, address)
                              |
        +---------------------+-----------------------+-----------------------+
     execute               queries                  rewrite               serialize
     (sample)        (log_prob, posterior,        (do, update)          (to_config, repr)
                      filter, condition, effect)
                              |
                  datasets    priors    data    plot
```

### 3.1 The graph says everything statically

`Var` becomes the whole description of a node:

```python
Var(kind, shape, axes, categories, random: bool, shared: bool)
```

`random` is true for a law and for anything that reads one; `shared` for a value that does not
depend on the example. Both are computed once by the compiler. `_NoDraw`, `_DrawError` and
`_is_random` are removed (F3). The compiler, `repr`, `to_config` and the search of shared objects
use one iterative walk (F10).

Identity is global: one random expression object is one node. An object used in two model scopes, or
both inside and outside the step of a `Scan`, raises at construction and says how to write it
(name the variable and read it) (F7).

### 3.2 Values shared by a task

One concept replaces the seeded weights, most of the code of the priors and the one-`Model`-per-task
loop:

```python
model = st.Model(
    {
        "w": st.shared(laws.Normal(shape=(8, 1))),  # one draw per task
        "x": laws.Normal(shape=(8,)),
        "y": laws.Normal(mean=st.ref("x") @ st.ref("w"), std=0.1),
    },
    roles={"x": "input", "y": "target"},
)
one = model.sample(128, rng=0)  # "x": (128, 8), task 0
many = model.sample(128, tasks=256, rng=0, keep="all")  # "x": (256, 128, 8), "w": (256, 8, 1)
same = model.sample(128, tasks=range(100, 101), rng=0)  # equals many[100:101]
test = model.sample(128, rng=0, split="test")  # same weights, new examples
```

- The address of a shared value is `(seed, path, task)`; the one of an example value is
  `(seed, split, path, task, index)`. The executor computes tasks as extra examples, as it already
  does for the axes.
- `Affine(..., seed=)`, `MLP(..., seed=)` and the `seed=` of the datasets with random weights are
  removed: their weights are shared latent variables. They are returned with `keep="all"`, changed
  with `do`, fitted and batched (F5, F6). The property "independent weights" becomes automatic.
- A random **size** (number of features, of nodes) is an axis of variable size with its mask, as
  today. Only a random **structure** (`CausalGraphPrior`) still needs `prior.sample(seed=...)`.
- `data.IterableDataset(model, batch_size, num_tasks)` gives the batches of in-context and
  meta-learning directly.

### 3.3 Queries are passes, with one hook per expression

A new `queries` package holds the passes. An expression that can give a density says how, from the
values and densities of its inputs, and `queries` knows no particular expression:

```python
class Expr:
    def log_density(self, value, inputs: DensityInputs) -> torch.Tensor | None:
        """None if there is no closed form."""
```

Laws, `Mixture`, invertible operations and selections implement it; their code leaves `Model`.

- **Observed recurrences.** If every law of a step has its value observed, or recoverable through
  invertible operations, the density is the sum over the steps. When `prev` and `lags` only read
  observed values, they are these values shifted and there is **no loop** (`AR`, `Markov`); a state
  that is deduced from the past (the variance of `Garch`, the noise of `ARMA`) keeps the loop.
  `Cumsum` implements `invert`, for `Wiener`. The series datasets built this way get a density
  (F1, F2).
- **Latent discrete chains.** `posterior` accepts a target with an axis when it is the categorical
  state of a recurrence, and runs forward-backward; `filter` gives the probabilities given the past.
- **Latent continuous chains.** `LinearGaussianStateSpace` runs a Kalman filter. Any other `Scan`
  has `filter(..., num_particles=...)`, a particle filter, returned as an estimate with its
  effective sample size.
- **Effects.** `model.effect("y", do={"t": 1}, versus={"t": 0})` returns the paired individual
  effects, whose means are the ATE and, by group, the CATE.
- **Evaluation.** With `roles`, `bayes_accuracy(model)`, the oracle log score and the CRPS need no
  names (F13).

The datasets that still have no density (`SwissRoll` and the other curves, whose position is
latent) either expose their position as a variable, which gives the density of the noise around the
curve, or are in the documented list of exceptions.

### 3.4 Fused noise

The noise of a law does not depend on its parameters, and its shape is known once the sizes are.
So the executor computes, in one Threefry call, the blocks of all the laws of the plan that use
standard uniform or normal noise, then each law applies its `transform`. The values are bit-identical
to today's (section 6). Rejection samplers keep their own attempts. In the same pass, the part of a
`Scan` step that reads neither `prev` nor `lags` is computed once over all the steps, outside the
loop **[reading]**; the gain is to be measured.

The checks of computed parameters are gathered into one flag read once at the end of `sample`,
with the slow path finding which parameter failed (F12). They stay as strict.

### 3.5 Gradients

`Constant` keeps the graph of a tensor it is given (a clone, not a detach), so a model is fitted
with plain `torch`, and `Model` does not become an `nn.Module`:

```python
mean = torch.zeros(8, requires_grad=True)
model = st.Model({"x": laws.Normal(mean=mean)})
(-model.log_prob({"x": data}).mean()).backward()
```

### 3.6 Recipes instead of dataset classes

A dataset is a function that returns a `Model`. A decorator records the call, so the configuration
stays short, also after `update` (F14):

```python
@recipe
def lorenz(*, sigma: float = 10.0, rho: float = 28.0, dt: float = 0.01) -> Model:
    ...
    return Model({"value": ...}, roles={"value": "target"})


lorenz(rho=20.0).update(value=...).to_config()
# {"_target_": "startorch.Model", "base": {"_target_": "startorch.datasets.timeseries.lorenz",
#  "rho": 20.0}, "updates": [...]}
```

An operation can be a function, with the description of its output. The class `Op` stays for the
operations with `invert`, `split` or an axis:

```python
def binary(x: Var) -> Var:
    return Var("int", axes=x.axes, categories=2)


@op(infer=binary)
def parity(x: torch.Tensor) -> torch.Tensor:
    return x.sum(dim=-1).long() % 2
```

A lambda cannot be written in a configuration, so `op` needs the function and `infer` to be
importable for `to_config`, and raises otherwise. The token operations of `datasets/sequence` become
such functions.

### 3.7 Layout

```text
startorch/
  core/       component, var, expr, law, op, scan, graph, executor, keys, stream, model
  laws/       one module per law
  ops/        pure operations
  processes/  recurrences and signals
  queries/    log_prob, posterior, filtering, particles, effects, scores
  datasets/   functions, by domain
  priors/     only the distributions over structures
  data/       Dataset, IterableDataset, write_shards
  plot/       matplotlib, and the graph of a model as text
  utils/      device, domain, mask, tensor, validation
```

Layers, from the top: `data | priors | plot`, `datasets`, `queries`, `processes`, `corruptions`,
`ops | laws`, `core`, `utils`. `Model` keeps `sample`, `do`, `update` and `log_prob`, `posterior`,
`condition` as one-line methods over `queries`, through a protocol in `core`, so the users see one
object.

## 4. Public API after the change

| Today                                                  | After                                                        |
| ------------------------------------------------------ | ------------------------------------------------------------ |
| `sample(n, rng=0)`                                     | `sample(n, rng=0, split="train", tasks=None)`                |
| `Affine(4, 8, seed=1)`, `Classification(seed=1)`       | `st.shared(...)` variables, drawn from `rng` and the task    |
| `Classification(...)`, `Lorenz(...)` (classes)         | `classification(...)`, `lorenz(...)` (recipes)               |
| `bayes_accuracy(model, "y", observed=("x",))`          | `bayes_accuracy(model)`, the names from `roles`              |
| `posterior` for a target without axes                  | also for a chain; `filter`, `effect`                         |
| `processes.Constant`                                   | `processes.Hold`                                             |
| `TabularPrior().sample(seed=i).sample(16)` in a loop   | `tabular_task().sample(16, tasks=n)`                         |
| `plot_sequence(..., seq_len=, batch_size=)`            | `num_examples=`, `sizes=`                                    |
| `Expr.sample(n)`                                       | the arguments of `Model.sample`                              |
| values of a seed, saved configurations                 | change once, no converter                                    |

`Model`, `do`, `update`, `keep`, `ref`, the law names, `Scan`, `prev`, `lags`, the `_target_` format,
`data` and `plot` stay.

## 5. New generators and functionalities

Each item is one pull request after its prerequisite. A short composition of existing pieces is a
documented recipe, not a public name. Priority 1 needs nothing new; priority 2 needs the step of
section 7 in brackets; priority 3 is larger and should be confirmed by a user need.

### Laws

| Priority | Add                                                                                                  |
| -------- | ---------------------------------------------------------------------------------------------------- |
| 1        | `Geometric`, `ChiSquare`, `Triangular`, `BetaPrime`, multivariate Student-t, Wishart and inverse Wishart |
| 1        | Ranking laws: Plackett-Luce and Mallows                                                              |
| 2        | Dirichlet and Pitman-Yor processes (stick breaking along a named axis), for clustering with an unknown number of clusters [shared] |
| 2        | `laws.fit`: a Gaussian copula with empirical margins, or a tree-structured network, fitted to a user's table, to make data like real data |

### Processes and time series

| Priority | Add                                                                                                                    |
| -------- | ---------------------------------------------------------------------------------------------------------------------- |
| 1        | Heston stochastic volatility, Cox-Ingersoll-Ross, Merton jump diffusion, fractional Brownian motion                     |
| 1        | Inhomogeneous Poisson process by thinning, continuous-time Markov chains, birth and death, queue networks               |
| 1        | `processes.ODE` and `processes.PDE` steps: promote `ODEStep` from `datasets`; heat, wave and Burgers on a `space` axis  |
| 2        | Temporal causal graphs: random lagged mechanisms with the true graph and interventions, for causal discovery [shared]    |
| 2        | Retail and demand panels with hierarchy, calendar, price elasticity and stock-outs, with the true elasticity [shared]    |
| 2        | Irregularly sampled and multi-rate multivariate series with informative missingness                                     |

### Tasks, reasoning and decisions

| Priority | Add                                                                                                                          |
| -------- | ---------------------------------------------------------------------------------------------------------------------------- |
| 1        | Graph reasoning (connectivity, shortest path, topological order), boolean circuits, random k-SAT, with the solution          |
| 1        | An optional `scratchpad` variable with the intermediate steps of the sequence tasks, and a shared token vocabulary across them |
| 2        | In-context function classes (linear, sparse, tree, Gaussian process, network) in one recipe [shared]                          |
| 2        | Random structural causal models: observational, interventional and counterfactual queries of the same task [shared]           |
| 2        | Contextual bandits, partially observed decision processes, repeated matrix games, with the optimal or equilibrium policy [shared] |
| 3        | Multi-table relational generator from a schema (tables, keys, cardinalities, causal links across tables)                      |

### Functionalities

| Priority | Add                                                                                                                                  |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| 1        | `model.describe()`: a text card and the graph of a model (variables, shapes, roles, what reads what)                                  |
| 1        | Difficulty as a number: each task recipe documents the argument that makes it harder, and `sample_recipe` draws curricula             |
| 2        | Exporters: Arrow or Parquet and WebDataset shards, with optional dependencies, and `python -m startorch config.json` [recipes]         |
| 2        | A benchmark suite: fixed recipes, splits, shifts of several severities, and the oracle score of each [queries]                        |
| 3        | Simulation-based inference: batches of `(parameters, observation)` from the shared variables, with the exact posterior where it exists |

Out of scope: images, audio, natural language, and general probabilistic inference (MCMC,
variational inference).

## 6. Evidence

**Fused noise.** A prototype gave Threefry a key per element and computed the blocks of 50 laws in
one call. The words were bit-identical to those of 50 calls **[verified]**:

| 50 laws          | One call per law | One fused call |
| ---------------- | ---------------- | -------------- |
| 1 example        | 3.72 ms          | 0.09 ms        |
| 64 examples      | 3.76 ms          | 0.15 ms        |
| 4,096 examples   | 6.94 ms          | 3.96 ms        |

It measures the block function only, not the conversion to floating values nor the plumbing. A
chain of 50 laws and one example takes 7.3 ms on `main`, of which these calls are about half, so a
whole `sample` is expected to be about 2 times faster, not 40.

**Reference timings of `main`** (best of 2 to 50 runs, `(64, 1000)` unless stated) **[verified]**:
`Uniform` 0.8 ms (`torch.rand` 0.16), `Normal` 1.0 ms (`torch.randn` 0.6), `Gamma` 8.6 ms,
`Poisson` 8.7 ms, `Wiener` 0.9 ms, `Markov` 6.6 ms, Ornstein-Uhlenbeck 26 ms, `AR(2)` 35 ms,
`Garch` 35 ms, `Lorenz` with its warmup 99 ms, one example of one `Normal` 0.22 ms, `posterior` of
100 classes for 1,000 examples 22 ms.

## 7. Changes to reach the target state

One branch and one pull request per step, stacked where they touch the same files. `main` works
after each step, and each step updates the guide pages it changes.

| Step | Branch                          | Change                                                                                                         | Fixes      | Breaking | PR    |
| ---- | ------------------------------- | -------------------------------------------------------------------------------------------------------------- | ---------- | -------- | ----- |
| 1    | `bugfix/walk-deep-expressions`  | One iterative walk for compile, `repr` and `to_config`.                                                          | F10        | no       | #1302|
| 2    | `bugfix/share-across-scopes`    | Raise for an object that cannot be one value.                                                                    | F7         | yes      | #1303|
| 3    | `refactor/describe-randomness`  | `Var.random`; remove `_NoDraw`.                                                                                   | F3         | no       | #1305|
| 4    | `refactor/add-queries-package`  | `log_density` hook; move densities, posterior and conditioning out of `Model`. No change of results.              | F3, F4     | no       | #1306|
| 5    | `feat/add-recurrence-density`   | Densities of observed recurrences; `Cumsum.invert`.                                                               | F1, F2     | no       | #1307|
| 6    | `feat/keep-gradients`           | `Constant` keeps the graph.                                                                                       | F8         | yes      | #1308|
| 7    | `perf/fuse-noise`               | One Threefry call per plan; one read of the checks; hoisting in `Scan`. Bit-identical values.                     | F9, F12    | no       | #1309|
| 8    | `feat/add-shared-values`        | `st.shared`, `tasks`, `split`, addresses.                                                                         | F5         | yes      | #1310|
| 9    | `refactor/draw-weights-in-graph` | `Affine`, `MLP`, datasets and priors use shared variables; remove `torch.Generator` from `src`.                  | F5, F6     | yes      | #1311, #1316, #1317, #1319 |
| 10   | `feat/add-roles`                | `roles`; generic `bayes_accuracy` and scores.                                                                     | F13        | yes      | #1321 |
| 11   | `refactor/add-recipes`          | `recipe` and `op`; one pull request per dataset domain, stacked.                                                  | F14        | yes      | #1322 to #1331 |
| 12   | `refactor/unify-names`          | `Hold`, `Expr.sample`, `plot` arguments.                                                                          | F11        | yes      | #1332 |
| 13   | `feat/add-chain-inference`      | Forward-backward, `filter`, Kalman, particle filter, `effect`.                                                    | F1         | no       | #1333, #1334, #1335 |
| 14+  | `feat/add-<item>`               | The items of section 5, by priority.                                                                              |            | no       |       |

Steps 1 to 7 are worth doing even if the rest is rejected. Steps 2, 8, 9, 11 and 12 change the values
of a seed or the API, so they are best released together as `0.3.0`.

## 8. Tests and gates

The rules of `CLAUDE.md` apply. Each property gets a **contract test over every public name**, found
by walking the packages, as today.

- **Depth** (step 1): 10,000 chained operations build, sample, print and round-trip.
- **Densities** (steps 4 and 5): step 4 gives the same numbers as `main`. A recurrence is compared
  with the closed form (AR, random walk, Markov chain) and with the same model written with one
  variable per step.
- **Inference** (step 13): forward-backward against enumeration on a short chain; Kalman against the
  joint Gaussian; the particle filter against both, within its error.
- **Fused noise** (step 7): golden values of every law and dataset, recorded before the step, are
  equal.
- **Tasks** (steps 8 and 9): `tasks=range(a, b)` equals the slice of `tasks=b`; the splits share the
  shared variables and not the others; a model without shared variables gives the values of `main`.
- **Gradients** (step 6): the gradient of a sample and of a `log_prob` against finite differences.
- **Speed**: `benchmarks/` and `tests/benchmarks/` against `main`. No step is slower than 1.2 times;
  step 7 is at least 1.5 times faster on a chain of 50 laws and one example. The target of step 8
  is 10 times faster than the loop over a prior for 1,000 tasks (not measured).
- **Gates**: `ruff`, `ty`, `import-linter`, doctests and coverage.

## 9. Decisions for the maintainers

The design assumes each recommendation.

| #   | Decision                                     | Recommendation                                                                          | Alternative and its cost                                                                                       |
| --- | -------------------------------------------- | --------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| D1  | Shared values or only priors                 | **Shared values.** One concept for weights, tasks and most priors.                        | Keep priors: no new address, but no batched tasks, and weights stay outside the graph.                           |
| D2  | An object that cannot be one value           | **Raise.** Explicit, and stable under composition.                                       | Make it one value at the address of its first use: adding a variable can then change the values of another one.  |
| D3  | Recipes or classes                           | **Recipes.** Less code, short configurations, one type (`Model`) for users.              | Keep classes: no churn, and `isinstance` works, but it is already lost after `update`.                           |
| D4  | Where the queries live                       | **A package**, with methods on `Model` that call it.                                     | Functions only (`queries.posterior(model, ...)`): no protocol in `core`, less discoverable.                      |
| D5  | Gradients                                    | **Keep the graph**, no `nn.Module`.                                                       | `Model` as a module: idiomatic training, but it has state and breaks "Pure".                                     |
| D6  | Own inference or a probabilistic library     | **Own, exact where the structure gives it**: enumeration, chains, Kalman, particles.     | A library: general inference, a large dependency and another model of randomness.                                |
| D7  | Batch type                                   | **Keep `dict`.**                                                                          | `TensorDict`: a new dependency for little gain.                                                                  |
| D8  | `sequence.Cache` (pull request 1043, open)   | **Close.** It is stateful and targets a removed API.                                       | Exceptions to "Pure" and "Reproducible".                                                                         |

## 10. Not covered

- CUDA, MPS performance, Windows, free-threaded Python, CI and the release process were not
  reviewed. All timings are of one CPU.
- `utils`, `plot` and the 41 laws were not audited one by one; the findings come from `core`,
  `processes`, `data`, `priors` and samples of the other packages.
- Making a `Scan` faster by compiling it was measured for the previous plan and did not pay.
