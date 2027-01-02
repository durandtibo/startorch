# `startorch`: target state and the changes to reach it

`startorch` should be the library where a user **writes a data-generating process once** and gets
everything that follows from it, at the speed of hand-written `torch`: samples at any scale, any
example by its index, many tasks in one call, interventions, true answers and gradients.

This document gives the **properties** the package must have, where it stands (`main`, `4075a230`),
the target design, the speed of the current generators, the new generators and functionalities, and
the changes to make.

It replaces the previous version, whose steps are merged (pull requests 1302 to 1358; its text stays
in the git history). That work gave the package keyed noise, one static plan, values shared by a
task, densities, inference, recipes and about 100 datasets. **This part stays.** What limits the
package now is that the core can express and run less than the datasets need:

- A recurrence has one output, one loop axis (`time`) and a state without axes, so datasets write
  their own loops.
- The plan is interpreted node by node at each step of a loop, so a process with a simple closed
  form can be 20 times slower than `torch`.
- A dimension is either a named axis or a fixed event shape, and only the first can be sized when
  sampling.
- A prior builds a Python model for each task, which costs far more than sampling it.

The design below is: **one kind of dimension, one recurrence over any of them, and one lowering of
the graph into a flat program that is optimized once and run many times**.

Items marked **[verified]** were reproduced with throw-away scripts kept outside the repository
(Python 3.14.11, torch 2.16.0, arm64 CPU, 4 threads); **[reading]** comes from the code. Nothing in
`src`, `tests` or `docs` is changed by this document.

## 1. Properties of the package

_(new)_ is not in [the user guide](../docs/docs/guide/properties.md) today, _(changed)_ replaces or
extends a statement of the guide, _(fails)_ is in the guide or intended by it but does not hold in
every case today. The others are kept as they are.

| Property                               | Statement                                                                                                                                                                                | Enforced by                     |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| Declared shape _(changed)_             | A value is `(num_examples, *dims)`. A dimension is an integer or a name, such as `time` or `num_nodes`. The object declares them; the caller gives the sizes of the names.               | `Var`, executor                 |
| Batch-independent                      | No object fixes a number of examples, tasks or a size of a named dimension, except stored data, which bounds them.                                                                       | contract tests                  |
| Addressable examples                   | Example `i` of task `t` depends only on the model, the seed, the split, the sizes, `t` and `i`: not on the number of examples, the batching or the workers.                              | keyed noise                     |
| Tasks are explicit                     | A value is drawn once per example, or once per task and shared by its examples. The splits of a seed share the tasks and have independent examples.                                      | `Var.shared`, addresses         |
| Causal in time _(changed)_             | In a recurrence, a value depends only on the noise of its step and of the earlier steps, up to rounding.                                                                                 | executor, contract tests        |
| Optimization-neutral _(new)_           | An optimization of the program changes no value beyond rounding. Replacing a loop by batched draws changes no bit of the draws.                                                          | optimized against plain program |
| Fully described                        | Before any sampling, a model gives for each variable its kind, dimensions, categories, whether it is random and shared, and its role.                                                    | `Schema`                        |
| Checked at construction                | A missing name, a cycle, a wrong kind, dimension or number of categories raises when the model is built.                                                                                 | graph compiler                  |
| Stable under composition               | The values of a variable depend only on the seed, its path of names and the values of what it reads.                                                                                     | `Stream`                        |
| Reproducible _(changed)_               | Randomness comes only from `rng`. The same integer seed, sizes and release give the same values on every device and `torch` version, up to rounding. Other sizes can give other values.  | keyed noise                     |
| Counterfactual-consistent _(changed)_  | With the same integer seed, a model and its intervention share the noise of every variable.                                                                                              | keyed noise                     |
| Shared means equal                     | One expression object is one value. Where this cannot hold, building the model raises.                                                                                                   | graph compiler                  |
| One source of randomness               | Only a law draws. An operation is a pure function of its inputs.                                                                                                                         | `Op.forward`                    |
| Composable                             | A model can be a variable of another model, and a recurrence can be inside a recurrence.                                                                                                 | graph compiler                  |
| Pure _(fails)_                         | No call changes an object, its arguments or its input, except that a `torch.Generator` given as `rng` advances. No import order, class attribute or global registry changes a behaviour. | layers, contract tests          |
| One device rule                        | Values are on `device`, else on the device of a `torch.Generator`, else on the default device.                                                                                           | executor                        |
| Predictable dtype _(changed)_          | Floating values have the `dtype` of the call, by default `torch.get_default_dtype()`; categories are `int64`; the dtype never depends on the draws.                                      | `Schema`, contract tests        |
| Differentiable                         | A gradient flows from a parameter to the reparameterized samples and to the log densities.                                                                                               | contract tests                  |
| Correct _(fails)_                      | A law returns samples of the documented law and its `log_prob` agrees with them. A dataset matches its definition. A process that diverges raises.                                       | law and dataset tests           |
| Ground truth by default _(fails)_      | A variable has a density when what it reads is observed. An exception is listed with its reason in the catalogue.                                                                        | contract test over all datasets |
| Honest ground truth _(changed)_        | A density, a posterior or a target such as an optimal policy is exact, or a named estimate with its error, or raises.                                                                    | `queries`, dataset tests        |
| One padding rule                       | Each dimension of variable size is padded at the end, and the model creates its `<name>_mask`.                                                                                           | executor                        |
| Strict                                 | A wrong argument raises at construction with its name. Values align by dimension name.                                                                                                   | `Domain`, `Var`                 |
| Any depth                              | Building, sampling, printing and configuring an expression of any depth does not raise `RecursionError`.                                                                                 | iterative walks                 |
| Configurable                           | Every object is built from `{"_target_": ...}` with plain data, and `to_config` gives back the recipe that built it.                                                                     | `Component`, `recipe`           |
| Scalable                               | Any range of examples or tasks is computed alone, so a dataset is indexed, streamed and sharded on any number of processes.                                                              | keyed noise                     |
| Fast _(new)_                           | The cost is the one of the tensor operations: the interpretation of the graph is paid once per call, not once per step or task. Every dataset has a time budget.                         | optimizer, benchmarks           |
| Discoverable _(new)_                   | Every dataset is found by code, with its domain, roles, dimensions, difficulty arguments and exceptions to these properties.                                                             | catalogue                       |
| Few concepts                           | Two things to implement, a `Law` (noise to values) and an `Op` (values to values), and one object that composes them, `Model`.                                                           | review rule                     |
| Extensible with one or two methods     | A new operation is a function and its output description; a new law implements `noise`, `transform` and, if it has one, `log_prob`.                                                      | base classes, decorators        |
| Lazy optional libraries, PyTorch first | Only `plot` uses `matplotlib` and `numpy`. Data is a `torch.Tensor`, a number or a nested list.                                                                                          | integration test                |

**Removed: "Prefix-stable"**, which the guide has today. A longer `time` (or another size) may give
other values, including at the first steps. Reproducibility is for the same inputs, except for the
number of examples and tasks, which "Addressable examples" covers.

Not guaranteed, and documented as such: identical values for other sizes; identical values across releases; identical rounding across
devices and `torch` versions; full MPS support; `torch.compile` and `vmap` of `sample`; and the
safety of a configuration from an untrusted source.

## Constraints

1. **Simple and easy to maintain.** A step has to remove special cases or enable several features,
   not add one beside them.
2. **Breaking changes are accepted.** No alias and no deprecation period. The future state matters
   more than the past one.
3. **No new required dependency**: `torch`, `coola`, `batchtensor` and `typing-extensions`, with
   `matplotlib` and `numpy` optional.
4. **Speed is a gate** (section 8).
5. **The rules of `CLAUDE.md`** apply to every step.

## 2. Where `main` stands

`main` is healthy: 9,669 tests pass and 414 are skipped (`pytest tests`), and `ruff`, `ty` and the
3 `import-linter` contracts are clean **[verified]**. Keyed noise, `sample(index=...)`, shared
values, path-named streams, `do` and `update`, the checks at construction, recipes and the contract
tests work well and must not regress. Over the 173 cases of the contract tests, sampling 0 examples
works and `sample(index=...)` matches the full batch **[verified]**.

### Bugs to fix first

| #   | Bug                                                                                                                                                                                                                                                                                                               | Status         |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| B1  | `log_prob` raises a `RuntimeError` of shapes for a law with an axis and a vector event that is shifted or scaled: `Model({"v": Normal(shape=(5,), axes="time") * 0.1})`, and the same with `+ 1.0`. It also breaks `temporal_causal_graph`. The constant has no axis and the inversion does not align it by name. | **[verified]** |
| B2  | `log_prob` of a model whose variables are all shared raises "need the same numbers of tasks and of examples".                                                                                                                                                                                                     | **[verified]** |
| B3  | The target `strategy` of `matrix_game` is not the equilibrium: 2,000 iterations leave an exploitability up to 1.7e-2 (64 games, 3 to 6 actions), with no error given to the caller.                                                                                                                               | **[verified]** |

### Design limits

| #   | Area          | Today                                                                                                                                                                                                                                                                                                                      | Status         |
| --- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | Recurrences   | `Scan` has one `output`, loops only over `time`, and no variable of its step can have an axis, so a state per node of a graph needs to be an event dimension of fixed size. Rollouts, POMDP trajectories, graph dynamics, circuits, shortest paths and irregular series are custom operations with their own Python loops. | **[verified]** |
| F2  | Dimensions    | `shape` and `axes` are two notions. A size such as `num_nodes`, `num_items` or `feature_size` is an argument of the recipe, fixed when the model is built.                                                                                                                                                                 | **[reading]**  |
| F3  | Workarounds   | `retail_demand` writes `Ref("store") * 0.0` to repeat a shared value for each example; several models build the time index as `Cumsum` of a constant 1; `partially_observed_mdp` packs states and observations in one tensor because an expression has one output.                                                         | **[reading]**  |
| F4  | Execution     | Each step of a recurrence goes through the plan: a `Scan` that adds 1 costs 4.3 µs per step against 1.5 µs for a loop. Only laws with fixed parameters and one noise call are drawn outside the loop, so a `Poisson` or a sum of increments is computed step by step.                                                      | **[verified]** |
| F5  | Priors        | A prior builds a `Model` for each task: 8 ms (tabular), 15 ms (time series) and 28 ms (causal graph, 65 variables) per task of 64 examples, mostly to build and compile it. Tasks of a prior cannot be batched.                                                                                                            | **[verified]** |
| F6  | Ground truth  | 30 of the 173 contract cases have no `log_prob` on their own samples: 2 crash (B1, B2), the others raise. The main reasons are warmup steps, a latent initial state, a variable that is not a law, and two random inputs of one operation.                                                                                 | **[verified]** |
| F7  | Latent values | `posterior` only takes categorical targets and chains. A continuous latent value, such as the weights of a linear regression, is left to likelihood weighting, whose effective sample size falls with the dimension.                                                                                                       | **[reading]**  |
| F8  | Layers        | `core` cannot import `queries`, so `startorch/__init__.py` assigns `Model.queries` at import. `expr.py` (1,520 lines), `model.py` (1,429) and `plan.py` (969) each mix several jobs, and `Context` has 13 fields.                                                                                                          | **[reading]**  |
| F9  | Discovery     | There is no list of datasets in the code. The contract tests keep their own table of cases and `benchmark_suite` has 3 tasks. `tests/benchmarks` times every case, but with 9 steps and no budget, so a slow loop does not fail anything.                                                                                  | **[reading]**  |
| F10 | Ergonomics    | An operation is a class that is built, then applied (`Sum()("means")`), 69 names in `ops`; an expression has operators but no method. `sample` has no `dtype`.                                                                                                                                                             | **[verified]** |

## 3. Target architecture

```text
 laws (noise, transform, log_prob)        ops (functions with their description)
                 \                              /
                  +---------- Expr ------------+     Ref, Constant, Law, Apply, Scan
                              |
                     { name: Expr | Model }
                              |  compile once, no recursion
                            Graph     flat, immutable: node = (expr, inputs, Var, address)
                              |
          +-------------------+--------------------+--------------------+
       lower               queries              rewrite              serialize
          |          (log_prob, posterior,     (do, update)       (to_config, repr)
       Program        filter, effect)
   (optimized, run                |
    many times)                 Model           facade: one object for the user
                              |
                datasets (catalogue)  ->  data, plot
```

Layers, from the top: `data | plot`, `datasets`, `model`, `queries`, `processes`, `corruptions`,
`ops | laws`, `core`, `utils`. `Model` moves above `queries` and imports it, which removes the
assignment at import (F8). `priors` disappears (3.4).

```text
startorch/
  core/       component, stream, keys, var, expr, law, op, scan, graph
  engine/     lower, optimize, run            (a part of core for import-linter)
  laws/ ops/ corruptions/ processes/
  queries/    density, discrete, gaussian, particle, effects, scores
  model/      model, recipe, catalogue
  datasets/   one module per dataset, by domain
  data/ plot/ utils/
```

### 3.1 One kind of dimension

`shape` takes integers and names, and `axes=` is removed:

```python
adjacency = st.shared(laws.Bernoulli(0.2, shape=("num_nodes", "num_nodes")))
noise = laws.Normal(shape=("time", "num_nodes"))
model.sample(128, sizes={"time": 100, "num_nodes": 20}, rng=0)
```

- Values align by name, then the anonymous dimensions broadcast as today. An operation says which
  names it reads or removes (`ops.sum(x, "num_nodes")`), and the others pass through.
- A recipe gives the default size of its names (`defaults={"num_nodes": 10}`), so `sample` only
  needs the others. A size can still be a `(min, max)` pair, with its mask, for **any** name.
- A matrix or a sort along a name works as it does along an event dimension, so the executor no
  longer flattens the axes into the examples.

This removes F2, most size arguments of the recipes, and `Var.axes` next to `Var.shape`.

### 3.2 One recurrence

`scan` loops over any named dimension, carries any values and returns several of them:

```python
out = st.scan(
    init={"state": start},
    step={
        "action": ops.where(noise < eps, random, ops.take(policy, prev("state"))),
        "state": laws.Categorical(ops.take(transition, prev("state"), "action")),
        "reward": ops.take(expected, prev("state"), "action"),
    },
    over="time",
)
model = st.Model({"state": out["state"], "reward": out["reward"], ...})
```

- A variable of the step has any dimensions, so a state per node is natural (F1).
- `over` is any named dimension: `time`, the nodes of a DAG in topological order, the gates of a
  circuit, the clauses of a formula, the tokens of a stack machine.
- A step that reads a value with the loop dimension gets its current slice. `st.position("time")`
  gives the index of the step (F3).
- A scan can be inside a step, which gives panels, hierarchical dynamics and inner solvers.
- `out[name]` selects an output, which is the multiple output of F3. `st.expand(value)` repeats a
  shared value for each example.

The custom loop operations of `datasets` become scans, and get densities and inference from them.

### 3.3 One program, optimized once

The graph is lowered once per call into a **program**: a list of instructions (a tensor function,
the slots it reads, the slot it writes) with shapes, streams and checks already resolved. A loop is
one instruction that runs an inner program. No `Context`, `Var` or dictionary lookup is read inside
a loop (F4). The passes on the graph, each one a pure function with its own tests:

| Pass            | Rewrite                                                                                                                                 |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| fold            | a node that reads only constants is computed once                                                                                       |
| hoist           | a node of a step that reads neither `prev` nor `lags` moves out of the loop, **rejection laws included**                                |
| scan-to-batched | `x = prev(x) + u`, with `u` hoisted, becomes `cumsum`; the product becomes `cumprod`; a scan with an empty carry becomes a batched node |
| fuse noise      | the noise of all laws is one Threefry call, as today                                                                                    |

Hoisting is exact: 50 calls of the `Poisson` sampler in a loop and one call of shape `(8, 50)` give
identical values for the rates 0.5, 3 and 40 **[verified]**.

A pass keeps causality up to rounding, not to the last bit. So a stable linear recurrence can be
solved with an FFT: `AR(2)` of 64 series of 1,000 steps, noise included, takes 2.1 ms, against 6.3 ms
for a plain loop and 25 ms on `main` **[verified]**. The rounding of a step then depends on the
length and on later noise (difference up to 1.3e-6 between 1,000 and 1,500 steps), which the
properties now allow. The FFT is not used for an unstable recurrence, whose large values would
drown the small ones in rounding.

`sample` keeps no cache on the object. `model.program(sizes=...)` returns the program, which `data`
holds to lower once for all its batches.

### 3.4 Structures as data: no priors

A prior chooses a structure in Python, so each task is a new model (F5). The target draws the
structure as **shared values**, so thousands of tasks are one program:

- a graph is a shared mask of a lower triangular matrix of `("num_nodes", "num_nodes")`, and its
  mechanisms are a scan over the nodes;
- a number of features or of layers is a shared integer that gives a mask over a maximum size;
- a choice between families (kernels, trend, noise) is a shared categorical index and
  `ops.choose(index, [a, b, c])`, which computes each candidate for the tasks that need it.

`st.shared(...)`, `tasks=` and `sizes=` already exist, `temporal_causal_graph` draws its graph as a
shared value and `network_scm` draws one graph per example. Then
`Prior` and its six subclasses become recipes in `datasets`, and `sample(n, tasks=1000)` replaces a
loop over 1,000 models. Difficulty and curricula apply to them as to any recipe. The cost of padding
to a maximum size is the price; it is to be measured before the classes are removed.

### 3.5 Ground truth

- **Alignment.** The inversions of the operations align their inputs by name (B1), and shared-only
  models get a batch of one example (B2). The density contract test samples every dataset with two
  sizes of each named dimension and more than one task.
- **Starts of recurrences.** The state before the first step, warmup included, is a named latent
  variable (`<name>/start`). Given it, the density of the path is exact, and `log_prob` says it is
  conditional when the start has no density itself (F6).
- **Linear Gaussian posterior.** `posterior` returns an exact Normal for latent values on which the
  observed Normal variables depend linearly: Bayesian linear regression, Gaussian processes,
  mixed-effect models. With chains, Kalman and enumeration, this covers most oracles (F7).
- **Exact targets.** `matrix_game` uses support enumeration, which solves all the supports in one
  batched solve. It is limited to about 6 actions, above which it raises (B3):

  | actions | `main` | max. exploitability | enumeration | max. exploitability |
  | ------- | ------ | ------------------- | ----------- | ------------------- |
  | 3       | 98 ms  | 1.1e-2              | 1.1 ms      | 4e-16               |
  | 5       | 104 ms | 1.6e-2              | 7.0 ms      | 3e-16               |
  | 6       | 105 ms | 1.7e-2              | 23 ms       | 4e-16               |

  **[verified]**, 64 games with standard Normal payoffs, which are never degenerate in practice.

### 3.6 A catalogue of datasets

`@recipe` takes the metadata that is today in docstrings and test tables:

```python
@recipe(
    domain="decision",
    difficulty=("num_actions",),
    budget_ms=5.0,
    defaults={"num_actions": 3, "time": 100},
    no_density={},
)
def matrix_game(*, noise_std: float = 0.1) -> Model: ...


st.datasets.catalogue(domain="decision")  # names, roles, dimensions, difficulty
```

It is built by walking the packages, so it is not a mutable registry. The contract tests, the speed
benchmarks, the benchmark suite, the dataset cards, the documentation page and the command line
(`python -m startorch list`, `describe`, `generate`) read it (F9).

### 3.7 Writing expressions

- `ops` gives functions, with methods on expressions for the common ones:
  `ops.sum(x, "time")`, `x.sum("time")`, `x.exp()`, `ops.take(table, index)`. A class remains only
  for an operation with `invert` or a configuration of its own, and is not the public way to call
  it.
- `@op(infer=...)` stays the extension point.
- `sample(..., dtype=torch.float64)` sets the floating type of one call (F10).

### 3.8 Seed or generator

`rng` keeps accepting an integer, a `torch.Generator` or `None`, as today. The integer is the
reference:

- **An integer** gives repeatable values, and pairs a model with its intervention.
- **A generator** gives a new draw at each call, which suits a training loop: one integer is drawn
  from it, and it advances. Two calls with the same generator object are therefore neither equal nor
  paired: `model.sample(2, rng=g)` and then the same call give different values **[verified]**. The
  guide and the docstrings of `sample`, `do` and `effect` say so.
- `Dataset`, configurations, splits and tasks take an integer only, which can be stored.

A generator alone was considered and rejected (D7). Keyed noise is kept: its fixed cost is about
0.2 ms per call, and 1,024 × 1,000 values take 6.6 ms against 10 ms for `torch.randn` (normal), and
5.3 ms against 2.5 ms for `torch.rand` (uniform) **[verified]**.

## 4. Speed of the current generators

Time of 64 examples with 256 steps, best of up to 7 runs on `main` **[verified]**. Laws and tabular
datasets are mostly under 1 ms and are not listed. The prototypes are hand-written `torch` that
show what the fix can reach, not the final code.

| Generator                                   | `main`, 256 steps | Cause                                                | Fix                                                                    | Prototype                                               |
| ------------------------------------------- | ----------------- | ---------------------------------------------------- | ---------------------------------------------------------------------- | ------------------------------------------------------- |
| `matrix_game`                               | 102 ms            | 2,000 iterations of `softmax`, at any length         | support enumeration                                                    | 98 → 1.1 ms (3 actions), exact                          |
| `retail_demand`                             | 84 ms             | `Poisson` inversion, 2 draws per store, item and day | invert a block of values at once when a rate is above 1                | rates in [0, 10): 60 → 36 ms per 1e6 draws, same values |
| `QueueNetwork`                              | 75 ms             | a Python loop over the events, about 12 operations   | one lookup of the change per event; all the gaps drawn before the loop | not measured                                            |
| `double_pendulum`, `lorenz`                 | 54, 51 ms         | derivative built with `unbind` and `stack`; warmup   | derivatives as fused in-place operations                               | `lorenz` warmup: 34 → 21 ms (a plain loop takes 32 ms)  |
| `network_sir`, `network_diffusion`          | 31, 16 ms         | one step per plan run                                | lowered program (3.3)                                                  | not measured                                            |
| `MertonJumpDiffusion`                       | 26 ms             | `Poisson` and a sum drawn step by step               | write it with `cumsum`, no recurrence                                  | 1,000 steps: 100 → 4.9 ms (values change by rounding)   |
| `mackey_glass`, `SIR`, `lotka_volterra`     | 13 to 23 ms       | one step per plan run                                | lowered program                                                        | not measured                                            |
| `AutoRegressive`, `Arma`, `Garch`, `Heston` | 7 to 14 ms        | one step per plan run                                | lowered program; FFT for a stable `AutoRegressive` or `Arma`           | `AR(2)`, 1,000 steps: 25 → 6.3 ms (loop), 2.1 ms (FFT)  |

Notes:

- **Inversion by blocks** is slower when all rates are at most 1 (11 → 13 ms per 1e6 draws), so it
  is chosen from the largest rate. It applies to `Binomial` too.
- The plan is not what makes `lorenz` slow: the same 509 steps written as a plain loop take 32 ms
  against 34 ms. The other recurrences, whose steps are cheap, gain more from 3.3.
- **Fixed costs.** A law costs about 50 µs (a chain of 100 `Normal` samples one example in 5 ms, and
  1,000 in 44 ms, after 65 ms of construction). The lowered program targets 10 µs.
- The warmup of chaotic systems is work that cannot be removed, only made cheaper. A `warmup` of
  500 steps is 50 times the work of a series of 10 steps, which each recipe should say.

## 5. Public API after the change

| Today                                                | After                                              |
| ---------------------------------------------------- | -------------------------------------------------- |
| `Normal(shape=(5,), axes="time")`                    | `Normal(shape=("time", 5))`                        |
| `erdos_renyi(num_nodes=20)`                          | `erdos_renyi().sample(4, sizes={"num_nodes": 20})` |
| `Scan(init, step, output="x")`                       | `scan(init, step, over="time")["x"]`               |
| `Sum()(x)`, `Exp()(x)`                               | `x.sum("name")`, `x.exp()`, `ops.sum(x, "name")`   |
| `TabularPrior().sample(seed=i).sample(16)` in a loop | `tabular_task().sample(16, tasks=n)`               |
| `sample(n, rng=0)`                                   | `sample(n, rng=0, dtype=...)`                      |
| `Model.queries` set at import                        | `Model` in `startorch.model`, above `queries`      |
| values of a seed, saved configurations               | change once, no converter                          |

`Model`, `do`, `update`, `log_prob`, `posterior`, `condition`, `effect`, `keep`, `ref`, `shared`,
`tasks`, `split`, the law names, `prev`, `lags`, the `_target_` format and `data` stay.

## 6. New generators and functionalities

Each item is one pull request after its prerequisite (the step of section 7 in brackets). Priority 1
is useful and small; priority 2 needs the new core; priority 3 should be confirmed by a user need.

### Generators

| Priority | Domain          | Add                                                                                                                            |
| -------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| 1        | Data quality    | Operations and recipes for censoring, truncation, selection bias, measurement error and unit errors, each with the clean value |
| 1        | Relational      | Noisy duplicate records with the true entity of each row, for entity resolution                                                |
| 1        | Events          | Transaction streams with rare fraud episodes and their labels                                                                  |
| 2 [6]    | Physics         | Springs, charged particles and N-body systems with the true interaction graph, for relational inference                        |
| 2 [6]    | Control         | Linear quadratic control with the optimal controller, and pendulum-like control tasks                                          |
| 2 [6]    | Spatio-temporal | Gaussian fields on a grid, traffic on a road graph, spatial point processes                                                    |
| 2 [6]    | Reasoning       | Execution traces of small random programs, register machines and permutation composition, with the scratchpad                  |
| 2 [3]    | Optimization    | Assignment, knapsack and routing instances with their exact solution for small sizes                                           |
| 2 [8]    | Tables          | A prior of tables from random causal graphs with categorical columns, missing values and imbalance, batched over tasks         |
| 3        | Finance         | A limit order book, and a factor market with its true exposures                                                                |
| 3        | Relational      | Multi-table data from a schema (keys, cardinalities, causal links across tables)                                               |

### Functionalities

| Priority | Add                                                                                                                                |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| 1 [2]    | The catalogue, and from it a benchmark suite over every dataset with an oracle                                                     |
| 1        | `calibrate(recipe, argument, target_score=...)`: the difficulty that gives a Bayes accuracy or an oracle score, found by bisection |
| 2 [9]    | Conditional generation: `model.sample(n, given={...})`, exact where `posterior` is, otherwise with the effective sample size       |
| 2        | A report of a dataset: balance, correlations, oracle score and shift between two severities                                        |
| 3 [4]    | Compilation of a program with `torch.compile`, if the lowered program makes it possible                                            |

Out of scope: images, audio, natural language, and general probabilistic inference (MCMC,
variational inference).

## 7. Changes to reach the target state

One branch and one pull request per step, stacked where they touch the same files. `main` works
after each step, and each step updates the guide pages that it changes.

| Step | Branch                           | Change                                                                                                                                                   | Fixes  | Breaking | PR                                             |
| ---- | -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ | -------- | ---------------------------------------------- |
| 1    | `bugfix/align-inverted-inputs`   | Align the inputs of inversions by name; densities of shared-only models.                                                                                 | B1, B2 | no       | 1360                                           |
| 2    | `feat/add-dataset-catalogue`     | Metadata of `recipe`, catalogue, contract tests and speed budgets read from it.                                                                          | F9     | no       | 1361                                           |
| 3    | `bugfix/solve-matrix-games`      | Support enumeration for `matrix_game`.                                                                                                                   | B3     | yes      | 1362                                           |
| 4    | `refactor/lower-to-program`      | Program with resolved slots; `Scan` runs it. Same values.                                                                                                | F4     | no       | 1364                                           |
| 5    | `perf/hoist-loop-invariants`     | Drop "Prefix-stable" from the guide and its tests; fold, hoist and batched rewrites, FFT filter; faster samplers and derivatives. One pull request each. | F4     | values   | 1365, 1366, 1367, 1368, 1369, 1370, 1371, 1372 |
| 6    | `feat/add-general-scan`          | State with dimensions, several outputs, `over=`, nesting; replace the loop operations.                                                                   | F1, F3 | yes      |                                                |
| 7    | `refactor/merge-axes-into-shape` | Named dimensions in `shape`, default sizes.                                                                                                              | F2     | yes      |                                                |
| 8    | `refactor/draw-structures`       | Priors become recipes with shared structures. Keep them if padding is too slow.                                                                          | F5     | yes      |                                                |
| 9    | `feat/add-gaussian-posterior`    | Linear Gaussian posterior and starts of recurrences.                                                                                                     | F6, F7 | no       |                                                |
| 10   | `refactor/move-model-package`    | `startorch.model` above `queries`; split `expr.py` and `plan.py`.                                                                                        | F8     | yes      |                                                |
| 11   | `refactor/add-op-functions`      | Functions and methods; `dtype` of `sample`.                                                                                                              | F10    | yes      |                                                |
| 12+  | `feat/add-<item>`                | The items of section 6, by priority.                                                                                                                     |        | no       |                                                |

Steps 1 to 5 are worth doing even if the rest is rejected. Steps 6, 7, 8 and 11 change the API, so
they are best released together. Step 7 touches nearly every dataset: it is one stack, with the core
first and then one pull request per domain.

## 8. Tests and gates

The rules of `CLAUDE.md` apply. Each property gets a **contract test over every dataset of the
catalogue and every public law and process**.

- **Densities** (steps 1 and 9): every variable that is not a listed exception has a finite
  `log_prob` on its samples, with two sizes of each named dimension and several tasks. Posteriors
  are compared with enumeration or with the joint Gaussian on small cases.
- **Program and passes** (steps 4 and 5): golden values of every dataset, recorded before step 4,
  are equal; each pass is compared with the program without it, up to rounding; changing the noise of
  a step changes no earlier value beyond rounding.
- **Scan** (step 6): each replaced loop operation gives the values of the old one.
- **Dimensions** (step 7): the values for the default sizes equal the ones of the former arguments,
  or the change is listed.
- **Structures** (step 8): the distribution of the structures matches the former prior, and 1,000
  tasks are at least 10 times faster than the loop (not measured yet).
- **Speed**: every dataset is timed against its budget and against `main`. No step makes one slower
  than 1.2 times.
- **Gates**: `ruff`, `ty`, `import-linter`, doctests and coverage.

## 9. Decisions for the maintainers

The design assumes each recommendation.

| #   | Decision                  | Recommendation                                                                                                               | Alternative and its cost                                                                                   |
| --- | ------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| D1  | `shape` and `axes`        | **Merge them.** One notion, and every size can be given when sampling.                                                       | Keep both and only allow axes in a scan state: much less churn, but sizes stay fixed in recipes.           |
| D2  | Loops                     | **One general `scan`.**                                                                                                      | Custom operations per dataset: faster to write once, but no density and no optimization.                   |
| D3  | Speed                     | **Own lowered program.**                                                                                                     | `torch.compile`: needs a compiler at run time, fails on `sample` today, and does not hoist draws.          |
| D4  | Priors                    | **Shared structures**, removed only if the speed gate of step 8 holds.                                                       | Keep `Prior`: simple and flexible, 8 to 28 ms per task.                                                    |
| D5  | Values after optimization | **May change by rounding** between releases and sizes; batching only by rounding. Other sizes need not keep the same values. | Prefix-stable and bit-identical: no `cumsum` rewrite, FFT filter or fused derivative.                      |
| D6  | Large matrix games        | **Raise** above the limit of exact enumeration.                                                                              | Iterations, returned with the exploitability as a variable, or an LP solver as an optional dependency.     |
| D7  | Source of randomness      | **Integer or generator**, the integer as the reference (3.8).                                                                | Generator only: idiomatic `torch`, but no pairing with an intervention, and `Dataset` needs a seed anyway. |

## 10. Not covered

- CUDA, MPS, Windows, free-threaded Python, CI and the release process were not reviewed. All
  timings are of one CPU, and an accelerator would pay more for the Python loops.
- The laws, `plot`, `data` and `utils` were not audited one by one: the findings come from `core`,
  `processes`, the slowest datasets, probes of the public API and the contract cases.
- The gains of section 4 without a prototype, and the ones of the lowered program, are estimates.
