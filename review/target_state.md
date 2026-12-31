# `startorch`: target state and the changes to reach it

`startorch` generates synthetic data (tensors, sequences, time series, small datasets) with
PyTorch, from recipes that the user composes. This document gives, first, the **properties** the
package must have, then what differs today, the target design, and the changes to make to `main`
(`d7dd7910`).

It replaces the previous version, whose plan is merged (pull requests 1063 to 1070), as are the
features of [`roadmap.md`](roadmap.md). The package now has many generators. What limits it next is
the **shape of the library**: how pieces are composed, how randomness flows through a composition
and how many interfaces a contributor has to learn. This version redesigns those three.

Items marked **[verified]** were reproduced with throw-away scripts (Python 3.14.10, torch 2.16.0,
coola 2.0.1, macOS, CPU); **[reading]** comes from the code. Nothing in `src`, `tests` or `docs` was
changed.

## Constraints

1. **Simple and easy to maintain.** A rule is enforced in one place. A redesign has to remove more
   concepts than it adds.
2. **Breaking changes are accepted.** `0.3.0` is not released and the API is not stable. No alias
   and no deprecation period. The future state matters more than the past one.
3. **No new dependency.** The required ones become `torch`, `coola` and `batchtensor`
   (`typing-extensions` is removed), with `matplotlib` and `numpy` optional.
4. **No visible slowdown** of the generation of a batch.

## 1. Properties of the package

_(new)_ is not in [the user guide](../docs/docs/guide/properties.md) today, _(changed)_ replaces or
extends a statement of the guide.

| Property                          | Statement                                                                                                                                                                                                                                              | Enforced by                             |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------- |
| Caller-owned shape                | A generator fills the `size` it is given: a tensor of shape `size`, or a batch (`dict`) whose values start with `size`. A dimension of length 0 is valid. A negative or non-integer dimension, or a number of dimensions it does not support, raises. | `Generator.generate`                    |
| Batch-independent                 | No object fixes a batch size or a sequence length, except stored data (`Vanilla`), which bounds them.                                                                                                                                                  | contract tests                          |
| Composable _(changed)_            | Any combinator accepts any generator, of tensors or of batches, when it makes sense. A child is an object, a configuration or a number.                                                                                                              | one `Generator` class, `compose`        |
| Checked composition _(new)_       | A batch generator declares its keys. A missing key, a duplicated key or a tensor where a batch is expected raises **at construction**, not at the first batch.                                                                                        | `Generator.keys`, `Transformer.out_keys` |
| Stable under composition _(new)_  | The values of a child depend on the seed and on its **name** in its parent, not on its siblings. Adding, removing or reordering a key, or changing how a parameter is generated, does not change the other values.                                    | `core.rng.split`                        |
| Reproducible                      | Randomness comes only from `rng` (`None` means the global `torch` generator). The same seed, size, release, `torch` version and device give the same values.                                                                                          | golden tests                            |
| Pure                              | No call changes the object, its arguments or its input. No object is stateful, and the package has no mutable global registry. A generated tensor belongs to the caller.                                                                              | contract tests                          |
| One device rule _(changed)_       | A generator returns values on the device of `rng`, or on the default device. An op and a transformer keep the device of their input. **Building** an object works under any default device.                                                           | `utils.device`, contract tests          |
| Predictable dtype                 | Sampled floating values have `torch.get_default_dtype()`; indices, states and tokens are `int64`; the dtype never depends on the draws.                                                                                                              | `core.domain`, contract tests           |
| Correct _(changed)_               | A law returns samples of the documented law within its bounds. A dataset matches its definition. A process that diverges (non-stationary coefficients) raises.                                                                                        | law and dataset tests                   |
| Padding-safe _(new)_              | If a batch has a `mask`, it is `True` on the real steps, which come first. Every combinator and transformer keeps this true or raises.                                                                                                                | one mask helper, contract test          |
| Strict                            | A wrong argument raises at construction (`TypeError` or `ValueError`) with its name. Nothing is silently truncated, wrapped, broadcast or ignored.                                                                                                    | `core.domain`, `coola.validation`       |
| Configurable                      | Every object is built from `{"_target_": ...}` with plain data only, and `to_config` gives that configuration back as **standard** JSON. The wrong kind of object raises `TypeError`.                                                                 | `Component`                             |
| Few concepts _(new)_              | Three things to implement: a `Generator` (makes data from a size), an `Op` (tensors to a tensor) and a `Transformer` (batch to batch). One class per behaviour, one way to get an output.                                                            | review rule, layering contracts         |
| Extensible with one method        | A custom generator, op or transformer implements one method (a batch generator also lists its keys). Size checks, `repr`, configuration and every combinator come for free.                                                                          | the three base classes                  |
| Lazy optional libraries           | Only `plot` uses `matplotlib` and `numpy`; importing `startorch` needs neither.                                                                                                                                                                        | `lazy_exports`, integration test        |
| PyTorch first, `coola` consistent | Data is a `torch.Tensor`, a number or a nested list. A helper of `coola` is used, not rewritten.                                                                                                                                                       | review rule                             |

Not guaranteed, and documented as such: identical values across releases, `torch` versions or
devices; full MPS support; the exclusive upper bound to the last bit; the domain of an elementwise
`torch` operation; and safety of a configuration from an untrusted source.

## 2. What differs today

`main` is healthy: 3,020 unit tests pass with 100% line and branch coverage, the whole test suite
gives 5,007 passed and 484 skipped, and `ruff`, `ty` and the 5 `import-linter` contracts are clean,
with no `noqa`, `type: ignore` or `pragma` in `src` **[verified]**. The gaps below are mostly gaps
of design, which coverage does not show.

### 2.1 Design

| #   | Property                 | Today                                                                                                                                                                                                                                                                                  | Evidence       |
| --- | ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | Stable under composition | All the children share one stream. `Fields({"b": Normal()})` and `Fields({"a": Normal(), "b": Normal()})` give different `b` for the same seed. So `reproducibility.md` has to list the order of the draws of about 45 classes, and every refactor of a generator changes its values. | **[verified]** |
| F2  | Checked composition      | `Transform(SwissRoll(), Remove(["nope"]))` and `Combine("add", ["x", "y"], "z")` on it are built. They fail at the first batch.                                                                                                                                                       | **[verified]** |
| F3  | Composable               | Tensors and batches are two parallel worlds: `Choice`, `Periodic`, `Transform`, `Vanilla` and `Sequential` each exist twice under the same name. `Choice` and `Periodic` share their logic only through helpers.                                                             | **[verified]** |
| F4  | Few concepts             | Six interfaces: tensor, sequence and example generators, tensor and example transformers, mechanisms. A mechanism is a tensor transformer with weights; `Combine` is a transformer with several inputs.                                                                                 | **[reading]**  |
| F5  | One way                  | `a + b` can be `tensor.Add`, `Combine("add", ...)` or a transformer. The operations are split between classes (`Add`, `SineWave`, `Clamp`) and two public mutable dicts (`UNARY_OPS`, `COMBINE_OPS`). `Fields` is a `DAG` with only roots.                                            | **[reading]**  |
| F6  | Few concepts             | A law is written twice: a function in `random/functions.py` (1,151 lines) and a class that checks the constant parameters again.                                                                                                                                                       | **[reading]**  |
| F7  | Scalable                 | `startorch.example` exports 44 names in one flat namespace that mixes tabular data, sequence tasks, time series and combinators.                                                                                                                                                       | **[verified]** |
| F8  | Strict                   | 9 places check `len(size) != 2` by hand, because a class can only declare a minimum number of dimensions.                                                                                                                                                                              | **[verified]** |

One dependency can also go **[verified]**:

| #   | Today                                                                                                                                                                                                                                    |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| F13 | `typing-extensions` is a required dependency only for `override`, imported by 12 modules of `src` and 6 test modules. `typing.override` exists from Python 3.12, and the package supports 3.11. `torch` installs it anyway. |

### 2.2 Wrong or unexpected results

| #   | Property     | Today                                                                                                                                                                    | Evidence       |
| --- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------- |
| F9  | Padding-safe | `example.Periodic(Copy(min_length=1), 5)` repeats the mask with the values: a row is `TTTFFTTTFFTT`, so real steps follow padded steps.                                  | **[verified]** |
| F10 | Correct      | `VectorAutoRegressive([[3.0]])` and `Arma(ar=[3.0])` return `inf` or `nan` after a few hundred steps, without an error.                                                  | **[verified]** |
| F11 | Device rule  | Under `torch.device("meta")`, `Normal()`, `Markov(...)` and `Classification()` fail **at construction**: constant checks and weights are built on the default device. | **[verified]** |
| F12 | Configurable | The configuration of a tensor with `nan` is written as the token `NaN`, which is not JSON. `write_shards` puts it in `dataset.json`.                                     | **[verified]** |

## 3. Target architecture

```text
           Generator                 Op                      Transformer
   size, rng -> Tensor | Batch   *tensors, rng -> Tensor   batch, rng -> batch
                 \____________________|____________________________/
                                  Component   (repr, config, resolve)
```

### 3.1 One `Generator`

```python
class Generator(Component, ABC):
    keys: tuple[str, ...] | None = None  # None: generates a tensor
    min_ndim: int = 0
    max_ndim: int | None = None

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> Data: ...

    @abstractmethod
    def _generate(self, size: Size, *, rng: torch.Generator | None) -> Data: ...
```

- `TensorGenerator`, `SequenceGenerator` and `ExampleGenerator` become this class. A sequence
  generator only sets `min_ndim = 2`; `sequence` stays as a package.
- `keys` replaces the three base classes where a type was checked: a slot for a tensor requires
  `keys is None`, a slot for a batch requires keys. A combinator computes its keys from its
  children, so F2 and duplicated keys raise at construction, with no batch drawn.
- Only names are declared. Shapes and dtypes are **not**: that would need a schema language and
  two methods per class.
- `min_ndim` and `max_ndim` replace the hand-written checks (F8).

### 3.2 One `Op`

```python
class Op(Component, ABC):
    num_inputs: int = 1

    def apply(self, *inputs: Tensor, rng: torch.Generator | None = None) -> Tensor: ...
```

It replaces `TensorTransformer`, `Mechanism`, the entries of `COMBINE_OPS` and `UNARY_OPS`, and the
arithmetic generators. One object works in the three places:

```python
import startorch.op as ops
from startorch.compose import Map, Transform
from startorch.example import Graph, Node
from startorch.tensor import Normal, Shaped, Uniform
from startorch.transformer import Apply

Map(ops.Add(), Normal(), Uniform())  # generator of tensors
Transform(Graph({"a": Normal()}), Apply(ops.Abs(), ["a"], "b"))  # on a batch
Graph(  # in a graph
    {"z": Shaped(Normal(), 4), "x": Node(["z"], ops.Affine(4, 8, seed=1), noise=Normal(std=0.1))}
)
```

- `ops.Affine`, `ops.MLP`, `ops.Lookup`, `ops.Argmax` and `ops.Threshold` are the mechanisms.
- A `Node` with several parents and an op of one input concatenates them on the last dimension, as
  today; an op of several inputs receives one tensor per parent.
- A custom operation is a class, so the two mutable dictionaries are removed.
- `SineWave` and `tensor.Linear` become ops used through `Map`.

### 3.3 Named random streams

```python
def split(rng: torch.Generator | None, names: Sequence[str]) -> dict[str, torch.Generator]:
    """Draw one integer from rng, then make one generator per name, seeded with
    sha256(integer, name), on the device of rng."""
```

- Every composite (law parameters, `Map`, `Graph`, `Union`, `Merge`, `Choice`, `Periodic`,
  `Sequential`, datasets with several random parts) gives each child its own stream, named by the
  key, the parameter name or the position.
- A composite consumes **one draw** of its parent, whatever the number of its children.
- Only a leaf law has an order of draws, so the order table of `reproducibility.md` is removed.
- Positions are names only where they mean something (the operands of `Map`, the choices of
  `Choice`): there, inserting an item does change the following ones.
- `data.BlockDataset` uses the same seed derivation for its blocks.

The public signature does not change: callers still pass a `torch.Generator`.

### 3.4 Combinators written once

`startorch.compose` works on any generator, tensor or batch.

| Class                        | Replaces                                                  |
| ---------------------------- | --------------------------------------------------------- |
| `Map(op, *generators)`       | `Add`, `Sub`, `Mul`, `Div`, `Fmod`, `SineWave`, `Linear`  |
| `Transform(generator, t)`    | the two `Transform` (`t` is an op or a transformer)       |
| `Choice`                     | `tensor.Choice`, `example.Choice`                         |
| `Periodic`                   | `sequence.Periodic`, `example.Periodic`                   |
| `VariableLength`             | `example.VariableLength`                                  |
| `Vanilla`                    | `tensor.Vanilla`, `example.Vanilla`                       |
| `Union`, `Merge`             | the same classes of `example`                             |
| `Sequential` (in `transformer`, in `op`) | stays one per kind: the two signatures differ |

`Graph` (in `example`) replaces `Fields` and `DAG`: a node is a generator of tensors or a `Node`.
`Choice`, `Periodic` and `Vanilla` apply the same code to a tensor and to each value of a batch,
through one private `map` over the two cases, so there is no general pytree support. `Periodic`
raises on a batch with a `mask` (F9).

### 3.5 One table of parameter domains

```python
REAL = Domain(finite=True)
POSITIVE = Domain(finite=True, low=0.0, low_inclusive=False)
PROBABILITY = Domain(finite=True, low=0.0, high=1.0)
```

A law declares the domain of each parameter **once**. The function of `random` uses it on the
sampled values; the generator uses it on constant values at construction. `resolve_parameter`,
`resolve_probability`, `resolve_int` and most `validate_*` calls of the laws become one
`resolve(value, name, domain)` (F6). Each law keeps an explicit `__init__`, so that signatures stay
readable; no class is generated at run time. Constant checks and dataset weights are computed on
the CPU (F11).

The domain of a process is checked too: `Arma` and `VectorAutoRegressive` raise for coefficients
whose companion matrix has a spectral radius of 1 or more (F10).

### 3.6 Layout and layering

```text
startorch/
  core/         Component, Generator, Op, Transformer, Full, rng, domain, recipe
  random/       one function per law, the truncated sampler
  op/           arithmetic and elementwise ops, matrix ops, Affine, MLP, Lookup
  tensor/       laws and tensor generators without a time axis
  sequence/     generators that need a time axis
  transformer/  Apply, Select, Remove, Sequential, corruptions
  compose/      the combinators of 3.4
  example/      Graph; tabular/, task/, timeseries/ (one sub-package per family of datasets)
  data/         BlockDataset, write_shards
  plot/         matplotlib
  utils/        device, mask, tensor, validation
```

Layers, from the top: `data`, then `example | plot`, `compose`, `sequence`,
`tensor | transformer`, `op`, `core`, `random`, `utils`. The `ignored_imports` exception of today
goes away, because `core.Generator` is below the transformers. Each dataset family exports its own
names, so a new family does not grow a flat list (F7).

### 3.7 No `typing-extensions`

The `@override` decorators are removed, and the package keeps Python 3.11. The decorator does
nothing at run time; without it, a type checker no longer reports a method that stops overriding one.
`ruff` allows unused parameters only in marked methods, so they are named in a `del` statement.
The abstract methods still fail at construction if a class does not implement them.
`typing-extensions` leaves `pyproject.toml`, `uv.lock` and the dependency table of the README. An
install does not get smaller, because `torch` depends on it: the gain is one version range less to
maintain.

## 4. Public API after the change

| Today                                                      | After                                        |
| ---------------------------------------------------------- | -------------------------------------------- |
| `TensorGenerator`, `SequenceGenerator`, `ExampleGenerator` | `core.Generator`                             |
| `TensorTransformer`, `Mechanism`                           | `core.Op`                                    |
| `ExampleTransformer`                                       | `core.Transformer`                           |
| `startorch.mechanism`, tensor transformers                 | `startorch.op`                               |
| `tensor.Add(terms)`                                        | `compose.Map(op.Add(), *terms)`              |
| `Apply(t, input_key="a", output_key="b")`, `Combine`       | `Apply(op, ["a"], "b")`                      |
| `SamplePoisson`, `SampleExponential`                       | `Graph` node with an op that samples the law |
| `example.Fields`, `example.DAG`                            | `example.Graph`                              |
| `example.Friedman1Regression`, `example.Copy`, ...         | `example.tabular.*`, `example.task.*`        |
| `utils.recipe.sample_recipe`                               | `core.sample_recipe`                         |
| the values of a seed                                       | all composed generators change once          |
| saved configurations                                       | `_target_` paths change, no converter        |

The `generate(size, *, rng=None)` signature, the configuration format and the leaf laws stay.

## 5. Dependents

- **Docs.** All the guide pages and `refs/`; new pages for `op` and `compose`; the order table of
  `reproducibility.md` is removed; the README.
- **Tests.** The unit tests move with the source. The golden values change in step 2 only (step 1 changes the fixed results).
  `tests/package/checks.py` runs against the published package.
- **Notebooks and benchmarks.** Update the calls; notebooks do not run on pull requests, so run
  them in the pull requests that change these calls.
- **Tracking.** The PR numbers in section 7, and `roadmap.md`, whose sketches use the old names.

## 6. Evidence: prototypes

A prototype of `split` (section 3.3) with a small graph, on CPU **[verified]**:

| Check                                                       | Result     |
| ----------------------------------------------------------- | ---------- |
| a key is unchanged when another key is added                | yes        |
| the order of the keys does not change the values            | yes        |
| the parent stream is the same after 1 or 3 children         | yes        |
| `rng=None` is reproducible with `torch.manual_seed`         | yes        |
| the children are on MPS when `rng` is                       | yes        |
| one child of size `(1,)`: shared stream, split              | 1.5, 7.0 µs |
| four children of size `(1,)`                                | 5.2, 21.8 µs |
| one child of size `(64, 128)`                               | 84, 90 µs  |
| four children of size `(64, 128)`                           | 340, 353 µs |

The overhead is about 5 µs per child, fixed. It is small for a batch and large for a loop that
generates one example at a time, which `BlockDataset` already avoids.

Not prototyped: the unified `Generator`, the ops, the `keys` checks and CUDA.

## 7. Changes to reach the target state

One branch and one pull request per step, stacked. Each step updates its tests and docs and leaves
`main` working. A step that moves many files can be cut by package.

| Step | Branch                             | Change                                                                                        | Fixes       | PR  |
| ---- | ---------------------------------- | --------------------------------------------------------------------------------------------- | ----------- | --- |
| 1    | `bugfix/fix-composition-results`   | Mask of `Periodic`, stationarity, construction on any device, standard JSON.                 | F9 - F12    |     |
| 2    | `feat/add-random-streams`          | `split`, used by every composite. New golden values.                                          | F1          |     |
| 3    | `refactor/add-core-package`        | `core`: `Component`, `Generator` with `keys` and `ndim` bounds; remove the three bases.       | F2, F8      |     |
| 4    | `refactor/unify-ops`               | `op` package; remove mechanisms, tensor transformers, the two dictionaries, `Combine`.        | F4, F5      |     |
| 5    | `refactor/unify-combinators`       | `compose` package.                                                                            | F3          |     |
| 6    | `feat/add-graph-generator`         | `Graph` replaces `Fields` and `DAG`.                                                          | F5          |     |
| 7    | `refactor/declare-law-domains`     | Section 3.5.                                                                                  | F6          |     |
| 8    | `refactor/split-example-packages`  | Dataset families.                                                                             | F7          |     |
| 9    | `docs/update-properties`           | Properties of section 1, guides, README, notebooks.                                           |             |     |
| 10   | `chore/remove-typing-extensions`   | Section 3.7.                                                                                  | F13         | #1145 |

Steps 1 and 10 stand alone and are worth doing even if the redesign is not accepted. Step 2 does
not depend on the refactors and gives the largest gain for the smallest change.

## 8. Tests and gates

The rules of `CLAUDE.md` apply. Each property gets a **contract test over every public class**,
found by walking the packages, so a new class cannot miss it:

- **Keys**: the keys of a generated batch equal `keys`, also for a size of 0.
- **Streams**: for each composite, adding a sibling leaves the values of the others equal.
- **Mask**: each combinator and transformer, given a padded batch, keeps the mask a prefix or
  raises.
- **Device and dtype**: each class is built under the `meta` default device; values follow `rng`
  and the default dtype.
- **Configuration**: `resolve(json.loads(json.dumps(x.to_config(), allow_nan=False)))` has the same
  `repr` and gives the same values.
- **Gates**: `ruff`, `ty`, `import-linter`, doctests, 100% coverage, the benchmarks of
  `benchmarks/` and `tests/integration` compared with `main`.

## 9. Decisions for the maintainers

The design assumes each recommendation. D8 is decided.

| #   | Decision                              | Recommendation                                                                                                 | Alternative and its cost                                                          |
| --- | ------------------------------------- | -------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| D1  | Named streams (3.3)                   | **Yes.** One change of values buys stable values afterwards.                                                   | Keep one stream: no overhead, and every composition change keeps changing values. |
| D2  | One `Generator` for tensors and batches | **Yes.** `generate` is typed `Tensor \| dict`, which is less precise for type checkers.                      | A generic `Generator[T]`: precise, but `resolve` and configurations lose `T`.     |
| D3  | Declare keys only                     | **Keys only.**                                                                                                 | Full schema: catches shape errors early, at the cost of a method in every class.  |
| D4  | Arithmetic shortcuts                  | **Remove** `Add`, `Sub`, ...; `Map` is the one way.                                                            | `a + b` on generators: short, but a second way and hidden objects in configs.     |
| D5  | Non-stationary processes              | **Raise.**                                                                                                     | A `max_abs_value` clamp, as `AutoRegressive`: silently another process.           |
| D6  | `sequence.AutoRegressive` and `Arma`  | **Keep both** for now: the first draws its coefficients for each row.                                          | One class with generator coefficients: needs a design of the warm-up.             |
| D7  | `sequence.Cache` (pull request 1043)  | **Decline.** It is stateful and ignores `rng`.                                                                 | Exceptions to "Pure" and "Reproducible".                                          |
| D8  | `override` without `typing-extensions` | **Decided:** remove the decorators and keep Python 3.11.                                                              | Require Python 3.12 and use `typing.override`: keeps the check, drops 3.11.       |

## 10. Not covered

- No new law or dataset.
- No `device` or `dtype` argument on `generate`: they follow `rng` and the `torch` defaults.
- No `torch.compile` or `vmap` support, and no vectorization of the loops over time.
- No streaming `IterableDataset`; `BlockDataset` stays map-style.
- CUDA, Windows and thread safety were not checked. CI and the release process were not reviewed.
