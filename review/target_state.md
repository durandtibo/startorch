# `startorch`: target state and the changes to reach it

`startorch` generates synthetic data (tensors, sequences, time series, small datasets) with
PyTorch, from recipes that the user composes. This document gives, first, the **properties** the
package must have, then the design that makes them true by construction, then the changes to make to
the current implementation (`main`, `66d58e6`). The aim is a small library that is easy to
maintain: **one entry point that checks the size, one rule for the device, one way to resolve an
argument, and one way to create each thing**. Breaking changes are accepted, and the future state is
more important than the past one.

It replaces the previous version of this document. The plan of that version is merged (pull
requests 1029 to 1037): the `size` contract, `Configurable`, the mixture helper,
`FlatExampleGenerator`, `Combine` and the reuse of `coola` are the starting point, not the goal.

Evidence comes from probes and throw-away prototypes run on `66d58e6` (Python 3.14, torch 2.16.0,
coola 2.0.1, batchtensor 0.2.0, Apple MPS), with scripts kept outside the repository. Items marked
**[verified]** were reproduced; **[reading]** comes from the code. Nothing in `src`, `tests` or
`docs` was changed.

## 1. Properties of the package

Every design choice below exists to make one of these true **by construction** (in a base class or
a shared helper) instead of by the discipline of each class.

| Property                   | Statement                                                                                                                                                                                                                           | Enforced by                                                   |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| Caller-owned shape         | A generator fills the `size` it is given: a tensor of shape `size`, or a dict whose values start with `size`. A sequence is `(batch, seq, *feature)`. A dimension of length 0 is valid. A negative or non-integer dimension raises. | the `generate` method of the base classes                     |
| Composable                 | Every value parameter accepts a generator, a configuration `dict` or a number (Python or NumPy real).                                                                                                                               | `resolve_parameter`                                           |
| Configurable               | Every object is built from `{"_target_": ...}` with plain data only (numbers, strings, lists, dicts). The wrong kind of object raises `TypeError` and is not built. `repr` lists the constructor arguments.                         | `Configurable`                                                |
| Reproducible               | Randomness comes only from `rng` (`None` means the global torch RNG). The same seed, size, release, torch version and device give the same values. The order of the draws is part of the contract.                                  | golden tests                                                  |
| Pure                       | `generate` and `transform` never change the object, its arguments or their input. No object is stateful. An object never shares data with the arguments it was built from. A generated or transformed tensor belongs to the caller. | copy at construction, out-of-place operations, contract tests |
| One device rule            | A generator returns values on the device of `rng`, or on the default device of `torch` if `rng` is `None`. A transformer returns values on the device of its input.                                                                 | `utils.device.get_device`                                     |
| Predictable dtype          | Sampled floating values have `torch.get_default_dtype()`; class indices and states are `int64`; a recipe of numbers follows the numbers (all integers give `int64`). The dtype never depends on the draws.                          | `sample_float`, the mixture helper                            |
| Correct                    | A distribution returns samples of the documented law and respects its bounds.                                                                                                                                                       | the law table, statistical tests                              |
| Strict                     | A wrong argument raises at construction (`TypeError` for a type, `ValueError` for a value) with a message that names it. Nothing is silently truncated, reinterpreted or ignored.                                                   | `resolve_*`, `coola.validation`, `utils.validation`           |
| Extensible with one method | A custom generator implements one method. The size check, `repr`, configuration and reshaping come for free.                                                                                                                        | the base classes                                              |
| Small surface              | One public name per class, one class per behaviour, one way to create a given output. A module says where a class belongs: `sequence` is for what needs a time axis.                                                                | review rule, `__all__`                                        |
| Consistent with `coola`    | A helper that `coola` provides is used, not rewritten, and names follow `coola` (`validate_*`, `resolve_*`, `make_*`, `sample_*`).                                                                                                  | review rule                                                   |
| Lazy optional libraries    | `matplotlib` is the only optional library. Importing `startorch`, or any of its subpackages, does not import it.                                                                                                                    | `lazy_exports`, package tests                                 |

Not guaranteed, and documented as such:

- **Identical values across releases, torch versions or devices.** Golden tests make a change
  visible; they do not forbid it.
- **Full MPS support.** A feature that needs an operation or a dtype that `torch` does not support
  there (the truncated laws and `Integer` use `float64`) raises the `torch` error.
- **The exclusive upper bound, to the last bit.** A uniform sample can round to `high` when the
  floating spacing is large: `Uniform(16777216.0, 16777218.0)` returns `high` about half of the
  time in `float32` **[verified]**.
- **Per-element structure.** A _structural_ parameter (period, order, change point, sequence length)
  is drawn once per call and shared by the batch. A _value_ parameter is drawn per element. A
  mixture is per row.
- **Meaning of the keys under repetition.** `example.Periodic` repeats every value, the time
  included, so the time of its output is not monotonic.

## Constraints

1. **Simple and easy to maintain.** The target removes code (a stateful cache, no-op transformers,
   one-line factories, repeated checks) instead of adding code next to it. A helper is added only
   where it replaces at least two copies.
2. **Breaking changes are fine.** `0.3.0` is not released and the README says that the API is not
   stable. No alias and no deprecation period. `CHANGELOG.md` lists the changes.
3. **Keep what works.** The `size` contract, `Configurable`, the law table and its `float64`
   sampler, the mixture helper, the golden tests and the lazy plots stay. On `66d58e6`, 2,023 tests
   pass and 83 are skipped, with 100% line and branch coverage, and `ruff`, `ty` and `import-linter`
   are clean **[verified]**. Empty sizes work for the stochastic and structural generators probed,
   `float16`, `bfloat16` and `float64` default dtypes work, and the objects can be pickled
   **[verified]**.
4. **Required dependencies stay** `torch`, `numpy`, `coola`, `batchtensor`.

## 2. What differs today

The tests cover every line, so these are behaviours that no test asks about.

| #   | Property                | Today                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Evidence       |
| --- | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | Caller-owned shape      | A negative dimension returns data of another shape: `sequence.Vanilla(torch.arange(10)).generate((-1,))` gives 9 values, `example.Vanilla` with `(-3,)` gives 7, and `Constant(1.0).generate((2, -1))` gives shape `(2, 1)`. Elsewhere the same mistake is a `RuntimeError` of `torch`. No class checks `size`.                                                                                                                                         | **[verified]** |
| F2  | One device rule         | With `torch.set_default_device("mps")`, `Multinomial` returns CPU values, and `BlobsClassification.make_uniform_centers()` and `LinearRegression.make_uniform_weights()` raise a device error. `get_generator_device(None)` returns `None`, which each caller reads in its own way.                                                                                                                                                                     | **[verified]** |
| F3  | One device rule         | `transformer.Exponential().transform` of an MPS tensor without `rng` raises a device error; with a CPU input and an MPS `rng` the output is on MPS. `Vanilla` and `Cache` ignore the device of `rng`. The reproducibility guide says the opposite of both.                                                                                                                                                                                              | **[verified]** |
| F4  | Pure, Reproducible      | `Cache` returns the first batch whatever `rng` is: two seeds give the same data. It is the only stateful class.                                                                                                                                                                                                                                                                                                                                         | **[verified]** |
| F5  | Pure                    | `Sequential([])`, tensor and example, returns its input object, so a change of the output changes the input.                                                                                                                                                                                                                                                                                                                                            | **[verified]** |
| F6  | Strict: silent          | `Markov(torch.ones(3, 3), num_states=5)` generates 3 states. `Select("abc")` and `Remove("abc")` use the keys `a`, `b`, `c`. `Shaped(x, feature_size=(True,))` is a dimension of 1.                                                                                                                                                                                                                                                                     | **[verified]** |
| F7  | Strict: at construction | Accepted, then fail at use (often with `RuntimeError`, `IndexError` or `ZeroDivisionError`) or return `nan`: `Full("a")`, `Shaped(1.0, feature_size=-1)`, a non-square or negative `Markov.transition`, a wrong `init` shape, `LinearRegression` weights that are a scalar, 2D or `nan`, `BlobsClassification` with 1D centers, no center or a `cluster_std` of 0 or less, a negative `Fields.feature_size`. `Multinomial([])` raises a `RuntimeError`. | **[verified]** |
| F8  | Configurable            | `Full(1.0, dtype="float64")` is accepted and fails at `generate`, so a configuration cannot set a dtype (`Cast` accepts a name). A NumPy `cluster_std` scalar is rejected as a shape mismatch.                                                                                                                                                                                                                                                          | **[verified]** |
| F9  | Configurable            | `coola` cannot check that a class method builds the expected class, so `base.py` has a second resolution path (`_is_classmethod_factory`) for the five `make_*` class methods.                                                                                                                                                                                                                                                                          | **[verified]** |
| F10 | Small surface           | `sequence.Linear`, `SineWave` and `Vanilla` need no time axis (they accept a 1D size), against the naming rule of the user guide.                                                                                                                                                                                                                                                                                                                       | **[verified]** |
| F11 | Small surface           | Seven `make_*time*` functions and three `Multinomial` factories are one-line compositions of public classes. The two `Identity` transformers do nothing. `transformer.Exponential` and `Poisson` share their names with generators that do something else (they sample from the rates given as input).                                                                                                                                                  | **[reading]**  |
| F12 | Duplication             | `noise_std` is validated 9 times and added 8 times. A value parameter is resolved then checked in up to three calls (30 calls of `validate_constant`; `LogUniform` checks `low` twice). `validate_sequence_size` is called in 11 places. `_prepare_probabilities` repeats `to_probabilities`. `Circles`/`Moons` and `Friedman2`/`3` share their bodies.                                                                                                 | **[reading]**  |
| F13 | Internal rules          | `src` has 15 `noqa: ARG002`, 2 `A002`, 1 `B024` and 1 `pragma: no cover`, which `CLAUDE.md` forbids as fixes. `AutoRegressive` draws the initial values for the whole sequence and uses `order` of them. `_merge_by_time` checks an empty list that cannot happen.                                                                                                                                                                                      | **[verified]** |
| F14 | Documentation           | The README, `docs/index.md` and `pyproject.toml` describe a time-series library; the package also creates tabular datasets and tensors.                                                                                                                                                                                                                                                                                                                 | **[reading]**  |

## 3. Architecture

### 3.1 Layout and layering

```text
startorch/
  base.py         Configurable
  constants.py    DEFAULT_SEED, FEATURE, TARGET, TIME
  random/         laws.py (law table, truncated sampler), functions.py (one function per law)
  tensor/         TensorGenerator and every generator that needs no time axis
  sequence/       SequenceGenerator and the generators that need a time axis
  example/        ExampleGenerator, FlatExampleGenerator, combinators, datasets
  transformer/    tensor transformers; example/ for dict transformers
  plot/           feature.py, sequence.py (matplotlib)
  utils/          device, keys, mixture, periodic, tensor, typing, validation
```

The `import-linter` layers do not change. The contract of the calls does not change either:

| Kind                 | Call                             | Returns                                               |
| -------------------- | -------------------------------- | ----------------------------------------------------- |
| `TensorGenerator`    | `generate(size, *, rng=None)`    | a tensor of shape `size`                              |
| `ExampleGenerator`   | `generate(size, *, rng=None)`    | a `dict[str, Tensor]`; every value starts with `size` |
| `TensorTransformer`  | `transform(tensor, *, rng=None)` | a new tensor                                          |
| `ExampleTransformer` | `transform(data, *, rng=None)`   | a new `dict[str, Tensor]`                             |

### 3.2 One entry point that checks the size

`generate` is implemented once in each base class, and a child implements `_generate`:

```python
class TensorGenerator(Configurable):
    _min_ndim: ClassVar[int] = 0

    def generate(self, size, *, rng=None):
        return self._generate(validate_size(size, min_ndim=self._min_ndim), rng=rng)

    @abstractmethod
    def _generate(self, size, *, rng): ...


class SequenceGenerator(TensorGenerator):
    _min_ndim = 2
```

- `utils.validation.validate_size(size, *, min_ndim=0, name="size")` accepts a tuple, a list or a
  `torch.Size` of non-negative integers (Python or NumPy, not `bool`) and returns a tuple. It also
  checks `feature_size` of `Shaped` and `Fields`, after an `int` is wrapped in a tuple.
  `validate_sequence_size` is deleted.
- `ExampleGenerator` is the same. `Merge` and `Periodic` set `_min_ndim = 2`, `Choice` sets 1.
- `FlatExampleGenerator` implements `_generate` and asks its children for
  `_generate_flat(num_examples, *, rng)`.
- A custom generator overrides `_generate` instead of `generate` (breaking).
- Transformers have no size, so `transform` stays the method to implement.

### 3.3 One rule for the device

`utils/seed.py` becomes `utils/device.py`:

```python
def get_device(rng):
    return torch.get_default_device() if rng is None else rng.device
```

It always returns a device, so the `or "cpu"` fallbacks disappear.

- **Generators** create every tensor on `get_device(rng)`. `Vanilla` (tensor and example) moves its
  slice there.
- **Seeded factories** draw with `device="cpu"`, the device of their generator, and the data is
  moved
  at `generate` like any data argument.
- **Transformers** return on the device of the input. A stochastic one draws on the device of `rng`
  (the input device if `None`) and moves the result.
- `Cache` is deleted (decision D1): `batch = generator.generate(size, rng=rng)` is the cache.

### 3.4 Arguments: resolved and checked once

| Kind                                                              | Rule                                                                                                                            |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| value parameter (`mean`, `scale`, ...)                            | `resolve_parameter(value, name, *, positive=False)`: returns a generator, and a constant has to be finite (and greater than 0). |
| truncation bounds                                                 | `resolve_bounds(min_value, max_value)`: optional, ordered, may be infinite, not `nan`.                                          |
| structural integer (`period`, `order`, `changepoints`, `seq_len`) | `resolve_int(value, name, *, low)` at construction, `sample_int` at `generate`.                                                 |
| weights and probabilities (`Multinomial`, `Choice`, `Markov`)     | `to_probabilities`: finite, non-negative, positive sum along the last dimension. One implementation.                            |
| data (`Vanilla`, `Lut`, `centers`, `weights`)                     | converted and copied, with the number of dimensions and the values checked (`utils.validation`).                                |
| dtype (`Full`, `Cast`)                                            | `resolve_dtype`: a `torch.dtype` or its name.                                                                                   |
| plain option                                                      | `coola.validation` in `__init__`. A collection of keys rejects a `str`.                                                         |

The first three live in `tensor/base.py` and replace `validate_constant`, `validate_constant_bounds`
and the `partial(validate_integer, ...)` lines. In addition:

- `Markov` uses `num_states` only to call a generator. It raises if `num_states` contradicts the
  shape of data, or the shape of a generated matrix.
- `Full` accepts a number or a `bool` as value.
- `Sequential` rejects an empty list.
- `cluster_std` accepts any real number and has to be greater than 0.

### 3.5 Tensor and sequence generators

- `Linear`, `SineWave` and `Vanilla` move to `startorch.tensor` (F10). The sequence generators are
  `Arange`, `AutoRegressive`, `Cat`, `Constant`, `Cumsum`, `Markov`, `Periodic`, `Sort` and
  `Wiener`, all subclasses of `SequenceGenerator`.
- The seven time functions are deleted (decision D2). `make_uniform_time()` is
  `Sort(Uniform(0.0, 1.0))`, and `make_exponential_time_diff(rate)` is `Cumsum(Exponential(rate))`.
- `AutoRegressive` calls `value` with `(batch, order, *feature)`. Its values change for a seed.

### 3.6 Example generators and datasets

- The class methods become two module functions with a return annotation,
  `make_uniform_blobs` and `make_uniform_linear_regression`, which `coola` can check.
  `Configurable.resolve` becomes a single call of `resolve_object(..., strict=True)`, and
  `_is_classmethod_factory` is deleted (F9).
- `utils.tensor.add_gaussian_noise(values, std, rng=rng)` replaces the eight noise blocks. It draws
  as today, so the values do not change.
- `CirclesClassification` and `MoonsClassification` share a private base class in one module
  (assembly of the two classes, noise, shuffle). `Friedman2Regression` and `Friedman3Regression`
  share the creation of the features.

### 3.7 Transformers

| Need                                | Target                                      | Replaces                                          |
| ----------------------------------- | ------------------------------------------- | ------------------------------------------------- |
| sample from rates                   | `SampleExponential`, `SamplePoisson`        | `transformer.Exponential`, `Poisson`              |
| clamp                               | `Clamp(min_value=None, max_value=None)`     | `Clamp(min, max)`, the names of the distributions |
| apply a tensor transformer to a key | `Apply(transformer, input_key, output_key)` | `input`, `output`                                 |
| combine several keys                | `Combine(op, input_keys, output_key)`       | `inputs`, `output`                                |
| identity                            | removed                                     | the two `Identity`                                |

`MaskSquare` keeps `mask_square_matrix` and `circulant` as private helpers of its module, their only
user; `utils/mask.py` is deleted. `transformer/utils.py` becomes `utils/keys.py`, as a helper shared
by several modules belongs in `utils`.

### 3.8 No suppressed warning

- `ARG002`: a method that ignores `rng` is decorated with `typing_extensions.override`, which states
  that the signature is the parent's; `ruff` then does not report the argument **[verified]**.
  `typing_extensions` is already installed with `torch`, and is declared as a dependency (decision
  D5).
- `A002`: removed by the argument names of section 3.7.
- `B024`: `Configurable` does not inherit `ABC`; the base classes that have an abstract method do.
- `pragma: no cover` of `startorch/__init__.py`: test the fallback version by patching
  `importlib.metadata.version`.

## 4. Public API after the change

| Today                                                       | After                                                      |
| ----------------------------------------------------------- | ---------------------------------------------------------- |
| override `generate` in a custom generator                   | override `_generate` (`_generate_flat` for a flat dataset) |
| (new)                                                       | `sequence.SequenceGenerator`                               |
| `sequence.Linear`, `SineWave`, `Vanilla`                    | `tensor.Linear`, `SineWave`, `Vanilla`                     |
| `sequence.make_uniform_time(a, b)`                          | `Sort(Uniform(a, b))`                                      |
| `sequence.make_<law>_time_diff(...)`                        | `Cumsum(<Law>(...))`                                       |
| `sequence.make_<law>_constant_time_diff(...)`               | `Cumsum(Constant(<Law>(...)))`                             |
| `Multinomial.make_uniform_weights(n)` (and linear, exp)     | `Multinomial(weights)`                                     |
| `BlobsClassification.make_uniform_centers(...)`             | `example.make_uniform_blobs(...)`                          |
| `LinearRegression.make_uniform_weights(...)`                | `example.make_uniform_linear_regression(...)`              |
| `example.Cache`                                             | removed                                                    |
| `transformer.Identity`, `transformer.example.Identity`      | removed                                                    |
| `transformer.Exponential`, `Poisson`                        | `SampleExponential`, `SamplePoisson`                       |
| `Clamp(min, max)`                                           | `Clamp(min_value, max_value)`                              |
| `Apply(..., input, output)`, `Combine(..., inputs, output)` | `input_key`, `input_keys`, `output_key`                    |
| `utils.seed.get_generator_device`                           | `utils.device.get_device`                                  |
| `utils.mask`, `utils.validation.validate_sequence_size`     | removed, `validate_size(size, min_ndim=2)`                 |
| `transformer.utils`                                         | `utils.keys`                                               |

## 5. Dependents

- **Notebooks.** They use the `Multinomial` factories, `make_uniform_centers`,
  `sequence.Linear`, `sequence.SineWave` and `Clamp`. They run nightly only, so run them in the PRs
  that change these names.
- **Docs.** The composing guide uses `transformer.Identity`; the shapes and examples guides use
  `make_uniform_time`; the reproducibility guide states the device rule; the writing guide shows
  `generate`; `refs/utils.md` lists `utils.mask`. The list of generators is regenerated with
  `dev/generate_generator_list.py`.
- **Package tests.** `tests/package/checks.py` runs against the published package.

## 6. Evidence: prototypes

| Prototype                                                                    | Result **[verified]**                                                                                                       |
| ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `validate_size`                                                              | accepts `(2, 3)`, `[2, 3]`, `torch.Size([0, 3])`, `(np.int64(2),)`; rejects `(-1,)`, `(2, -1)`, `(2.0,)`, `(True,)` and `4` |
| concrete device under a `mps` default device                                 | `multinomial` without generator runs on MPS; a CPU generator needs `device="cpu"` and then works                            |
| exponential transform: draw on `rng` or input device, return on input device | correct device for the three mixes of CPU and MPS tried; same values as `main` on CPU                                       |

Not prototyped: the template method in the classes, `resolve_parameter`, and CUDA (no GPU).

## 7. Changes to reach the target state

One branch and one pull request per step, stacked where a step depends on the previous one. Each
step updates its tests, docs, notebooks and `CHANGELOG.md`.

| Step | Change                                                                                                                                                                                   | Fixes         | Breaking                         |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | -------------------------------- |
| 1    | `validate_size`, `generate` in the base classes, `SequenceGenerator`.                                                                                                                    | F1, F12       | yes (custom generators)          |
| 2    | `utils/device.py`, the device rule, remove `Cache`.                                                                                                                                      | F2, F3, F4    | yes                              |
| 3    | `resolve_parameter`, `resolve_bounds`, `resolve_int`, `resolve_dtype`, one `to_probabilities`, data checks, `Markov`, `Sequential`, keys.                                                | F5 to F8, F12 | yes (earlier errors)             |
| 4    | Move `Linear`, `SineWave`, `Vanilla`; delete the time functions, `Multinomial` factories and `Identity`; `make_uniform_blobs` and `make_uniform_linear_regression`; one resolution path. | F9 to F11     | yes                              |
| 5    | Transformer and argument names, `utils/keys.py`, `utils/mask.py`, `override`, `B024`, `pragma`.                                                                                          | F11, F13      | yes                              |
| 6    | Dataset duplication, `add_gaussian_noise`, `AutoRegressive` initial values, dead check.                                                                                                  | F12, F13      | yes (values of `AutoRegressive`) |
| 7    | Add the properties of section 1 to the user guide; describe the library as synthetic data.                                                                                               | F14           | no                               |

Step 1 goes first, because later steps rename methods of the same classes. Steps 2 and 3 can follow
in any order. Step 7 is last.

## 8. Tests and gates

The rules of `CLAUDE.md` apply (one behaviour per test, `match` on every `raises`, a regression test
for every bug, checked to fail without the fix). In addition:

- **Contract tests over every public class**, extending `tests/integration/test_smoke.py` and
  `test_purity.py`: a negative dimension raises; a 0 dimension works; the same seed twice; the
  output
  can be changed without changing the next call or the input; a configuration made of plain data
  builds the object. A new class without a case fails the test.
- **Device tests**: every generator with a CUDA or MPS `rng`, every transformer with an input on the
  device, and both seeded factories under a non-CPU default device. They are skipped without the
  hardware, and CI has no GPU (MPS on the hosted macOS runners is not checked), so the PR of step 2
  says where they were run.
- **Golden values** stay equal, except for `AutoRegressive` in step 6, as a reviewed diff.
- **Gates**: `ruff`, `ty`, `import-linter`, doctests, 100% coverage, notebooks.

## 9. Decisions for the maintainers

The design assumes each recommendation.

| #   | Decision                                         | Recommendation                                                                                                         | Cost of the alternative                                                                                                         |
| --- | ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| D1  | Delete `Cache`                                   | **Yes.** Keeping the batch in a variable does the same, and it is the only class that breaks purity and ignores `rng`. | Keep it and document it as the exception, with a device move. A recipe in a configuration can then still ask for a fixed batch. |
| D2  | Delete the time functions                        | **Yes.** Each is one line of public classes.                                                                           | They read well and check `min_time >= 0`; keeping them keeps seven names.                                                       |
| D3  | `generate` as a template method                  | **Yes.** The size is checked for every generator, custom ones included.                                                | Call `validate_size` in each `generate`: no break, but about 45 calls and nothing enforces them.                                |
| D4  | Move `Linear`, `SineWave`, `Vanilla` to `tensor` | **Yes.** It follows the naming rule.                                                                                   | Keep them and weaken the rule; recipes keep their `_target_`.                                                                   |
| D5  | `typing_extensions.override`                     | **Yes.** A typing statement instead of a suppression, also checked by `ty`.                                            | `del rng` in each method needs no dependency.                                                                                   |
| D6  | Rename `Exponential` and `Poisson` transformers  | **Yes.** Same name, different meaning of the argument.                                                                 | The module path tells them apart.                                                                                               |

## 10. Not covered

- No statistical test of the datasets, and no new distribution.
- No performance work. `Markov` and `AutoRegressive` loop in Python over time (29 ms and 19 ms for
  `(64, 1000)` on this machine, against 1.4 ms for `Wiener`) **[verified]**; add a benchmark before
  optimising. The `random` functions also check their tensors at each call.
- No `device` or `dtype` argument on `generate`: they follow `rng` and the torch defaults.
- Thread safety, CUDA and Windows were not checked.
- CI workflows and the release process were not reviewed.
