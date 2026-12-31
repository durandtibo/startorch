# `startorch`: target state and the changes to reach it

`startorch` generates synthetic data (tensors, sequences, time series, small datasets) with
PyTorch, from recipes that the user composes. This document gives, first, the **properties** the
package must have, then what differs today, the design that makes the properties true by
construction, and the changes to make to the current implementation (`main`, `51208e71`). The aim is
a small library that is easy to maintain: **each property is enforced in one place** (a base class,
a shared helper or one contract test) instead of by the discipline of each class. Breaking changes
are accepted, and the future state is more important than the past one.

It replaces the previous version of this document, whose plan is merged (pull requests 1051 to
1058). The layout, the `_generate` template methods, `Configurable`, the shared bases and the
optional NumPy are the starting point, not the goal.

Evidence comes from probes and throw-away prototypes run on `51208e71` (Python 3.14.10, torch
2.16.0, coola 2.0.1, batchtensor 0.2.0, macOS, CPU), with scripts kept outside the repository. Items
marked **[verified]** were reproduced; **[reading]** comes from the code. Nothing in `src`, `tests`
or `docs` was changed.

## 1. Properties of the package

These are the properties of `docs/docs/guide/properties.md`. Rows marked _(extended)_ say more than
the guide does today, and rows marked _(new)_ are not in it.

| Property                                | Statement                                                                                                                                                                                                                                                                       | Enforced by                                            |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| Caller-owned shape _(extended)_         | A generator fills the `size` it is given: a tensor of shape `size`, or a dict whose values start with `size`. This holds through every combinator: a transformer that changes the shape raises. A dimension of length 0 is valid. A negative or non-integer dimension raises.   | the `generate` method of the base classes, `Transform` |
| Batch-independent                       | No object fixes a batch size, a sequence length or a feature shape, except stored data (`Vanilla`), which bounds them. A tensor transformer accepts any leading batch dimensions.                                                                                               | constructor arguments, contract tests                  |
| Composable                              | Every parameter of a law and every child of a combinator accepts a generator, a configuration `dict` or a number (Python or NumPy real). Options of datasets, transformers and processes (`noise_std`, `ratio`, `eps`, ...) are plain numbers.                                  | `resolve_parameter`, `resolve_int`, `resolve_bounds`   |
| Configurable _(extended)_               | Every object is built from `{"_target_": ...}` with plain data only (numbers, strings, lists, dicts). The wrong kind of object raises `TypeError` and is not built. `repr` lists the constructor arguments. Every object can be pickled.                                        | `Configurable`, contract tests                         |
| Reproducible                            | Randomness comes only from `rng` (`None` means the global torch RNG). The same seed, size, release, torch version and device give the same values. The order of the draws is part of the contract.                                                                              | golden tests                                           |
| Pure                                    | `generate` and `transform` never change the object, its arguments or their input. No object is stateful. An object never shares data with the arguments it was built from. A generated or transformed tensor belongs to the caller.                                             | copy at construction, out-of-place operations          |
| One device rule _(extended)_            | A generator and a function of `random` return values on the device of `rng`, or on the default device of `torch` if `rng` is `None`. A transformer returns values on the device of its input.                                                                                   | `utils.device.get_device`                              |
| Predictable dtype _(extended)_          | Sampled floating values have `torch.get_default_dtype()`, whatever creates them (generator, function of `random`, sampling transformer); class indices and states are `int64`; a recipe of numbers follows the numbers. The dtype never depends on the draws or on the bounds.  | `sample_float`, one helper of `random.functions`       |
| Correct _(extended)_                    | A distribution returns samples of the documented law and respects its bounds. A dataset matches its documented definition. A range that cannot be sampled correctly raises instead of returning a biased or constant result.                                                    | the law table, statistical and dataset tests           |
| Strict _(extended)_                     | A wrong argument raises at construction (`TypeError` for a type, `ValueError` for a value) with a message that names it. Nothing is silently truncated, wrapped, broadcast to a new dimension, reinterpreted or ignored. A value that only exists at call time raises likewise. | `resolve_*`, `coola.validation`, `utils.validation`    |
| Regular signatures _(extended)_         | What to generate (parameters of a law, children, data) can be positional. Bounds, flags and options are keyword-only. The same concept has the same name and the same default everywhere.                                                                                       | review rule, signature tests                           |
| Extensible with one method _(extended)_ | A custom generator or transformer implements one method. The size check, `repr`, configuration and reshaping come for free.                                                                                                                                                     | the base classes                                       |
| Small surface _(extended)_              | One public name per class, one class per behaviour, one way to create a given output, except the shortcut `tensor.Linear` and the sampling transformers (which sample from existing data). Each package exports its base class. `sequence` is for what needs a time axis.       | review rule, `__all__`                                 |
| Consistent with `coola`                 | A helper that `coola` provides is used, not rewritten, and names follow `coola` (`validate_*`, `resolve_*`, `make_*`, `sample_*`).                                                                                                                                              | review rule                                            |
| Lazy optional libraries                 | `matplotlib` and `numpy` are optional and only `plot` uses them. Importing `startorch`, or any of its subpackages, needs neither.                                                                                                                                               | `lazy_exports`, integration test                       |
| PyTorch first                           | Data is a `torch.Tensor`, a number or a (nested) list. Only `plot` accepts NumPy arrays.                                                                                                                                                                                        | type hints, contract tests                             |

Not guaranteed, and documented as such:

- **Identical values across releases, torch versions or devices.** Golden tests make a change
  visible; they do not forbid it.
- **Full MPS support.** A feature that needs an operation or a dtype that `torch` does not support
  there (the truncated laws and `Integer` use `float64`) raises the `torch` error.
- **The exclusive upper bound, to the last bit.** A uniform sample can round to `high` when the
  floating spacing is large.
- **Per-element structure.** A _structural_ parameter (period, order, change point, sequence length)
  is drawn once per call and shared by the batch. A _value_ parameter is drawn per element. A
  mixture is per row.
- **The domain of an elementwise operation.** `Unary`, `Pow` and `Logit` behave like the `torch`
  operation: `log` of a negative value is `nan`, and an unsupported dtype raises the `torch` error.
- **Meaning of the keys under repetition.** `example.Periodic` repeats every value, the time
  included, so the time of its output is not monotonic.
- **A safe configuration from an untrusted source.** `_target_` can only build the expected kind of
  object, but every class or function of that kind that can be imported is allowed.

## Constraints

1. **Simple and easy to maintain.** The package is about 7,800 lines. A change adds a check in one
   shared place, not in each class, and removes code where it can.
2. **Breaking changes are fine.** `0.3.0` is not released and the README says that the API is not
   stable. No alias and no deprecation period. The pull request descriptions list the changes.
3. **Keep what works.** On `51208e71`, 2,451 tests pass and 230 are skipped, with 100% line and
   branch coverage, `ruff`, `ty` and `import-linter` are clean, and `src` has no `noqa`,
   `type: ignore` or `pragma` **[verified]**.
4. **Dependencies do not change**: `torch`, `coola`, `batchtensor` and `typing-extensions`, with
   `matplotlib` and `numpy` optional.

## 2. What differs today

Full coverage does not ask these questions: every line runs, but not with these values.

### 2.1 Wrong results

| #   | Property          | Today                                                                                                                                                                                                                                                         | Evidence       |
| --- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | Correct           | `CirclesClassification` uses `linspace(0, 2 * pi, n)`, which includes both ends: the first and last points of each circle are the same. With `generate((4,))`, each class is **one point twice**. `make_circles`, the documented reference, excludes the end. | **[verified]** |
| F2  | Correct           | `Uniform(-3e38, 3e38)` returns `3e38` for every element: `high - low` overflows and the clamp hides it.                                                                                                                                                       | **[verified]** |
| F3  | Correct           | `Integer(0, 2**62)` returns even numbers only (2,000 of 2,000): the values come from a `float64` in `[0, 1)`, which has 53 bits.                                                                                                                              | **[verified]** |
| F4  | Correct           | `AutoRegressive(value=100.0, ..., max_abs_value=1.0, warmup=0)` returns values of 100: the initial values are not clamped.                                                                                                                                    | **[verified]** |
| F5  | Caller-owned      | `tensor.Transform(Integer(0, 2), Lut(torch.ones(2, 3))).generate((4,))` has shape `(4, 3)`.                                                                                                                                                                   | **[verified]** |
| F6  | Strict: wrapped   | `Full(-1, dtype="uint8")` gives 255 and `Full(1.7, dtype="int64")` gives 1. `Full(300, dtype="int8")` is built and then raises a `RuntimeError` at generation.                                                                                                | **[verified]** |
| F7  | Strict: broadcast | `Combine("add", ["a", "b"], "c")` with `a` of shape `(3,)` and `b` of shape `(3, 1)` creates a `(3, 3)` value: the usual target and prediction mistake passes.                                                                                                | **[verified]** |
| F8  | Strict: ignored   | `make_uniform_linear_regression(feature_size=3, informative_feature_size=10)` silently uses 3.                                                                                                                                                                | **[verified]** |

### 2.2 Late, unclear or missing errors

| #   | Property | Today                                                                                                                                                                                                                                         | Evidence       |
| --- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F9  | Strict   | `Exponential`, `HalfNormal`, `HalfCauchy` and `LogNormal` accept a constant `max_value <= 0` and fail at generation. The `LogNormal` message blames a `min_value` that the user did not give.                                                 | **[verified]** |
| F10 | Strict   | `Cat([0, 1, 2], changepoints=[5, 2])`, with constant decreasing change points, is built and fails at generation.                                                                                                                              | **[verified]** |
| F11 | Strict   | `SineWave`, `Linear` and `AutoRegressive` accept `nan` or infinite parameters and return `nan` or `inf`, while the composing guide says that parameters have to be finite.                                                                    | **[verified]** |
| F12 | Strict   | The error is not a `ValueError` or `TypeError` of the package: `Merge` of different feature shapes (`RuntimeError`), `Normalize(dim=5)` (`IndexError`), `Normalize` of integers (`NotImplementedError`), `Fields([1, 2])` (`AttributeError`). | **[verified]** |
| F13 | Strict   | `Clamp(min_value=True)` is accepted, while the other number options reject a `bool`. `hist_feature(ncols=0)` raises `ZeroDivisionError`, `hist_sequence(num_batches=0)` a `torch.cat` error.                                                  | **[verified]** |

### 2.3 Consistency and maintenance

| #   | Property           | Today                                                                                                                                                                                                                                                            | Evidence       |
| --- | ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F14 | Predictable dtype  | `random.normal` of `float64` parameters returns `float64` without a bound and `float32` with one. `uniform`, `exponential` and `cauchy` follow the parameters, `poisson` uses the default. `SamplePoisson` returns `float32` and `SampleExponential` `float64`.  | **[verified]** |
| F15 | One device rule    | Only `exponential` moves its parameters to the device of `rng`; `normal`, `uniform` and `cauchy` mix a sample on that device with parameters that stay where they are.                                                                                           | **[reading]**  |
| F16 | Regular signatures | `noise_std` defaults to 0.2 in `HypercubeClassification` and 0.0 elsewhere. `ratio` is in `[0, 1)`: all the examples can be in class 1 but not in class 0. The plot functions call a generator `sequence`. `generate` is typed `tuple` and documents `list` too. | **[reading]**  |
| F17 | Small surface      | `ExampleTransformer` is exported by `transformer`, not by `transformer.example`, where its subclasses are. `Shaped(generator)` has a default `feature_size=()` that does nothing.                                                                                | **[verified]** |
| F18 | Simple             | `_BinaryGenerator` is `_ReduceGenerator` with two operands. `BlobsClassification` loops over the clusters, over-samples, shuffles and slices. `SwissRoll` uses `multinomial` of equal weights with a special case for 0 samples where `randint` does it.         | **[reading]**  |
| F19 | Documentation      | The plot docstrings give `figsize` in pixels (it is inches).                                                                                                                                                                                                     | **[reading]**  |

## 3. Architecture

### 3.1 Layout and layering

The layout and the `import-linter` layers do not change. The one addition is
`transformer/example/base.py`, which holds `ExampleTransformer`, so that every package has its base
class in its own `base.py`.

```text
startorch/
  base.py         Configurable
  constants.py    DEFAULT_SEED, FEATURE, TARGET, TIME, VALUE
  random/         laws.py (law table, truncated sampler), functions.py (one function per law)
  tensor/         TensorGenerator and every generator that needs no time axis
  sequence/       SequenceGenerator and the generators that need a time axis
  example/        ExampleGenerator, FlatExampleGenerator, combinators, datasets
  transformer/    tensor transformers; example/ for dict transformers
  plot/           feature.py, sequence.py (matplotlib)
  utils/          device, keys, mixture, periodic, tensor, typing, validation
```

The contracts (`generate(size, *, rng=None)`, `transform(x, *, rng=None)`, one method to implement)
do not change.

### 3.2 `random`: one preparation of the parameters

Each function of `random.functions` checks its parameters and then does its own device and dtype
handling, which is why they disagree (F14, F15). One private helper does both:

```python
def _prepare(rng, **parameters) -> list[torch.Tensor]:
    """Check the shapes and the finite values, then move the parameters to the
    device of ``rng`` with the default floating dtype."""
```

Every function starts with it, then checks what is specific to its law (positive scale, ordered
bounds). The sampling transformers inherit the dtype. The generators already give the parameters in
the default dtype, so their values do not change.

### 3.3 `tensor` and `sequence`: check where the argument enters

| Where                    | Target                                                                                                               | Fixes   |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- | ------- |
| `Full.__init__`          | With a `dtype`, the converted value has to be equal to `value` (integers and `bool`) or stay finite (floats).        | F6      |
| `BoundedGenerator`       | A law of positive values says so, and a constant `max_value <= 0` raises at construction with the name `max_value`.  | F9      |
| `uniform` and the family | `high - low` has to be finite.                                                                                       | F2      |
| `Integer`                | `high - low` has to be at most `2**53`.                                                                              | F3      |
| `Transform`              | The output of the transformer has to have the shape `size`.                                                          | F5      |
| `SineWave`, `Linear`     | `frequency`, `phase`, `amplitude`, `slope`, `intercept` use `resolve_parameter`. `value` is data and is not checked. | F11     |
| `AutoRegressive`         | `value`, `coefficient`, `noise` use `resolve_parameter`; the initial values are clamped.                             | F4, F11 |
| `Cat`                    | Two constant change points that decrease raise at construction.                                                      | F10     |
| `Shaped`                 | `feature_size` has no default.                                                                                       | F17     |
| `_BinaryGenerator`       | Removed: `Sub`, `Div` and `Fmod` pass `(left, right)` to `_ReduceGenerator`. Same draws, same values.                | F18     |

### 3.4 `transformer`: no hidden broadcast

- `Combine` requires inputs with the same number of dimensions. Size-1 dimensions still broadcast,
  so a time of shape `(b, s, 1)` with frequencies of shape `(b, s, 3)` works, and `(n,)` with
  `(n, 1)` raises `ValueError` (F7).
- `Normalize` raises `TypeError` for a non-floating tensor and `ValueError` for a `dim` out of range.
- `Clamp` rejects a `bool` bound.
- `ExampleTransformer` moves to `transformer.example`. It is no longer exported by
  `startorch.transformer`, to keep one public name per class.

### 3.5 `example`: datasets written as their definition

- `CirclesClassification` uses `n` angles that exclude `2 * pi`:
  `arange(n) * (2 * pi / n)` (F1).
- `BlobsClassification` draws each example directly. The classes are balanced by construction, and
  the loop, the over-sampling and the call to `slice_along_batch` go:

  ```python
  targets = torch.randperm(num_examples, generator=rng, device=device) % num_centers
  noise = torch.randn(num_examples, feature_size, generator=rng, device=device)
  features = centers[targets] + cluster_std[targets] * noise
  ```

- `SwissRoll(hole=True)` draws the corner with `torch.randint`.
- `Transform` (example) checks that every value of the output starts with `size`.
- `Merge` checks that the children give the same feature shapes.
- `Fields` and `Vanilla` raise `TypeError` for a value that is not a mapping.
- `make_uniform_linear_regression` raises if `informative_feature_size > feature_size`; its default
  becomes `None`, which means `min(10, feature_size)`, so that a small `feature_size` still works.
- `ratio` is in `[0, 1]`, and `noise_std` defaults to 0.0 in every dataset.

### 3.6 `plot` and `utils`

- `hist_sequence` and `plot_sequence` call their first argument `generator`, and validate
  `num_batches`, `batch_size`, `seq_len`, `feature_size` and `ncols` (at least 1).
- The `figsize` docstrings say inches.
- `utils.typing.Size` accepts what `validate_size` accepts: `tuple[int, ...] | list[int]` for the
  arguments. The functions that return a checked size keep `tuple[int, ...]`.

### 3.7 What does not change

The size contract, the device rule of the generators, the mixtures, the law table and the truncated
sampler, `Configurable`, the shared bases (`BoundedGenerator`, `NoisyRegression`), the split between
tensor and example transformers, the lazy plots and the dependencies.

## 4. Public API after the change

| Today                                                    | After                                              |
| -------------------------------------------------------- | -------------------------------------------------- |
| `startorch.transformer.ExampleTransformer`               | `startorch.transformer.example.ExampleTransformer` |
| `Shaped(generator)`                                      | `TypeError`: `feature_size` is required            |
| `Full(-1, dtype="uint8")`, `Full(1.7, dtype="int64")`    | `ValueError`                                       |
| `Uniform(-3e38, 3e38)`, `Integer(0, 2**62)`              | `ValueError`                                       |
| `Transform` with a transformer that changes the shape    | `ValueError`                                       |
| `Combine` of `(n,)` and `(n, 1)` values                  | `ValueError`                                       |
| `SineWave`, `Linear`, `AutoRegressive` with `nan`        | `ValueError`                                       |
| `informative_feature_size > feature_size`                | `ValueError`                                       |
| `random.*` with `float64` parameters                     | values of the default dtype                        |
| `CirclesClassification`, `BlobsClassification`           | other values for a seed                            |
| `SwissRoll(hole=True)`                                   | other values for a seed                            |
| `HypercubeClassification()` has `noise_std=0.2`          | `noise_std=0.0`                                    |
| `hist_sequence(sequence=g)`, `plot_sequence(sequence=g)` | `generator=g`                                      |

Every other public name and signature stays.

## 5. Dependents

- **Docs.** `guide/properties.md` (section 1), `guide/reproducibility.md` (order of the draws of the
  datasets), `guide/composing.md`, `refs/transformer.md`, the README quick start if it changes.
- **Notebooks.** Check the calls of the plot functions and of `Shaped`. Notebooks do not run on pull
  requests, so run them in the pull requests that change these calls.
- **Tests.** The golden tests change only for the rows of section 4 that change values.
  `tests/package/checks.py` runs against the published package.
- **Tracking.** The PR numbers in section 7.

## 6. Evidence: prototypes

| Prototype                            | Result **[verified]**                                                                                    |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------- |
| blobs of section 3.5 with 3 centers  | 0, 1, 6 and 7 examples give counts `(0,0,0)`, `(1,0,0)`, `(2,2,2)`, `(3,2,2)`                            |
| angles `arange(n) * (2 * pi / n)`    | `n` distinct points for `n` in 1, 2 and 5; `n = 0` works                                                 |
| `Sub` as a reduction of two operands | equal values for a seed                                                                                  |
| `Full` check of section 3.3          | rejects the cases of F6, `nan` as an integer and `1e39` as `float32`; accepts `2.0` as `int64` and `0.1` |
| `torch.randint(0, 8, (0,))`          | works, so the special case of `SwissRoll` is not needed                                                  |

Not prototyped: the helper of section 3.2, and CUDA or MPS for any of the new code.

## 7. Changes to reach the target state

One branch and one pull request per step, stacked where a step touches the files of the previous
one. Each step updates its tests, docs and notebooks.

| Step | Branch                            | Change                                                                                              | Fixes    | Breaking     | PR    |
| ---- | --------------------------------- | --------------------------------------------------------------------------------------------------- | -------- | ------------ | ----- |
| 1    | `bugfix/correct-datasets`         | Circles angles, `AutoRegressive` initial values, ranges of `Uniform` and `Integer`.                 | F1 - F4  | yes (values) | #1063 |
| 2    | `bugfix/keep-shapes-and-values`   | Shape check of both `Transform`, `Full` with a `dtype`, `Combine` dimensions, informative features. | F5 - F8  | yes (errors) | #1064 |
| 3    | `bugfix/early-errors`             | Section 2.2: bounds, change points, finite parameters, error types, plot arguments.                 | F9 - F13 | yes (errors) | #1066 |
| 4    | `refactor/prepare-law-parameters` | The helper of section 3.2.                                                                          | F14, F15 | yes (dtype)  | #1067 |
| 5    | `refactor/simplify-generators`    | `_BinaryGenerator`, `BlobsClassification`, `SwissRoll` corners.                                     | F18      | yes (values) | #1068 |
| 6    | `feat/consistent-api`             | `ExampleTransformer`, `Shaped`, defaults, `ratio`, plot argument name, `Size`.                      | F16, F17 | yes          | #1069 |
| 7    | `docs/update-properties`          | Properties of section 1 in the user guide, `figsize` docstrings.                                    | F19      | no           | #1070 |

Steps 1 and 2 go first because they fix results that are wrong without an error. Step 3 does not
depend on them. Step 5 is separate from
step 1, so that a bug fix does not wait for a refactor.

## 8. Tests and gates

The rules of `CLAUDE.md` apply (one behaviour per test, `match` on every `raises`, a regression test
for every bug, checked to fail without the fix). Each property that was missed gets a test over
**every** public class, so that a new class cannot miss it again:

- **Shape**: each combinator with a child or a transformer that returns a wrong shape raises.
- **Dtype and device**: each function of `random`, with `float32`, `float64` and integer parameters,
  with and without bounds, returns the default dtype.
- **Strict**: for each constant numeric argument of each generator, `nan` raises at construction
  (with an explicit list of the arguments that are data).
- **Correct**: the two-curve datasets have no duplicated point; the blobs are balanced; each class of
  a dataset matches its formula for a small size.
- **Pickle**: every public class can be pickled and gives the same values.
- **Golden values** stay equal in steps 2, 3, 4 (except for `float64` parameters) and 6 (except the
  new default `noise_std`). Another diff there is a bug.
- **Gates**: `ruff`, `ty`, `import-linter`, doctests, 100% coverage, notebooks.

## 9. Decisions for the maintainers

The design assumes each recommendation.

| #   | Decision                                        | Recommendation                                                                                                                                          | Cost of the alternative                                                                 |
| --- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| D1  | Ranges that overflow or lose bits (F2, F3)      | **Raise.** No value changes for the ranges that work today.                                                                                             | `low * (1 - u) + high * u` and a multi-draw integer sampler: more code, changed values. |
| D2  | `Combine` dimensions                            | **Same number of dimensions.** Feature broadcasting still works.                                                                                        | Exact shapes are safer but break `(b, s, 1)` with `(b, s, 3)`; today's rule hides bugs. |
| D3  | `SamplePoisson` and `SampleExponential`         | **Keep**, as a documented exception. `Transform(g, SamplePoisson())` equals `Poisson(g)` **[verified]**, but they also sample from the keys of a batch. | Remove them: a rate that is already in a batch cannot be sampled.                       |
| D4  | Default `noise_std` of the hypercube            | **0.0**, like the other datasets.                                                                                                                       | Keep 0.2: the features are not exactly one-hot by default.                              |
| D5  | `ExampleTransformer` in `transformer.example`   | **Move**, without alias.                                                                                                                                | Export it twice: two public names for one class.                                        |
| D6  | `sequence.Cache` (pull request 1043, issue 232) | **Decline and close.** A batch kept in a variable is the cache.                                                                                         | A stateful object that ignores `rng`: "Pure" and "Reproducible" need exceptions.        |

## 10. Not covered

- No new distribution, dataset or operation. The `faker` integration (issue 721) is not designed.
- No performance work. `Markov` and `AutoRegressive` loop over time in Python (18 ms and 11 ms for
  `(64, 1000)`, against 0.7 ms for `Wiener`) **[verified]**. A `searchsorted` prototype of `Markov`
  takes 10 ms, but changes the values; add a benchmark (`benchmarks/` has none) before optimising.
- No `device` or `dtype` argument on `generate`: they follow `rng` and the torch defaults.
- Thread safety, CUDA, MPS and Windows were not checked.
- CI workflows and the release process were not reviewed.
