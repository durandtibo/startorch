# `startorch`: target state and the changes to reach it

`startorch` generates synthetic data (sequences, time series, small datasets) with PyTorch, from
recipes that the user composes. This document gives, first, the **properties** the package must
have, then the design that makes them true by construction, then the changes to make to the current
implementation (`main`, `ed6ae3a`) to get there. The aim is a small library that is easy to
maintain: **one way to create each thing, one place to resolve an argument, one rule for device and
dtype, one plotting backend, and nothing that `coola` already does**. Breaking changes are accepted, and the future state is more important
than the past one.

It replaces the previous version of this document, written at `85bacbb`. The plan of that version is
merged (PRs #1013 to #1026): the `size` contract, `Configurable`, the truncated sampler, the
per-example `Choice` and the removal of `objectory` are now the starting point, not the goal.

Evidence comes from probes and throw-away prototypes run on `ed6ae3a` (`.venv`, Python 3.14,
torch 2.16.0, coola 2.0.1, batchtensor 0.2.0, Apple MPS), with scripts kept outside the repository.
Items marked **[verified]** were reproduced; **[reading]** comes from the code. Nothing in `src`,
`tests` or `docs` was changed.

## 1. Properties of the package

Every design choice below exists to make one of these true **by construction** (in a base class or
a shared helper) instead of by the discipline of each class.

| Property                   | Statement                                                                                                                                                                                                                                                                                | Enforced by                                       |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| Caller-owned shape         | A generator fills the `size` it is given: a tensor of shape `size`, or a dict whose values start with `size`. A sequence is `(batch, seq, *feature)`. A dimension of length 0 is valid for every generator.                                                                              | the `generate(size)` contract                     |
| Composable                 | Every argument that accepts a generator also accepts a number (Python or NumPy scalar) or a configuration `dict`.                                                                                                                                                                        | `TensorGenerator.resolve`                         |
| Configurable               | Every object is built from `{"_target_": ...}` with plain data only (numbers, strings, lists, dicts). A wrong kind raises `TypeError`. `repr` lists all the constructor arguments.                                                                                                       | `Configurable`, data converted at construction    |
| Reproducible               | Randomness comes only from `rng` (`None` means the global torch RNG). The same seed, `size`, release, torch version and device give the same values. The order of the draws is part of the contract.                                                                                     | golden tests                                      |
| Pure                       | `generate` and `transform` never change the object, its arguments or their input. A generated tensor belongs to the caller. An object never shares data with the arguments it was built from. `Cache` is the only stateful class.                                                        | copy at construction, out-of-place operations     |
| Correct                    | A distribution returns samples of the documented law and respects its bounds.                                                                                                                                                                                                            | the law table, statistical tests                  |
| Strict                     | A wrong argument raises at construction (`TypeError` for a type, `ValueError` for a value) with a message that names it. Nothing is silently truncated, clamped or ignored. A non-finite parameter is rejected.                                                                          | `coola.validation`, `startorch.utils.validation`  |
| Device and dtype aware     | Sampled values are on the device of `rng` (CPU if `None`). Floating values have `torch.get_default_dtype()`; integer generators return `int64`. CPU and CUDA are supported; MPS works as far as `torch` supports it.                                                                     | device passed on every draw                       |
| Stable output type         | The keys, dtype and trailing shape of an output depend on the recipe, never on the random draws.                                                                                                                                                                                         | the mixture helper                                |
| Extensible with one method | A custom generator implements one method. The repr, the configuration, the argument resolution and (for a flat dataset) the reshaping come for free.                                                                                                                                     | the base classes                                  |
| Small surface              | One public name per class, one class per behaviour, one way to create a given output.                                                                                                                                                                                                    | review rule, `__all__`                            |
| Consistent with `coola`    | A helper that `coola` provides is used, not rewritten. Names follow `coola`: `validate_*` checks a value, `check_*` checks that a package is installed, `is_*` returns a `bool`, `resolve_*` accepts an object or its configuration, `make_*` builds an object, `sample_*` draws values. | review rule, section 3.12                         |
| Lazy optional libraries    | `matplotlib` is the only optional library. Importing `startorch`, or any of its subpackages, does not import it.                                                                                                                                                                         | `coola.utils.imports.lazy_exports`, package tests |

Not guaranteed, and documented as such:

- **Identical values across releases, torch versions or devices.** Golden tests make a change
  visible; they do not forbid it.
- **Full MPS support.** MPS covers fewer operations and dtypes than CPU and CUDA. A feature that
  needs one that is missing (truncated laws and `Integer` use `float64`) raises the `torch` error
  until `torch` supports it. `startorch` adds no workaround.
- **Per-element structure.** A _structural_ parameter (period, order, change point, sequence length)
  is drawn once per `generate` call and shared by the batch. A _value_ parameter is drawn per
  element. A mixture is per row.
- **Mixtures of different shapes.** The children of `Choice` must return the same trailing shape for
  the same `size`; a child that draws its own length (`VariableLength`) cannot be mixed.
- **Thread safety of `Cache`.**

## Constraints

1. **Simple and easy to maintain.** The target removes code (a second plotting backend, a second way
   to create each dataset, copies of the same logic at the tensor and example level) instead of
   adding code next to it. New shared code is added only where it replaces at least two copies.
2. **Breaking changes are fine.** `0.3.0` is not released and the README says that the API is not
   stable. No alias and no deprecation period. `CHANGELOG.md` lists the changes.
3. **Keep what works.** The `size` contract, `Configurable`, the law table and its float64 sampler,
   the golden tests and the repr completeness test stay. On `ed6ae3a`, 1,811 tests pass with 100%
   line and branch coverage, and `ruff`, `ty` and `import-linter` are clean **[verified]**.
4. **Required dependencies stay** `torch`, `numpy`, `coola`, `batchtensor`.

## 2. What differs today

| #   | Property           | Today                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Evidence       |
| --- | ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | Device             | A generator does not pass the device of `rng` everywhere: with an MPS `rng`, `Markov` (with a CPU `transition`), `MaskSquare`, `Blobs`, `SwissRoll`, `Moons` and `Friedman1` raise a device error, although the reproducibility guide says "the values are created on the device of `rng`". The same code paths are expected to fail on CUDA **[reading]**. Truncated laws and `Integer` also raise, because MPS has no `float64`: that is a `torch` limitation, not counted here. | **[verified]** |
| F2  | Dtype              | With a `float64` default, `BlobsClassification` still returns `float32` features. `LinearRegression` with `float64` or integer weights raises `RuntimeError: expected m1 and m2 to have the same dtype`.                                                                                                                                                                                                                                                                           | **[verified]** |
| F3  | Strict: non-finite | `Normal(std=nan)`, `Exponential(rate=nan)`, `Wiener(nan)` and `AutoRegressive(max_abs_value=nan)` return `nan`; `Uniform(0.0, inf)` returns `inf`. `check_positive` tests `value <= 0`, which is false for `nan`.                                                                                                                                                                                                                                                                  | **[verified]** |
| F4  | Strict: silent     | `Integer(0.5, 2.9)` returns values in `{0, 1}`; `Periodic(..., 2.7)` uses 2; `Sort(..., descending="no")` sorts descending; `Cat([1.0, 2.0], [-5])` clamps the change point; a typo in a `Fields.feature_size` key is ignored. `MaskSquare(-1)`, `Normalize(p=-1.0)` and `Round("a")` are accepted at construction.                                                                                                                                                                | **[verified]** |
| F5  | Strict: exceptions | 9 `raise RuntimeError` sites report a wrong argument (`check_integer_ge`, `check_interval`, `check_std`, `scale_batch`, the plot preparation, `Blobs`, `merge_by_time`). `validation.py` re-implements checks that `coola.validation` has.                                                                                                                                                                                                                                         | **[verified]** |
| F6  | Composable         | `Periodic(Arange(), np.int64(3))` and `Normal(mean=np.float32(1))` raise `TypeError: expected a TensorGenerator`.                                                                                                                                                                                                                                                                                                                                                                  | **[verified]** |
| F7  | Empty size         | `Normal().generate((0, 4))` works; every dataset raises for `size=(0,)`, and so does a `Choice` of datasets.                                                                                                                                                                                                                                                                                                                                                                       | **[verified]** |
| F8  | Stable output type | `Choice([Integer(0, 3), 0.5])` returns `int64` or `float32` depending on the draw. A `Choice` of example generators with different keys raises `KeyError` only when both are drawn: 27 of 50 seeds for two rows. With `size[0] == 0` the tensor `Choice` returns the default dtype.                                                                                                                                                                                                | **[verified]** |
| F9  | Configurable: data | `Vanilla(data=[[1.0, 2.0]])`, `Lut(weights=[1.0, 2.0])` and `BlobsClassification(centers=[[0.0, 0.0], ...])` fail at use with `AttributeError` or `TypeError`, so they cannot be written in a YAML file. `LinearRegression` does accept a list.                                                                                                                                                                                                                                    | **[verified]** |
| F10 | Pure               | A mutation of the tensor given to `Vanilla` changes its later outputs. `Identity(copy=False)` returns its input, so a mutation of the output changes the input.                                                                                                                                                                                                                                                                                                                    | **[verified]** |
| F11 | Small surface      | Each of the 10 datasets exists twice (`SwissRoll` and `make_swiss_roll`), with the arguments, defaults and validation written twice, plus a `lambda` that forwards them. `merge_by_time` and `make_markov_chain` are second public ways to do what `Merge` and `Markov` do.                                                                                                                                                                                                        | **[reading]**  |
| F12 | Duplication        | The per-row mixture and the periodic tiling are written once for tensors and once for examples, with different behaviour (F8). `Binary`, `Linear`, `Wave` and `Apply` are four "read keys, compute, write a key" classes. `get_uniform_weights`, `utils/batch.py` and `utils/conversion.py` have one user each or almost.                                                                                                                                                          | **[reading]**  |
| F13 | Internal rules     | `random/semi_infinite.py` imports the private `_sample_truncated_log_normal` from `bounded.py`, against `CLAUDE.md`. `Full._value` is read from two other modules. `uniform(low, high, rng)` takes `rng` positionally while `normal(..., *, rng)` does not. `shapes_are_equal` and `mask_by_row` have no user in `src`.                                                                                                                                                            | **[reading]**  |
| F14 | Plotting           | Two backends mirror each other (`plot/matplotlib`, `plot/plotly`, about 225 lines of source and 225 of tests for the second), and a second optional dependency must be tested and documented.                                                                                                                                                                                                                                                                                      | **[reading]**  |
| F15 | Error message      | `Configurable.resolve` formats the expected class with `cls.__name__` and the received one with `__qualname__`.                                                                                                                                                                                                                                                                                                                                                                    | **[reading]**  |
| F16 | Tests              | `tests/integration/test_smoke.py` covers one class (`CirclesClassification`), not every class as planned. Golden values cover tensor and sequence generators, not examples. The repr test has a branch for a class that no longer exists (`BlobsClassificationExampleGenerator`). No test uses a non-default device.                                                                                                                                                               | **[reading]**  |
| F17 | Documentation      | The README dependency table has an `objectory` column; `docs/docs/index.md` shows a badge for a `Nightly Tests` workflow that does not exist. `notebooks/loss.ipynb` does not use `startorch`.                                                                                                                                                                                                                                                                                     | **[reading]**  |
| F18 | Strict: targets    | `Configurable.resolve` calls a `_target_` that is a function before it checks the kind: `TensorGenerator.resolve({"_target_": "builtins.print"})` runs `print`, then raises `TypeError`. `coola.factory.resolve_object(..., strict=True)` does not call it.                                                                                                                                                                                                                        | **[verified]** |
| F19 | Consistent         | `startorch` re-implements helpers of `coola` (scalar validation, seeded generators, `to_array`, `to_tensor`, the multi-line `repr`, `is_config`) and names its checks `check_*` where `coola` uses `validate_*`.                                                                                                                                                                                                                                                                   | **[reading]**  |

## 3. Architecture

### 3.1 Layout and layering

```text
startorch/
  base.py         Configurable
  constants.py
  random/         laws.py (law table, truncated sampler), functions.py (one function per law)
  tensor/         TensorGenerator and the elementwise generators
  sequence/       generators that need a time axis
  example/        ExampleGenerator, FlatExampleGenerator, combinators, datasets
  transformer/    tensor transformers; example/ for dict transformers
  plot/           __init__.py, feature.py, sequence.py   (matplotlib only)
  utils/          validation, mixture, periodic, mask, seed, tensor, typing
```

Dependencies point one way: `utils` <- `base` <- `random` <- `transformer` <- `tensor` <-
`sequence` <- `example`; `plot` uses `utils` and the types of `tensor`. An `import-linter` `layers`
contract replaces the lists of forbidden modules, so a new package cannot be forgotten.

The contract does not change:

| Kind                 | Call                             | Returns                                               |
| -------------------- | -------------------------------- | ----------------------------------------------------- |
| `TensorGenerator`    | `generate(size, *, rng=None)`    | a tensor of shape `size`                              |
| `ExampleGenerator`   | `generate(size, *, rng=None)`    | a `dict[str, Tensor]`; every value starts with `size` |
| `TensorTransformer`  | `transform(tensor, *, rng=None)` | a tensor                                              |
| `ExampleTransformer` | `transform(data, *, rng=None)`   | a `dict[str, Tensor]`                                 |

### 3.2 `Configurable`

`Configurable` keeps its role and delegates to `coola`:

- **Resolution** is `coola.factory.resolve_object(value, cls, strict=True)`. A target that is not
  known to build a `cls` is not called (F18). The message of `coola` names the expected class with
  `__qualname__`.
- **`cls.__qualname__` replaces `cls.__name__`** wherever a class is named (F15): delegating does it
  in `resolve`, and `tests/unit/test_base.py` is updated.
- **`is_config` is deleted**: it only forwards to `coola.factory.is_object_config`.
- **The repr comes from `coola.display.MultilineDisplayMixin`**: `_display_fields` returns the
  constructor arguments, which `_get_repr_args` already computes. `_has_configurable`,
  `_format_value` and their tests are deleted, and `str` comes for free. The format changes: it is
  always multi-line, one `(name): value` per line (decision D7).
- **Data arguments are converted at construction** (F9, F10): `self._x = to_tensor(x).clone()`, with
  `coola.utils.tensor.to_tensor`, for `Vanilla.data` (tensor and each value of the example version),
  `Lut.weights`, `BlobsClassification.centers` / `cluster_std`, `LinearRegression.weights`,
  `Multinomial.weights`, `Markov.transition` / `init` when they are data. A list from a
  configuration and a tensor behave the same, and the caller cannot change a generator by mutating
  the tensor.

`strict=True` accepts a class and a function with a return annotation such as
`create_uniform_time`, but it rejects the classmethod
`Multinomial.create_uniform_weights` **[verified]**. The step has to make the classmethod factories
resolvable, with a test for each one.

A `repr` prints the data of a tensor argument (torch truncates large ones). No `to_config` method
is added (decision D5).

### 3.3 Arguments: one place to resolve them

Every argument is one of four kinds, each with one rule:

| Kind                                                                       | Rule                                                                                                                                                                                                                       |
| -------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| value parameter (`mean`, `scale`, ...)                                     | `TensorGenerator.resolve`: a generator, a configuration, or any `numbers.Real` except `bool` (becomes `Full`). A constant is validated at construction, a sampled value at `generate`, by the same check.                  |
| optional value (`min_value`, ...)                                          | `TensorGenerator.resolve_optional` (`None` stays `None`); replaces the repeated `None if x is None else ...`.                                                                                                              |
| structural integer (`period`, `order`, `changepoints`, `seq_len`)          | resolved the same way, then drawn with `sample_int(generator, rng, name=, low=)`: a non-integer or a value below `low` raises `ValueError`, nothing is truncated or clamped.                                               |
| plain option (`descending`, `p`, `decimals`, `num_mask`, `step_size`, ...) | validated in `__init__` with `coola.validation` (`validate_isinstance` for a `bool`, `validate_int`, `validate_ge`, `validate_range`, `validate_finite`, `validate_in` for a name, `validate_not_empty` for a collection). |

`sample_int` replaces the draw-cast-check code of `AutoRegressive`, the two `Periodic`, `Cat` and
`VariableLength`. `check_constant` and `draw_float` are renamed `validate_constant` and
`sample_float`; `validate_constant_bounds` and the two range
checks of `uniform.py` move next to them, so only `tensor/base.py` reads `Full._value`, and
`tensor/utils.py` is deleted.

### 3.4 Validation

- `coola.validation` for every scalar check: it rejects `bool` as an `int` and raises `TypeError` or
  `ValueError`; `validate_gt`, `validate_ge` and `validate_range` reject `nan` **[verified]**.
  `check_integer_ge`, `check_interval`, `check_std`, `check_feature_size` and `check_num_examples`
  are deleted. `validate_int` has no bound, so a count is `validate_int` then `validate_ge`.
- `startorch.utils.validation` keeps only what `coola` does not have, the checks on tensors and
  sizes, under `coola` names: `validate_positive`, `validate_ordered`, `validate_same_shape`,
  `validate_sequence_size`, and the new `validate_all_finite` (`validate_finite` is the scalar check
  of `coola`). Positivity is written `torch.all(value > 0)`, so `nan` fails.
- Parameters must be finite. Truncation bounds may be infinite (it means unbounded) but not `nan`.
  `validate_ge` accepts `inf`, so it is combined with `validate_finite`.
- `validate_int` rejects a NumPy integer, as `check_integer_ge` does today. NumPy scalars are
  accepted for generator arguments (section 3.3), not for plain options.
- No `RuntimeError` for a wrong argument.

### 3.5 Randomness, device and dtype

One rule: **every random draw and every tensor created by a generator passes
`device=get_generator_device(rng)`**, and floating tensors use the default dtype.

- `linspace`, `zeros`, `ones`, `randperm`, `randint` and `multinomial` in the datasets, `Markov` and
  `mask_square_matrix` receive the device; `dtype=torch.float` literals are removed.
- MPS limitations of `torch` are left as they are: the truncated sampler and `Integer` keep
  `float64`, and the user guide says that they do not run on MPS.
- Data-backed values (`Vanilla`) stay on the device of their data; they take no random draw.
- `random` keeps one function per law, all with keyword-only `rng`. `bounded.py`, `infinite.py`,
  `semi_infinite.py` and `discrete.py` become `functions.py` next to `laws.py`, which removes the
  private cross-module import and the import from the package `__init__`.

### 3.6 Tensor and sequence generators

The set of classes does not change. Changes:

- `Markov` converts `transition` and `init` given as nested lists like tensors, and
  `make_markov_chain` becomes the private helper of the module.
- `Cat` raises on a change point outside `[0, seq_len]` or lower than the previous one (a change
  point sampled outside the range is an error of the recipe; decision D3).
- `Arange`, `Wiener`, `AutoRegressive`, `Linear`, `SineWave`, `Cumsum`, `Sort`, `Constant`,
  `Periodic` and the `create_*_time*` functions (renamed `make_*`, section 3.12) keep their behaviour apart from
  sections 3.3 to 3.5.

### 3.7 Mixtures and periodicity: written once

- `utils/mixture.py`: `to_probabilities(weights, num)`, `sample_rows` (one child index per row) and
  `combine_rows`. **Every child is
  called**, with 0 rows if it was not drawn. The output dtype is the promotion of all the children,
  and different keys or trailing shapes raise on every call, not only for some seeds (F8). This
  needs every generator to accept 0 rows (property _Caller-owned shape_). A child with a structural
  draw (`Periodic`, `AutoRegressive`) then draws even with 0 rows, so the values of some recipes
  change once.
- `utils/periodic.py`: repeat along dimension 1 and cut to `seq_len`, used by `sequence.Periodic`
  and `example.Periodic`.

Both `utils` modules work on tensors and import no other `startorch` package.

### 3.8 Example generators and datasets

- **One base class for flat datasets** replaces the class plus function pair (F11):

  ```python
  class FlatExampleGenerator(ExampleGenerator):
      def generate(self, size, *, rng=None):
          data = self._generate(math.prod(size), rng=rng)
          return {key: value.reshape(*size, *value.shape[1:]) for key, value in data.items()}

      @abstractmethod
      def _generate(self, num_examples, *, rng): ...
  ```

  The 10 datasets subclass it; the `make_*` functions and `example/utils.py` are deleted. The
  arguments are written and validated once, in `__init__`. `make_swiss_roll(num_examples=n)`
  becomes `SwissRoll().generate((n,))`, and gives the same values on CPU **[verified]** by the
  prototype.

- `Fields` raises on a `feature_size` key that is not a generator key, and accepts an `int`.
- `Merge`, `Union`, `Fields` and `Choice` reject an empty collection at construction.
- `LinearRegression` converts the weights to the default dtype; `create_uniform_weights` stays
  (renamed `make_uniform_weights`) and `get_uniform_weights` becomes private.
- `merge_by_time` becomes the private helper of `Merge`.
- `Cache` documents that `rng` is used only when the batch is generated (same `size`: same data).

### 3.9 Transformers

| Need                                | Target                                                                                                                                                        | Replaces                   |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| apply a tensor transformer to a key | `Apply(transformer, input, output)`                                                                                                                           | `Apply`                    |
| combine several keys                | `Combine(op, inputs, output)` with `COMBINE_OPS` = `add`, `sub`, `mul`, `div`, `fmod`, `linear`, `sine_wave`; the number of inputs is checked at construction | `Binary`, `Linear`, `Wave` |
| read values in a table              | `transformer.Lut(weights)`, a tensor transformer used with `Apply`                                                                                            | `transformer.example.Lut`  |
| identity                            | `Identity()` with no `copy` flag                                                                                                                              | the `copy` argument (F10)  |

The purity rule of transformers: the input is never modified; a tensor transformer returns a new
tensor (`Identity` returns a clone); an example transformer returns a new dict whose untouched
values are the input tensors (`Select`, `Remove` and `Apply` do this today, and it is documented).

### 3.10 Plotting: `matplotlib` only, in `startorch.plot`

**Remove all the code that uses `plotly`, and rename `startorch.plot.matplotlib` to
`startorch.plot`.**

```python
from startorch.plot import hist_feature, hist_sequence, plot_sequence
```

- Delete `src/startorch/plot/plotly/` and `tests/unit/plot/plotly/`.
- Delete the `plotly` extra of `pyproject.toml` (and refresh `uv.lock`), `check_plotly`,
  `is_plotly_available` and their tests (all of `utils/imports.py` goes, section 3.12), `plotly_available` in `startorch.testing`,
  `notebooks/plot_plotly.ipynb`, the `plotly` entry of `dev/config/package_versions.json`, the
  column of the README table, and its mentions in `CLAUDE.md` and `tests/package/checks.py`.
- Move `plot/matplotlib/feature.py` and `sequence.py` to `plot/`, and their tests to
  `tests/unit/plot/`. With one backend the shared `plot/utils.py` has no reason to exist: its
  functions and `scale_batch` (`utils/batch.py`) move into the two modules as private helpers with
  their tests, and `to_array` comes from `coola.utils.array` (it also handles `bfloat16`).
- **The package must stay lazy.** `plot/__init__.py` is empty today, and the package test
  `check_lazy_imports` imports every subpackage and fails if `matplotlib` is loaded. A plain
  re-export would break it. `plot/__init__.py` uses `coola.utils.imports.lazy_exports`:

  ```python
  __getattr__, __dir__ = lazy_exports(
      __name__,
      {
          "hist_feature": "startorch.plot.feature",
          "hist_sequence": "startorch.plot.sequence",
          "plot_sequence": "startorch.plot.sequence",
      },
      globals(),
  )
  ```

  **[verified]** by a prototype: `import startorch.plot` does not load `matplotlib`, and the two
  functions tried (`hist_feature`, `plot_sequence`) return a `Figure`.

### 3.11 Utilities and repository

- `utils/`: delete `batch.py`, `conversion.py` (`coola.utils.array.to_array`,
  `coola.utils.tensor.to_tensor`; `to_tuple` moves into `Shaped`), `imports.py`, `weight.py`
  (`to_probabilities` in `mixture.py`; `prepare_probabilities` moves into `Multinomial`),
  `mask_by_row` and `shapes_are_equal`. `circulant` moves to `mask.py`. `seed.py` keeps only
  `get_generator_device`.
- Delete `notebooks/loss.ipynb` (unrelated to the package) and `review/suggestions.md` (it reviews
  a code base that no longer exists).
- Fix the README table and the badges of `index.md`.
- Update `CLAUDE.md` in the step that renames what it names (`startorch.utils.validation`,
  `check_*`, `startorch.utils.imports`).

### 3.12 Reuse `coola` and follow its names

Reviewed: the public names of `coola` 2.0.1.

**Reused** (the `startorch` code is deleted):

| `startorch` today                                      | `coola`                                                                             | Note                                                               |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `check_integer_ge`, `check_interval`, `check_std`, ... | `coola.validation.validate_*`                                                       | messages change                                                    |
| `Configurable.resolve` body                            | `coola.factory.resolve_object(..., strict=True)`                                    | fixes F18; see section 3.2                                         |
| `is_config`                                            | `coola.factory.is_object_config`                                                    |                                                                    |
| `_has_configurable`, `_format_value`                   | `coola.display.MultilineDisplayMixin`                                               | repr format changes                                                |
| `get_torch_generator(seed)`                            | `coola.random.make_torch_generator(seed)`                                           | the seed has no default and must be lower than `2**63` (see below) |
| `to_array`, `to_tensor`                                | `coola.utils.array.to_array`, `coola.utils.tensor.to_tensor`                        |                                                                    |
| `is_matplotlib_available`, `check_matplotlib`          | `coola.utils.imports.module_available("matplotlib")`, `check_package("matplotlib")` | `coola` has no helper named after `matplotlib`                     |
| device checks in the new tests                         | `coola.utils.tensor.is_mps_available`, `is_cuda_available`                          |                                                                    |
| `sorted(data.keys())` in `check_input_keys`            | `coola.utils.selection.sort_items`                                                  | keys of mixed types no longer break the error message              |

`DEFAULT_SEED` is `17532042831661189422`, which `make_torch_generator` rejects
(`seed must be in the range [0, 9223372036854775808)`) **[verified]**. It takes a smaller value, so
the data of `make_uniform_centers`, `make_uniform_weights` and the default plots change once
(decision D8).

**Renamed** (no equivalent in `coola`, so only the name changes):

| Today                                                                                             | Target                                                                                   |
| ------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `check_positive`, `check_ordered`, `check_same_shape`, `check_sequence_size`                      | `validate_positive`, `validate_ordered`, `validate_same_shape`, `validate_sequence_size` |
| `check_input_keys`                                                                                | `validate_keys`                                                                          |
| `check_constant`, `check_constant_bounds`                                                         | `validate_constant`, `validate_constant_bounds`                                          |
| `_check_square_size`, `_check_constant_range`, `_check_integer_range`                             | `_validate_square_size`, `_validate_constant_range`, `_validate_integer_range`           |
| `draw_float`                                                                                      | `sample_float`                                                                           |
| `setup_torch_generator` (seed or generator)                                                       | private `_resolve_torch_generator` in `plot`                                             |
| `create_*_time_diff`, `create_uniform_time`                                                       | `make_*_time_diff`, `make_uniform_time`                                                  |
| `create_uniform_weights`, `create_linear_weights`, `create_exp_weights`, `create_uniform_centers` | `make_*` (decision D9)                                                                   |

**Not reused**, and why:

| `coola`                                         | Why not                                                                                                                                                                                     |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `coola.nested.merge_mappings` for `Union`       | With `on_duplicate="raise"` it accepts a duplicated key whose two values are equal **[verified]**, so whether `Union` raises could depend on the random draws. The check of the keys stays. |
| `coola.registry` for `UNARY_OPS`, `COMBINE_OPS` | A constant `dict` with `validate_in` is enough; nothing is registered at run time.                                                                                                          |
| `coola.recursive` for `Cache` and `Vanilla`     | The data is a flat `dict` of tensors: a comprehension is simpler.                                                                                                                           |
| `coola.random.random_seed`, random managers     | They set global state; `startorch` passes a `torch.Generator`.                                                                                                                              |

## 4. Public API after the change

| Today                                                      | After                                                    |
| ---------------------------------------------------------- | -------------------------------------------------------- |
| `startorch.plot.matplotlib.*`                              | `startorch.plot.*`                                       |
| `startorch.plot.plotly.*`, the `plotly` extra              | removed                                                  |
| `example.make_<name>(num_examples=n, ...)`                 | `example.<Name>(...).generate((n,), rng=rng)`            |
| `example.merge_by_time(batches)`                           | `example.Merge(generators)`                              |
| `sequence.make_markov_chain(...)`                          | `sequence.Markov(...).generate((batch, seq))`            |
| `transformer.example.Binary(op, left, right, output)`      | `transformer.example.Combine(op, [left, right], output)` |
| `transformer.example.Linear`, `Wave`                       | `Combine("linear", ...)`, `Combine("sine_wave", ...)`    |
| `transformer.example.Lut(weights, index, output)`          | `Apply(transformer.Lut(weights), index, output)`         |
| `Identity(copy=...)`                                       | `Identity()`                                             |
| (new)                                                      | `example.FlatExampleGenerator`                           |
| `utils.validation.check_integer_ge`, `check_interval`, ... | `coola.validation`                                       |
| the other `check_*` helpers                                | `validate_*` (section 3.12)                              |
| `create_*` factories                                       | `make_*`                                                 |
| `utils.seed.get_torch_generator`                           | `coola.random.make_torch_generator`                      |
| `base.is_config`                                           | `coola.factory.is_object_config`                         |
| `utils.imports`, `utils.conversion`                        | `coola.utils.imports`, `.array`, `.tensor`               |
| `RuntimeError` for a wrong argument                        | `TypeError` or `ValueError`                              |

## 5. Dependents

- **Notebooks.** `example`, `sequence_core` and `sequence_advanced` import
  `startorch.plot.matplotlib`; `example` also calls `make_swiss_roll`. `example`,
  `sequence_core`, `sequence_advanced` and `async_time_series` run on `ed6ae3a` **[verified]** and
  must still run after each step. They run nightly only, so run them in the PRs that change the API.
- **Docs.** `refs/plot.md` becomes `::: startorch.plot` (with the three names listed, because they
  are exported lazily). The user guide, the generated list of generators, the README and
  `CHANGELOG.md` change with the step that changes the API.
- **Package tests.** `tests/package/checks.py` runs against the published package: update
  `EXTRA_MODULES` and `check_plot_plotly` with step 1.
- **Dependencies.** One optional dependency less; no new one.

## 6. Evidence: prototypes

| Prototype                                         | Result **[verified]**                                                                                                                                      |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| truncated `N(0,1)`, CPU, `[-1, 1]` and `[9, 10]`  | KS 0.0022 (1% critical value 0.0052), bounds respected                                                                                                     |
| `SwissRoll` on a `FlatExampleGenerator`-like base | sizes `(8,)`, `(2, 5)`, `(0,)` on CPU and MPS (so passing the device is enough there); same values as `main` on CPU; `repr` from the constructor arguments |
| `startorch.plot` with `lazy_exports`              | section 3.10                                                                                                                                               |

Not prototyped: the mixture helper, `Combine`, and CUDA (no GPU).

## 7. Changes to reach the target state

One branch and one pull request per step, stacked where a step depends on the previous one. Each
step updates its tests, docs, notebooks and `CHANGELOG.md`.

| Step | Change                                                                                                                                                                            | Fixes              | Breaking                  | PR    |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------ | ------------------------- | ----- |
| 1    | Remove `plotly`; move `startorch.plot.matplotlib` to `startorch.plot` with lazy exports (section 3.10).                                                                           | F14                | yes                       | #1029 |
| 2    | Reuse `coola` in `Configurable` (`resolve_object(strict=True)`, `is_object_config`, `MultilineDisplayMixin`); `cls.__qualname__`; delete the dead branch of the repr test.        | F15, F18, F19      | yes (repr, `is_config`)   | #1030 |
| 3    | Validation and names: `coola.validation`, the `validate_*` and `sample_*` renames, `resolve_optional`, `sample_int`, `numbers.Real`; `TypeError` / `ValueError` only.             | F3 to F6, F19      | yes (names, exceptions)   | #1031 |
| 4    | `FlatExampleGenerator`; delete the `make_*` functions; datasets accept 0 examples.                                                                                                | F7, F11            | yes                       | #1032 |
| 5    | Device and dtype: device on every draw, `random/functions.py`.                                                                                                                    | F1, F2, F13        | yes (`rng` keyword-only)  | #1033 |
| 6    | Data arguments converted and copied at construction.                                                                                                                              | F9, F10            | yes (no sharing)          | #1034 |
| 7    | `utils/mixture.py` and `utils/periodic.py`; every child of `Choice` is called; `Cat` rejects a bad change point.                                                                  | F4, F8, F12        | yes (values for a seed)   | #1035 |
| 8    | `Combine`, tensor `Lut`, `Identity` without `copy`.                                                                                                                               | F10, F12           | yes                       |       |
| 9    | `coola` for seeds and conversions, `make_*` factories, clean `utils`, the `layers` contract, smoke and golden tests, README and badges, delete `loss.ipynb` and `suggestions.md`. | F13, F16, F17, F19 | yes (names, default seed) |       |

Steps 1 and 2 are independent of the others and can be merged first. Step 7 needs step 4. Step 1
uses `coola.utils.array.to_array` directly.

## 8. Tests and gates

The rules of `CLAUDE.md` apply (one behaviour per test, `match` on every `raises`, a regression test
for every bug, checked to fail without the fix). In addition:

- **Smoke test of every public class** (`tests/integration/test_smoke.py`): build each concrete
  `Configurable` class from a `_target_` configuration made of plain data, generate or transform,
  check shape, dtype and finiteness. A new class without a case fails the test.
- **Contract tests**, parametrised over the same cases: `size` with a 0 dimension; the same seed
  twice; the output can be mutated without changing the next call; a mutation of the data given to
  the constructor changes nothing.
- **Device tests**: the same cases with a CUDA or MPS `rng`, skipped without the hardware; a
  `float64` default dtype on CPU. On MPS, the cases that need an operation or a dtype that `torch`
  does not support there are skipped with that reason. CI has no GPU, and whether the hosted macOS
  runners expose MPS is not checked, so the PR of step 5 states where they were run.
- **Mixtures**: keys and dtype identical over many seeds (an integration test, because it loops).
- **Golden values** for examples (mixtures and datasets) in addition to tensors and sequences; they
  are re-baselined only in the PRs of steps 5, 7 and 9, as a reviewed diff.
- **Package tests**: `check_lazy_imports` covers `startorch.plot`; step 1 runs
  `tests/package/checks.py` with and without `--extra matplotlib`.
- **Gates**: `ruff`, `ty`, `import-linter`, doctests, 100% coverage, notebooks.

## 9. Decisions for the maintainers

The design assumes each recommendation.

| #   | Decision                                        | Recommendation                                                                                                        | Cost of the alternative                                                                                      |
| --- | ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| D1  | Delete the `make_*` dataset functions           | **Yes.** One way to create a dataset, arguments written once.                                                         | Keeping them as one-line wrappers keeps 10 extra public names and their defaults in two places.              |
| D2  | Replace `Binary`, `Linear`, `Wave` by `Combine` | **Yes.** Same choice as `Unary`: a validated table of operations.                                                     | Three classes, with named keyword arguments that are easier to read in a configuration.                      |
| D3  | A sampled change point outside the range raises | **Yes** (strict). The user clamps in the recipe if needed.                                                            | Keep the clamp and document it; a negative constant should still raise.                                      |
| D4  | `plot` names are exported lazily                | **Yes.** It keeps the import of every subpackage free of optional libraries.                                          | Exporting nothing and using `startorch.plot.sequence.plot_sequence` is simpler but longer to write.          |
| D5  | `to_config()` on `Configurable`                 | **Not now.** `repr` is enough to read a recipe. Add it if users need to save one; it needs tensors turned into lists. | A small method and one more contract to test for every class.                                                |
| D6  | MPS operations that `torch` does not support    | **Leave them** (decided). Document them; they work when `torch` adds the support.                                     | A `float32` draw with a `float64` inversion on the CPU works today, but is code to maintain for one backend. |
| D7  | Use the `coola` multi-line repr                 | **Yes.** It deletes the custom formatting and matches the rest of the stack.                                          | Keeping the inline form for plain arguments is shorter to read and keeps two formatters.                     |
| D8  | A new `DEFAULT_SEED` below `2**63`              | **Yes.** It is what lets `make_torch_generator` replace the local helper.                                             | Keeping the value keeps `get_torch_generator` only for it.                                                   |
| D9  | Rename the `create_*` factories to `make_*`     | **Yes.** `coola` builds objects with `make_*`.                                                                        | `create_*` reads well on a classmethod, and `coola` has one `create_default_registry`.                       |

## 10. Not covered

- No statistical test of the datasets, and no new distribution.
- No performance measurement: there is no benchmark in the repository, and the truncated sampler
  computes both inversion branches. Add one before optimising.
- No `device` or `dtype` argument on `generate`: they follow `rng` and the torch default, as today.
- CUDA behaviour (no GPU) and Windows were not checked.
- CI workflows, release process and shared Makefiles were not reviewed, except where a change of
  this document touches them.
