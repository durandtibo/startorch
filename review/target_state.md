# `startorch`: target state and the changes to reach it

`startorch` generates synthetic data (sequences, time series, small datasets) with PyTorch, from
recipes that the user composes. This document gives, first, the **properties** the package must
have, then the design that makes them true by construction, then the changes to make to the current
implementation (`main`, `ed6ae3a`) to get there. The aim is a small library that is easy to
maintain: **one way to create each thing, one place to resolve an argument, one rule for device and
dtype, one plotting backend**. Breaking changes are accepted, and the future state is more important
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

| Property                   | Statement                                                                                                                                                                                                            | Enforced by                                       |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| Caller-owned shape         | A generator fills the `size` it is given: a tensor of shape `size`, or a dict whose values start with `size`. A sequence is `(batch, seq, *feature)`. A dimension of length 0 is valid for every generator.           | the `generate(size)` contract                     |
| Composable                 | Every argument that accepts a generator also accepts a number (Python or NumPy scalar) or a configuration `dict`.                                                                                                     | `TensorGenerator.resolve`                         |
| Configurable               | Every object is built from `{"_target_": ...}` with plain data only (numbers, strings, lists, dicts). A wrong kind raises `TypeError`. `repr` lists all the constructor arguments.                                      | `Configurable`, data converted at construction    |
| Reproducible               | Randomness comes only from `rng` (`None` means the global torch RNG). The same seed, `size`, release, torch version and device give the same values. The order of the draws is part of the contract.                   | golden tests                                      |
| Pure                       | `generate` and `transform` never change the object, its arguments or their input. A generated tensor belongs to the caller. An object never shares data with the arguments it was built from. `Cache` is the only stateful class. | copy at construction, out-of-place operations     |
| Correct                    | A distribution returns samples of the documented law and respects its bounds.                                                                                                                                         | the law table, statistical tests                  |
| Strict                     | A wrong argument raises at construction (`TypeError` for a type, `ValueError` for a value) with a message that names it. Nothing is silently truncated, clamped or ignored. A non-finite parameter is rejected.        | `coola.validation`, `startorch.utils.validation`  |
| Device and dtype aware     | Sampled values are on the device of `rng` (CPU if `None`), including MPS and CUDA. Floating values have `torch.get_default_dtype()`; integer generators return `int64`.                                              | the sampling helpers                              |
| Stable output type         | The keys, dtype and trailing shape of an output depend on the recipe, never on the random draws.                                                                                                                      | the mixture helper                                |
| Extensible with one method | A custom generator implements one method. The repr, the configuration, the argument resolution and (for a flat dataset) the reshaping come for free.                                                                  | the base classes                                  |
| Small surface              | One public name per class, one class per behaviour, one way to create a given output.                                                                                                                                 | review rule, `__all__`                            |
| Lazy optional libraries    | `matplotlib` is the only optional library. Importing `startorch`, or any of its subpackages, does not import it.                                                                                                       | `coola.utils.imports.lazy_exports`, package tests |

Not guaranteed, and documented as such:

- **Identical values across releases, torch versions or devices.** Golden tests make a change
  visible; they do not forbid it.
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

| #   | Property            | Today                                                                                                                                                                                                                                                                                                                                                      | Evidence       |
| --- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------- |
| F1  | Device              | With an MPS `rng`: truncated laws and `Integer` raise (`float64` is not supported); `Markov`, `MaskSquare` and `Blobs` raise a device error; `SwissRoll`, `Moons` and `Friedman1` raise `Expected a 'cpu' device type for generator`. The reproducibility guide says "the values are created on the device of `rng`".                                       | **[verified]** |
| F2  | Dtype               | With a `float64` default, `BlobsClassification` still returns `float32` features. `LinearRegression` with `float64` or integer weights raises `RuntimeError: expected m1 and m2 to have the same dtype`.                                                                                                                                                    | **[verified]** |
| F3  | Strict: non-finite  | `Normal(std=nan)`, `Exponential(rate=nan)`, `Wiener(nan)` and `AutoRegressive(max_abs_value=nan)` return `nan`; `Uniform(0.0, inf)` returns `inf`. `check_positive` tests `value <= 0`, which is false for `nan`.                                                                                                                                          | **[verified]** |
| F4  | Strict: silent      | `Integer(0.5, 2.9)` returns values in `{0, 1}`; `Periodic(..., 2.7)` uses 2; `Sort(..., descending="no")` sorts descending; `Cat([1.0, 2.0], [-5])` clamps the change point; a typo in a `Fields.feature_size` key is ignored. `MaskSquare(-1)`, `Normalize(p=-1.0)` and `Round("a")` are accepted at construction.                                         | **[verified]** |
| F5  | Strict: exceptions  | 9 `raise RuntimeError` sites report a wrong argument (`check_integer_ge`, `check_interval`, `check_std`, `scale_batch`, the plot preparation, `Blobs`, `merge_by_time`). `validation.py` re-implements checks that `coola.validation` has.                                                                                                                  | **[verified]** |
| F6  | Composable          | `Periodic(Arange(), np.int64(3))` and `Normal(mean=np.float32(1))` raise `TypeError: expected a TensorGenerator`.                                                                                                                                                                                                                                           | **[verified]** |
| F7  | Empty size          | `Normal().generate((0, 4))` works; every dataset raises for `size=(0,)`, and so does a `Choice` of datasets.                                                                                                                                                                                                                                                | **[verified]** |
| F8  | Stable output type  | `Choice([Integer(0, 3), 0.5])` returns `int64` or `float32` depending on the draw. A `Choice` of example generators with different keys raises `KeyError` only when both are drawn: 27 of 50 seeds for two rows. With `size[0] == 0` the tensor `Choice` returns the default dtype.                                                                          | **[verified]** |
| F9  | Configurable: data  | `Vanilla(data=[[1.0, 2.0]])`, `Lut(weights=[1.0, 2.0])` and `BlobsClassification(centers=[[0.0, 0.0], ...])` fail at use with `AttributeError` or `TypeError`, so they cannot be written in a YAML file. `LinearRegression` does accept a list.                                                                                                              | **[verified]** |
| F10 | Pure                | A mutation of the tensor given to `Vanilla` changes its later outputs. `Identity(copy=False)` returns its input, so a mutation of the output changes the input.                                                                                                                                                                                             | **[verified]** |
| F11 | Small surface       | Each of the 10 datasets exists twice (`SwissRoll` and `make_swiss_roll`), with the arguments, defaults and validation written twice, plus a `lambda` that forwards them. `merge_by_time` and `make_markov_chain` are second public ways to do what `Merge` and `Markov` do.                                                                                   | **[reading]**  |
| F12 | Duplication         | The per-row mixture and the periodic tiling are written once for tensors and once for examples, with different behaviour (F8). `Binary`, `Linear`, `Wave` and `Apply` are four "read keys, compute, write a key" classes. `get_uniform_weights`, `utils/batch.py` and `utils/conversion.py` have one user each or almost.                                    | **[reading]**  |
| F13 | Internal rules      | `random/semi_infinite.py` imports the private `_sample_truncated_log_normal` from `bounded.py`, against `CLAUDE.md`. `Full._value` is read from two other modules. `uniform(low, high, rng)` takes `rng` positionally while `normal(..., *, rng)` does not. `shapes_are_equal` and `mask_by_row` have no user in `src`.                                        | **[reading]**  |
| F14 | Plotting            | Two backends mirror each other (`plot/matplotlib`, `plot/plotly`, about 225 lines of source and 225 of tests for the second), and a second optional dependency must be tested and documented.                                                                                                                                                               | **[reading]**  |
| F15 | Error message       | `Configurable.resolve` formats the expected class with `cls.__name__` and the received one with `__qualname__`.                                                                                                                                                                                                                                             | **[reading]**  |
| F16 | Tests               | `tests/integration/test_smoke.py` covers one class (`CirclesClassification`), not every class as planned. Golden values cover tensor and sequence generators, not examples. The repr test has a branch for a class that no longer exists (`BlobsClassificationExampleGenerator`). No test uses a non-default device.                                         | **[reading]**  |
| F17 | Documentation       | The README dependency table has an `objectory` column; `docs/docs/index.md` shows a badge for a `Nightly Tests` workflow that does not exist. `notebooks/loss.ipynb` does not use `startorch`.                                                                                                                                                               | **[reading]**  |

## 3. Architecture

### 3.1 Layout and layering

```text
startorch/
  base.py         Configurable, is_config
  constants.py
  random/         laws.py (law table, truncated sampler), functions.py (one function per law)
  tensor/         TensorGenerator and the elementwise generators
  sequence/       generators that need a time axis
  example/        ExampleGenerator, FlatExampleGenerator, combinators, datasets
  transformer/    tensor transformers; example/ for dict transformers
  plot/           __init__.py, feature.py, sequence.py   (matplotlib only)
  utils/          validation, sampling, mixture, periodic, mask, seed, imports, tensor, typing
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

`Configurable` stays as it is, with two changes:

- **`cls.__qualname__` replaces `cls.__name__`** in the `TypeError` of `resolve`, and in
  `tests/unit/test_base.py`, so both sides of the message name a class the same way (a nested class
  is shown as `Outer.Inner`).
- **Data arguments are converted at construction** (F9, F10): `self._x = torch.as_tensor(x).clone()`
  for `Vanilla.data` (tensor and each value of the example version), `Lut.weights`,
  `BlobsClassification.centers` / `cluster_std`, `LinearRegression.weights`,
  `Multinomial.weights`, `Markov.transition` / `init` when they are data. A list from a
  configuration and a tensor behave the same, and the caller cannot change a generator by mutating
  the tensor.

A `repr` prints the data of a tensor argument (torch truncates large ones). No `to_config` method
is added (decision D5).

### 3.3 Arguments: one place to resolve them

Every argument is one of four kinds, each with one rule:

| Kind                                    | Rule                                                                                                                                                                                                     |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| value parameter (`mean`, `scale`, ...)  | `TensorGenerator.resolve`: a generator, a configuration, or any `numbers.Real` except `bool` (becomes `Full`). A constant is validated at construction, a sampled value at `generate`, by the same check. |
| optional value (`min_value`, ...)       | `TensorGenerator.resolve_optional` (`None` stays `None`); replaces the repeated `None if x is None else ...`.                                                                                             |
| structural integer (`period`, `order`, `changepoints`, `seq_len`) | resolved the same way, then drawn with `draw_int(generator, rng, name=, low=)`: a non-integer or a value below `low` raises `ValueError`, nothing is truncated or clamped.         |
| plain option (`descending`, `p`, `decimals`, `num_mask`, `step_size`, ...) | validated in `__init__` with `coola.validation` (`validate_isinstance` for a `bool`, `validate_int`, `validate_ge`, `validate_finite`).                               |

`draw_int` replaces the draw-cast-check code of `AutoRegressive`, the two `Periodic`, `Cat` and
`VariableLength`. `check_constant` and `draw_float` stay; `check_constant_bounds` and the two range
checks of `uniform.py` move next to them, so only `tensor/base.py` reads `Full._value`, and
`tensor/utils.py` is deleted.

### 3.4 Validation

- `coola.validation` for scalar checks: it rejects `bool` as an `int`, rejects `nan`, and raises
  `TypeError` or `ValueError` **[verified]**. `check_integer_ge`, `check_interval`, `check_std`,
  `check_feature_size` and `check_num_examples` are deleted.
- `startorch.utils.validation` keeps the checks on tensors and sizes: `check_positive`,
  `check_ordered`, `check_same_shape`, `check_sequence_size`, and gains `check_finite`. Positivity
  is written `torch.all(value > 0)`, so `nan` fails.
- Parameters must be finite. Truncation bounds may be infinite (it means unbounded) but not `nan`.
- No `RuntimeError` for a wrong argument.

### 3.5 Randomness, device and dtype

One rule: **every random draw and every tensor created by a generator passes
`device=get_generator_device(rng)`**, and floating tensors use the default dtype.

- `utils/sampling.py` holds `uniform64(size, rng)`, used by the truncated sampler and `Integer`.
  MPS has no `float64`: the uniform draw is made in `float32` on the device, the inversion in
  `float64` on the CPU, and the result is moved back. CPU and CUDA draws are unchanged.
- `linspace`, `zeros`, `ones`, `randperm`, `randint` and `multinomial` in the datasets, `Markov` and
  `mask_square_matrix` receive the device; `dtype=torch.float` literals are removed.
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
  `Periodic` and the `create_*_time*` functions keep their behaviour apart from sections 3.3 to 3.5.

### 3.7 Mixtures and periodicity: written once

- `utils/mixture.py`: draw one child index per row, then combine the pieces. **Every child is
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
- `LinearRegression` converts the weights to the default dtype; `create_uniform_weights` stays and
  `get_uniform_weights` becomes private.
- `merge_by_time` becomes the private helper of `Merge`.
- `Cache` documents that `rng` is used only when the batch is generated (same `size`: same data).

### 3.9 Transformers

| Need                                   | Target                                                                                                     | Replaces                          |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------- | --------------------------------- |
| apply a tensor transformer to a key    | `Apply(transformer, input, output)`                                                                        | `Apply`                           |
| combine several keys                   | `Combine(op, inputs, output)` with `COMBINE_OPS` = `add`, `sub`, `mul`, `div`, `fmod`, `linear`, `sine_wave`; the number of inputs is checked at construction | `Binary`, `Linear`, `Wave` |
| read values in a table                 | `transformer.Lut(weights)`, a tensor transformer used with `Apply`                                          | `transformer.example.Lut`         |
| identity                               | `Identity()` with no `copy` flag                                                                           | the `copy` argument (F10)         |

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
  `is_plotly_available` and their tests, `plotly_available` in `startorch.testing`,
  `notebooks/plot_plotly.ipynb`, the `plotly` entry of `dev/config/package_versions.json`, the
  column of the README table, and its mentions in `CLAUDE.md` and `tests/package/checks.py`.
- Move `plot/matplotlib/feature.py` and `sequence.py` to `plot/`, and their tests to
  `tests/unit/plot/`. With one backend the shared `plot/utils.py` has no reason to exist: its
  functions, `scale_batch` (`utils/batch.py`) and `to_array` move into the two modules as private
  helpers with their tests.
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

- `utils/`: delete `batch.py`, `conversion.py` (`torch.as_tensor` replaces `to_tensor`; `to_tuple`
  moves into `Shaped`), `weight.py` (`prepare_weights` moves to `mixture.py`,
  `prepare_probabilities` into `Multinomial`), `mask_by_row` and `shapes_are_equal`. `circulant`
  moves to `mask.py`. `setup_torch_generator` moves into `plot`.
- Delete `notebooks/loss.ipynb` (unrelated to the package) and `review/suggestions.md` (it reviews
  a code base that no longer exists).
- Fix the README table and the badges of `index.md`.

## 4. Public API after the change

| Today                                                   | After                                                   |
| ------------------------------------------------------- | ------------------------------------------------------- |
| `startorch.plot.matplotlib.*`                           | `startorch.plot.*`                                      |
| `startorch.plot.plotly.*`, the `plotly` extra           | removed                                                 |
| `example.make_<name>(num_examples=n, ...)`              | `example.<Name>(...).generate((n,), rng=rng)`           |
| `example.merge_by_time(batches)`                        | `example.Merge(generators)`                             |
| `sequence.make_markov_chain(...)`                       | `sequence.Markov(...).generate((batch, seq))`           |
| `transformer.example.Binary(op, left, right, output)`   | `transformer.example.Combine(op, [left, right], output)` |
| `transformer.example.Linear`, `Wave`                    | `Combine("linear", ...)`, `Combine("sine_wave", ...)`   |
| `transformer.example.Lut(weights, index, output)`       | `Apply(transformer.Lut(weights), index, output)`        |
| `Identity(copy=...)`                                    | `Identity()`                                            |
| (new)                                                   | `example.FlatExampleGenerator`                          |
| `utils.validation.check_integer_ge`, `check_interval`, ... | `coola.validation`                                   |
| `RuntimeError` for a wrong argument                     | `TypeError` or `ValueError`                             |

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

| Prototype                                              | Result **[verified]**                                                                                                   |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| truncated `N(0,1)`, CPU, `[-1, 1]` and `[9, 10]`       | KS 0.0022 (1% critical value 0.0052), bounds respected                                                                   |
| same on MPS (`float32` draw, `float64` inversion on CPU) | KS 0.0026, output on `mps:0`, `float32`, bounds respected                                                              |
| `SwissRoll` on a `FlatExampleGenerator`-like base      | sizes `(8,)`, `(2, 5)`, `(0,)` on CPU and MPS; same values as `main` on CPU; `repr` from the constructor arguments       |
| `startorch.plot` with `lazy_exports`                   | section 3.10                                                                                                             |

Not prototyped: the mixture helper, `Combine`, and CUDA (no GPU).

## 7. Changes to reach the target state

One branch and one pull request per step, stacked where a step depends on the previous one. Each
step updates its tests, docs, notebooks and `CHANGELOG.md`.

| Step | Change                                                                                                                                          | Fixes        | Breaking                      |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------ | ----------------------------- |
| 1    | Remove `plotly`; move `startorch.plot.matplotlib` to `startorch.plot` with lazy exports (section 3.10).                                          | F14          | yes                           |
| 2    | `cls.__qualname__` in `resolve` and in `test_base.py`; delete the dead branch of the repr test.                                                  | F15          | no (message)                  |
| 3    | Validation: `coola.validation`, `check_finite`, `resolve_optional`, `draw_int`, `numbers.Real`; `TypeError` / `ValueError` only.                  | F3 to F6     | yes (exceptions, rejections)  |
| 4    | `FlatExampleGenerator`; delete the `make_*` functions; datasets accept 0 examples.                                                               | F7, F11      | yes                           |
| 5    | Device and dtype: `uniform64`, device on every draw, `random/functions.py`.                                                                      | F1, F2, F13  | yes (`rng` keyword-only)      |
| 6    | Data arguments converted and copied at construction.                                                                                             | F9, F10      | yes (no sharing)              |
| 7    | `utils/mixture.py` and `utils/periodic.py`; every child of `Choice` is called; `Cat` rejects a bad change point.                                 | F4, F8, F12  | yes (values for a seed)       |
| 8    | `Combine`, tensor `Lut`, `Identity` without `copy`.                                                                                              | F10, F12     | yes                           |
| 9    | Clean `utils`, the `layers` contract, smoke and golden tests, README and badges, delete `loss.ipynb` and `suggestions.md`.                       | F13, F16, F17 | yes (`utils` names)          |

Steps 1 and 2 are independent of the others and can be merged first. Step 7 needs step 4.

## 8. Tests and gates

The rules of `CLAUDE.md` apply (one behaviour per test, `match` on every `raises`, a regression test
for every bug, checked to fail without the fix). In addition:

- **Smoke test of every public class** (`tests/integration/test_smoke.py`): build each concrete
  `Configurable` class from a `_target_` configuration made of plain data, generate or transform,
  check shape, dtype and finiteness. A new class without a case fails the test.
- **Contract tests**, parametrised over the same cases: `size` with a 0 dimension; the same seed
  twice; the output can be mutated without changing the next call; a mutation of the data given to
  the constructor changes nothing.
- **Device tests**: the same cases with an MPS or CUDA `rng`, skipped without the hardware; a
  `float64` default dtype on CPU. CI has no GPU, and whether the hosted macOS runners expose MPS is
  not checked, so the PR of step 5 states where they were run.
- **Mixtures**: keys and dtype identical over many seeds (an integration test, because it loops).
- **Golden values** for examples (mixtures and datasets) in addition to tensors and sequences; they
  are re-baselined only in the PRs of steps 5 and 7, as a reviewed diff.
- **Package tests**: `check_lazy_imports` covers `startorch.plot`; step 1 runs
  `tests/package/checks.py` with and without `--extra matplotlib`.
- **Gates**: `ruff`, `ty`, `import-linter`, doctests, 100% coverage, notebooks.

## 9. Decisions for the maintainers

The design assumes each recommendation.

| #   | Decision                                                   | Recommendation                                                                                                   | Cost of the alternative                                                                                 |
| --- | ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| D1  | Delete the `make_*` dataset functions                      | **Yes.** One way to create a dataset, arguments written once.                                                    | Keeping them as one-line wrappers keeps 10 extra public names and their defaults in two places.         |
| D2  | Replace `Binary`, `Linear`, `Wave` by `Combine`            | **Yes.** Same choice as `Unary`: a validated table of operations.                                                | Three classes, with named keyword arguments that are easier to read in a configuration.                 |
| D3  | A sampled change point outside the range raises            | **Yes** (strict). The user clamps in the recipe if needed.                                                        | Keep the clamp and document it; a negative constant should still raise.                                 |
| D4  | `plot` names are exported lazily                           | **Yes.** It keeps the import of every subpackage free of optional libraries.                                      | Exporting nothing and using `startorch.plot.sequence.plot_sequence` is simpler but longer to write.     |
| D5  | `to_config()` on `Configurable`                            | **Not now.** `repr` is enough to read a recipe. Add it if users need to save one; it needs tensors turned into lists. | A small method and one more contract to test for every class.                                       |
| D6  | Support MPS for truncated laws and `Integer`               | **Yes**, with the `float32` draw.                                                                                 | Raising a clear error on MPS is smaller, but property _Device aware_ then has an exception.             |

## 10. Not covered

- No statistical test of the datasets, and no new distribution.
- No performance measurement: there is no benchmark in the repository, and the truncated sampler
  computes both inversion branches. Add one before optimising.
- No `device` or `dtype` argument on `generate`: they follow `rng` and the torch default, as today.
- CUDA behaviour (no GPU) and Windows were not checked.
- CI workflows, release process and shared Makefiles were not reviewed, except where a change of
  this document touches them.
