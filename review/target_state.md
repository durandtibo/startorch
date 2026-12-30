# `startorch`: target state and the changes to reach it

`startorch` generates synthetic data (tensors, sequences, time series, small datasets) with
PyTorch, from recipes that the user composes. This document gives, first, the **properties** the
package must have, then the design that makes them true by construction, then the changes to make to
the current implementation (`main`, `20d60cfc`). The aim is a small library that is easy to
maintain: **one entry point that checks the size, one rule for the device, one way to resolve an
argument, one way to create each output, and one copy of each piece of logic**. Breaking changes are
accepted, and the future state is more important than the past one.

It replaces the previous version of this document. The plan of that version is merged (pull requests
1040 to 1048): the `_generate` template methods, the device rule, the `resolve_*` helpers, the
smaller public surface and the properties page are the starting point, not the goal.

Evidence comes from probes and throw-away prototypes run on `20d60cfc` (Python 3.14.10, torch
2.16.0, coola 2.0.1, batchtensor 0.2.0, macOS), with scripts kept outside the repository. Items
marked **[verified]** were reproduced; **[reading]** comes from the code. Nothing in `src`, `tests`
or `docs` was changed.

## 1. Properties of the package

Every design choice below exists to make one of these true **by construction** (in a base class or
a shared helper) instead of by the discipline of each class. Rows marked _(new)_ or _(extended)_ are
not in `docs/docs/guide/properties.md` today.

| Property                             | Statement                                                                                                                                                                                                                                                  | Enforced by                                                   |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| Caller-owned shape                   | A generator fills the `size` it is given: a tensor of shape `size`, or a dict whose values start with `size`. A sequence is `(batch, seq, *feature)`. A dimension of length 0 is valid. A negative or non-integer dimension raises.                        | the `generate` method of the base classes                     |
| Batch-independent _(new)_            | No object fixes a batch size, a sequence length or a feature shape, except stored data (`Vanilla`), which bounds them. A tensor transformer accepts any leading batch dimensions.                                                                          | constructor arguments, contract tests                         |
| Composable                           | Every parameter of a law and every child of a combinator accepts a generator, a configuration `dict` or a number (Python or NumPy real). Options of datasets, transformers and processes (`noise_std`, `ratio`, `eps`, ...) are plain numbers.             | `resolve_parameter`, `resolve_int`, `resolve_bounds`          |
| Configurable                         | Every object is built from `{"_target_": ...}` with plain data only (numbers, strings, lists, dicts). The wrong kind of object raises `TypeError` and is not built. `repr` lists the constructor arguments.                                                | `Configurable`                                                |
| Reproducible                         | Randomness comes only from `rng` (`None` means the global torch RNG). The same seed, size, release, torch version and device give the same values. The order of the draws is part of the contract.                                                         | golden tests                                                  |
| Pure                                 | `generate` and `transform` never change the object, its arguments or their input. No object is stateful. An object never shares data with the arguments it was built from. A generated or transformed tensor belongs to the caller.                        | copy at construction, out-of-place operations, contract tests |
| One device rule                      | A generator returns values on the device of `rng`, or on the default device of `torch` if `rng` is `None`. A transformer returns values on the device of its input.                                                                                        | `utils.device.get_device`                                     |
| Predictable dtype                    | Sampled floating values have `torch.get_default_dtype()`; class indices and states are `int64`; a recipe of numbers follows the numbers. The dtype never depends on the draws.                                                                             | `sample_float`, the mixture helper                            |
| Correct                              | A distribution returns samples of the documented law and respects its bounds.                                                                                                                                                                              | the law table, statistical tests                              |
| Strict _(extended)_                  | A wrong argument raises at construction (`TypeError` for a type, `ValueError` for a value) with a message that names it. Nothing is silently truncated, reinterpreted or **ignored**. A value that only exists at call time raises the same kind of error. | `resolve_*`, `coola.validation`, `utils.validation`           |
| Regular signatures _(new)_           | What to generate (parameters of a law, children, data) can be positional. Bounds, flags and options are keyword-only. The same concept has the same name everywhere.                                                                                       | review rule                                                   |
| Extensible with one method           | A custom generator implements one method. The size check, `repr`, configuration and reshaping come for free.                                                                                                                                               | the base classes                                              |
| Small surface                        | One public name per class, one class per behaviour, one way to create a given output. `sequence` is for what needs a time axis.                                                                                                                            | review rule, `__all__`                                        |
| Consistent with `coola`              | A helper that `coola` provides is used, not rewritten, and names follow `coola` (`validate_*`, `resolve_*`, `make_*`, `sample_*`).                                                                                                                         | review rule                                                   |
| Lazy optional libraries _(extended)_ | `matplotlib` and `numpy` are optional and only `plot` uses them. Importing `startorch`, or any of its subpackages, needs neither.                                                                                                                          | `lazy_exports`, package tests                                 |
| PyTorch first _(new)_                | Data is a `torch.Tensor`, a number or a (nested) list. Only `plot` accepts NumPy arrays.                                                                                                                                                                   | type hints, contract tests                                    |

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
- **Meaning of the keys under repetition.** `example.Periodic` repeats every value, the time
  included, so the time of its output is not monotonic.
- **A safe configuration from an untrusted source.** `_target_` can only build the expected kind of
  object **[verified]** with `subprocess.Popen`, but every class or function of that kind that can
  be imported is allowed.

## Constraints

1. **Simple and easy to maintain.** The target removes code (duplicated `_generate` bodies, two
   ways to create the same output, dead checks) instead of adding code next to it. A shared base
   class or helper is added only where it replaces at least two copies.
2. **Breaking changes are fine.** `0.3.0` is not released (`0.3.0a0`) and the README says that the
   API is not stable. No alias and no deprecation period. `CHANGELOG.md` lists the changes.
3. **Keep what works.** On `20d60cfc`, 2,374 tests pass and 230 are skipped, with 100% line and
   branch coverage, and `ruff`, `ty` and `import-linter` are clean **[verified]**. `src` has no
   `noqa`, `type: ignore` or `pragma` **[verified]**. The `size` contract, `Configurable`, the law
   table and its `float64` sampler, the mixture helper, the contract tests of every public class,
   the golden tests and the lazy plots stay.
4. **Required dependencies** are `torch`, `coola`, `batchtensor` and `typing-extensions`. `numpy`
   becomes optional.

## 2. What differs today

The tests cover every line, so these are behaviours that no test asks about, and code that works but
is written more than once.

| #   | Property            | Today                                                                                                                                                                                                                                                                                                                                                                | Evidence       |
| --- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | Strict: ignored     | `SwissRoll(hole=True, spin=...)` ignores `spin`: `spin=1.0` and `spin=9.0` give the same data for a seed.                                                                                                                                                                                                                                                            | **[verified]** |
| F2  | Strict: reinterpret | `Lut([10, 20, 30])` maps the index `-1` to `30`, and a `bool` input is read as a mask: `[True, False, True]` gives `[10, 30]` (2 values for 3 inputs).                                                                                                                                                                                                               | **[verified]** |
| F3  | Strict: late        | `make_uniform_linear_regression(feature_size=-1)` and `(informative_feature_size=-1)` raise a `RuntimeError` of `torch`. `BlobsClassification(cluster_std=True)` is accepted.                                                                                                                                                                                        | **[verified]** |
| F4  | Strict: message     | `Merge` with a time of 2 features fails inside `batchtensor` ("index must be a 1-D or 2-D tensor"). Children with different keys raise `ValueError` in `Merge` but `KeyError` in `Choice`.                                                                                                                                                                           | **[verified]** |
| F5  | Batch-independent   | `MaskSquare` accepts only one 2D matrix, although `Eye` and `Permutation` create batches `(*, n, n)`.                                                                                                                                                                                                                                                                | **[verified]** |
| F6  | Batch-independent   | `Markov` accepts `init` of shape `(batch_size, num_states)`, so the object works for one batch size only. The error for another size reports the batch multiplied by the number of features (`(8, 2)` for a batch of 4).                                                                                                                                             | **[verified]** |
| F7  | Small surface       | `tensor.Linear(v, a, b)` gives the values of `Add([Mul([v, a]), b])`. `Fields(..., feature_size=3)` gives the values of `Fields` with `Shaped(..., 3)`.                                                                                                                                                                                                              | **[verified]** |
| F8  | Regular signatures  | Options are keyword-only in some classes (`AutoRegressive`, `SwissRoll`, `HypercubeClassification`, ...), positional in others (`Sort(g, True)`, `Apply(t, "a", "b", True)`, `Friedman1Regression(10, 0.1)`). `Wiener(step_size)` is a variance, the other laws take `std`. `hist_sequence` and `plot_sequence` take an `int` seed and do not default to `rng=None`. | **[reading]**  |
| F9  | Simple              | The same `__init__` and `_generate` are written 6 times for the truncated laws and 3 times for the uniform laws; `noise_std` and `feature_size` are set up in 4 regression datasets; `Add`/`Mul`, `Sub`/`Fmod` and `Select`/`Remove` are copies. `_make_markov_chain` checks shapes already checked, and `_mask_square_matrix` has an unused `mask_value`.           | **[reading]**  |
| F10 | Documentation       | The `Merge` helper documents `BatchedTensorSeq`, which does not exist here. The circles and moons `ratio` is documented as "outer to inner" (it is the proportion of class 0). `HypercubeClassification` documents "greater than" where it checks "greater or equal".                                                                                                | **[reading]**  |
| F11 | Pure                | The open pull request 1043 (issue 232) adds `sequence.Cache`, a stateful generator that ignores `rng`. `example.Cache` was removed in 1041 for this reason.                                                                                                                                                                                                          | **[reading]**  |
| F12 | PyTorch first       | `numpy` is a required dependency. Only `sequence/markov.py` imports it at run time, to accept arrays as `transition` and `init`. The plot modules use it for type hints and, through `coola`, to give arrays to `matplotlib`.                                                                                                                                        | **[verified]** |

## 3. Architecture

### 3.1 Layout and layering

The layout and the `import-linter` layers do not change.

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

`random` holds the math on tensors, `tensor` turns it into composable objects. A law is written
once in `random`; a class only says which parameters it has.

### 3.2 Contracts

| Kind                   | Call                             | Implemented by a child         | Returns                                               |
| ---------------------- | -------------------------------- | ------------------------------ | ----------------------------------------------------- |
| `TensorGenerator`      | `generate(size, *, rng=None)`    | `_generate`                    | a tensor of shape `size`                              |
| `SequenceGenerator`    | `generate(size, *, rng=None)`    | `_generate` (`len(size) >= 2`) | a tensor of shape `size`                              |
| `ExampleGenerator`     | `generate(size, *, rng=None)`    | `_generate`                    | a `dict[str, Tensor]`; every value starts with `size` |
| `FlatExampleGenerator` | `generate(size, *, rng=None)`    | `_generate_flat(num_examples)` | the same, for independent examples                    |
| `TensorTransformer`    | `transform(tensor, *, rng=None)` | `transform`                    | a new tensor                                          |
| `ExampleTransformer`   | `transform(data, *, rng=None)`   | `transform`                    | a new `dict[str, Tensor]`                             |

### 3.3 One copy of each shape of class

Most generators are one of a few shapes. Each shape is one base class; a concrete class keeps its
name, its docstring, its signature and the validation of its own arguments.

| Base                            | Holds                                                                                                    | Used by                                                                    |
| ------------------------------- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `tensor.base.BoundedGenerator`  | the parameters in signature order, the two optional bounds, the draws (parameters, then bounds), the law | `Normal`, `HalfNormal`, `LogNormal`, `Cauchy`, `HalfCauchy`, `Exponential` |
| private, in `tensor/uniform.py` | `low` and `high`, their ordering, the law                                                                | `Uniform`, `LogUniform`, `AsinhUniform`                                    |
| private, in `tensor/math.py`    | a list of operands reduced with one operator; two operands and one operator                              | `Add`, `Mul`; `Sub`, `Div`, `Fmod`                                         |
| `example.base.NoisyRegression`  | `feature_size` and its minimum, `noise_std`, the noise, the two keys; a child gives features and targets | `Friedman1`, `2`, `3`, `SparseUncorrelated`                                |
| private, in `selection.py`      | the keys (not a `str`), `missing_ok`, the check                                                          | `Select`, `Remove`                                                         |

`BoundedGenerator` and `NoisyRegression` are shared by several modules, so they are not underscored
(`CLAUDE.md`), and they stay out of the `__all__` of the packages, like `resolve_parameter`.

```python
class BoundedGenerator(TensorGenerator):
    def __init__(self, law, parameters, min_value, max_value): ...

    def _generate(self, size, *, rng):
        parameters = [sample_float(p, size, rng) for p in self._parameters]
        low, high = (sample_float(b, size, rng) for b in (self._min_value, self._max_value))
        return self._law(*parameters, min_value=low, max_value=high, rng=rng)


class Normal(BoundedGenerator):
    def __init__(self, mean=0.0, std=1.0, *, min_value=None, max_value=None):
        self._mean = resolve_parameter(mean, "mean")
        self._std = resolve_parameter(std, "std", positive=True)
        super().__init__(normal, (self._mean, self._std), min_value, max_value)
```

`repr` still reads `self._<name>`, so it does not change. `Poisson` has no bounds and stays as it is.

### 3.4 Arguments and signatures

The argument rules of today stay (`resolve_parameter`, `resolve_bounds`, `resolve_int`,
`resolve_dtype`, `to_probabilities`, data copied and checked). Three rules are added:

- **Keyword-only options.** A configuration passes arguments by name, so no recipe changes.

  | Class                                  | Target signature                                             |
  | -------------------------------------- | ------------------------------------------------------------ |
  | truncated laws                         | `Normal(mean, std, *, min_value, max_value)`                 |
  | `Full`, `Div`, `Sort`                  | `*, dtype`; `*, rounding_mode`; `*, descending`              |
  | `Choice` (both)                        | `Choice(generators, *, weights)`                             |
  | `Markov`                               | `Markov(transition, *, init, num_states)`                    |
  | `Apply`, `Combine`, `Select`, `Remove` | `*, exist_ok`; `*, missing_ok`                               |
  | `Merge`                                | `Merge(generators, *, time_key)`                             |
  | datasets and `make_uniform_blobs`      | everything keyword-only, except `BlobsClassification(centers)` |
  | `Clamp`, `Normalize`, `Round`, `Logit` | everything keyword-only                                      |

- **Same name, same meaning.** `Wiener(std=1.0)` is the standard deviation of an increment.
- **One random argument.** The plot functions take `rng: torch.Generator | None = None`.

A value that is wrong raises a `ValueError` or `TypeError` of `startorch`: the factories validate
their sizes, `Lut` checks that the indices are integers in `[0, len(weights))`, `Merge` checks the
shape of the time, and `cluster_std` rejects a `bool`. `SwissRoll` raises if `spin` is given with
`hole=True` (`spin: float | None = None`, 1.5 without a hole). Different keys raise `KeyError` in
`Merge` as in `Choice`.

### 3.5 Batches

- `MaskSquare` transforms `(*, n, n)`, with one independent mask per matrix, and uses
  `masked_fill`. `_circulant` and `_mask_square_matrix` become one function:

  ```python
  i = torch.arange(n, device=device)
  band = (i.unsqueeze(1) - i) % n < num_mask
  rows, cols = (torch.rand(*batch, n, generator=rng, device=device).argsort(-1) for _ in range(2))
  mask = band[rows.unsqueeze(-1), cols.unsqueeze(-2)]
  ```

- `Markov.init` is `(num_states,)` only. A chain per initial distribution is `Choice` of chains, or
  one call per group.

### 3.6 What does not change

The device rule, the dtype rule, the mixtures, `Cat`, `Periodic`, `AutoRegressive`, the law table,
the sampler of the truncated laws, `Configurable`, and the split between tensor and example
transformers.

### 3.7 NumPy is optional

- `Markov` takes a tensor, a (nested) list, a generator or a configuration. A NumPy array is not
  supported any more and raises `TypeError`; `torch.from_numpy(array)` converts it.
- `numpy` moves from the dependencies to the `matplotlib` extra. `matplotlib` installs it anyway,
  and listing it keeps its version bounds.
- `numpy` also joins the `dev` dependency group: many tests import it, including in the CI job
  without optional dependencies.
- That job cannot show that the package works without NumPy, so an integration test does: it
  blocks the import in a new interpreter, imports the subpackages and generates data.
- NumPy real numbers stay valid arguments: they are checked with `numbers.Real`, without NumPy.
- `torch` itself warns ("Failed to initialize NumPy") when NumPy is not installed. `startorch`
  does not hide this warning.

## 4. Public API after the change

| Today                                    | After                                                          |
| ---------------------------------------- | -------------------------------------------------------------- |
| `tensor.Linear(value, slope, intercept)` | `tensor.Add([tensor.Mul([value, slope]), intercept])`          |
| `Fields(generators, feature_size=3)`     | `Fields({key: Shaped(generator, 3)})`                          |
| `Wiener(step_size=v)`                    | `Wiener(std=math.sqrt(v))`                                     |
| `Markov(t, init)` with a 2D `init`       | removed                                                        |
| positional options (`Sort(g, True)`)     | keyword (`Sort(g, descending=True)`)                           |
| `hist_sequence(..., rng=42)`             | `rng=make_torch_generator(42)`                                 |
| `SwissRoll(hole=True, spin=2.0)`         | `ValueError`                                                   |
| `Lut` with a negative or `bool` index    | `ValueError`, `TypeError`                                      |
| `MaskSquare` on a 3D tensor raises       | masks each matrix                                              |
| NumPy arrays in `Markov`                 | `TypeError`; convert with `torch.from_numpy`                   |
| `pip install startorch` installs `numpy` | `numpy` is installed by the `matplotlib` extra only            |
| (new)                                    | `tensor.base.BoundedGenerator`, `example.base.NoisyRegression` |

Every other public name stays. The `transformer.example` `"linear"` operation of `Combine` stays:
without it, a linear combination of keys needs an intermediate key.

## 5. Dependents

- **Notebooks.** `sequence_advanced` uses `tensor.Linear`, so it breaks at step 3. The other
  notebooks already pass the changed options by name **[reading]**. The figures of the plot
  functions change at step 4 (decision D7). Notebooks do not run on pull requests, so run them in
  the PRs of steps 2 to 4.
- **Dependencies.** `pyproject.toml`, `uv.lock`, the dependency table of the README, `CLAUDE.md`
  (it lists `numpy` as required) and the comment of `ci-test-deps.yaml`.
- **Docs.** The guides that use `Fields(feature_size=...)` (examples, shapes) change; the writing guide
  and `refs/` gain the two bases; the list of generators is regenerated with
  `dev/generate_generator_list.py`; `refs/plot.md` and the README are checked.
- **Tests.** `tests/integration/test_smoke.py` has a case for `Linear`; the golden tests change only
  as listed in section 7. `tests/package/checks.py` runs against the published package.

## 6. Evidence: prototypes

| Prototype                                                 | Result **[verified]**                                                                                                                |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| batched mask of section 3.5 (`num_mask=2`, `n=5`)         | shapes `(5, 5)`, `(2, 3, 5, 5)`, `(0, 5, 5)` and `(3, 0, 0)` work; every non-empty matrix has 2 masked values per row and per column |
| `BoundedGenerator` with `normal`, against `tensor.Normal` | same values for a seed with no bound, two constant bounds and one generated bound                                                    |
| `tensor.Linear` against `Add([Mul(...), ...])`            | equal values for a seed                                                                                                              |

The batched mask draws its permutations with `rand` and `argsort` instead of `randperm`, so the
values of `MaskSquare` change for a seed. Not prototyped: `NoisyRegression`, the other shared bases,
and CUDA or MPS for the new code.

## 7. Changes to reach the target state

One branch and one pull request per step, stacked where a step touches the files of the previous
one. Each step updates its tests, docs, notebooks and `CHANGELOG.md`.

| Step | Branch                            | Change                                                                                                    | Fixes   | Breaking                               | PR    |
| ---- | --------------------------------- | --------------------------------------------------------------------------------------------------------- | ------- | -------------------------------------- | ----- |
| 1    | `bugfix/strict-arguments`         | `SwissRoll.spin`, `Lut` indices, factory sizes, `cluster_std`, time of `Merge`, error of different keys.  | F1 - F4 | yes (errors)                           | #1051 |
| 2    | `feat/batched-matrix-transformer` | Batched `MaskSquare`, 1D `Markov.init`, remove the dead checks of the two.                                | F5, F6  | yes (`Markov`, values of `MaskSquare`) | #1052 |
| 3    | `refactor/one-way-to-create`      | Remove `tensor.Linear` and `Fields.feature_size`.                                                         | F7      | yes                                    | -     |
| 4    | `feat/regular-signatures`         | Keyword-only options, `Wiener(std)`, `rng` of the plots.                                                  | F8      | yes                                    | -     |
| 5    | `refactor/share-generator-bases`  | The bases of section 3.3. No value changes.                                                               | F9      | no                                     | -     |
| 6    | `docs/update-properties`          | Properties of section 1 in the user guide, docstrings of F10, `CONTRIBUTING` note: no stateful generator. | F10     | no                                     | -     |
| 7    | `chore/make-numpy-optional`       | Move `numpy` to the `matplotlib` extra and the `dev` group, remove it from `Markov` (section 3.7).        | F12     | yes (arrays in `Markov`, dependencies) | -     |

Before step 1, answer pull request 1043 and close issue 232 (decision D5), so that the contributor
does not rebase for nothing.

Step 1 goes first because it fixes wrong results. Step 5 comes after step 4, so that the bases are
written with the final signatures. Step 7 does not depend on the others and can go at any time.

## 8. Tests and gates

The rules of `CLAUDE.md` apply (one behaviour per test, `match` on every `raises`, a regression test
for every bug, checked to fail without the fix). In addition:

- **Contract tests over every public class** (`tests/integration/test_smoke.py`): add that each
  tensor transformer of matrices accepts a leading batch dimension, and that options cannot be
  passed positionally (one parametrised test on the signatures).
- **Golden values** stay equal in steps 1, 4 (except `Wiener`, compared with
  `std = sqrt(step_size)`) and 5. A diff of a golden value in step 5 is a bug.
- **Shared bases** have their own unit tests, including the order of the draws of
  `BoundedGenerator`.
- **Gates**: `ruff`, `ty`, `import-linter`, doctests, 100% coverage, notebooks.

## 9. Decisions for the maintainers

The design assumes each recommendation. D8 is already decided.

| #  | Decision                             | Recommendation                                                                                                | Cost of the alternative                                                                         |
| -- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| D1 | Remove `tensor.Linear`               | **Yes.** It is `Add` and `Mul`.                                                                               | Keep it for readability, next to `SineWave`, and weaken "one way to create a given output".     |
| D2 | Remove `Fields.feature_size`         | **Yes.** `Shaped` does it; the mapping, its validation and its copy go (the source of the bug fixed in 1047). | It is shorter when all the keys share a shape.                                                  |
| D3 | Remove the 2D `init` of `Markov`     | **Yes.** It is the only argument that fixes a batch size.                                                     | Keep it, document the exception and fix the error message.                                      |
| D4 | `Wiener(std)` instead of `step_size` | **Yes.** Same word as the other laws.                                                                         | Keep the name; a user has to read that it is a variance.                                        |
| D5 | Decline `sequence.Cache` (PR 1043)   | **Yes.** A batch kept in a variable is the cache: `batch = generator.generate(size, rng=rng)`.                | An object that ignores `rng` and `size` changes, and "Reproducible" and "Pure" need exceptions. |
| D6 | Keyword-only options                 | **Yes.** Safer to extend, and recipes are not affected.                                                       | Python calls with positional options keep working.                                              |
| D7 | Plots default to `rng=None`          | **Yes.** One rule for randomness. A plot is then different at each call unless a generator is given.          | Keep the seeded default for stable figures, and document it.                                    |
| D8 | Make `numpy` optional                | **Decided: yes.** PyTorch is the first class citizen, and `Markov` may drop NumPy arrays.                     | Every user installs `numpy` for the plot functions and one input type of `Markov`.              |

## 10. Not covered

- No new distribution, dataset or operation, and no statistical test of the datasets.
- No performance work. `Markov` and `AutoRegressive` loop in Python over time (about 20 ms and 10 ms
  for `(64, 1000)` here, against 0.7 ms for `Wiener`) **[verified]**; add a benchmark
  (`benchmarks/` has none) before optimising. The `random` functions check their tensors at each
  call.
- No `device` or `dtype` argument on `generate`: they follow `rng` and the torch defaults.
- Thread safety, CUDA and Windows were not checked.
- CI workflows and the release process were not reviewed.
