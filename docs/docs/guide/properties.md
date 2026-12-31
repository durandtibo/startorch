# Properties of the package

`startorch` generates synthetic data (tensors, sequences, time series, small datasets) with
PyTorch, from recipes that you compose. The properties below hold for every public object.

| Property                   | Statement                                                                                                                                                                                                                                                                                                                   |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Caller-owned shape         | A generator fills the `size` it is given: a tensor of shape `size`, or a dictionary whose values start with `size`. A sequence is `(batch, seq, *feature)`. This holds through every combinator: a transformer that changes the shape raises. A dimension of length 0 is valid. A negative or non-integer dimension raises, and so does a number of dimensions that the generator does not support (`min_ndim`, `max_ndim`). |
| Batch-independent          | No object fixes a batch size, a sequence length or a feature shape, except stored data (`Vanilla`), which bounds them. An operation accepts any leading batch dimensions.                                                                                                                                           |
| Composable                 | Every parameter of a law and every child of a combinator accepts a generator, a configuration `dict` or a number (Python or NumPy real). Options of datasets, transformers and processes (`noise_std`, `ratio`, `eps`, ...) are plain numbers. The [combinators](composing.md) accept a generator of tensors or of batches, except `Map` (tensors), `Union` and `Merge` (batches).|
| Configurable               | Every object is built from `{"_target_": ...}` with plain data only (numbers, strings, lists, dictionaries), and `to_config` gives it back as standard JSON. The wrong kind of object raises `TypeError` and is not built. `repr` lists the constructor arguments. Every object can be pickled. A composition of generators of batches with a missing or a duplicated key, or with a generator of tensors where a batch is expected, raises at construction (`keys`).|
| Reproducible               | Randomness comes only from `rng` (`None` means the global `torch` generator). The same seed, size, release, `torch` version and device give the same values.                                                                                                                |
| Stable under composition | The values of a child depend on the seed and on its name in its parent, not on its siblings. Adding, removing or reordering a key, or changing how a parameter is generated, does not change the other values. |
| Pure                       | `generate` and `transform` never change the object, its arguments or their input. No object is stateful. An object never shares data with the arguments it was built from. A generated or transformed tensor belongs to the caller.                                                                                         |
| One device rule            | A generator and a function of `random` return values on the device of `rng`, or on the default device of `torch` if `rng` is `None`. An operation and a transformer return values on the device of their input. An object can be built under any default device.                                                            |
| Predictable dtype          | Sampled floating values have `torch.get_default_dtype()`, whatever creates them (generator, function of `random`, sampling transformer); class indices and states are `int64`; a recipe of numbers follows the numbers (all integers give `int64`). The dtype never depends on the draws or on the bounds.                  |
| Correct                    | A distribution returns samples of the documented law and respects its bounds. A dataset matches its documented definition. A range that cannot be sampled correctly raises instead of returning a biased or constant result. A process that diverges (non-stationary coefficients of `Arma` or `VectorAutoRegressive`) raises.                                                                                                |
| Padding-safe               | If a batch has a `mask`, it is `True` on the real steps, which come first. The combinators and the transformers keep this or raise. An operation that `Apply` writes to the `mask` key is not checked.                                                                                                                      |
| Strict                     | A wrong argument raises at construction (`TypeError` for a type, `ValueError` for a value) with a message that names it. Nothing is silently truncated, wrapped, broadcast to a new dimension, reinterpreted or ignored. A value that only exists at call time raises the same kind of error.                               |
| Regular signatures         | What to generate (parameters of a law, children, data) can be positional. Bounds, flags and options are keyword-only. The same concept has the same name and the same default everywhere.                                                                                                                                   |
| Extensible with one method | A [custom generator](writing_generator.md), [operation](operations.md) or transformer implements one method (a generator of batches also lists its keys). The size check, `repr`, configuration and the combinators come for free.                                                                                          |
| Small surface              | One public name per class, one class per behaviour, one way to create a given output, except the sampling operations (which sample from existing data). The combinators are in `compose`. There is one generator class and one transformer class of batches, in `core`. `sequence` is for what needs a time axis.                                                   |
| Few concepts               | There are three things to implement: a `Generator` (makes data from a size), an `Op` (tensors to a tensor) and a `Transformer` (batch to batch).                                                                                                                                                                            |
| Consistent with `coola`    | A helper that `coola` provides is used, not rewritten, and names follow `coola` (`validate_*`, `resolve_*`, `make_*`, `sample_*`).                                                                                                                                                                                          |
| Lazy optional libraries    | `matplotlib` and `numpy` are optional and only `plot` uses them. Importing `startorch`, or any of its subpackages, needs neither.                                                                                                                                                                                           |
| PyTorch first              | Data is a `torch.Tensor`, a number or a (nested) list. Only `plot` accepts NumPy arrays.                                                                                                                                                                                                                                    |

A tensor that `generate` returns belongs to the caller. A transformer of batches returns a new
dictionary, but the values that it does not compute are the tensors of its input.

```pycon
>>> from startorch.core import Full
>>> Full(1).generate((2, 3))
tensor([[1, 1, 1],
        [1, 1, 1]])
>>> Full(1).generate((2, -1))
Traceback (most recent call last):
...
ValueError: All the `size` dimensions have to be non-negative (received (2, -1))

```

## What is not guaranteed

- **Identical values across releases, `torch` versions or devices.** Golden tests make a change
  visible; they do not forbid it.
- **Full MPS support.** A feature that needs an operation or a data type that `torch` does not
  support there raises the `torch` error. The truncated laws and `Integer` use `float64`.
- **The exclusive upper bound, to the last bit.** A uniform sample can round to `high` when the
  floating spacing is large: `Uniform(16777216.0, 16777218.0)` can return `high` in `float32`.
- **Per-element structure.** A _structural_ parameter (period, order, change point, sequence
  length) is drawn once per call and shared by the batch. A _value_ parameter is drawn per element.
  A mixture is per row.
- **The domain of an elementwise operation.** The elementwise operations (`Log`, `Pow`, `Logit`, ...) behave like the `torch`
  operation: `log` of a negative value is `nan`, and an unsupported data type raises the `torch`
  error.
- **Meaning of the keys under repetition.** `compose.Periodic` repeats every value, the time
  included, so the time of its output is not monotonic.
- **A safe configuration from an untrusted source.** `_target_` can only build the expected kind of
  object, but every class or function of that kind that can be imported is allowed.
