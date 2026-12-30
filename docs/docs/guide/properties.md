# Properties of the package

`startorch` generates synthetic data (tensors, sequences, time series, small datasets) with
PyTorch, from recipes that you compose. The properties below hold for every public object.

| Property                   | Statement                                                                                                                                                                                                                                   |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Caller-owned shape         | A generator fills the `size` it is given: a tensor of shape `size`, or a dictionary whose values start with `size`. A sequence is `(batch, seq, *feature)`. A dimension of length 0 is valid. A negative or non-integer dimension raises. |
| Composable                 | Every value parameter accepts a generator, a configuration `dict` or a number (Python or NumPy real).                                                                                                                                       |
| Configurable               | Every object is built from `{"_target_": ...}` with plain data only (numbers, strings, lists, dictionaries). The wrong kind of object raises `TypeError` and is not built. `repr` lists the constructor arguments.                        |
| Reproducible               | Randomness comes only from `rng` (`None` means the global `torch` generator). The same seed, size, release, `torch` version and device give the same values. The order of the draws is part of the contract.                              |
| Pure                       | `generate` and `transform` never change the object, its arguments or their input. No object is stateful. An object never shares data with the arguments it was built from.                                                                |
| One device rule            | A generator returns values on the device of `rng`, or on the default device of `torch` if `rng` is `None`. A transformer returns values on the device of its input.                                                                       |
| Predictable dtype          | Sampled floating values have `torch.get_default_dtype()`; class indices and states are `int64`; a recipe of numbers follows the numbers (all integers give `int64`). The dtype never depends on the draws.                                |
| Correct                    | A distribution returns samples of the documented law and respects its bounds.                                                                                                                                                              |
| Strict                     | A wrong argument raises at construction (`TypeError` for a type, `ValueError` for a value) with a message that names it. Values of generators that are not constant are checked when they are sampled.                                    |
| Extensible with one method | A [custom generator](writing_generator.md) implements one method. The size check, `repr`, configuration and reshaping come for free.                                                                                                      |
| Small surface              | One public name per class, one class per behaviour, one way to create a given output. `sequence` is for what needs a time axis.                                                                                                           |
| Lazy optional libraries    | `matplotlib` is the only optional library. Importing `startorch`, or any of its subpackages, does not import it.                                                                                                                          |

A tensor that `generate` returns belongs to the caller. An example transformer returns a new
dictionary, but the values that it does not compute are the tensors of its input.

```pycon
>>> from startorch.tensor import Full
>>> Full(1).generate((2, 3))
tensor([[1, 1, 1],
        [1, 1, 1]])
>>> Full(1).generate((2, -1))
Traceback (most recent call last):
...
ValueError: All the `size` dimensions have to be non-negative (received (2, -1))

```

## What is not guaranteed

- **Identical values across releases, `torch` versions or devices.**
- **Full MPS support.** A feature that needs an operation or a data type that `torch` does not
  support there raises the `torch` error. The truncated laws and `Integer` use `float64`.
- **The exclusive upper bound, to the last bit.** A uniform sample can round to `high` when the
  floating spacing is large: `Uniform(16777216.0, 16777218.0)` can return `high` in `float32`.
- **Per-element structure.** A _structural_ parameter (period, order, change point, sequence
  length) is drawn once per call and shared by the batch. A _value_ parameter is drawn per element.
  A mixture is per row.
- **Meaning of the keys under repetition.** `example.Periodic` repeats every value, the time
  included, so the time of its output is not monotonic.
