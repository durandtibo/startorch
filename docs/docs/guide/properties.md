# Properties of the package

`startorch` generates synthetic data (tensors, sequences, time series, small datasets) with
PyTorch, from expressions that you compose. The properties below hold for every public object.

| Property                               | Statement                                                                                                                                                                                                       |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Declared shape                         | A value is `(num_examples, *event)`, or `(num_examples, length, *event)` if it has a time axis. The caller gives `num_examples` and `length`; the object declares `event`. Any of them can be 0.               |
| Batch-independent                      | No object fixes a number of examples or a length, except stored data, which bounds them.                                                                                                                        |
| Fully described                        | Before any sampling, a model gives for each variable its kind, event shape, time axis and number of categories.                                                                                                 |
| Checked at construction                | A missing name, a cycle, a wrong kind, event shape or time axis raises when the model is built.                                                                                                                 |
| Stable under composition               | The values of a variable depend only on the seed, its path of names and the values of what it reads. Adding, removing or reordering other variables does not change them.                                       |
| Reproducible                           | Randomness comes only from `rng`. The same seed, sizes, release, `torch` version and device give the same values. A saved dataset records these versions.                                                       |
| Counterfactual-consistent              | With the same `rng`, a model and its intervention share the noise of every variable.                                                                                                                             |
| Causal in time                         | In a recurrence, a value depends only on the noise of its step and of the earlier steps.                                                                                                                        |
| Independent weights                    | Two objects with random weights are independent unless they are given the same `seed`, which is required.                                                                                                       |
| Pure                                   | No call changes an object, its arguments or its input. No object is stateful (the block cache of `data.Dataset` excepted), and there is no mutable global registry. A returned tensor belongs to the caller.    |
| One device rule                        | Values are on `device`, else on the device of a `torch.Generator`, else on the default device. An operation keeps the device of its inputs.                                                                     |
| Predictable dtype                      | Floating values have `torch.get_default_dtype()`; categories, states and tokens are `int64`; the dtype never depends on the draws.                                                                              |
| Correct                                | A law returns samples of the documented law within its bounds. A dataset matches its definition. A process that diverges raises.                                                                                |
| One padding rule                       | Sequences of variable length are padded at the end. The model creates the `mask`. A non-causal operation receives it.                                                                                           |
| Strict                                 | A wrong argument raises at construction with its name. Nothing is silently truncated, wrapped, ignored or skipped.                                                                                              |
| Configurable                           | Every object is built from `{"_target_": ...}` with plain data, `to_config` gives it back as standard JSON, and it can be pickled.                                                                              |
| Few concepts                           | Two things to implement: a `Law` (noise to values) and an `Op` (values to values). One object composes them: `Model`.                                                                                           |
| Extensible with one or two methods     | A new operation implements `forward` and `infer`; a new law implements `noise` and `transform`. Sampling, checks, `repr`, configuration and recurrences come for free.                                          |
| Lazy optional libraries, PyTorch first | Only `plot` uses `matplotlib` and `numpy`. Data is a `torch.Tensor`, a number or a nested list.                                                                                                                 |

## What is not guaranteed

- **Identical values across releases, `torch` versions or devices.**
- **The same example whatever `num_examples`.** Use `data.Dataset` for that.
- **Full MPS support.** Some laws and datasets draw `float64` values, which MPS does not support.
- **The exclusive upper bound, to the last bit.** A uniform sample can round to `high` when the
  floating spacing is large.
- **The domain of an elementwise operation.** The elementwise operations behave like the `torch`
  operation: `log` of a negative value is `nan`.
- **A safe configuration from an untrusted source.** `_target_` can only build the expected kind of
  object, but every class or function of that kind that can be imported is allowed.

## Rules for new features

- A dataset that is a short composition of existing pieces is a documented recipe, not a class.
- A new dataset should work with the corruptions: its variables can be changed with
  `Model.update`.
- A corruption returns its mask or the clean value, so that a model can be evaluated.
- Images and text are out of scope for now: the package covers tabular data, time series and
  sequences.
