# Properties of the package

`startorch` generates synthetic data (tensors, sequences, time series, small datasets) with
PyTorch, from expressions that you compose. The properties below hold for every public object.

| Property                               | Statement                                                                                                                                                                                                                                                          |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Declared shape                         | A value is `(num_examples, *event)`, or `(num_examples, length, *event)` if it has a time axis. The caller gives `num_examples` and `length`; the object declares `event`. Any of them can be 0, except the length of a task that needs a minimum number of steps. |
| Batch-independent                      | No object fixes a number of examples or a length, except stored data, which bounds them.                                                                                                                                                                           |
| Addressable examples                   | Example `i` depends only on the object, the seed, the lengths and `i`: `sample(index=range(64, 128))` is `sample(128)[64:128]`.                                                                                                                                    |
| Prefix-stable                          | A longer series extends the noise and keeps its start, so a value that reads only the past keeps its first steps.                                                                                                                                                  |
| Fully described                        | Before any sampling, a model gives for each variable its kind, event shape, time axis and number of categories.                                                                                                                                                    |
| Checked at construction                | A missing name, a cycle, a wrong kind, event shape, number of categories or time axis raises when the model is built.                                                                                                                                              |
| Stable under composition               | The values of a variable depend only on the seed, its path of names and the values of what it reads. Adding, removing or reordering other variables does not change them.                                                                                          |
| Reproducible                           | Randomness comes only from `rng`. The same seed, sizes and release give the same values. The noise does not depend on the device or the `torch` version; values can differ by rounding.                                                                            |
| Counterfactual-consistent              | With the same `rng`, a model and its intervention share the noise of every variable, including the laws sampled by rejection.                                                                                                                                      |
| Causal in time                         | In a recurrence, a value depends only on the noise of its step and of the earlier steps.                                                                                                                                                                           |
| Shared means equal                     | One expression object used twice is one value. Two objects are two independent values.                                                                                                                                                                             |
| Composable                             | A model can be a variable of another model, under a namespace.                                                                                                                                                                                                     |
| Independent weights                    | Two objects with random weights are independent unless they are given the same `seed`, which is required.                                                                                                                                                          |
| Pure                                   | No call changes an object, its arguments or its input. No object is stateful (the block cache of `data.Dataset` excepted), and there is no mutable global registry. A returned tensor belongs to the caller.                                                       |
| One device rule                        | Values are on `device`, else on the device of a `torch.Generator`, else on the default device. An operation keeps the device of its inputs.                                                                                                                        |
| Predictable dtype                      | Floating values have `torch.get_default_dtype()`; categories, states and tokens are `int64`; the dtype never depends on the draws.                                                                                                                                 |
| Correct                                | A law returns samples of the documented law within its bounds, and its `log_prob` agrees with them. A dataset matches its definition. A process that diverges raises.                                                                                              |
| One padding rule                       | Sequences of variable length are padded at the end. The model creates the `mask`. A non-causal operation receives it.                                                                                                                                              |
| Strict                                 | A wrong argument raises at construction with its name. Nothing is silently truncated, wrapped, ignored or skipped. Values align on their leading dimensions, examples with examples and time with time.                                                            |
| Configurable                           | Every object is built from `{"_target_": ...}` with plain data, `to_config` gives it back as standard JSON, and it can be pickled.                                                                                                                                 |
| Scalable                               | A dataset can be indexed or streamed without end, across workers and processes, without repeating or holding examples. A stream can be sampled on any device.                                                                                                      |
| Few concepts                           | Two things to implement: a `Law` (noise to values) and an `Op` (values to values). One object composes them: `Model`.                                                                                                                                              |
| Extensible with one or two methods     | A new operation implements `forward` and `infer`; a new law implements `noise` and `transform`, and `log_prob` if it has one. Sampling, checks, `repr`, configuration, recurrences and interventions come for free.                                                |
| Lazy optional libraries, PyTorch first | Only `plot` uses `matplotlib` and `numpy`. Data is a `torch.Tensor`, a number or a nested list.                                                                                                                                                                    |

## What is not guaranteed

- **Identical values across releases.**
- **Identical rounding** across devices, `torch` versions and numbers of examples: a matrix product,
  such as the one of a Gaussian process, can differ in the last bits.
- **Unchanged values of a sampler that changes method.** A Poisson or binomial sampler uses another
  method from a mean of 10, so an intervention that crosses it changes more than the effect.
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
