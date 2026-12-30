# Changelog

## Unreleased

This release changes the public API. The generators are called with the shape of the output, and
there is one class for each behaviour.

### Migration

| Old                                                                                       | New                                                               |
| ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `sequence.RandX`, `sequence.X`, `sequence.RandTruncX`, `sequence.TruncX`, `tensor.*` same | `tensor.X(..., min_value, max_value)`                             |
| `sequence.RandInt`                                                                        | `tensor.Integer`                                                  |
| `sequence.Abs`, `Exp`, ... , `tensor.Abs`, ..., `tensor.transformer.AbsTensorTransformer` | `transformer.Unary("abs")`, used with `Transform`                 |
| `sequence.Add`, `AddScalar`, `Mul`, `MulScalar`, `Div`, `Fmod`, `Neg`                     | `tensor.Add`, `Mul`, `Sub`, `Div`, `Fmod` (numbers as operands)   |
| `sequence.Full`, `tensor.Full`                                                            | `tensor.Full`                                                     |
| `sequence.Tensor` (`TensorSequenceGenerator`)                                             | `tensor.Shaped`                                                   |
| `sequence.MultinomialChoice`, `timeseries.MultinomialChoice`, `tensor.MultinomialChoice`  | `tensor.Choice`, `example.Choice` (per example)                   |
| `sequence.Cat2`                                                                           | `sequence.Cat`                                                    |
| `sequence.Periodic`, `periodic.*`, `timeseries.Periodic`                                  | `sequence.Periodic`, `example.Periodic`                           |
| `transition.*`                                                                            | `tensor.Eye`, `tensor.Permutation`, `transformer.Normalize`       |
| `timeseries.Sequence`, `example.Tensor`                                                   | `example.Fields`                                                  |
| `timeseries.Concatenate`, `example.Concatenate`                                           | `example.Union` (duplicate key raises)                            |
| `timeseries.Mixed`                                                                        | removed                                                           |
| `setup_*`, `is_*_config`                                                                  | `Base.resolve(value)`, `coola.factory.is_object_config`           |
| `generate(seq_len, batch_size, rng)`                                                      | `generate(size, *, rng=None)`                                     |
| `startorch.plot.matplotlib`                                                               | `startorch.plot`                                                  |
| `startorch.plot.plotly`, the `plotly` extra                                               | removed                                                           |
| `startorch.utils.imports`                                                                 | `coola.utils.imports`                                             |
| `startorch.utils.batch.scale_batch`                                                       | removed, use the `scale` argument of `hist_sequence`              |
| `utils.validation.check_integer_ge`, `check_interval`, `check_std`, ...                   | `coola.validation`                                                |
| `utils.validation.check_positive`, `check_ordered`, `check_same_shape`, ...               | `validate_positive`, `validate_ordered`, `validate_same_shape`    |
| `tensor.base.check_constant`, `draw_float`, `tensor.utils.check_constant_bounds`          | `resolve_parameter`, `sample_float`, `resolve_bounds`             |
| `transformer.utils.check_input_keys`                                                      | `validate_keys`                                                   |
| `utils.seed.setup_torch_generator`                                                        | removed                                                           |
| `example.make_<name>(num_examples=n, ...)`                                                | `example.<Name>(...).generate((n,), rng=rng)`                     |
| `example.regression.get_uniform_weights`                                                  | `example.make_uniform_linear_regression`                          |
| `startorch.random.bounded`, `discrete`, `infinite`, `semi_infinite`                       | `startorch.random` (or `startorch.random.functions`)              |
| `uniform(low, high, rng)`, `poisson(rate, rng)`                                           | `uniform(low, high, rng=rng)`, `poisson(rate, rng=rng)`           |
| `transformer.example.Binary(op, left, right, output)`                                     | `transformer.example.Combine(op, [left, right], output)`          |
| `transformer.example.Linear`, `Wave`                                                      | `Combine("linear", ...)`, `Combine("sine_wave", ...)`             |
| `transformer.example.Lut(weights, index, output)`                                         | `Apply(transformer.Lut(weights), index, output)`                  |
| `transformer.Identity`, `transformer.example.Identity`                                    | removed                                                           |
| `utils.seed.get_torch_generator(seed)`                                                    | `coola.random.make_torch_generator(seed)`                         |
| `utils.conversion.to_array`, `to_tensor`                                                  | `coola.utils.array.to_array`, `coola.utils.tensor.to_tensor`      |
| `utils.conversion.to_tuple`, `utils.weight`, `mask_by_row`, `shapes_are_equal`            | removed                                                           |
| `utils.tensor.circulant`                                                                  | `utils.mask.circulant`                                            |
| `create_uniform_time`, `sequence.make_uniform_time(a, b)`                                 | `sequence.Sort(tensor.Uniform(a, b))`                             |
| `create_<law>_time_diff`, `make_<law>_time_diff`                                          | `sequence.Cumsum(tensor.<Law>(...))`                              |
| `create_<law>_constant_time_diff`, `make_<law>_constant_time_diff`                        | `sequence.Cumsum(sequence.Constant(tensor.<Law>(...)))`           |
| `Multinomial.create_*_weights(n)`, `Multinomial.make_*_weights(n)`                        | `Multinomial(weights)`                                            |
| `create_uniform_centers`, `BlobsClassification.make_uniform_centers`                      | `example.make_uniform_blobs`                                      |
| `LinearRegression.make_uniform_weights`                                                   | `example.make_uniform_linear_regression`                          |
| `sequence.Linear`, `SineWave`, `Vanilla`                                                  | `tensor.Linear`, `SineWave`, `Vanilla`                            |
| `example.merge_by_time(batches)`                                                          | `example.Merge(generators)`                                       |
| `sequence.make_markov_chain(...)`                                                         | `sequence.Markov(...).generate((batch, seq))`                     |
| `startorch.base.is_config`                                                                | `coola.factory.is_object_config`                                  |
| `generator=` in `startorch.random` and `make_*`                                           | `rng=`                                                            |
| override `generate` in a custom generator                                                 | override `_generate` (`_generate_flat` for a flat dataset)        |
| `utils.validation.validate_sequence_size(size)`                                           | `utils.validation.validate_size(size, min_ndim=2)`                |
| `example.Cache(generator)`                                                                | keep the batch: `batch = generator.generate(size, rng=rng)`       |
| `utils.seed.get_generator_device(rng)`                                                    | `utils.device.get_device(rng)` (always returns a device)          |
| `transformer.Exponential`, `Poisson`                                                      | `transformer.SampleExponential`, `SamplePoisson`                  |
| `transformer.Clamp(min, max)`                                                             | `transformer.Clamp(min_value, max_value)`                         |
| `transformer.example.Apply(..., input, output)`                                                       | `Apply(..., input_key, output_key)`                               |
| `transformer.example.Combine(..., inputs, output)`                                                    | `Combine(..., input_keys, output_key)`                            |
| `utils.mask`                                                                              | removed, private helpers of `MaskSquare`                          |
| `transformer.utils`                                                                       | `utils.keys`                                                      |
| `tensor.base.validate_constant`, `validate_constant_bounds`                               | `resolve_parameter`, `resolve_int`, `resolve_bounds`              |
| NumPy arrays as `transition` or `init` of `sequence.Markov`                               | a tensor: `torch.from_numpy(array)`                               |

### Changes

- Make `numpy` an optional dependency, installed by the `matplotlib` extra (#1058).
- Add the `Configurable` base class: representation, configuration with `_target_` (#1017).
- Remove the `objectory` dependency (#1016).
- Fix the sampling of the truncated distributions (#1018).
- Fix the generators that changed or shared tensors (#1019).
- Redesign the tensor generators around one size contract (#1021).
- Move the sequence generators to that contract, and remove `startorch.periodic` and
  `startorch.transition` (#1022).
- Rewrite the transformers, and remove `startorch.tensor.transformer` (#1023).
- Move the example generators to the size contract, remove `startorch.timeseries` and the `rand_*`
  and `trunc_*` functions. `make_linear_regression` adds the noise to the target (#1024).
- Draw one line per feature in the plots, add `__version__` and `py.typed` (#1025).
- Rewrite the documentation and execute the notebooks in CI (#1026).
- Remove the `plotly` backend and move `startorch.plot.matplotlib` to `startorch.plot` (#1029).
- Resolve configurations and build representations with `coola` (#1030).
- Validate the arguments with `coola.validation`, reject wrong values and follow the `coola` names (#1031).
- Add `example.FlatExampleGenerator`, remove the `make_*` dataset functions and accept 0 examples (#1032).
- Draw on the device of `rng` with the default data type and merge the `random` modules (#1033).
- Convert and copy the data arguments at construction (#1034).
- Call every generator of a `Choice`, reject wrong change points and share the mixture and periodic helpers (#1035).
- Add `Combine` and the tensor `Lut`, and remove the `copy` argument of `Identity` (#1036).
- Use `coola` for seeds and conversions, rename the `create_*` factories to `make_*` and clean `utils` (#1037).
- Check the size in the base classes of the generators, add `sequence.SequenceGenerator` (#1040).
- Apply one device rule with `utils.device.get_device` and remove `example.Cache` (#1041).
- Resolve and check the arguments once, at construction (#1042).
- Move `Linear`, `SineWave` and `Vanilla` to `tensor` and remove the one-line factories and
  `Identity` (#1044).
- Rename the transformers and their arguments, and remove the suppressed warnings (#1045).
- Share the code of the datasets and draw only the initial values of `AutoRegressive` (#1046).
- Fix the `feature_size` mapping shared between `Fields` and its caller (#1047).
- Describe `startorch` as a synthetic data library and list its properties (#1048).

### Other behaviour changes

- `AutoRegressive` clamps to `max_abs_value` instead of using `fmod`.
- `Vanilla` raises `ValueError` when the size does not fit in the data.
- Every generator checks `size`: it has to be a tuple or a list of non-negative integers, so a
  negative dimension raises `ValueError` instead of returning data of another shape, and a float,
  a `bool` or a number raises `TypeError`. The messages of the size errors changed.
- `Shaped` and `Fields` check `feature_size` at construction.
- `Vanilla` (tensor and example) returns its values on the device of `rng`, or on the default
  device of `torch`.
- The transformers that draw (`Exponential`, `Poisson`, `MaskSquare`) return on the device of their
  input, and draw on that device if `rng` is `None`.
- The generators and the seeded factories work when the default device of `torch` is not the CPU.
- Wrong arguments raise at construction instead of at use: non-finite or non-positive constant
  parameters, a `Full` value that is not a number or a `bool`, a transition of a `Markov` that is
  not square, has wrong weights or contradicts `num_states`, a wrong `init`, `LinearRegression`
  weights that are not a finite vector, `BlobsClassification` centers that are not a finite matrix
  with at least one row or a `cluster_std` not greater than 0, a scalar `Lut` table, an empty
  `Sequential` and a string as the keys of `Select` or `Remove`.
- `typing-extensions` is declared as a dependency (it was already installed with `torch`).
- `Configurable` does not inherit `ABC`: a custom subclass that declares abstract methods has to
  inherit `ABC`.
- The package is described as a generator of synthetic data, and the user guide lists its
  properties.
- `AutoRegressive` calls `value` with the size `(batch_size, order, *)` instead of the size of the
  whole warmed-up sequence, so its values change for a given seed.
- `CirclesClassification` and `MoonsClassification` are in `example.two_classes`; the modules
  `example.circles` and `example.moons` are removed.
- `Full` accepts the name of a data type, and `cluster_std` any real number.
- The `Binary` transformer takes exactly two keys and has no `rounding_mode` (now `Combine`).
- The sampled period of `SineWavePeriodic` has no direct replacement.
- `repr` of an object uses several lines when an argument has a representation of several lines, such
  as a matrix.
- `resolve` calls a `_target_` only if it is known to build the expected class: a function needs a
  return type annotation.
- A wrong argument raises `TypeError` or `ValueError`, never `RuntimeError`, and the messages are
  those of `coola.validation`.
- Non-finite parameters, fractional integers, negative change points, unknown `Fields` keys, empty
  collections and non-`bool` options raise instead of being accepted.
- Every real number (NumPy scalars included) is accepted as a generator argument.
- The datasets accept any size, including 0 examples.
- The outputs for a given seed differ from the previous release.
- The datasets use the default floating data type, and the datasets, `Markov` and the masks draw on
  the device of `rng`.
- Data arguments are converted and copied at construction: a list works like a tensor, and mutating
  the argument afterwards has no effect.
- Every generator of a `Choice` is called, so the keys, data type and trailing shape of its output do
  not depend on the draws. The values of some recipes change.
- `Cat` raises `ValueError` on a change point outside `[previous, seq_len]` instead of clipping it.
- The two `Identity` transformers are removed.
- A configuration can only call a class or a function with a return type annotation: class methods
  are not accepted.
- `constants.DEFAULT_SEED` is lower than `2**63`, so the data of `make_uniform_blobs`,
  `make_uniform_linear_regression` and the default plots changes once.
- A seed given to `plot` has to be lower than `2**63`.
- `SwissRoll(hole=True, spin=...)`, `Lut` with indices that are not integers in
  `[0, len(weights))`, negative sizes of the `make_*` factories, a `bool` `cluster_std` and a time
  of `Merge` that is not a scalar per step raise. `Merge` raises `KeyError` for children with
  different keys (#1051).
- `MaskSquare` transforms batches of matrices `(*, n, n)` with one mask per matrix, and its values
  for a seed change. `Markov.init` has to have the shape `(num_states,)`: one initial distribution
  per sequence is not supported any more (#1052).
- The `feature_size` argument of `example.Fields` is removed. Use
  `Fields({key: tensor.Shaped(generator, feature_size)})` (#1053).
- The bounds, flags and options of the public classes and functions are keyword-only, such as
  `Sort(generator, descending=True)`. `Wiener(step_size=v)` is now `Wiener(std=math.sqrt(v))`.
  `hist_sequence` and `plot_sequence` take `rng: torch.Generator | None = None` instead of a seed or
  a generator with a fixed default, so a figure differs at each call unless `rng` is given (#1055).
- Add `tensor.base.BoundedGenerator` and `example.base.NoisyRegression`, the base classes of the
  truncated laws and of the noisy regression datasets (#1056).
- Complete the properties of the package in the user guide, and fix the docstrings of `Merge`,
  `CirclesClassification`, `MoonsClassification` and `HypercubeClassification` (#1057).
