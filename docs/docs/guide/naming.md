# Naming rules

- One public name per class and one class per behaviour.
- A tensor generator is named after what it creates: `Normal`, `Uniform`, `Integer`.
  It has no `Rand` or `Trunc` prefix: parameters are numbers or generators, and truncation is
  given by `min_value` and `max_value`.
- A behaviour that is a composition of two classes is not a third class: there is no
  `AbsNormal`, use `Transform(Normal(), Unary("abs"))`.
- A sequence generator is in `startorch.sequence` only if it needs a time axis.
- A function that creates a dataset is `make_<name>`, and its class is `<Name>`.
- The random number generator argument is always `rng`.
