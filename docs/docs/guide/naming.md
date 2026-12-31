# Naming rules

- One public name per class and one class per behaviour.
- A tensor generator is named after what it creates: `Normal`, `Uniform`, `Integer`.
  It has no `Rand` or `Trunc` prefix: parameters are numbers or generators, and truncation is
  given by `min_value` and `max_value`.
- A behaviour that is a composition of two classes is not a third class: there is no
  `AbsNormal`, use `Map(Abs(), [Normal()])`.
- A sequence generator is in `startorch.sequence` only if it makes a series (a process or a chain,
  and `Constant`). An operation over time is in `startorch.op`, and a generator that combines other
  generators is in `startorch.compose`.
- A dataset is created by its class, `<Name>(...).generate(size)`.
- The random number generator argument is always `rng`.
