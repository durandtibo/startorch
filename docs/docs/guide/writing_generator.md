# Writing a generator

A tensor generator subclasses `TensorGenerator` and implements `_generate`.
`generate` checks the size first, so `_generate` receives a tuple of non-negative integers.
Store each constructor argument `x` in `self._x`: the representation is built from them.

The method has to follow these rules:

- return a tensor of shape `size` that the caller owns (never a view of stored data),
- use only `rng` for the randomness. A generator with several random children, or with random
  values of its own next to a child, gives each one a stream with `startorch.core.split`,
- resolve the generator arguments with `TensorGenerator.resolve`, which accepts an object, a
  configuration or a number. `resolve_parameter`, `resolve_bounds` and `resolve_int` of
  `startorch.tensor.base` also check the constant values.

```pycon
>>> import torch
>>> from startorch.tensor import TensorGenerator
>>> class Square(TensorGenerator):
...     def __init__(self, generator):
...         super().__init__()
...         self._generator = TensorGenerator.resolve(generator)
...
...     def _generate(self, size, *, rng):
...         return self._generator.generate(size, rng=rng) ** 2
>>> generator = Square(3.0)
>>> generator
Square(generator=3.0)
>>> generator.generate((2,))
tensor([9., 9.])

```

A generator that needs a time axis subclasses `startorch.sequence.SequenceGenerator`: its size
has at least 2 dimensions.

A generator of independent examples subclasses `FlatExampleGenerator` and implements
`_generate_flat(num_examples, *, rng)`, which creates a flat batch: any `size` then works.

Two more base classes hold what several generators share:

- `startorch.tensor.base.BoundedGenerator`, for a law with optional `min_value` and `max_value`: it
  samples the parameters and the bounds, each from its own stream, and calls the function of the
  law.
- `startorch.example.base.NoisyRegression`, for a regression dataset: a child implements
  `_make_data`, which creates the features and the targets without noise.

An example generator subclasses `ExampleGenerator`, implements `_generate` and returns a dictionary
whose values start with `size`.

```pycon
>>> import torch
>>> from startorch.example import ExampleGenerator
>>> class Zeros(ExampleGenerator):
...     def _generate(self, size, *, rng):
...         return {"value": torch.zeros(size)}
>>> Zeros().generate((2,))
{'value': tensor([0., 0.])}

```
