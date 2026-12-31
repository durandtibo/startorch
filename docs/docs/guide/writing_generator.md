# Writing a generator

A generator subclasses `startorch.core.Generator` and implements `_generate`. `generate` checks the
size first, so `_generate` receives a tuple of non-negative integers. Store each constructor
argument `x` in `self._x`: the representation is built from them.

The method has to follow these rules:

- return a tensor of shape `size` that the caller owns (never a view of stored data),
- use only `rng` for the randomness. A generator with several random children, or with random
  values of its own next to a child, gives each one a stream with `startorch.core.split`,
- resolve the generator arguments with `Generator.resolve_tensor` or `Generator.resolve_batch`,
  which accept an object or a configuration (and a number for a tensor). `resolve_parameter`,
  `resolve_bounds` and `resolve_int` of `startorch.tensor.base` also check the constant values.

`Generator.generate` can return a tensor or a batch, so call a child with
`startorch.core.generate_tensor` or `generate_batch`.

```pycon
>>> from startorch.core import Generator, generate_tensor
>>> class Square(Generator):
...     def __init__(self, generator):
...         super().__init__()
...         self._generator = Generator.resolve_tensor(generator)
...
...     def _generate(self, size, *, rng):
...         return generate_tensor(self._generator, size, rng=rng) ** 2
>>> generator = Square(3.0)
>>> generator
Square(generator=3.0)
>>> generator.generate((2,))
tensor([9., 9.])

```

The class attributes `min_ndim` and `max_ndim` give the numbers of dimensions of `size` that are
supported. A generator that needs a time axis sets `min_ndim = 2`.

## Generators of batches

A generator of batches returns a dictionary of tensors whose values start with `size`, and lists
its keys in `keys` (a class attribute, or an instance attribute set in `__init__`). `generate`
checks that the output has these keys, and a composition with a missing or a duplicated key raises
at construction.

```pycon
>>> import torch
>>> from startorch.core import Generator
>>> class Zeros(Generator):
...     keys = ("value",)
...
...     def _generate(self, size, *, rng):
...         return {"value": torch.zeros(size)}
>>> Zeros().generate((2,))
{'value': tensor([0., 0.])}

```

A generator of independent examples subclasses `startorch.example.FlatExampleGenerator` and
implements `_generate_flat(num_examples, *, rng)`, which creates a flat batch: any `size` then
works.

Two more base classes hold what several generators share:

- `startorch.tensor.base.BoundedGenerator`, for a law with optional `min_value` and `max_value`: it
  samples the parameters and the bounds, each from its own stream, and calls the function of the
  law.
- `startorch.example.base.NoisyRegression`, for a regression dataset: a child implements
  `_make_data`, which creates the features and the targets without noise.

## Transformers of batches

A transformer of batches subclasses `startorch.core.Transformer` and implements `transform`, which
does not modify its input. A transformer that adds or removes keys also implements `out_keys`.
