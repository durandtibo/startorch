# Reproducibility and the random number generator contract

Every random call takes an optional keyword argument `rng`: a `torch.Generator`, an `int` seed or
a `startorch.core.Stream`. The same seed and size give the same values.

```pycon
>>> import torch
>>> from startorch.tensor import Normal
>>> from coola.random import make_torch_generator
>>> generator = Normal()
>>> first = generator.generate((4,), rng=make_torch_generator(42))
>>> second = generator.generate((4,), rng=make_torch_generator(42))
>>> torch.equal(first, second)
True
>>> torch.equal(generator.generate((4,), rng=42), generator.generate((4,), rng=42))
True

```

An `int` is the seed itself: nothing is drawn from a generator of `torch`. A `torch.Generator`, or
`None` (the global generator), gives one integer, which becomes the seed. A call that uses no
randomness draws nothing.

## Rules

- A generator never seeds, stores or replaces `rng`.
- A generator returns values on `device` if it is given, else on the device of `rng` if it is a
  `torch.Generator`, else on the default device of `torch`. This includes stored data (`Vanilla`),
  which is moved there.
- An operation and a transformer return values on the device of their input, and a stochastic one
  draws on that device.
- The classes with random weights (`Affine`, `MLP`, `Classification`, ...), `BlockDataset` and
  the seeded factories have no default seed: you give it.
- The seeded factories (`make_uniform_blobs`, `make_uniform_linear_regression`)
  draw on the CPU, so they give the same data whatever the default device is.
- `Integer` and the truncated laws (`min_value` or `max_value`) use `float64`, which `torch` does
  not support on MPS, so they do not run there.
- The outputs are stable for a given release of `startorch` and of `torch`, not across releases.

## Random streams

A composite gives each of its children its own random stream, so the values of a child depend on
the seed and on its **name** in its parent, not on its siblings. The name is the key (`Graph`,
a dictionary of `sample_recipe`), the name of the parameter (`mean`, `std`) or the
position (the terms of `Add`, the generators of `Choice`, the transformers of `Sequential`).
Adding, removing or reordering a key, or changing how a parameter is generated, does not change
the other values. A position is a name too: inserting an item changes the following ones.

```pycon
>>> from startorch.example import Graph
>>> alone = Graph({"b": Normal()}).generate((3,), rng=make_torch_generator(1))
>>> both = Graph({"a": Normal(), "b": Normal()}).generate((3,), rng=make_torch_generator(1))
>>> torch.equal(alone["b"], both["b"])
True

```

A `Stream` is a seed and a path of names. `child(name)` gives the stream of a child and draws
nothing. `torch(device)` makes the `torch.Generator` of the stream, seeded from the seed and the
path. A composite generator of your own passes `stream.child(name)` to each child, and a generator
that draws values itself calls `torch`, once per stream: two calls give two identical generators.

```pycon
>>> from startorch.core import Stream
>>> stream = Stream(1).child("noise")
>>> stream
Stream(seed=1, path=('noise',))
>>> torch.rand(3, generator=stream.torch("cpu")).shape
torch.Size([3])

```

## Recipe: a reproducible dataset

```pycon
>>> from startorch.example.tabular import HypercubeClassification
>>> from coola.random import make_torch_generator
>>> dataset = HypercubeClassification(num_classes=4, feature_size=8)
>>> batch = dataset.generate((100,), rng=make_torch_generator(1))
>>> again = dataset.generate((100,), rng=make_torch_generator(1))
>>> bool((batch["feature"] == again["feature"]).all())
True

```

## Examples by index

A batch is drawn from one `rng`, so an example depends on the size of its batch.
`data.BlockDataset` generates fixed blocks, each with the stream `Stream(seed).child(str(i))`, so
an example does not depend on the batch size of the loader or on the number of workers. The block
size and the seed are part of the identity of a dataset. `data.write_shards(dataset, path)` saves a
large dataset in several files without holding it in memory, and `dataset.json` records the
configuration of the dataset with the `startorch` and `torch` versions.

A `DataLoader` reads each batch of indices from the dataset at once, so each block of a batch is
generated once. A full shuffle (`shuffle=True`) still spreads a batch over many blocks. Use
`data.BlockSampler`, which shuffles the blocks and then the examples of each block, so a shuffled
epoch generates each block once (with `num_workers=0`). It changes the order, not the values.

```pycon
>>> from startorch.data import BlockDataset
>>> from startorch.example.tabular import Friedman1Regression
>>> dataset = BlockDataset(Friedman1Regression(), num_examples=10_000_000, seed=42)
>>> bool((dataset[5_000_000]["feature"] == dataset[5_000_000]["feature"]).all())
True
>>> from torch.utils.data import DataLoader
>>> from startorch.data import BlockSampler
>>> loader = DataLoader(dataset, batch_size=32, sampler=BlockSampler(dataset))
>>> next(iter(loader))["feature"].shape
torch.Size([32, 10])

```
