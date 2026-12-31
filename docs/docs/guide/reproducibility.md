# Reproducibility and the random number generator contract

Every random call takes an optional keyword argument `rng`, a `torch.Generator`.
The same generator, size and seed give the same values.

```pycon
>>> import torch
>>> from startorch.tensor import Normal
>>> from coola.random import make_torch_generator
>>> generator = Normal()
>>> first = generator.generate((4,), rng=make_torch_generator(42))
>>> second = generator.generate((4,), rng=make_torch_generator(42))
>>> torch.equal(first, second)
True

```

## Rules

- A generator never seeds, stores or replaces `rng`.
- A generator returns values on the device of `rng`, or on the default device of `torch` if `rng`
  is `None`. This includes stored data (`Vanilla`), which is moved there.
- A transformer returns values on the device of its input. A stochastic one draws on the device of
  `rng` (the device of the input if `rng` is `None`).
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

A composite draws one integer from `rng`, whatever the number of its children, and seeds one
generator per child from this integer and the name (`core.split`). A composite generator of your
own does the same:

```pycon
>>> from startorch.core import split
>>> streams = split(make_torch_generator(1), ["first", "second"])
>>> sorted(streams)
['first', 'second']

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
`data.BlockDataset` generates fixed blocks, each with a seed derived from `(seed, block_index)`, so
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
