# Quickstart

`startorch` generates synthetic data with PyTorch.
A _generator_ is an object that creates data, and the caller chooses the shape of the data.

## Generate a tensor

```pycon
>>> from startorch.tensor import Uniform
>>> generator = Uniform(-5.0, 5.0)
>>> generator
Uniform(low=-5.0, high=5.0)
>>> generator.generate((2, 6)).shape
torch.Size([2, 6])

```

## Generate sequences

A batch of sequences is a tensor of shape `(batch_size, seq_len, *features)`.

```pycon
>>> from startorch.sequence import Arange
>>> from startorch.compose import Map
>>> from startorch.op import SineWave
>>> wave = Map(SineWave(), [Arange(), 0.25, 0.0, 2.0])  # value, frequency, phase, amplitude
>>> wave.generate((3, 8, 1)).shape
torch.Size([3, 8, 1])

```

## Generate examples

An example generator returns a dictionary of tensors.

```pycon
>>> from startorch.example.tabular import SwissRoll
>>> batch = SwissRoll(noise_std=0.1).generate((4,))
>>> {key: tuple(value.shape) for key, value in batch.items()}
{'target': (4,), 'feature': (4, 3)}

```

## Recipe: a noisy wave

```pycon
>>> from startorch.compose import Map
>>> from startorch.op import Add, SineWave
>>> from startorch.sequence import Arange, Constant
>>> from startorch.tensor import LogUniform, Normal, Uniform
>>> wave = Map(
...     SineWave(),
...     [Arange(), Constant(LogUniform(0.01, 0.1)), Constant(Uniform(-1.0, 1.0)), 1.0],
... )
>>> recipe = Map(Add(), [wave, Normal(std=0.1)])
>>> recipe.generate((4, 128, 1)).shape
torch.Size([4, 128, 1])

```
