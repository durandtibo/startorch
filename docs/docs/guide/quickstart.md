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
>>> from startorch.tensor import SineWave
>>> wave = SineWave(value=Arange(), frequency=0.25, phase=0.0, amplitude=2.0)
>>> wave.generate((3, 8, 1)).shape
torch.Size([3, 8, 1])

```

## Generate examples

An example generator returns a dictionary of tensors.

```pycon
>>> from startorch.example import SwissRoll
>>> batch = SwissRoll(noise_std=0.1).generate((4,))
>>> {key: tuple(value.shape) for key, value in batch.items()}
{'target': (4,), 'feature': (4, 3)}

```

## Recipe: a noisy wave

```pycon
>>> from startorch.sequence import Arange, Constant
>>> from startorch.tensor import SineWave
>>> from startorch.tensor import Add, LogUniform, Normal, Uniform
>>> recipe = Add(
...     [
...         SineWave(
...             value=Arange(),
...             frequency=Constant(LogUniform(0.01, 0.1)),
...             phase=Constant(Uniform(-1.0, 1.0)),
...             amplitude=1.0,
...         ),
...         Normal(std=0.1),
...     ]
... )
>>> recipe.generate((4, 128, 1)).shape
torch.Size([4, 128, 1])

```
