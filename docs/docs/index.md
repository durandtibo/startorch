# Home

<p align="center">
    <a href="https://github.com/durandtibo/startorch/actions">
        <img alt="CI" src="https://github.com/durandtibo/startorch/workflows/CI/badge.svg">
    </a>
    <a href="https://github.com/durandtibo/startorch/actions">
        <img alt="Nightly Package Tests" src="https://github.com/durandtibo/startorch/workflows/Nightly%20Package%20Tests/badge.svg">
    </a>
    <a href="https://codecov.io/gh/durandtibo/startorch">
        <img alt="Codecov" src="https://codecov.io/gh/durandtibo/startorch/branch/main/graph/badge.svg">
    </a>
    <br/>
    <a href="https://durandtibo.github.io/startorch/">
        <img alt="Documentation" src="https://github.com/durandtibo/startorch/workflows/Documentation%20(stable)/badge.svg">
    </a>
    <a href="https://durandtibo.github.io/startorch/">
        <img alt="Documentation" src="https://github.com/durandtibo/startorch/workflows/Documentation%20(unstable)/badge.svg">
    </a>
    <br/>
    <a href="https://github.com/astral-sh/ruff">
        <img  alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json">
    </a>
    <a href="https://google.github.io/styleguide/pyguide.html#s3.8-comments-and-docstrings">
        <img  alt="Doc style: google" src="https://img.shields.io/badge/%20style-google-3666d6.svg">
    </a>
    <a href="https://github.com/astral-sh/ruff">
        <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"
          alt="Ruff" style="max-width:100%;">
    </a>
    <a href="https://github.com/guilatrova/tryceratops">
        <img  alt="Doc style: google" src="https://img.shields.io/badge/try%2Fexcept%20style-tryceratops%20%F0%9F%A6%96%E2%9C%A8-black">
    </a>
    <br/>
    <a href="https://pypi.org/project/startorch/">
        <img alt="PYPI version" src="https://img.shields.io/pypi/v/startorch">
    </a>
    <a href="https://pypi.org/project/startorch/">
        <img alt="Python" src="https://img.shields.io/pypi/pyversions/startorch.svg">
    </a>
    <a href="https://opensource.org/licenses/BSD-3-Clause">
        <img alt="BSD-3-Clause" src="https://img.shields.io/pypi/l/startorch">
    </a>
    <br/>
    <a href="https://pepy.tech/project/startorch">
        <img  alt="Downloads" src="https://static.pepy.tech/badge/startorch">
    </a>
    <a href="https://pepy.tech/project/startorch">
        <img  alt="Monthly downloads" src="https://static.pepy.tech/badge/startorch/month">
    </a>
    <br/>
</p>

## Overview

`startorch` is a Python library to generate synthetic data: tensors, sequences, time series and
small datasets.
As the name suggests, `startorch` relies mostly on PyTorch to generate the data and to control
the randomness.
The [properties of the package](guide/properties.md) list what it guarantees.
`startorch` is built to be modular, flexible and extensible.
For example, it is easy to combine laws and operations to describe complex data.
The user is responsible to define the recipe to generate the data.
Below show some generated sequences by `startorch` where the values are sampled from different
distribution.

|                                     uniform                                      |                                      log-uniform                                      |
| :------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------: |
|  ![uniform](https://durandtibo.github.io/startorch/assets/figures/uniform.png)   | ![log-uniform](https://durandtibo.github.io/startorch/assets/figures/log-uniform.png) |
|                                    sine wave                                     |                                    Wiener process                                     |
| ![sine wave](https://durandtibo.github.io/startorch/assets/figures/sinewave.png) |  ![Wiener process](https://durandtibo.github.io/startorch/assets/figures/wiener.png)  |

## Motivation

Collecting datasets to train Machine Learning models can be time consuming.
Another alternative is to use synthetic datasets.
`startorch` provides modules to easily generate synthetic data.
The user is responsible to define the recipe to generate the data.
The following example shows how to sample a batch of sequences whose values follow a Normal
distribution.

```python
from startorch.laws import Normal

batch = Normal(mean=0.0, std=1.0, axes="time").sample(4, sizes={"time": 128})  # (num_examples, time)
```

<p align="center">
  <img src="https://durandtibo.github.io/startorch/assets/figures/normal.png"
    width="640" align="center" alt="normal">
</p>

Expressions can be combined to build more complex data.
The example below sums three sine waves with random frequencies.

```python
from startorch.laws import LogUniform, Uniform
from startorch.ops import SineWave
from startorch.processes import Arange, Constant


def sine_wave():
    frequency = Constant(LogUniform(0.01, 0.1))
    phase = Constant(Uniform(-1.0, 1.0))
    amplitude = Constant(LogUniform(0.1, 1.0))
    return SineWave()(Arange(), frequency, phase, amplitude)


expr = sine_wave() + sine_wave() + sine_wave()
batch = expr.sample(4, sizes={"time": 128})
```

<p align="center">
  <img src="https://durandtibo.github.io/startorch/assets/figures/add3sinewaves.png"
    width="640" align="center" alt="add3sinewaves">
</p>

## API stability

:warning: While `startorch` is in development stage, no API is guaranteed to be stable from one
release to the next. In fact, it is very likely that the API will change multiple times before a
stable 1.0.0 release. In practice, this means that upgrading `startorch` to a new version will
possibly break any code that was using the old version of `startorch`.

## License

`startorch` is licensed under BSD 3-Clause "New" or "Revised" license available
in [LICENSE](https://github.com/durandtibo/startorch/blob/main/LICENSE) file.
