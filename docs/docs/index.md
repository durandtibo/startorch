# Home

<p align="center">
    <a href="https://github.com/durandtibo/startorch/actions/workflows/ci.yaml">
        <img alt="CI" src="https://img.shields.io/github/actions/workflow/status/durandtibo/startorch/ci.yaml?branch=main&label=CI&logo=github"></a>
    <a href="https://github.com/durandtibo/startorch/actions/workflows/nightly-package.yaml">
        <img alt="Nightly Package Tests" src="https://img.shields.io/github/actions/workflow/status/durandtibo/startorch/nightly-package.yaml?label=nightly&logo=github"></a>
    <a href="https://codecov.io/gh/durandtibo/startorch">
        <img alt="Codecov" src="https://img.shields.io/codecov/c/github/durandtibo/startorch?logo=codecov"></a>
    <a href="https://durandtibo.github.io/startorch/">
        <img alt="Documentation (stable)" src="https://img.shields.io/badge/docs-stable-blue?logo=readthedocs&logoColor=white"></a>
    <br/>
    <a href="https://pypi.org/project/startorch/">
        <img alt="PyPI version" src="https://img.shields.io/pypi/v/startorch?logo=pypi&logoColor=white"></a>
    <a href="https://pypi.org/project/startorch/">
        <img alt="Python" src="https://img.shields.io/pypi/pyversions/startorch?logo=python&logoColor=white"></a>
    <a href="https://opensource.org/licenses/BSD-3-Clause">
        <img alt="BSD-3-Clause" src="https://img.shields.io/pypi/l/startorch"></a>
    <br/>
    <a href="https://github.com/astral-sh/ruff">
        <img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
    <a href="https://google.github.io/styleguide/pyguide.html#s3.8-comments-and-docstrings">
        <img alt="Doc style: google" src="https://img.shields.io/badge/docstyle-google-3666d6"></a>
    <a href="https://scorecard.dev/viewer/?uri=github.com/durandtibo/startorch">
        <img alt="OpenSSF Scorecard" src="https://img.shields.io/ossf-scorecard/github.com/durandtibo/startorch?label=openssf%20scorecard"></a>
    <br/>
    <a href="https://pepy.tech/project/startorch">
        <img alt="Downloads" src="https://img.shields.io/pepy/dt/startorch"></a>
    <a href="https://pepy.tech/project/startorch">
        <img alt="Monthly downloads" src="https://img.shields.io/pepy/dm/startorch"></a>
    <a href="https://github.com/durandtibo/startorch/stargazers">
        <img alt="GitHub stars" src="https://img.shields.io/github/stars/durandtibo/startorch?logo=github"></a>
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

batch = Normal(mean=0.0, std=1.0, axes="time").sample(
    4, sizes={"time": 128}
)  # (num_examples, time)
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

## Where to start

- [Get started](get_started.md): installation.
- [Quickstart](guide/quickstart.md): the main features.
- [Laws](guide/laws.md), [time series](guide/time_series.md) and [operations](guide/operations.md):
  the building blocks.
- [Dataset catalogue](guide/catalogue.md): every ready-made dataset.
- [Querying a model](guide/queries.md): interventions, densities and posteriors.

## API stability

:warning: While `startorch` is in development stage, no API is guaranteed to be stable from one
release to the next. In fact, it is very likely that the API will change multiple times before a
stable 1.0.0 release. In practice, this means that upgrading `startorch` to a new version will
possibly break any code that was using the old version of `startorch`.

## License

`startorch` is licensed under BSD 3-Clause "New" or "Revised" license available
in [LICENSE](https://github.com/durandtibo/startorch/blob/main/LICENSE) file.
