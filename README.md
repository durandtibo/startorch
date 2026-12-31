# startorch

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

---

## Overview

Collecting datasets to train Machine Learning models can be time consuming.
Another alternative is to use synthetic datasets.
`startorch` is a Python library to generate synthetic data: tensors, sequences, time series and
small datasets.
As the name suggests, `startorch` relies mostly on PyTorch to generate the data and to control
the randomness.
`startorch` is built to be modular, flexible and extensible.
Below show some generated sequences by `startorch` where the values are sampled from different
distribution.

|                                     uniform                                      |                                      log-uniform                                      |
| :------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------: |
|  ![uniform](https://durandtibo.github.io/startorch/assets/figures/uniform.png)   | ![log-uniform](https://durandtibo.github.io/startorch/assets/figures/log-uniform.png) |
|                                    sine wave                                     |                                    Wiener process                                     |
| ![sine wave](https://durandtibo.github.io/startorch/assets/figures/sinewave.png) |  ![Wiener process](https://durandtibo.github.io/startorch/assets/figures/wiener.png)  |

- [Documentation](https://durandtibo.github.io/startorch/)
- [Installation](https://durandtibo.github.io/startorch/get_started/)
- [Contributing](#contributing)
- [API stability](#api-stability)
- [License](#license)

## Quick start

A generator fills the shape that the caller gives:

```python
from startorch.tensor import Normal

generator = Normal(mean=0.0, std=1.0)
batch = generator.generate((4, 128, 1))  # (batch_size, seq_len, features)
```

A batch is a dictionary of tensors, whose keys can depend on each other:

```python
from startorch.example import Graph, Node
from startorch.op import Affine
from startorch.tensor import Normal, Shaped

generator = Graph(
    {
        "z": Shaped(Normal(), 4),
        "x": Node(["z"], Affine(4, 8, seed=1), noise=Normal(std=0.1)),
    }
)
batch = generator.generate((128,))  # {"z": (128, 4), "x": (128, 8)}
```

Ready-made datasets are in `startorch.example.tabular`, `startorch.example.task` and
`startorch.example.timeseries`.

The [user guide](https://durandtibo.github.io/startorch/guide/quickstart/) explains how to compose
generators, create examples and time series, and control the randomness.
The [properties](https://durandtibo.github.io/startorch/guide/properties/) that the package
guarantees are listed there too.
The changes of each release are in the
[release notes](https://github.com/durandtibo/startorch/releases).

## Dependencies

| `startorch` | `batchtensor`  | `coola`      | `numpy`                  | `torch`       | `matplotlib`<sup>*</sup> | `typing-extensions` | `python`      |
| ----------- | -------------- | ------------ | ------------------------ | ------------- | ------------------------ | ------------------- | ------------- |
| `main`      | `>=0.2,<1.0`   | `>=2.0,<3.0` | `>=2.0,<3.0`<sup>*</sup> | `>=2.10,<3.0` | `>=3.7,<4.0`             | `>=4.5,<5.0`        | `>=3.11`      |
| `0.2.0`     | `>=0.0.1,<0.1` | `>=0.2,<1.0` | `>=1.23,<2.0`            | `>=2.0,<3.0`  | `>=3.6,<4.0`             | not required        | `>=3.9,<3.13` |
| `0.1.0`     | `>=0.0.1,<0.1` | `>=0.2,<1.0` | `>=1.22,<2.0`            | `>=2.0,<3.0`  | `>=3.6,<4.0`             | not required        | `>=3.9,<3.13` |

<sup>*</sup> indicates an optional dependency

<details>
    <summary>older versions</summary>

| `startorch` | `coola`            | `objectory`      | `redcat`           | `torch`      | `matplotlib`<sup>_</sup> | `python`      |
| ----------- | ------------------ | ---------------- | ------------------ | ------------ | ------------------------ | ------------- |
| `0.0.8`     | `>=0.0.20,<0.2`    | `>=0.0.7,<0.2`   | `>=0.0.16,<0.1`    | `>=2.0,<3.0` | `>=3.6,<4.0`             | `>=3.9,<3.12` |
| `0.0.7`     | `>=0.0.20,<0.0.25` | `>=0.0.7,<0.0.9` | `>=0.0.16,<0.0.18` | `>=2.0,<2.2` | `>=3.6,<3.9`             | `>=3.9,<3.12` |
| `0.0.6`     | `>=0.0.20,<0.0.25` | `>=0.0.7,<0.0.9` | `>=0.0.16,<0.0.18` | `>=2.0,<2.2` | `>=3.6,<3.9`             | `>=3.9,<3.12` |
| `0.0.5`     | `>=0.0.20,<0.0.24` | `>=0.0.7,<0.0.8` | `>=0.0.16,<0.0.17` | `>=2.0,<2.1` | `>=3.6,<3.9`             | `>=3.9,<3.12` |
| `0.0.4`     | `>=0.0.20,<0.0.24` | `>=0.0.7,<0.0.8` | `>=0.0.16,<0.0.17` | `>=2.0,<2.1` | `>=3.6,<3.9`             | `>=3.9,<3.12` |
| `0.0.3`     | `>=0.0.20,<0.0.24` | `>=0.0.7,<0.0.8` | `>=0.0.9,<0.0.10`  | `>=2.0,<2.1` | `>=3.6,<3.9`             | `>=3.9,<3.12` |

</details>

## Contributing

Please check the instructions in [CONTRIBUTING.md](.github/CONTRIBUTING.md).

## API stability

:warning: While `startorch` is in development stage, no API is guaranteed to be stable from one
release to the next.
In fact, it is very likely that the API will change multiple times before a stable 1.0.0 release.
In practice, this means that upgrading `startorch` to a new version will possibly break any code
that was using the old version of `startorch`.

## License

`startorch` is licensed under BSD 3-Clause "New" or "Revised" license available
in [LICENSE](LICENSE) file.
