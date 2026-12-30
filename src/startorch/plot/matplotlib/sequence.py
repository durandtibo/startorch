r"""Contain functions to plot the distribution of values in
sequences."""

from __future__ import annotations

__all__ = ["hist_sequence", "plot_sequence"]

from typing import TYPE_CHECKING, Any

from startorch import constants as ct
from startorch.plot.utils import prepare_lines, prepare_values
from startorch.utils.imports import check_matplotlib, is_matplotlib_available

if is_matplotlib_available():
    from matplotlib import pyplot as plt
if TYPE_CHECKING:
    import torch

    from startorch.tensor.base import TensorGenerator


def hist_sequence(
    sequence: TensorGenerator,
    *,
    bins: int = 500,
    seq_len: int = 1000,
    batch_size: int = 10000,
    num_batches: int = 1,
    feature_size: int = 1,
    rng: int | torch.Generator = ct.DEFAULT_SEED,
    figsize: tuple[float, float] = (16, 5),
    scale: str = "identity",
    **kwargs: Any,
) -> plt.Figure:
    r"""Plot the distribution from a sequence generator.

    Args:
        sequence: The sequence generator.
        bins: The number of histogram bins.
        seq_len: The sequence length.
        batch_size: The batch size.
        num_batches: The number of batches to generate.
        feature_size: The number of features.
        rng: A random number generator or a random seed.
        figsize: The figure size.
        scale: The transformation scale of the features.
        **kwargs: Additional keyword arguments for ``plt.hist``.

    Returns:
        The generated figure.

    Example usage:

    ```pycon

    >>> from startorch.plot.matplotlib import hist_sequence
    >>> from startorch.tensor import Uniform
    >>> fig = hist_sequence(Uniform(low=-5, high=5))

    ```
    """
    check_matplotlib()
    values = prepare_values(
        sequence,
        seq_len=seq_len,
        batch_size=batch_size,
        num_batches=num_batches,
        feature_size=feature_size,
        rng=rng,
        scale=scale,
    )
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(values, bins=bins, **kwargs)
    return fig


def plot_sequence(
    sequence: TensorGenerator,
    *,
    seq_len: int = 128,
    batch_size: int = 1,
    num_batches: int = 1,
    feature_size: int = 1,
    rng: int | torch.Generator = ct.DEFAULT_SEED,
    figsize: tuple[float, float] = (16, 5),
    xscale: str = "linear",
    yscale: str = "linear",
    **kwargs: Any,
) -> plt.Figure:
    r"""Plot some sequences generated from a sequence generator.

    Args:
        sequence: The sequence generator.
        seq_len: The sequence length.
        batch_size: The batch size.
        num_batches: The number of batches.
        feature_size: The number of features.
        rng: A random number generator or a random seed.
        figsize: The figure size.
        xscale: The x-axis scale.
        yscale: The y-axis scale.
        **kwargs: Additional keyword arguments for ``plt.plot``.

    Returns:
        The generated figure.

    Example usage:

    ```pycon

    >>> from startorch.plot.matplotlib import plot_sequence
    >>> from startorch.tensor import Uniform
    >>> fig = plot_sequence(Uniform(low=-5, high=5), batch_size=4)

    ```
    """
    check_matplotlib()
    lines = prepare_lines(
        sequence,
        seq_len=seq_len,
        batch_size=batch_size,
        num_batches=num_batches,
        feature_size=feature_size,
        rng=rng,
    )
    fig, ax = plt.subplots(figsize=figsize)
    for line in lines:
        ax.plot(line, marker="o", **kwargs)
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    return fig
