r"""Contain functions to plot the distribution of values in
sequences."""

from __future__ import annotations

__all__ = ["hist_sequence", "plot_sequence"]

from typing import TYPE_CHECKING, Any

import numpy as np

from startorch import constants as ct
from startorch.plot.utils import prepare_lines, prepare_values
from startorch.utils.imports import check_plotly, is_plotly_available

if is_plotly_available():
    import plotly.graph_objects as go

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
    figsize: tuple[int, int] = (800, 600),
    scale: str = "identity",
    **kwargs: Any,
) -> go.Figure:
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
        scale: A scale transformation of the features.
        **kwargs: Additional keyword arguments for
            ``plotly.graph_objects.Histogram``.

    Returns:
        The generated figure.

    Example usage:

    ```pycon

    >>> from startorch.plot.plotly import hist_sequence
    >>> from startorch.tensor import Uniform
    >>> fig = hist_sequence(Uniform(low=-5, high=5))

    ```
    """
    check_plotly()
    values = prepare_values(
        sequence,
        seq_len=seq_len,
        batch_size=batch_size,
        num_batches=num_batches,
        feature_size=feature_size,
        rng=rng,
        scale=scale,
    )
    fig = go.Figure(data=[go.Histogram(x=values, nbinsx=bins, **kwargs)])
    fig.update_layout(height=figsize[1], width=figsize[0], showlegend=False)
    return fig


def plot_sequence(
    sequence: TensorGenerator,
    *,
    seq_len: int = 128,
    batch_size: int = 1,
    num_batches: int = 1,
    feature_size: int = 1,
    rng: int | torch.Generator = ct.DEFAULT_SEED,
    figsize: tuple[int, int] = (800, 600),
    xscale: str = "linear",
    yscale: str = "linear",
    **kwargs: Any,
) -> go.Figure:
    r"""Plot some sequences generated from a sequence generator.

    Args:
        sequence: The sequence generator.
        seq_len: The sequence length.
        batch_size: The batch size.
        num_batches: The number of batches.
        feature_size: The number of features.
        rng: A random number generator or a random seed.
        figsize: The figure size in pixels.
        xscale: The x-axis scale: ``"linear"`` or ``"log"``.
        yscale: The y-axis scale: ``"linear"`` or ``"log"``.
        **kwargs: Additional keyword arguments for
            ``plotly.graph_objects.Scatter``.

    Returns:
        The generated figure.

    Example usage:

    ```pycon

    >>> from startorch.plot.plotly import plot_sequence
    >>> from startorch.tensor import Uniform
    >>> fig = plot_sequence(Uniform(low=-5, high=5), batch_size=4)

    ```
    """
    check_plotly()
    lines = prepare_lines(
        sequence,
        seq_len=seq_len,
        batch_size=batch_size,
        num_batches=num_batches,
        feature_size=feature_size,
        rng=rng,
    )
    fig = go.Figure()
    for y in lines:
        fig.add_trace(go.Scatter(x=np.arange(y.shape[0]), y=y, **kwargs))
    fig.update_layout(height=figsize[1], width=figsize[0])
    fig.update_xaxes(type=xscale)
    fig.update_yaxes(type=yscale)
    return fig
