r"""Contain functions to plot the distribution of values in
sequences."""

from __future__ import annotations

from coola.validation import validate_ge, validate_in, validate_int

__all__ = ["hist_sequence", "plot_sequence"]

from typing import TYPE_CHECKING, Any

from batchtensor.tensor import cat_along_batch
from coola.utils.array import to_array
from coola.utils.imports import check_package, module_available

if module_available("matplotlib"):
    from matplotlib import pyplot as plt
if TYPE_CHECKING:
    import numpy as np
    import torch

    from startorch.tensor.base import TensorGenerator


def hist_sequence(
    generator: TensorGenerator,
    *,
    bins: int = 500,
    seq_len: int = 1000,
    batch_size: int = 10000,
    num_batches: int = 1,
    feature_size: int = 1,
    rng: torch.Generator | None = None,
    figsize: tuple[float, float] = (16, 5),
    scale: str = "identity",
    **kwargs: Any,
) -> plt.Figure:
    r"""Plot the distribution from a sequence generator.

    Args:
        generator: The sequence generator.
        bins: The number of histogram bins.
        seq_len: The sequence length.
        batch_size: The batch size.
        num_batches: The number of batches to generate.
        feature_size: The number of features.
        rng: An optional random number generator.
        figsize: The figure size.
        scale: The transformation applied to the values before the
            histogram: ``"identity"``, ``"log"``, ``"log10"``,
            ``"log2"``, ``"log1p"`` or ``"asinh"``.
        **kwargs: Additional keyword arguments for ``plt.hist``.

    Returns:
        The generated figure.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1 or ``scale`` is unknown.

    Example usage:

    ```pycon

    >>> from startorch.plot import hist_sequence
    >>> from startorch.tensor import Uniform
    >>> fig = hist_sequence(Uniform(low=-5, high=5))

    ```
    """
    check_package("matplotlib")
    values = _prepare_values(
        generator,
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
    generator: TensorGenerator,
    *,
    seq_len: int = 128,
    batch_size: int = 1,
    num_batches: int = 1,
    feature_size: int = 1,
    rng: torch.Generator | None = None,
    figsize: tuple[float, float] = (16, 5),
    xscale: str = "linear",
    yscale: str = "linear",
    **kwargs: Any,
) -> plt.Figure:
    r"""Plot some sequences generated from a sequence generator.

    Args:
        generator: The sequence generator.
        seq_len: The sequence length.
        batch_size: The batch size.
        num_batches: The number of batches.
        feature_size: The number of features.
        rng: An optional random number generator.
        figsize: The figure size.
        xscale: The x-axis scale.
        yscale: The y-axis scale.
        **kwargs: Additional keyword arguments for ``plt.plot``.

    Returns:
        The generated figure.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.plot import plot_sequence
    >>> from startorch.tensor import Uniform
    >>> fig = plot_sequence(Uniform(low=-5, high=5), batch_size=4)

    ```
    """
    check_package("matplotlib")
    lines = _prepare_lines(
        generator,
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


def _prepare_values(
    generator: TensorGenerator,
    *,
    seq_len: int,
    batch_size: int,
    num_batches: int,
    feature_size: int,
    rng: torch.Generator | None,
    scale: str = "identity",
) -> np.ndarray:
    r"""Generate the values of the histogram of a sequence generator.

    Args:
        generator: The sequence generator.
        seq_len: The sequence length.
        batch_size: The batch size.
        num_batches: The number of batches to generate.
        feature_size: The number of features.
        rng: An optional random number generator.
        scale: The scaling transformation.

    Returns:
        A 1D array with all the values.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1 or ``scale`` is unknown.

    Example usage:

    ```pycon

    >>> from startorch.plot.sequence import _prepare_values
    >>> from startorch.tensor import Full
    >>> _prepare_values(
    ...     Full(1.0), seq_len=2, batch_size=1, num_batches=2, feature_size=1, rng=None
    ... )
    array([1., 1., 1., 1.], dtype=float32)

    ```
    """
    _validate_sizes(
        seq_len=seq_len,
        batch_size=batch_size,
        num_batches=num_batches,
        feature_size=feature_size,
    )
    batch = cat_along_batch(
        [
            generator.generate((batch_size, seq_len, feature_size), rng=rng)
            for _ in range(num_batches)
        ]
    )
    return to_array(_scale_batch(batch, scale=scale).flatten())


def _prepare_lines(
    generator: TensorGenerator,
    *,
    seq_len: int,
    batch_size: int,
    num_batches: int,
    feature_size: int,
    rng: torch.Generator | None,
) -> list[np.ndarray]:
    r"""Generate the lines to plot from a sequence generator.

    Args:
        generator: The sequence generator.
        seq_len: The sequence length.
        batch_size: The batch size.
        num_batches: The number of batches to generate.
        feature_size: The number of features.
        rng: An optional random number generator.

    Returns:
        One 1D array of length ``seq_len`` for each feature of each
            sequence of each batch.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.plot.sequence import _prepare_lines
    >>> from startorch.tensor import Full
    >>> _prepare_lines(
    ...     Full(1.0), seq_len=2, batch_size=1, num_batches=1, feature_size=2, rng=None
    ... )
    [array([1., 1.], dtype=float32), array([1., 1.], dtype=float32)]

    ```
    """
    _validate_sizes(
        seq_len=seq_len,
        batch_size=batch_size,
        num_batches=num_batches,
        feature_size=feature_size,
    )
    lines = []
    for _ in range(num_batches):
        batch = to_array(generator.generate((batch_size, seq_len, feature_size), rng=rng))
        lines.extend(batch[i, :, j] for i in range(batch_size) for j in range(feature_size))
    return lines


def _validate_sizes(**sizes: int) -> None:
    r"""Check that sizes are positive integers.

    Args:
        **sizes: The sizes, by variable name.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.plot.sequence import _validate_sizes
    >>> _validate_sizes(seq_len=4, batch_size=1)

    ```
    """
    for name, size in sizes.items():
        validate_int(size, name=name)
        validate_ge(size, 1, name=name)


def _scale_batch(batch: torch.Tensor, scale: str = "identity") -> torch.Tensor:
    r"""Scale a batch.

    Args:
        batch: The batch to scale.
        scale: The scaling transformation.

    Returns:
        The scaled batch.

    Raises:
        ValueError: if the scaling transformation is unknown.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.plot.sequence import _scale_batch
    >>> batch = torch.arange(10).view(2, 5)
    >>> _scale_batch(batch, scale="asinh")
    tensor([[0.0000, 0.8814, 1.4436, 1.8184, 2.0947],
            [2.3124, 2.4918, 2.6441, 2.7765, 2.8934]])

    ```
    """
    validate_in(scale, ("identity", "log", "log10", "log2", "log1p", "asinh"), name="scale")
    if scale == "identity":
        return batch
    return getattr(batch, scale)()
