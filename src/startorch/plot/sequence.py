r"""Contain functions to plot the distribution of values in
sequences."""

from __future__ import annotations

from coola.validation import validate_ge, validate_in, validate_int

__all__ = ["hist_sequence", "plot_sequence"]

import math
from typing import TYPE_CHECKING, Any

from batchtensor.tensor import cat_along_batch
from coola.utils.array import to_array
from coola.utils.imports import check_package, module_available

if module_available("matplotlib"):
    from matplotlib import pyplot as plt

from startorch.core.stream import Stream

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    import torch

    from startorch.core.expr import Expr


def hist_sequence(
    expr: Expr,
    *,
    bins: int = 500,
    num_examples: int = 10000,
    sizes: Mapping[str, int] | None = None,
    num_batches: int = 1,
    rng: torch.Generator | int | None = None,
    figsize: tuple[float, float] = (16, 5),
    scale: str = "identity",
    **kwargs: Any,
) -> plt.Figure:
    r"""Plot the distribution of the values of a time series.

    Args:
        expr: The expression of a time series, with a time axis.
        bins: The number of histogram bins.
        num_examples: The number of examples of each batch.
        sizes: The number of steps of each axis, at least 1. ``None``
            means ``{"time": 1000}``.
        num_batches: The number of batches to generate.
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
        ValueError: if a size is lower than 1, ``scale`` is unknown or
            ``expr`` has no time axis.

    Example usage:

    ```pycon

    >>> from startorch.plot import hist_sequence
    >>> from startorch.laws import Uniform
    >>> fig = hist_sequence(Uniform(low=-5, high=5, axes="time"))

    ```
    """
    check_package("matplotlib")
    values = _prepare_values(
        expr,
        num_examples=num_examples,
        sizes={"time": 1000} if sizes is None else sizes,
        num_batches=num_batches,
        rng=rng,
        scale=scale,
    )
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(values, bins=bins, **kwargs)
    return fig


def plot_sequence(
    expr: Expr,
    *,
    num_examples: int = 1,
    sizes: Mapping[str, int] | None = None,
    num_batches: int = 1,
    rng: torch.Generator | int | None = None,
    figsize: tuple[float, float] = (16, 5),
    xscale: str = "linear",
    yscale: str = "linear",
    **kwargs: Any,
) -> plt.Figure:
    r"""Plot some sequences of a time series.

    Args:
        expr: The expression of a time series, with a time axis.
        num_examples: The number of examples of each batch.
        sizes: The number of steps of each axis, at least 1. ``None``
            means ``{"time": 128}``.
        num_batches: The number of batches.
        rng: An optional random number generator.
        figsize: The figure size.
        xscale: The x-axis scale.
        yscale: The y-axis scale.
        **kwargs: Additional keyword arguments for ``plt.plot``.

    Returns:
        The generated figure.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1 or ``expr`` has no time
            axis.

    Example usage:

    ```pycon

    >>> from startorch.plot import plot_sequence
    >>> from startorch.laws import Uniform
    >>> fig = plot_sequence(Uniform(low=-5, high=5, axes="time"), num_examples=4)

    ```
    """
    check_package("matplotlib")
    lines = _prepare_lines(
        expr,
        num_examples=num_examples,
        sizes={"time": 128} if sizes is None else sizes,
        num_batches=num_batches,
        rng=rng,
    )
    fig, ax = plt.subplots(figsize=figsize)
    for line in lines:
        ax.plot(line, marker="o", **kwargs)
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    return fig


def _prepare_values(
    expr: Expr,
    *,
    num_examples: int,
    sizes: Mapping[str, int],
    num_batches: int,
    rng: torch.Generator | int | None,
    scale: str = "identity",
) -> np.ndarray:
    r"""Sample the values of the histogram of a time series.

    Args:
        expr: The expression of a time series, with a time axis.
        num_examples: The number of examples of each batch.
        sizes: The number of steps of each axis, at least 1.
        num_batches: The number of batches to generate.
        rng: An optional random number generator.
        scale: The scaling transformation.

    Returns:
        A 1D array with all the values.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1, ``scale`` is unknown or
            ``expr`` has no time axis.

    Example usage:

    ```pycon

    >>> from startorch.plot.sequence import _prepare_values
    >>> from startorch.processes import Hold
    >>> _prepare_values(Hold(1.0), num_examples=1, sizes={"time": 2}, num_batches=2, rng=None)
    array([1., 1., 1., 1.], dtype=float32)

    ```
    """
    _validate_sizes(num_examples=num_examples, num_batches=num_batches)
    _validate_sizes(**{f"sizes[{axis!r}]": size for axis, size in sizes.items()})
    stream = Stream.from_rng(rng)
    batch = cat_along_batch(
        [
            expr.sample(num_examples, sizes=sizes, rng=stream.child(str(i)))
            for i in range(num_batches)
        ]
    )
    return to_array(_scale_batch(batch, scale=scale).flatten())


def _prepare_lines(
    expr: Expr,
    *,
    num_examples: int,
    sizes: Mapping[str, int],
    num_batches: int,
    rng: torch.Generator | int | None,
) -> list[np.ndarray]:
    r"""Sample the lines to plot of a time series.

    Args:
        expr: The expression of a time series, with a time axis.
        num_examples: The number of examples of each batch.
        sizes: The number of steps of each axis, at least 1.
        num_batches: The number of batches to generate.
        rng: An optional random number generator.

    Returns:
        One 1D array of one value per step for each feature of each
            sequence of each batch.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1 or ``expr`` has no time
            axis.

    Example usage:

    ```pycon

    >>> from startorch.plot.sequence import _prepare_lines
    >>> from startorch.processes import Hold
    >>> _prepare_lines(
    ...     Hold([1.0, 1.0]), num_examples=1, sizes={"time": 2}, num_batches=1, rng=None
    ... )
    [array([1., 1.], dtype=float32), array([1., 1.], dtype=float32)]

    ```
    """
    _validate_sizes(num_examples=num_examples, num_batches=num_batches)
    _validate_sizes(**{f"sizes[{axis!r}]": size for axis, size in sizes.items()})
    stream = Stream.from_rng(rng)
    lines = []
    for index in range(num_batches):
        sample = expr.sample(num_examples, sizes=sizes, rng=stream.child(str(index)))
        batch = to_array(sample.reshape(*sample.shape[:2], math.prod(sample.shape[2:])))
        lines.extend(batch[i, :, j] for i in range(num_examples) for j in range(batch.shape[2]))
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
    >>> _validate_sizes(num_examples=4, num_batches=1)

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
