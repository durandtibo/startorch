r"""Contain the data preparation shared by the plotting backends.

This module does not import any plotting library.
"""

from __future__ import annotations

__all__ = ["prepare_features", "prepare_lines", "prepare_values"]

from typing import TYPE_CHECKING

from batchtensor.tensor import cat_along_batch

from startorch.utils.batch import scale_batch
from startorch.utils.conversion import to_array
from startorch.utils.seed import setup_torch_generator

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import torch

    from startorch.tensor.base import TensorGenerator


def prepare_features(
    features: torch.Tensor | np.ndarray, feature_names: Sequence[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    r"""Prepare the features to plot.

    Args:
        features: The features, of shape ``(num_examples, num_features)``.
        feature_names: The feature names. ``None`` means generated
            names.

    Returns:
        The features as an array and the feature names.

    Raises:
        RuntimeError: if the features are not 2D or the number of names
            is not the number of features.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.plot.utils import prepare_features
    >>> prepare_features(torch.zeros(1, 2))
    (array([[0., 0.]], dtype=float32), ['feature 0', 'feature 1'])

    ```
    """
    array = to_array(features)
    if array.ndim != 2:
        msg = f"Expected a 2D array/tensor but received {array.ndim} dimensions"
        raise RuntimeError(msg)
    feature_size = array.shape[1]
    if feature_names is None:
        return array, [f"feature {i}" for i in range(feature_size)]
    if len(feature_names) != feature_size:
        msg = (
            f"The number of features ({feature_size:,}) does not match with the number of "
            f"feature names ({len(feature_names):,})"
        )
        raise RuntimeError(msg)
    return array, list(feature_names)


def prepare_values(
    sequence: TensorGenerator,
    *,
    seq_len: int,
    batch_size: int,
    num_batches: int,
    feature_size: int,
    rng: int | torch.Generator,
    scale: str = "identity",
) -> np.ndarray:
    r"""Generate the values of the histogram of a sequence generator.

    Args:
        sequence: The sequence generator.
        seq_len: The sequence length.
        batch_size: The batch size.
        num_batches: The number of batches to generate.
        feature_size: The number of features.
        rng: A random number generator or a random seed.
        scale: The scaling transformation.

    Returns:
        A 1D array with all the values.

    Example usage:

    ```pycon

    >>> from startorch.plot.utils import prepare_values
    >>> from startorch.tensor import Full
    >>> prepare_values(
    ...     Full(1.0), seq_len=2, batch_size=1, num_batches=2, feature_size=1, rng=1
    ... )
    array([1., 1., 1., 1.], dtype=float32)

    ```
    """
    rng = setup_torch_generator(rng)
    batch = cat_along_batch(
        [
            sequence.generate((batch_size, seq_len, feature_size), rng=rng)
            for _ in range(num_batches)
        ]
    )
    return to_array(scale_batch(batch, scale=scale).flatten())


def prepare_lines(
    sequence: TensorGenerator,
    *,
    seq_len: int,
    batch_size: int,
    num_batches: int,
    feature_size: int,
    rng: int | torch.Generator,
) -> list[np.ndarray]:
    r"""Generate the lines to plot from a sequence generator.

    Args:
        sequence: The sequence generator.
        seq_len: The sequence length.
        batch_size: The batch size.
        num_batches: The number of batches to generate.
        feature_size: The number of features.
        rng: A random number generator or a random seed.

    Returns:
        One 1D array of length ``seq_len`` for each feature of each
            sequence of each batch.

    Example usage:

    ```pycon

    >>> from startorch.plot.utils import prepare_lines
    >>> from startorch.tensor import Full
    >>> prepare_lines(
    ...     Full(1.0), seq_len=2, batch_size=1, num_batches=1, feature_size=2, rng=1
    ... )
    [array([1., 1.], dtype=float32), array([1., 1.], dtype=float32)]

    ```
    """
    rng = setup_torch_generator(rng)
    lines = []
    for _ in range(num_batches):
        batch = to_array(sequence.generate((batch_size, seq_len, feature_size), rng=rng))
        lines.extend(batch[i, :, j] for i in range(batch_size) for j in range(feature_size))
    return lines
