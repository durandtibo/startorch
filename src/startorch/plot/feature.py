r"""Contain functions to plot features distribution."""

from __future__ import annotations

__all__ = ["hist_feature"]

import math
from typing import TYPE_CHECKING, Any

from coola.utils.array import to_array
from coola.utils.imports import check_package, module_available
from coola.validation import validate_ge, validate_int

if module_available("matplotlib"):
    from matplotlib import pyplot as plt

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import torch


def hist_feature(
    features: torch.Tensor | np.ndarray,
    *,
    feature_names: Sequence[str] | None = None,
    ncols: int = 2,
    figsize: tuple[float, float] = (6, 4),
    **kwargs: Any,
) -> plt.Figure:
    r"""Plot the distribution of each feature.

    If the input has ``n`` features, this function returns a figure
    with ``n`` histograms: one for each features.

    Args:
        features: The features. It must be a tensor of shape
            ``(d0, d1, ..., dn)``.
        feature_names: The feature names. If ``None``,
            the feature names are generated automatically.
        ncols: The number of columns.
        figsize: The individual figure size in inches.
            The first dimension is the width and the second is the
            height.
        **kwargs: Additional keyword arguments for ``plt.hist``.

    Returns:
        ``matplotlib.pyplot.Figure``: The generated figure.

    Raises:
        TypeError: if ``ncols`` is not an integer.
        ValueError: if ``ncols`` is lower than 1
        ValueError: if the ``features`` shape is invalid
        ValueError: if ``features`` and ``feature_names`` are not
            consistent

    Example usage:

    ```pycon

    >>> from startorch.plot import hist_feature
    >>> import numpy as np
    >>> fig = hist_feature(np.random.rand(10, 5))

    ```
    """
    check_package("matplotlib")
    validate_int(ncols, name="ncols")
    validate_ge(ncols, 1, name="ncols")
    features, feature_names = _prepare_features(features, feature_names)
    feature_size = features.shape[1]

    nrows = math.ceil(feature_size / ncols)
    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=(figsize[0] * ncols, figsize[1] * nrows), squeeze=False
    )
    for i in range(feature_size):
        x, y = i // ncols, i % ncols
        axes[x, y].hist(features[:, i], **kwargs)
        axes[x, y].set_title(feature_names[i])
    return fig


def _prepare_features(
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
        ValueError: if the features are not 2D or the number of names
            is not the number of features.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.plot.feature import _prepare_features
    >>> _prepare_features(torch.zeros(1, 2))
    (array([[0., 0.]], dtype=float32), ['feature 0', 'feature 1'])

    ```
    """
    array = to_array(features)
    if array.ndim != 2:
        msg = f"Expected a 2D array/tensor but received {array.ndim} dimensions"
        raise ValueError(msg)
    feature_size = array.shape[1]
    if feature_names is None:
        return array, [f"feature {i}" for i in range(feature_size)]
    if len(feature_names) != feature_size:
        msg = (
            f"The number of features ({feature_size:,}) does not match with the number of "
            f"feature names ({len(feature_names):,})"
        )
        raise ValueError(msg)
    return array, list(feature_names)
