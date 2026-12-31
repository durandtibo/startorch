r"""Contain utility functions to validate tensors and sizes.

The checks of scalar values are in ``coola.validation``.
"""

from __future__ import annotations

import numbers

__all__ = [
    "resolve_dtype",
    "validate_all_finite",
    "validate_finite_width",
    "validate_integer",
    "validate_ndim",
    "validate_noise_std",
    "validate_ordered",
    "validate_positive",
    "validate_probability",
    "validate_same_shape",
    "validate_size",
    "validate_stationary",
]

import torch
from coola.validation import validate_finite, validate_ge


def resolve_dtype(dtype: object) -> torch.dtype:
    r"""Get a data type from a data type or its name.

    Args:
        dtype: A ``torch.dtype``, or the name of one, such as
            ``"float64"``.

    Returns:
        The data type.

    Raises:
        TypeError: if ``dtype`` does not give a data type.

    Example usage:

    ```pycon

    >>> from startorch.utils.validation import resolve_dtype
    >>> resolve_dtype("float64")
    torch.float64

    ```
    """
    value = getattr(torch, dtype, None) if isinstance(dtype, str) else dtype
    if not isinstance(value, torch.dtype):
        msg = f"Incorrect data type: {dtype!r}"
        raise TypeError(msg)
    return value


def validate_all_finite(value: torch.Tensor, name: str) -> None:
    r"""Check that all the values of a tensor are finite.

    Args:
        value: The tensor to check.
        name: The variable name.

    Raises:
        ValueError: if at least one value is ``nan`` or infinite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_all_finite
    >>> validate_all_finite(torch.tensor([1.0, 2.0]), name="mean")

    ```
    """
    if not torch.all(torch.isfinite(value)):
        msg = f"All the `{name}` values have to be finite"
        raise ValueError(msg)


def validate_finite_width(
    low: torch.Tensor, high: torch.Tensor, low_name: str, high_name: str
) -> None:
    r"""Check that the width ``high - low`` of each range is finite.

    The difference of two finite values can overflow their data type.

    Args:
        low: The tensor with the lower values.
        high: The tensor with the upper values.
        low_name: The variable name of ``low``.
        high_name: The variable name of ``high``.

    Raises:
        ValueError: if at least one difference is ``nan`` or infinite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_finite_width
    >>> validate_finite_width(torch.tensor([1.0]), torch.tensor([2.0]), "low", "high")

    ```
    """
    if not torch.all(torch.isfinite(high - low)):
        msg = f"All the `{high_name} - {low_name}` values have to be finite"
        raise ValueError(msg)


def validate_integer(value: torch.Tensor, name: str, *, low: int | None = None) -> None:
    r"""Check that all the values of a tensor are integers.

    A floating value without fractional part, such as ``2.0``, is an
    integer.

    Args:
        value: The tensor to check.
        name: The variable name.
        low: The minimum value (inclusive), or ``None``.

    Raises:
        ValueError: if at least one value is not a finite integer or is
            lower than ``low``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_integer
    >>> validate_integer(torch.tensor([1.0, 2.0]), name="period", low=1)

    ```
    """
    if value.is_floating_point():
        validate_all_finite(value, name)
        if torch.any(value != value.trunc()):
            msg = f"All the `{name}` values have to be integers"
            raise ValueError(msg)
    if low is not None and torch.any(value < low):
        msg = f"All the `{name}` values have to be greater or equal to {low}"
        raise ValueError(msg)


def validate_ndim(value: torch.Tensor, ndim: int, name: str) -> None:
    r"""Check the number of dimensions of a tensor.

    Args:
        value: The tensor to check.
        ndim: The expected number of dimensions.
        name: The variable name.

    Raises:
        ValueError: if the tensor does not have ``ndim`` dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_ndim
    >>> validate_ndim(torch.ones(2, 3), 2, name="centers")

    ```
    """
    if value.ndim != ndim:
        msg = f"`{name}` has to be a {ndim}D tensor (received shape: {tuple(value.shape)})"
        raise ValueError(msg)


def validate_noise_std(noise_std: float) -> float:
    r"""Check the standard deviation of a noise and convert it to a
    float.

    Args:
        noise_std: The standard deviation.

    Returns:
        The standard deviation.

    Raises:
        TypeError: if ``noise_std`` is not a number.
        ValueError: if ``noise_std`` is not finite or is negative.

    Example usage:

    ```pycon

    >>> from startorch.utils.validation import validate_noise_std
    >>> validate_noise_std(1)
    1.0

    ```
    """
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")
    return float(noise_std)


def validate_ordered(low: torch.Tensor, high: torch.Tensor, low_name: str, high_name: str) -> None:
    r"""Check if each value of a tensor is lower or equal to the
    associated value of another tensor.

    Args:
        low: The tensor with the lower values.
        high: The tensor with the upper values.
        low_name: The variable name of ``low``.
        high_name: The variable name of ``high``.

    Raises:
        ValueError: if at least one value of ``low`` is higher than
            its associated value in ``high``, or if a value is ``nan``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_ordered
    >>> validate_ordered(torch.tensor([1.0]), torch.tensor([2.0]), "low", "high")

    ```
    """
    for value, name in ((low, low_name), (high, high_name)):
        if torch.any(torch.isnan(value)):
            msg = f"The `{name}` values cannot be nan"
            raise ValueError(msg)
    if torch.any(high < low):
        msg = (
            f"Found at least one value in `{low_name}` that is higher than its associated "
            f"value in `{high_name}`"
        )
        raise ValueError(msg)


def validate_positive(value: torch.Tensor, name: str) -> None:
    r"""Check if all the values of a tensor are greater than 0.

    Args:
        value: The tensor to check.
        name: The variable name.

    Raises:
        ValueError: if at least one value is not greater than 0
            (``nan`` is not).

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_positive
    >>> validate_positive(torch.tensor([1.0, 2.0]), name="scale")

    ```
    """
    if not torch.all(value > 0):
        msg = f"All the `{name}` values have to be greater than 0"
        raise ValueError(msg)


def validate_probability(value: torch.Tensor, name: str) -> None:
    r"""Check if all the values of a tensor are probabilities.

    Args:
        value: The tensor to check.
        name: The variable name.

    Raises:
        ValueError: if at least one value is not in ``[0, 1]`` (``nan``
            is not).

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_probability
    >>> validate_probability(torch.tensor([0.0, 0.5, 1.0]), name="prob")

    ```
    """
    if not torch.all((value >= 0) & (value <= 1)):
        msg = f"All the `{name}` values have to be in [0, 1]"
        raise ValueError(msg)


def validate_same_shape(**tensors: torch.Tensor) -> None:
    r"""Check if all the tensors have the same shape.

    Args:
        **tensors: The tensors to check, by variable name.

    Raises:
        ValueError: if the shapes are not all equal.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_same_shape
    >>> validate_same_shape(loc=torch.zeros(2), scale=torch.ones(2))

    ```
    """
    if len({tensor.shape for tensor in tensors.values()}) > 1:
        shapes = "  ".join(f"{name}={tensor.shape}" for name, tensor in tensors.items())
        msg = f"Incorrect shapes. The shapes of all the input tensors must be equal: {shapes}"
        raise ValueError(msg)


def validate_size(
    size: object, *, min_ndim: int = 0, max_ndim: int | None = None, name: str = "size"
) -> tuple[int, ...]:
    r"""Check the shape of a tensor and return it as a tuple.

    A dimension of length 0 is valid.

    Args:
        size: The shape: a ``tuple``, a ``list`` or a ``torch.Size`` of
            non-negative integers (Python or NumPy).
        min_ndim: The minimum number of dimensions.
        max_ndim: The maximum number of dimensions, or ``None``.
        name: The variable name.

    Returns:
        The shape as a tuple of Python integers.

    Raises:
        TypeError: if ``size`` is not a tuple or a list, or if a
            dimension is not an integer (a ``bool`` is not).
        ValueError: if a dimension is negative or ``size`` has less
            than ``min_ndim`` or more than ``max_ndim`` dimensions.

    Example usage:

    ```pycon

    >>> from startorch.utils.validation import validate_size
    >>> validate_size([4, 12], min_ndim=2)
    (4, 12)

    ```
    """
    if not isinstance(size, (tuple, list)):
        msg = f"`{name}` has to be a tuple or a list (received {size!r})"
        raise TypeError(msg)
    for dim in size:
        if isinstance(dim, bool) or not isinstance(dim, numbers.Integral):
            msg = f"All the `{name}` dimensions have to be integers (received {tuple(size)})"
            raise TypeError(msg)
        if dim < 0:
            msg = f"All the `{name}` dimensions have to be non-negative (received {tuple(size)})"
            raise ValueError(msg)
    if len(size) < min_ndim:
        msg = f"`{name}` has to have at least {min_ndim} dimension(s) (received {tuple(size)})"
        raise ValueError(msg)
    if max_ndim is not None and len(size) > max_ndim:
        msg = f"`{name}` has to have at most {max_ndim} dimension(s) (received {tuple(size)})"
        raise ValueError(msg)
    return tuple(int(dim) for dim in size)


def validate_stationary(matrix: torch.Tensor, name: str) -> None:
    r"""Check that a linear recursion ``x[t] = matrix @ x[t-1]`` is
    stationary.

    The spectral radius of the matrix, the largest modulus of its
    eigenvalues, has to be lower than 1. A radius within ``1e-6`` of 1
    counts as 1, because of the precision of the eigenvalues.

    Args:
        matrix: A finite square matrix.
        name: The variable name.

    Raises:
        ValueError: if the spectral radius is 1 or more.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_stationary
    >>> validate_stationary(torch.tensor([[0.5, 0.4], [0.0, 0.5]]), name="coefficients")

    ```
    """
    moduli = torch.linalg.eigvals(matrix.cpu().double()).abs()
    if torch.any(moduli > 1.0 - 1e-6):
        msg = (
            f"The `{name}` have to give a stationary process: the spectral radius has to be "
            f"lower than 1 (received {moduli.max().item():.6g})"
        )
        raise ValueError(msg)
