r"""Contain utility functions for PyTorch tensors."""

from __future__ import annotations

__all__ = [
    "add_gaussian_noise",
    "compute_cholesky",
    "find_grad_tensor",
    "insert_dims",
    "linear",
    "make_tensor",
    "shuffle_batch",
    "sine_wave",
    "solve_linear_recurrence",
    "to_data_tensor",
]

import math
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence
from coola.utils.tensor import to_tensor

from startorch.utils.device import get_device
from startorch.utils.number import make_float
from startorch.utils.validation import resolve_dtype, validate_all_finite


def add_gaussian_noise(
    values: torch.Tensor, std: float, *, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Add Gaussian noise of mean 0 to a tensor.

    No random number is drawn if ``std`` is 0.

    Args:
        values: The values.
        std: The standard deviation of the noise, greater or equal to 0.
        rng: An optional random number generator. The noise is drawn on
            its device, or on the default device of ``torch``.

    Returns:
        The noisy values. It is ``values`` itself if ``std`` is 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import add_gaussian_noise
    >>> add_gaussian_noise(torch.ones(3), 0.0)
    tensor([1., 1., 1.])

    ```
    """
    if std == 0:
        return values
    return values + std * torch.randn(values.shape, generator=rng, device=get_device(rng))


def compute_cholesky(covariance: torch.Tensor, name: str = "covariance") -> torch.Tensor:
    r"""Compute the Cholesky factor of a covariance matrix.

    The factor is computed on the CPU in ``float64``, which every
    device and data type supports.

    Args:
        covariance: The covariance matrix, of shape ``(d, d)``.
        name: The variable name.

    Returns:
        The lower triangular matrix ``L`` such that ``L @ L.T`` is the
            covariance, on the CPU with the data type ``float64``.

    Raises:
        ValueError: if the matrix is not square, finite, symmetric and
            positive definite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import compute_cholesky
    >>> compute_cholesky(torch.tensor([[4.0, 0.0], [0.0, 9.0]]))
    tensor([[2., 0.],
            [0., 3.]], dtype=torch.float64)

    ```
    """
    matrix = covariance.cpu().double()
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        msg = f"`{name}` has to be a square matrix (received shape: {tuple(matrix.shape)})"
        raise ValueError(msg)
    validate_all_finite(matrix, name)
    if not torch.allclose(matrix, matrix.T):
        msg = f"`{name}` has to be symmetric"
        raise ValueError(msg)
    factor, info = torch.linalg.cholesky_ex(matrix)
    if info.item() != 0:
        msg = f"`{name}` has to be positive definite"
        raise ValueError(msg)
    return factor


def insert_dims(value: torch.Tensor, ndim: int, *, dim: int = 1) -> torch.Tensor:
    r"""Insert dimensions of length 1, by default after the first
    dimension.

    It aligns values of shape ``(num_examples, *event)`` on the
    dimension of the examples before they are broadcast. With axes,
    ``dim`` is ``1 + len(axes)``, so the event dimensions are aligned.

    Args:
        value: The values, with at least 1 dimension.
        ndim: The number of dimensions of the result, at least
            ``value.ndim``.
        dim: The number of leading dimensions before the new ones, at
            most ``value.ndim``.

    Returns:
        A view of the values with ``ndim`` dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import insert_dims
    >>> insert_dims(torch.ones(2, 3), ndim=4).shape
    torch.Size([2, 1, 1, 3])
    >>> insert_dims(torch.ones(2, 3), ndim=3, dim=2).shape
    torch.Size([2, 3, 1])

    ```
    """
    return value.reshape(*value.shape[:dim], *[1] * (ndim - value.ndim), *value.shape[dim:])


def linear(value: torch.Tensor, slope: torch.Tensor, intercept: torch.Tensor) -> torch.Tensor:
    r"""Compute ``slope * value + intercept``.

    Args:
        value: The input values.
        slope: The slopes.
        intercept: The intercepts.

    Returns:
        The result, a new tensor.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import linear
    >>> linear(torch.tensor(2.0), torch.tensor(3.0), torch.tensor(1.0))
    tensor(7.)

    ```
    """
    return value * slope + intercept


def sine_wave(
    value: torch.Tensor,
    frequency: torch.Tensor,
    phase: torch.Tensor,
    amplitude: torch.Tensor,
) -> torch.Tensor:
    r"""Compute ``amplitude * sin(2 * pi * frequency * value + phase)``.

    Args:
        value: The input values.
        frequency: The frequencies.
        phase: The phases.
        amplitude: The amplitudes.

    Returns:
        The result, a new tensor.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import sine_wave
    >>> sine_wave(torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0))
    tensor(0.)

    ```
    """
    return torch.sin(2.0 * math.pi * frequency * value + phase) * amplitude


def shuffle_batch(
    batch: dict[str, torch.Tensor], *, rng: torch.Generator | None = None
) -> dict[str, torch.Tensor]:
    r"""Shuffle the examples of a batch with the same permutation for all
    the values.

    Unlike ``batchtensor.nested.shuffle_along_batch``, the permutation
    is created on the device of ``rng``, so any generator can be used.

    Args:
        batch: The values, whose dimension 0 is the batch dimension. It
            cannot be empty.
        rng: An optional random number generator.

    Returns:
        A new dictionary with the shuffled values.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import shuffle_batch
    >>> shuffle_batch({"a": torch.arange(4)})
    {'a': tensor([...])}

    ```
    """
    num_examples = next(iter(batch.values())).shape[0]
    permutation = torch.randperm(num_examples, generator=rng, device=get_device(rng))
    return {key: value[permutation.to(value.device)] for key, value in batch.items()}


def make_tensor(data: Any, dtype: str, shape: list[int]) -> torch.Tensor:
    r"""Make a tensor from its values, data type and shape, as written in
    a configuration.

    Args:
        data: The values, as nested lists or a number. A non-finite
            value can be written as its name, such as ``"nan"``.
        dtype: The name of the data type, such as ``"float64"``.
        shape: The shape, which is needed for tensors without values.

    Returns:
        The tensor, on the CPU.

    Raises:
        TypeError: if ``dtype`` does not give a data type.

    Example usage:

    ```pycon

    >>> from startorch.utils.tensor import make_tensor
    >>> make_tensor([[1, 2]], dtype="float64", shape=[1, 2])
    tensor([[1., 2.]], dtype=torch.float64)

    ```
    """
    values = _decode_floats(data)
    return torch.tensor(values, dtype=resolve_dtype(dtype), device="cpu").reshape(shape)


def _decode_floats(data: Any) -> Any:
    r"""Replace the names of floats by the floats in nested lists.

    Args:
        data: The values, as nested lists or a single value.

    Returns:
        The values without names. The input is not modified.
    """
    if isinstance(data, list):
        return [_decode_floats(item) for item in data]
    return make_float(data) if isinstance(data, str) else data


def find_grad_tensor(data: Any) -> torch.Tensor | None:
    r"""Find a tensor that requires a gradient in nested lists or tuples.

    Args:
        data: The data.

    Returns:
        The first tensor that requires a gradient, or ``None``. A tensor
            alone is not in a list, so it gives ``None``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import find_grad_tensor
    >>> find_grad_tensor([1.0, torch.ones((), requires_grad=True)])
    tensor(1., requires_grad=True)
    >>> find_grad_tensor([1.0, 2.0]) is None
    True

    ```
    """
    if not isinstance(data, (list, tuple)):
        return None
    for item in data:
        if isinstance(item, torch.Tensor) and item.requires_grad:
            return item
        if (tensor := find_grad_tensor(item)) is not None:
            return tensor
    return None


def to_data_tensor(data: Any) -> torch.Tensor:
    r"""Convert stored data, such as weights, to a tensor.

    Data that is not a tensor is put on the CPU, so that an object can be
    built under any default device of ``torch``. Nested lists with a
    tensor that requires a gradient are stacked, so that the gradient is
    kept, on the device of that tensor.

    Args:
        data: A tensor, a number, nested lists or a NumPy array.

    Returns:
        The tensor. A tensor is returned as is, so it keeps its device.

    Example usage:

    ```pycon

    >>> from startorch.utils.tensor import to_data_tensor
    >>> to_data_tensor([1, 2])
    tensor([1, 2])

    ```
    """
    if isinstance(data, torch.Tensor):
        return data
    if (tensor := find_grad_tensor(data)) is not None:
        return torch.stack([to_data_tensor(item).to(tensor.device) for item in data])
    with torch.device("cpu"):
        return to_tensor(data)


def solve_linear_recurrence(forcing: torch.Tensor, coefficients: Sequence[float]) -> torch.Tensor:
    r"""Solve ``x[t] = forcing[t] + c[0] * x[t-1] + ... + c[p-1] *
    x[t-p]`` along the second dimension, with an FFT.

    The values before the first step are 0. The solution is the
    convolution of the forcing with the response of the recurrence to an
    impulse. The recurrence has to be stable: the large values of an
    unstable one would drown the small ones in rounding. The rounding of
    a value depends on the length and on the later values.

    Args:
        forcing: The forcing, of shape ``(num_examples, length, *)``, of
            data type ``float32`` or ``float64``.
        coefficients: The coefficients ``c``, the one of the previous
            value first.

    Returns:
        The solution, of the shape and data type of the forcing.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import solve_linear_recurrence
    >>> solve_linear_recurrence(torch.tensor([[1.0, 0.0, 0.0]]), [0.5])
    tensor([[1.0000, 0.5000, 0.2500]])

    ```
    """
    length = forcing.shape[1]
    if not length or not coefficients:
        return forcing.clone()
    response = [1.0]
    for t in range(1, length):
        response.append(sum(c * response[t - 1 - i] for i, c in enumerate(coefficients[:t])))
    # long enough for the convolution not to be circular
    size = 1 << (2 * length - 1).bit_length()
    kernel = torch.tensor(response, dtype=forcing.dtype, device=forcing.device)
    kernel = kernel.reshape(1, length, *[1] * (forcing.ndim - 2))
    spectrum = torch.fft.rfft(forcing, n=size, dim=1) * torch.fft.rfft(kernel, n=size, dim=1)
    return torch.fft.irfft(spectrum, n=size, dim=1)[:, :length].to(forcing.dtype)
