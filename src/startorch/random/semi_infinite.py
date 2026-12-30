r"""Contain functions to sample values from continuous uni-variate
distributions with semi-infinite support."""

from __future__ import annotations

__all__ = [
    "exponential",
    "half_cauchy",
    "half_normal",
    "log_normal",
    "rand_exponential",
    "rand_half_cauchy",
    "rand_half_normal",
    "rand_log_normal",
]


import torch

from startorch.random import cauchy, normal, rand_cauchy, rand_normal
from startorch.utils.seed import get_generator_device
from startorch.utils.validation import check_positive


def rand_exponential(
    size: list[int] | tuple[int, ...],
    rate: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from an Exponential
    distribution.

    Args:
        size: The tensor shape.
        rate: The rate of the Exponential distribution.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from an Exponential
            distribution.

    Raises:
        ValueError: if the ``rate`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_exponential
    >>> rand_exponential((2, 3), rate=1.0)
    tensor([[...]])

    ```
    """
    if rate <= 0:
        msg = f"rate has to be greater than 0 (received: {rate})"
        raise ValueError(msg)
    values = torch.empty(*size, device=get_generator_device(rng))
    values.exponential_(rate, generator=rng)
    return values


def exponential(rate: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from an Exponential
    distribution.

    Unlike ``rand_exponential``, this function allows to sample values
    from different Exponential distributions at the same time.
    The shape of the ``rate`` tensor is used to infer the output size.

    Args:
        rate: The rates of the Exponential distribution.
            It must be a float tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from an Exponential distribution.

    Raises:
        ValueError: if the ``rate`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import exponential
    >>> exponential(torch.tensor([1.0, 3.0, 5.0]))
    tensor([...])

    ```
    """
    check_positive(rate, "rate")
    values = torch.empty_like(rate, dtype=torch.get_default_dtype())
    return values.exponential_(generator=rng) / rate


def rand_half_cauchy(
    size: list[int] | tuple[int, ...],
    scale: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a half-Cauchy
    distribution.

    Args:
        size: The tensor shape.
        scale: The scale of the half-Cauchy distribution.
            This value has to be greater than 0.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a half-Cauchy
            distribution.

    Raises:
        ValueError: if the ``scale`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_half_cauchy
    >>> rand_half_cauchy((2, 3), scale=1.0)
    tensor([[...]])

    ```
    """
    return rand_cauchy(size=size, loc=0.0, scale=scale, rng=rng).abs()


def half_cauchy(scale: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a half-Cauchy
    distribution.

    Unlike ``rand_half_cauchy``, this function allows to sample values
    from different half-Cauchy distributions at the same time.
    The shape of the ``scale`` tensor is used to infer
    the output size.

    Args:
        scale: The scale of the half-Cauchy distribution.
            It must be a float tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a half-Cauchy distribution.

    Raises:
        ValueError: if the ``scale`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import half_cauchy
    >>> half_cauchy(torch.tensor([1.0, 3.0, 5.0]))
    tensor([...])

    ```
    """
    return cauchy(loc=torch.zeros_like(scale), scale=scale, rng=rng).abs()


def rand_half_normal(
    size: list[int] | tuple[int, ...],
    std: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a half-Normal
    distribution.

    Args:
        size: The tensor shape.
        std: The standard deviation of the half-Normal
            distribution.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a half-Normal
            distribution.

    Raises:
        ValueError: if the ``std`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_half_normal
    >>> rand_half_normal((2, 3), std=1.0)
    tensor([[...]])

    ```
    """
    if std <= 0:
        msg = f"std has to be greater than 0 (received: {std})"
        raise ValueError(msg)
    return rand_normal(size=size, mean=0.0, std=std, rng=rng).abs()


def half_normal(std: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a half-Normal
    distribution.

    Unlike ``rand_half_normal``, this function allows to sample values
    from different half-Normal distributions at the same time.
    The shape of the ``std`` tensor is used to infer
    the output size.

    Args:
        std: The standard deviation of the half-Normal
            distribution. It must be a float tensor of shape
            ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a half-Normal distribution.

    Raises:
        ValueError: if the ``std`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import half_normal
    >>> half_normal(torch.tensor([1.0, 3.0, 5.0]))
    tensor([...])

    ```
    """
    return normal(mean=torch.zeros_like(std), std=std, rng=rng).abs()


def rand_log_normal(
    size: list[int] | tuple[int, ...],
    mean: float = 0.0,
    std: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a log-Normal
    distribution.

    Args:
        size: The tensor shape.
        mean: The mean of the underlying Normal distribution.
        std: The standard deviation of the underlying
            Normal distribution.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a log-Normal distribution.

    Raises:
        ValueError: if the ``mean`` and ``std`` parametera are not
            valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_log_normal
    >>> rand_log_normal((2, 3), mean=1.0, std=2.0)
    tensor([[...]])

    ```
    """
    if std <= 0:
        msg = f"std has to be greater than 0 (received: {std})"
        raise ValueError(msg)
    values = torch.empty(*size, device=get_generator_device(rng))
    values.log_normal_(mean=mean, std=std, generator=rng)
    return values


def log_normal(
    mean: torch.Tensor, std: torch.Tensor, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a log-Normal
    distribution.

    Unlike ``rand_log_normal``, this function allows to sample values
    from different log-Normal distributions at the same time.
    The shape of the ``mean`` and ``std`` tensors are used to infer
    the output size.

    Args:
        mean: The mean of the log-Normal distribution.
            It must be a float tensor of shape ``(d0, d1, ..., dn)``.
        std: The standard deviation of the log-Normal
            distribution. It must be a float tensor of shape
            ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a log-Normal distribution.

    Raises:
        ValueError: if the ``mean`` and ``std`` parametera are not
            valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import log_normal
    >>> log_normal(torch.tensor([-1.0, 0.0, 1.0]), torch.tensor([1.0, 3.0, 5.0]))
    tensor([...])

    ```
    """
    return normal(mean=mean, std=std, rng=rng).exp()
