r"""Contain the check of the constant parameters of the generators."""

from __future__ import annotations

__all__ = ["resolve"]

from typing import TYPE_CHECKING

import torch

from startorch.core.generator import Full, Generator

if TYPE_CHECKING:
    from startorch.utils.domain import Domain


def resolve(value: object, name: str, domain: Domain) -> Generator:
    r"""Resolve the generator of a parameter and check its constant
    value.

    Args:
        value: The generator of the parameter, or its configuration, or
            a number for a constant parameter.
        name: The name of the parameter.
        domain: The values that the parameter can take.

    Returns:
        The resolved generator.

    Raises:
        TypeError: if ``value`` is not a generator of tensors.
        ValueError: if the value of a constant parameter is not in the
            domain.

    Example usage:

    ```pycon

    >>> from startorch.core import resolve
    >>> from startorch.utils.domain import POSITIVE
    >>> generator = resolve(2.0, name="std", domain=POSITIVE)
    >>> generator.generate((2, 3))
    tensor([[2., 2., 2.],
            [2., 2., 2.]])

    ```
    """
    generator = Generator.resolve_tensor(value)
    if isinstance(generator, Full):
        domain.check(torch.as_tensor(generator._value, device="cpu"), name)
    return generator
