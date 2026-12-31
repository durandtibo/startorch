r"""Contain the generator that returns stored data."""

from __future__ import annotations

__all__ = ["Vanilla"]

from typing import TYPE_CHECKING

from startorch.tensor.base import TensorGenerator
from startorch.utils.device import get_device
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Vanilla(TensorGenerator):
    r"""Implement a generator that returns a copy of a slice of stored
    data.

    The values are returned on the device of ``rng`` (the default
    device of torch if ``rng`` is ``None``).

    Args:
        data: The data.

    Raises:
        ValueError: at generation, if ``size`` does not have the number
            of dimensions of the data or is larger than the data.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.tensor import Vanilla
    >>> generator = Vanilla(torch.arange(20).view(4, 5))
    >>> generator.generate((2, 3))
    tensor([[0, 1, 2],
            [5, 6, 7]])

    ```
    """

    def __init__(self, data: torch.Tensor) -> None:
        super().__init__()
        self._data = to_data_tensor(data).clone()

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> torch.Tensor:
        shape = tuple(self._data.shape)
        if len(size) != len(shape) or any(
            requested > stored for requested, stored in zip(size, shape, strict=True)
        ):
            msg = f"Incorrect size: {tuple(size)}. It has to fit in the data of shape {shape}"
            raise ValueError(msg)
        data = self._data[tuple(slice(length) for length in size)]
        return data.to(get_device(rng), copy=True)
