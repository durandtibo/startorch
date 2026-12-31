r"""Contain the generator that returns stored data."""

from __future__ import annotations

__all__ = ["Vanilla"]

from collections.abc import Mapping
from typing import TYPE_CHECKING

from typing_extensions import override

from startorch.core.field import Field, kind_of
from startorch.core.generator import Generator
from startorch.utils.data import map_data
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Data, Size


class Vanilla(Generator):
    r"""Implement a generator that returns stored data.

    ``generate`` returns the first ``size`` items, sliced on the leading
    dimensions, on the device of ``rng`` (the default device if ``rng``
    is ``None``). For a tensor, ``size`` has the number of dimensions of
    the data. For a batch, each value is sliced on its leading
    dimensions.

    Args:
        data: The stored tensor, or a dictionary of tensors. The data
            are copied.

    Raises:
        ValueError: if the dictionary is empty or, at generation, if
            ``size`` has not a supported number of dimensions or does
            not fit in the data.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.compose import Vanilla
    >>> Vanilla(torch.arange(6).view(2, 3)).generate((2, 2))
    tensor([[0, 1],
            [3, 4]])
    >>> Vanilla({"value": torch.arange(6).view(3, 2)}).generate((2,))
    {'value': tensor([[0, 1],
            [2, 3]])}

    ```
    """

    def __init__(self, data: torch.Tensor | dict[str, torch.Tensor]) -> None:
        super().__init__()
        if isinstance(data, Mapping):
            if not data:
                msg = "data cannot be empty"
                raise ValueError(msg)
            self._data = {key: to_data_tensor(value).clone() for key, value in data.items()}
            self.spec = {key: Field(kind_of(value.dtype)) for key, value in self._data.items()}
            self.max_ndim = min(value.ndim for value in self._data.values())
        else:
            self._data = to_data_tensor(data).clone()
            self.min_ndim = self.max_ndim = self._data.ndim
            self.spec = Field(kind_of(self._data.dtype))

    @override
    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> Data:
        slices = tuple(slice(length) for length in size)

        def take(value: torch.Tensor) -> torch.Tensor:
            r"""Copy the first ``size`` items of a value."""
            if any(
                requested > stored for requested, stored in zip(size, value.shape, strict=False)
            ):
                msg = (
                    f"Incorrect size: {tuple(size)}. It has to fit in the data "
                    f"of shape {tuple(value.shape)}"
                )
                raise ValueError(msg)
            return value[slices].to(device, copy=True)

        return map_data(take, self._data)
