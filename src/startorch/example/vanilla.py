r"""Contain the example generator that returns stored data."""

from __future__ import annotations

from coola.validation import validate_isinstance

__all__ = ["Vanilla"]

from collections.abc import Mapping
from typing import TYPE_CHECKING

from startorch.core.generator import Generator
from startorch.utils.device import get_device
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Vanilla(Generator):
    r"""Implement an example generator that returns a copy of a slice of
    stored data.

    The values are returned on the device of ``rng`` (the default
    device of torch if ``rng`` is ``None``).

    Args:
        data: The data.

    Raises:
        TypeError: if ``data`` is not a mapping.
        ValueError: if the data are empty or, at generation, if ``size``
            has more dimensions than a value or does not fit in the
            data.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.example import Vanilla
    >>> generator = Vanilla({"value": torch.arange(10)})
    >>> generator.generate((3,))
    {'value': tensor([0, 1, 2])}

    ```
    """

    def __init__(self, data: dict[str, torch.Tensor]) -> None:
        super().__init__()
        validate_isinstance(data, Mapping, name="data")
        if not data:
            msg = "data cannot be empty"
            raise ValueError(msg)
        self._data = {key: to_data_tensor(value).clone() for key, value in data.items()}
        self.keys = tuple(self._data)
        self.max_ndim = min(value.ndim for value in self._data.values())

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        slices = tuple(slice(length) for length in size)
        device = get_device(rng)
        out = {}
        for key, value in self._data.items():
            if any(
                requested > stored for requested, stored in zip(size, value.shape, strict=False)
            ):
                msg = (
                    f"Incorrect size: {tuple(size)}. It has to fit in the data {key!r} "
                    f"of shape {tuple(value.shape)}"
                )
                raise ValueError(msg)
            out[key] = value[slices].to(device, copy=True)
        return out
