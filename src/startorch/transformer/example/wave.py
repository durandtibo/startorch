r"""Contain the sine wave transformer."""

from __future__ import annotations

from coola.validation import validate_isinstance

__all__ = ["Wave"]

from typing import TYPE_CHECKING

from startorch.transformer.base import ExampleTransformer
from startorch.transformer.utils import add_item, validate_keys
from startorch.utils.tensor import sine_wave

if TYPE_CHECKING:
    import torch


class Wave(ExampleTransformer):
    r"""Implement a transformer that computes ``amplitude * sin(2 * pi *
    frequency * value + phase)``.

    Args:
        value: The key of the input values.
        frequency: The key of the frequencies.
        phase: The key of the phases.
        amplitude: The key of the amplitudes.
        output: The key of the output tensor.
        exist_ok: If ``False``, an exception is raised if the output key
            already exists.

    Raises:
        KeyError: if an input key is missing, or if the output key exists
            and ``exist_ok`` is ``False``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Wave
    >>> transformer = Wave(value="t", frequency="f", phase="p", amplitude="a", output="y")
    >>> transformer.transform({"t": torch.zeros(2), "f": torch.ones(2), "p": torch.zeros(2), "a": torch.ones(2)})
    {'t': tensor([...]), 'f': tensor([...]), 'p': tensor([...]), 'a': tensor([...]), 'y': tensor([...])}

    ```
    """

    def __init__(
        self,
        *,
        value: str,
        frequency: str,
        phase: str,
        amplitude: str,
        output: str,
        exist_ok: bool = False,
    ) -> None:
        super().__init__()
        self._value = value
        self._frequency = frequency
        self._phase = phase
        self._amplitude = amplitude
        self._output = output
        validate_isinstance(exist_ok, bool, name="exist_ok")
        self._exist_ok = exist_ok

    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> dict[str, torch.Tensor]:
        validate_keys(data=data, keys=[self._value, self._frequency, self._phase, self._amplitude])
        data = data.copy()
        add_item(
            data=data,
            key=self._output,
            value=sine_wave(
                data[self._value], data[self._frequency], data[self._phase], data[self._amplitude]
            ),
            exist_ok=self._exist_ok,
        )
        return data
