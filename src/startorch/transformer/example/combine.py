r"""Contain the transformer that combines several keys."""

from __future__ import annotations

from coola.validation import validate_in, validate_isinstance

__all__ = ["COMBINE_OPS", "Combine"]

from typing import TYPE_CHECKING

import torch
from typing_extensions import override

from startorch.core.transformer import Transformer
from startorch.utils.keys import add_item, add_key, validate_keys
from startorch.utils.tensor import linear, sine_wave

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


COMBINE_OPS: dict[str, tuple[Callable[..., torch.Tensor], int]] = {
    "add": (torch.add, 2),
    "div": (torch.div, 2),
    "fmod": (torch.fmod, 2),
    "linear": (linear, 3),
    "mul": (torch.mul, 2),
    "sine_wave": (sine_wave, 4),
    "sub": (torch.sub, 2),
}
r"""The operations that ``Combine`` can apply, with their number of
inputs."""


class Combine(Transformer):
    r"""Implement a transformer that computes a new value from the values
    of several keys.

    The inputs of the operations are, in order:

    - ``add``, ``sub``, ``mul``, ``div``, ``fmod``: the two operands.
    - ``linear``: the value, the slope and the intercept, to compute
      ``slope * value + intercept``.
    - ``sine_wave``: the value, the frequency, the phase and the
      amplitude, to compute
      ``amplitude * sin(2 * pi * frequency * value + phase)``.

    The inputs need the same number of dimensions. Their dimensions of
    size 1 are broadcast.

    Args:
        op: The name of the operation, a key of ``COMBINE_OPS``.
        input_keys: The keys of the inputs of the operation.
        output_key: The key of the output tensor.
        exist_ok: If ``False``, an exception is raised if the output key
            already exists.

    Raises:
        ValueError: if ``op`` is not a key of ``COMBINE_OPS`` or the
            number of inputs is not the one of the operation.
        TypeError: if ``input_keys`` is not a list or a tuple.
        KeyError: at transformation, if an input key is missing, or if
            the output key exists and ``exist_ok`` is ``False``.
        ValueError: at transformation, if the inputs do not have the
            same number of dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Combine
    >>> transformer = Combine("linear", input_keys=["x", "a", "b"], output_key="y")
    >>> transformer.transform(
    ...     {"x": torch.tensor([2.0]), "a": torch.tensor([3.0]), "b": torch.tensor([1.0])}
    ... )
    {'x': tensor([2.]), 'a': tensor([3.]), 'b': tensor([1.]), 'y': tensor([7.])}

    ```
    """

    def __init__(
        self, op: str, input_keys: Sequence[str], output_key: str, *, exist_ok: bool = False
    ) -> None:
        super().__init__()
        validate_in(op, tuple(sorted(COMBINE_OPS)), name="op")
        self._op = op
        validate_isinstance(input_keys, (list, tuple), name="input_keys")
        num_inputs = COMBINE_OPS[op][1]
        if len(input_keys) != num_inputs:
            msg = f"The operation {op!r} has {num_inputs} inputs but received {list(input_keys)}"
            raise ValueError(msg)
        self._input_keys = tuple(input_keys)
        self._output_key = output_key
        validate_isinstance(exist_ok, bool, name="exist_ok")
        self._exist_ok = exist_ok

    @override
    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        validate_keys(data=data, keys=self._input_keys)
        inputs = [data[key] for key in self._input_keys]
        if len({value.ndim for value in inputs}) > 1:
            shapes = ", ".join(
                f"{key!r}: {tuple(value.shape)}"
                for key, value in zip(self._input_keys, inputs, strict=True)
            )
            msg = f"The inputs have to have the same number of dimensions ({shapes})"
            raise ValueError(msg)
        data = data.copy()
        add_item(
            data=data,
            key=self._output_key,
            value=COMBINE_OPS[self._op][0](*inputs),
            exist_ok=self._exist_ok,
        )
        return data

    def out_keys(self, keys: tuple[str, ...]) -> tuple[str, ...]:
        r"""Get the keys of the output for the keys of the input.

        Args:
            keys: The keys of the input batch.

        Returns:
            The keys of the output batch.

        Raises:
            KeyError: if ``keys`` are not valid for the transformer.
        """
        validate_keys(data=dict.fromkeys(keys), keys=self._input_keys)
        return add_key(keys, self._output_key, exist_ok=self._exist_ok)
