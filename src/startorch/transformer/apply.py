r"""Contain the transformer that applies an operation to the values of
keys."""

from __future__ import annotations

from coola.validation import validate_isinstance

__all__ = ["Apply"]

from typing import TYPE_CHECKING

from typing_extensions import override

from startorch.core.op import Op
from startorch.core.stream import Stream
from startorch.core.transformer import Transformer
from startorch.utils.keys import add_item, add_key, validate_keys

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class Apply(Transformer):
    r"""Implement a transformer that applies an operation to the values
    of one or several keys.

    Args:
        op: An operation or its configuration.
        input_keys: The keys of the inputs of the operation, in order.
        output_key: The key of the output tensor.
        exist_ok: If ``False``, an exception is raised if the output key
            already exists.

    Raises:
        TypeError: if ``op`` is not an operation, ``input_keys`` is not a
            list or a tuple or ``exist_ok`` is not a ``bool``.
        ValueError: if the operation does not accept this number of
            inputs, or at transformation if the inputs do not have the
            same number of dimensions.
        KeyError: at transformation, if an input key is missing, or if
            the output key exists and ``exist_ok`` is ``False``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Abs
    >>> from startorch.transformer import Apply
    >>> transformer = Apply(Abs(), ["a"], "b")
    >>> transformer.transform({"a": torch.tensor([-1.0, 2.0])})
    {'a': tensor([-1.,  2.]), 'b': tensor([1., 2.])}

    ```
    """

    def __init__(
        self,
        op: Op | dict,
        input_keys: Sequence[str],
        output_key: str,
        *,
        exist_ok: bool = False,
    ) -> None:
        super().__init__()
        self._op = Op.resolve(op)
        validate_isinstance(input_keys, (list, tuple), name="input_keys")
        self._op.check_num_inputs(len(input_keys))
        self._input_keys = tuple(input_keys)
        self._output_key = output_key
        validate_isinstance(exist_ok, bool, name="exist_ok")
        self._exist_ok = exist_ok

    @override
    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | Stream | int | None = None,
    ) -> dict[str, torch.Tensor]:
        validate_keys(data=data, keys=self._input_keys)
        inputs = [data[key] for key in self._input_keys]
        # Broadcasting could silently add a dimension to the output.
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
            value=self._op.apply(*inputs, rng=Stream.from_rng(rng)),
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
