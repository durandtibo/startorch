r"""Contain the transformer that applies a tensor transformer to a
key."""

from __future__ import annotations

from coola.validation import validate_isinstance

__all__ = ["Apply"]

from typing import TYPE_CHECKING

from startorch.core.transformer import Transformer
from startorch.transformer.base import TensorTransformer
from startorch.utils.keys import add_item, add_key, validate_keys

if TYPE_CHECKING:
    import torch


class Apply(Transformer):
    r"""Implement a transformer that applies a tensor transformer to the
    value of a key.

    Args:
        transformer: A tensor transformer or its configuration.
        input_key: The key of the input tensor.
        output_key: The key of the output tensor.
        exist_ok: If ``False``, an exception is raised if the output key
            already exists.

    Raises:
        TypeError: if ``transformer`` is not a tensor transformer or
            ``exist_ok`` is not a ``bool``.
        KeyError: if an input key is missing, or if the output key exists
            and ``exist_ok`` is ``False``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Apply
    >>> from startorch.transformer import Unary
    >>> transformer = Apply(Unary("abs"), input_key="a", output_key="b")
    >>> transformer.transform({"a": torch.tensor([-1.0, 2.0])})
    {'a': tensor([-1.,  2.]), 'b': tensor([1., 2.])}

    ```
    """

    def __init__(
        self,
        transformer: TensorTransformer | dict,
        input_key: str,
        output_key: str,
        *,
        exist_ok: bool = False,
    ) -> None:
        super().__init__()
        self._transformer = TensorTransformer.resolve(transformer)
        self._input_key = input_key
        self._output_key = output_key
        validate_isinstance(exist_ok, bool, name="exist_ok")
        self._exist_ok = exist_ok

    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        validate_keys(data=data, keys=[self._input_key])
        data = data.copy()
        add_item(
            data=data,
            key=self._output_key,
            value=self._transformer.transform(data[self._input_key], rng=rng),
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
        validate_keys(data=dict.fromkeys(keys), keys=[self._input_key])
        return add_key(keys, self._output_key, exist_ok=self._exist_ok)
