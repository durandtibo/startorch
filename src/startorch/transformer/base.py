r"""Contain the base class to implement a transformer."""

from __future__ import annotations

__all__ = [
    "BaseTensorTransformer",
    "BaseTransformer",
]

from abc import abstractmethod
from typing import TYPE_CHECKING

from startorch.base import Configurable
from startorch.transformer.utils import add_item, check_input_keys

if TYPE_CHECKING:
    from collections.abc import Hashable

    import torch


class BaseTransformer(Configurable):
    r"""Define the base class to transform a batch of data.

    A child class has to implement the ``transform`` method.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Identity
    >>> transformer = Identity()
    >>> transformer
    IdentityTransformer(copy=True)
    >>> data = {"key": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])}
    >>> out = transformer.transform(data)
    >>> out
    {'key': tensor([[1., 2., 3.],
                    [4., 5., 6.]])}

    ```
    """

    @abstractmethod
    def transform(
        self, data: dict[Hashable, torch.Tensor], *, rng: torch.Generator | None = None
    ) -> dict[Hashable, torch.Tensor]:
        r"""Transform the input data.

        Args:
            data: The data to transform.
            rng: An optional random number transformer.

        Returns:
            The transformed data.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.transformer import Identity
        >>> transformer = Identity()
        >>> data = {"key": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])}
        >>> out = transformer.transform(data)
        >>> out
        {'key': tensor([[1., 2., 3.],
                        [4., 5., 6.]])}

        ```
        """


class BaseTensorTransformer(BaseTransformer):
    r"""Define the base class to transform a tensor.

    Args:
        input: The key that contains the input tensor.
        output: The key that contains the output tensor.
        exist_ok: If ``False``, an exception is raised if the output
            key already exists. Otherwise, the value associated to the
            output key is updated.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import LookupTable
    >>> transformer = LookupTable(
    ...     weights=torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0, 0.0]), index="index", output="output"
    ... )
    >>> transformer
    LookupTableTransformer(weights=tensor([5., 4., 3., 2., 1., 0.]), index='index',
    output='output', exist_ok=False)
    >>> data = {"index": torch.tensor([[1, 2, 3], [4, 0, 2]])}
    >>> out = transformer.transform(data)
    >>> out
    {'index': tensor([[1, 2, 3], [4, 0, 2]]), 'output': tensor([[4., 3., 2.], [1., 5., 3.]])}

    ```
    """

    def __init__(self, input: str, output: str, exist_ok: bool = False) -> None:  # noqa: A002
        super().__init__()
        self._input = input
        self._output = output
        self._exist_ok = exist_ok

    def transform(
        self,
        data: dict[Hashable, torch.Tensor],
        *,
        rng: torch.Generator | None = None,
    ) -> dict[Hashable, torch.Tensor]:
        check_input_keys(data=data, keys=[self._input])
        data = data.copy()
        add_item(
            data=data,
            key=self._output,
            value=self._transform(tensor=data[self._input], rng=rng),
            exist_ok=self._exist_ok,
        )
        return data

    @abstractmethod
    def _transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        r"""Transform a tensor.

        Args:
            tensor: The tensor to transform.
            rng: An optional random number transformer.

        Returns:
            The transformed tensor.
        """
