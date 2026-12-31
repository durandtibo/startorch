r"""Contain the mechanisms whose weights are drawn from a seed."""

from __future__ import annotations

__all__ = ["MLP", "Linear"]

import math

import torch
from coola.random import make_torch_generator
from coola.validation import validate_ge, validate_int, validate_isinstance

from startorch import constants as ct
from startorch.mechanism.base import Mechanism


def _validate_dimension(value: int, name: str) -> int:
    r"""Check the number of features of a mechanism.

    Args:
        value: The number of features.
        name: The variable name.

    Returns:
        The number of features.

    Raises:
        TypeError: if ``value`` is not an integer.
        ValueError: if ``value`` is lower than 1.
    """
    validate_int(value, name=name)
    validate_ge(value, 1, name=name)
    return int(value)


def _sample_weights(in_size: int, out_size: int, generator: torch.Generator) -> torch.Tensor:
    r"""Sample the weights of a linear layer on the CPU.

    Args:
        in_size: The number of input features.
        out_size: The number of output features.
        generator: The random number generator.

    Returns:
        A matrix of shape ``(in_size, out_size)`` with Normal values of
            variance ``1 / in_size``, so the outputs of standard Normal
            inputs have a variance close to 1.
    """
    weights = torch.randn(in_size, out_size, generator=generator, device="cpu")
    return weights / math.sqrt(in_size)


def _prepare_inputs(inputs: torch.Tensor, in_size: int) -> torch.Tensor:
    r"""Check the inputs of a layer and convert them to the default
    floating data type.

    Args:
        inputs: The inputs, of shape ``(*size, in_size)``.
        in_size: The expected number of features.

    Returns:
        The inputs with the default floating data type.

    Raises:
        ValueError: if the last dimension is not ``in_size``.
    """
    if inputs.shape[-1] != in_size:
        msg = (
            f"The last dimension of `inputs` has to be {in_size} "
            f"(received shape: {tuple(inputs.shape)})"
        )
        raise ValueError(msg)
    return inputs.to(torch.get_default_dtype())


class Linear(Mechanism):
    r"""Implement the mechanism ``inputs @ weights + bias``.

    The weights are Normal values of variance ``1 / in_size`` and the
    bias standard Normal values, drawn from ``seed`` at construction.
    The values have the default floating data type.

    Args:
        in_size: The number of input features, at least 1.
        out_size: The number of output features, at least 1.
        bias: If ``True``, a bias is added.
        seed: The seed of the weights.

    Raises:
        TypeError: if a size or ``seed`` is not an integer, or ``bias``
            is not a ``bool``.
        ValueError: if a size is lower than 1, or at application if the
            last dimension of the inputs is not ``in_size``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.mechanism import Linear
    >>> mechanism = Linear(in_size=3, out_size=1, seed=1)
    >>> mechanism.apply(torch.ones(4, 3)).shape
    torch.Size([4, 1])

    ```
    """

    def __init__(
        self, in_size: int, out_size: int, *, bias: bool = True, seed: int = ct.DEFAULT_SEED
    ) -> None:
        super().__init__()
        self._in_size = _validate_dimension(in_size, "in_size")
        self._out_size = _validate_dimension(out_size, "out_size")
        validate_isinstance(bias, bool, name="bias")
        self._bias = bias
        validate_int(seed, name="seed")
        self._seed = int(seed)
        generator = make_torch_generator(self._seed)
        self._weights = _sample_weights(self._in_size, self._out_size, generator)
        self._offset = (
            torch.randn(self._out_size, generator=generator, device="cpu") if bias else None
        )

    def _apply(self, inputs: torch.Tensor, *, rng: torch.Generator | None) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        inputs = _prepare_inputs(inputs, self._in_size)
        values = inputs @ self._weights.to(inputs)
        return values if self._offset is None else values + self._offset.to(inputs)


class MLP(Mechanism):
    r"""Implement the mechanism of a perceptron with one hidden layer:
    ``tanh(inputs @ weights1 + bias1) @ weights2 + bias2``.

    The weights of a layer are Normal values of variance
    ``1 / num_inputs`` of the layer and the biases standard Normal
    values, drawn from ``seed`` at construction. The values have the
    default floating data type.

    Args:
        in_size: The number of input features, at least 1.
        hidden_size: The number of hidden features, at least 1.
        out_size: The number of output features, at least 1.
        seed: The seed of the weights.

    Raises:
        TypeError: if a size or ``seed`` is not an integer.
        ValueError: if a size is lower than 1, or at application if the
            last dimension of the inputs is not ``in_size``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.mechanism import MLP
    >>> mechanism = MLP(in_size=3, hidden_size=16, out_size=1, seed=2)
    >>> mechanism.apply(torch.ones(4, 3)).shape
    torch.Size([4, 1])

    ```
    """

    def __init__(
        self, in_size: int, hidden_size: int, out_size: int, *, seed: int = ct.DEFAULT_SEED
    ) -> None:
        super().__init__()
        self._in_size = _validate_dimension(in_size, "in_size")
        self._hidden_size = _validate_dimension(hidden_size, "hidden_size")
        self._out_size = _validate_dimension(out_size, "out_size")
        validate_int(seed, name="seed")
        self._seed = int(seed)
        generator = make_torch_generator(self._seed)
        self._hidden_weights = _sample_weights(self._in_size, self._hidden_size, generator)
        self._hidden_offset = torch.randn(self._hidden_size, generator=generator, device="cpu")
        self._out_weights = _sample_weights(self._hidden_size, self._out_size, generator)
        self._out_offset = torch.randn(self._out_size, generator=generator, device="cpu")

    def _apply(self, inputs: torch.Tensor, *, rng: torch.Generator | None) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        inputs = _prepare_inputs(inputs, self._in_size)
        hidden = inputs @ self._hidden_weights.to(inputs) + self._hidden_offset.to(inputs)
        return hidden.tanh() @ self._out_weights.to(inputs) + self._out_offset.to(inputs)
