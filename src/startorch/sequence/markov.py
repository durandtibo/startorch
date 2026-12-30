r"""Contain the generator of Markov chains."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.utils.tensor import to_tensor
from coola.validation import validate_ge, validate_int

__all__ = ["Markov"]

import math

import numpy as np
import torch

from startorch.sequence.base import SequenceGenerator
from startorch.tensor.base import TensorGenerator
from startorch.utils.device import get_device
from startorch.utils.mixture import to_probabilities
from startorch.utils.validation import validate_ndim

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.utils.typing import Size


class Markov(SequenceGenerator):
    r"""Implement a sequence generator of Markov chains.

    The values are the states (integers in ``[0, num_states)``). Each
    feature of each sequence is an independent chain.

    Args:
        transition: The transition weights, of shape
            ``(num_states, num_states)``: a tensor (or nested lists), a
            tensor generator or its configuration. The generator is called with the size
            ``(num_states, num_states)``.
        init: The weights of the initial state, of shape
            ``(num_states,)`` or ``(batch_size, num_states)``: a tensor,
            a tensor generator or its configuration. A generator is
            called with the size ``(num_states,)``. ``None`` means a
            uniform initial state.
        num_states: The number of states. It can be omitted if
            ``transition`` is data.

    Raises:
        ValueError: if ``num_states`` is missing or lower than 1, or if
            it contradicts the shape of ``transition``, if the
            transition is not a square matrix, if the initial weights
            do not have ``num_states`` columns, or if some weights are
            not finite, non-negative and with a positive sum. The
            weights of a generator are checked at generation.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.sequence import Markov
    >>> from startorch.tensor import Transform, Uniform
    >>> from startorch.transformer import Normalize
    >>> generator = Markov(transition=Transform(Uniform(), Normalize(p=1)), num_states=5)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        transition: torch.Tensor | np.ndarray | Sequence | TensorGenerator | dict,
        init: torch.Tensor | np.ndarray | Sequence | TensorGenerator | dict | None = None,
        num_states: int | None = None,
    ) -> None:
        super().__init__()
        transition = _prepare_weights(transition)
        init = None if init is None else _prepare_weights(init)
        if isinstance(transition, torch.Tensor):
            validate_ndim(transition, 2, "transition")
            if num_states is None:
                num_states = transition.shape[0]
        elif num_states is None:
            msg = "num_states is required if transition is not a tensor"
            raise ValueError(msg)
        validate_int(num_states, name="num_states")
        validate_ge(num_states, 1, name="num_states")
        if isinstance(transition, torch.Tensor):
            _validate_transition(transition, num_states)
        if isinstance(init, torch.Tensor):
            if init.ndim not in (1, 2) or init.shape[-1] != num_states:
                msg = (
                    f"init has to have shape ({num_states},) or (batch_size, {num_states}) "
                    f"(received shape: {tuple(init.shape)})"
                )
                raise ValueError(msg)
            to_probabilities(init, name="init")
        self._num_states = num_states
        self._transition = transition
        self._init = init

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        n = self._num_states
        transition = self._transition
        if isinstance(transition, TensorGenerator):
            transition = transition.generate((n, n), rng=rng)
            _validate_transition(transition, n)
        init = self._init
        if isinstance(init, TensorGenerator):
            init = init.generate((n,), rng=rng)
            to_probabilities(init, name="init")
        batch_size, seq_len, feature_size = size[0], size[1], size[2:]
        num_chains = math.prod(feature_size)
        if init is not None and init.ndim == 2:
            init = init.repeat_interleave(num_chains, dim=0)
        chains = _make_markov_chain(
            batch_size=batch_size * num_chains,
            seq_len=seq_len,
            transition=transition,
            init=init,
            rng=rng,
        )
        return chains.view(batch_size, *feature_size, seq_len).movedim(-1, 1)


def _validate_transition(transition: torch.Tensor, num_states: int) -> None:
    r"""Check the transition weights of a Markov chain.

    Args:
        transition: The transition weights.
        num_states: The number of states.

    Raises:
        ValueError: if the shape is not ``(num_states, num_states)``, or
            if a row is not finite, non-negative and with a positive
            sum.
    """
    if transition.shape != (num_states, num_states):
        msg = (
            f"transition has to have shape ({num_states}, {num_states}) "
            f"(received shape: {tuple(transition.shape)})"
        )
        raise ValueError(msg)
    to_probabilities(transition, name="transition weights")


def _prepare_weights(
    value: torch.Tensor | np.ndarray | Sequence | TensorGenerator | dict,
) -> torch.Tensor | TensorGenerator:
    r"""Prepare the transition or initial weights of a Markov chain.

    Args:
        value: The weights, or a tensor generator or its
            configuration.

    Returns:
        A floating point copy of the weights if ``value`` is data,
            otherwise the tensor generator.
    """
    if isinstance(value, (torch.Tensor, np.ndarray, list, tuple)):
        weights = to_tensor(value)
        if not weights.is_floating_point():
            weights = weights.to(torch.get_default_dtype())
        return weights.clone()
    return TensorGenerator.resolve(value)


def _make_markov_chain(
    batch_size: int,
    seq_len: int,
    transition: torch.Tensor,
    init: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Generate a batch of Markov chains.

    Args:
        batch_size: The batch size.
        seq_len: The sequence length.
        transition: The transition weights, of shape
            ``(num_states, num_states)``.
        init: The weights of the initial state, of shape
            ``(num_states,)`` or ``(batch_size, num_states)``. ``None``
            means a uniform initial state.
        rng: An optional random number generator.

    Returns:
        A long tensor of shape ``(batch_size, seq_len)``.

    Raises:
        ValueError: if the shapes are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.sequence.markov import _make_markov_chain
    >>> _make_markov_chain(batch_size=2, seq_len=6, transition=torch.ones(3, 3))
    tensor([[...]])

    ```
    """
    if transition.ndim != 2 or transition.shape[0] != transition.shape[1]:
        msg = f"transition has to be a square matrix (received shape: {tuple(transition.shape)})"
        raise ValueError(msg)
    num_states = transition.shape[0]
    device = get_device(rng)
    transition = transition.to(device=device)
    init = None if init is None else init.to(device=device)
    out = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    if init is None:
        init = torch.ones(batch_size, num_states, device=device)
    elif init.ndim == 1 and init.shape[0] == num_states:
        init = init.unsqueeze(0).expand(batch_size, -1)
    elif tuple(init.shape) != (batch_size, num_states):
        msg = (
            f"init has to have shape ({num_states},) or ({batch_size}, {num_states}) "
            f"(received shape: {tuple(init.shape)})"
        )
        raise ValueError(msg)
    if batch_size == 0:
        return out
    for i in range(seq_len):
        weights = init if i == 0 else transition[out[:, i - 1]]
        out[:, i] = torch.multinomial(
            weights, num_samples=1, replacement=True, generator=rng
        ).flatten()
    return out
