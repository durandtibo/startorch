r"""Contain the generator of Markov chains."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.validation import validate_ge, validate_int

__all__ = ["Markov"]

import math

import torch

from startorch.core.field import Field
from startorch.core.generator import Generator, generate_tensor
from startorch.tensor.base import resolve_data
from startorch.utils.device import get_device
from startorch.utils.mixture import rescale_weights, to_probabilities
from startorch.utils.validation import validate_ndim

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Markov(Generator):
    r"""Implement a sequence generator of Markov chains.

    The values are the states (integers in ``[0, num_states)``). Each
    feature of each sequence is an independent chain.

    Args:
        transition: The transition weights, of shape
            ``(num_states, num_states)``: a tensor (or nested lists), a
            tensor generator or its configuration. The generator is called with the size
            ``(num_states, num_states)``.
        init: The weights of the initial state, of shape
            ``(num_states,)``: a tensor, a tensor generator or its
            configuration. A generator is called with the size
            ``(num_states,)``. ``None`` means a uniform initial state.
        num_states: The number of states. It can be omitted if
            ``transition`` is data.

    Raises:
        TypeError: if ``transition`` or ``init`` is not data and does not
            give a tensor generator, or ``num_states`` is not an integer.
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
    >>> from startorch.compose import Transform
    >>> from startorch.tensor import Uniform
    >>> from startorch.op import Normalize
    >>> generator = Markov(transition=Transform(Uniform(), Normalize(p=1)), num_states=5)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    spec = Field("int", (), time=True)

    min_ndim = 2

    def __init__(
        self,
        transition: torch.Tensor | Sequence | Generator | dict,
        *,
        init: torch.Tensor | Sequence | Generator | dict | None = None,
        num_states: int | None = None,
    ) -> None:
        super().__init__()
        transition = resolve_data(transition)
        init = None if init is None else resolve_data(init)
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
            if init.shape != (num_states,):
                msg = (
                    f"init has to have shape ({num_states},) (received shape: {tuple(init.shape)})"
                )
                raise ValueError(msg)
            to_probabilities(init, name="init")
        self._num_states = num_states
        self._transition = transition
        self._init = init

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        n = self._num_states
        transition = self._transition
        if isinstance(transition, Generator):
            transition = generate_tensor(
                transition, (n, n), rng=stream.child("transition"), device=device
            )
            _validate_transition(transition, n)
        init = self._init
        if isinstance(init, Generator):
            init = generate_tensor(init, (n,), rng=stream.child("init"), device=device)
            to_probabilities(init, name="init")
        batch_size, seq_len, feature_size = size[0], size[1], size[2:]
        num_chains = math.prod(feature_size)
        chains = _make_markov_chain(
            batch_size=batch_size * num_chains,
            seq_len=seq_len,
            transition=transition,
            init=init,
            rng=stream.child("values").torch(device),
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
            ``(num_states,)``. ``None`` means a uniform initial state.
        rng: An optional random number generator.

    Returns:
        A long tensor of shape ``(batch_size, seq_len)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.sequence.markov import _make_markov_chain
    >>> _make_markov_chain(batch_size=2, seq_len=6, transition=torch.ones(3, 3))
    tensor([[...]])

    ```
    """
    device = get_device(rng)
    cdf = _make_cdf(transition.to(device=device))
    num_states = cdf.shape[0]
    init = torch.ones(num_states, device=device) if init is None else init.to(device=device)
    # one column per step: ``searchsorted`` needs contiguous values
    uniform = torch.rand(seq_len, batch_size, 1, generator=rng, device=device)
    out = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    rows = _make_cdf(init).expand(batch_size, num_states).contiguous()
    for i in range(seq_len):
        # the first state whose cumulative probability is greater than the uniform value
        state = torch.searchsorted(rows, uniform[i], right=True)
        out[:, i : i + 1] = state
        rows = cdf[state.squeeze(1)]
    return out


def _make_cdf(weights: torch.Tensor) -> torch.Tensor:
    r"""Make cumulative probabilities from weights.

    Args:
        weights: The weights, non-negative with a positive sum along the
            last dimension.

    Returns:
        The cumulative probabilities along the last dimension, whose
            last value is exactly 1.
    """
    cdf = rescale_weights(weights.to(torch.get_default_dtype())).cumsum(dim=-1)
    return cdf / cdf[..., -1:]
