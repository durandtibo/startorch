r"""Contain functions to draw the choices of a prior."""

from __future__ import annotations

__all__ = ["draw_int", "draw_uniform", "validate_bounds", "validate_int_bounds"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_int, validate_isinstance

from startorch.core.expr import Ref, shared
from startorch.laws import Normal
from startorch.ops import Tanh

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys


def validate_bounds(bounds: Sequence[float], *, low: float, name: str) -> tuple[float, float]:
    r"""Check the bounds of a choice of a prior.

    Args:
        bounds: The lower and upper bounds, both included.
        low: The smallest valid lower bound.
        name: The name of the argument, for the error messages.

    Returns:
        The bounds as a tuple.

    Raises:
        TypeError: if ``bounds`` is not a list or a tuple, or a bound is
            not a number.
        ValueError: if there are not two bounds, a bound is not finite or
            ``low <= bounds[0] <= bounds[1]`` does not hold.

    Example usage:

    ```pycon

    >>> from startorch.priors.utils import validate_bounds
    >>> validate_bounds([1, 5], low=1, name="num_features")
    (1, 5)

    ```
    """
    validate_isinstance(bounds, (list, tuple), name=name)
    if len(bounds) != 2:
        msg = f"`{name}` has to have two bounds (received {bounds})"
        raise ValueError(msg)
    first, second = bounds
    for value in (first, second):
        validate_finite(value, name=name)
    validate_ge(first, low, name=name)
    validate_ge(second, first, name=name)
    return first, second


def draw_int(low: int, high: int, keys: Keys) -> int:
    r"""Draw an integer.

    Args:
        low: The lower bound.
        high: The upper bound, included.
        keys: The noise of one example, see ``Stream.keys``.

    Returns:
        An integer in ``[low, high]``.

    Example usage:

    ```pycon

    >>> from startorch.core import Stream
    >>> from startorch.priors.utils import draw_int
    >>> draw_int(3, 3, Stream(1).keys())
    3

    ```
    """
    # the clamp guards against a value rounded up to 1
    return min(high, low + int(draw_uniform(0.0, 1.0, keys) * (high - low + 1)))


def draw_uniform(low: float, high: float, keys: Keys) -> float:
    r"""Draw a floating value.

    Args:
        low: The lower bound.
        high: The upper bound.
        keys: The noise of one example, see ``Stream.keys``.

    Returns:
        A value uniform between ``low`` and ``high``.

    Example usage:

    ```pycon

    >>> from startorch.core import Stream
    >>> from startorch.priors.utils import draw_uniform
    >>> draw_uniform(2.0, 2.0, Stream(1).keys())
    2.0

    ```
    """
    fraction = keys.uniform((1,), dtype=torch.float64).item()
    return low + (high - low) * fraction


def validate_int_bounds(bounds: Sequence[int], *, low: int, name: str) -> tuple[int, int]:
    r"""Check the bounds of an integer choice of a prior.

    Args:
        bounds: The lower and upper bounds, both included.
        low: The smallest valid lower bound.
        name: The name of the argument, for the error messages.

    Returns:
        The bounds as a tuple.

    Raises:
        TypeError: if ``bounds`` is not a list or a tuple, or a bound is
            not an integer.
        ValueError: if there are not two bounds or
            ``low <= bounds[0] <= bounds[1]`` does not hold.

    Example usage:

    ```pycon

    >>> from startorch.priors.utils import validate_int_bounds
    >>> validate_int_bounds([2, 5], low=1, name="num_features")
    (2, 5)

    ```
    """
    first, second = validate_bounds(bounds, low=low, name=name)
    for value in (first, second):
        validate_int(value, name=name)
    return int(first), int(second)


def make_network(
    name: str, inputs: Expr, *, in_size: int, hidden_size: int
) -> tuple[dict[str, Expr], Expr]:
    r"""Make a perceptron with one hidden layer whose weights are shared
    variables: ``tanh(inputs @ weights1 + bias1) @ weights2 + bias2``.

    The weights of a layer are Normal values of variance
    ``1 / num_inputs`` of the layer and the biases standard Normal
    values.

    Args:
        name: The prefix of the names of the weights.
        inputs: The expression of the inputs, of event shape
            ``(in_size,)``.
        in_size: The number of input features.
        hidden_size: The number of hidden features.

    Returns:
        The variables of the weights and the expression of the output,
            of event shape ``(1,)``.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.priors.utils import make_network
    >>> weights, output = make_network("f", Normal(shape=(3,)), in_size=3, hidden_size=4)
    >>> Model({**weights, "y": output}).sample(2, rng=1)["y"].shape
    torch.Size([2, 1])

    ```
    """
    sizes = {"hidden": (in_size, hidden_size), "out": (hidden_size, 1)}
    variables: dict[str, Expr] = {}
    for layer, (size, out) in sizes.items():
        variables[f"{name}_{layer}_weights"] = shared(Normal(std=size**-0.5, shape=(size, out)))
        variables[f"{name}_{layer}_bias"] = shared(Normal(shape=(out,)))
    hidden = Tanh()(inputs @ Ref(f"{name}_hidden_weights") + Ref(f"{name}_hidden_bias"))
    return variables, hidden @ Ref(f"{name}_out_weights") + Ref(f"{name}_out_bias")
