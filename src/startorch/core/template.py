r"""Contain the function that samples random configurations from a
template."""

from __future__ import annotations

__all__ = ["sample_recipe"]

import math
from typing import Any

import torch
from coola.validation import validate_finite, validate_int, validate_range

from startorch.core.stream import Stream

_SAMPLE_KEY = "_sample_"

# the keys of the arguments of each kind of value
_ARGUMENTS = {
    "ramp": frozenset({"low", "high"}),
    "choice": {"values"},
    "int": {"low", "high"},
    "log_uniform": {"low", "high"},
    "uniform": {"low", "high"},
}


def sample_recipe(
    template: Any,
    *,
    rng: torch.Generator | Stream | int | None = None,
    level: float | None = None,
) -> Any:
    r"""Sample a configuration from a template with random values.

    A dictionary with the key ``_sample_`` is replaced by a random
    value of one of these kinds:

    - ``{"_sample_": "int", "low": 5, "high": 100}``: an integer in
      ``[low, high]``, both included;
    - ``{"_sample_": "uniform", "low": 0.0, "high": 1.0}``: a float in
      ``[low, high)``;
    - ``{"_sample_": "log_uniform", "low": 0.01, "high": 1.0}``: a float
      whose logarithm is uniform, with ``0 < low``;
    - ``{"_sample_": "choice", "values": [...]}``: one of the values,
      which can be a configuration with random values of its own.

    A dictionary ``{"_sample_": "ramp", "low": 2, "high": 10}`` is not
    random: it goes from ``low`` to ``high`` as ``level`` goes from 0 to
    1, to make curricula whose difficulty is ``level``. Two integer
    bounds give an integer.

    The other values are kept. Each item of a dictionary, a list or a
    tuple is sampled from its own random stream (``Stream.child``), named
    by its key or its position, so adding, removing or reordering the
    keys of a dictionary does not change the other values. The values
    are drawn on the CPU, whatever the device of ``rng``.

    Args:
        template: The template: usually a configuration, which can
            contain dictionaries, lists and tuples.
        rng: The source of randomness, see ``Stream.from_rng``.
        level: The difficulty of the ``ramp`` values, in ``[0, 1]``.
            ``None`` means that the template has none.

    Returns:
        A new configuration. The template is not modified.

    Raises:
        TypeError: if a bound of an ``int`` value is not an integer, a
            bound of another value is not a number, or the values of a
            ``choice`` are not a list or a tuple.
        ValueError: if the kind of a random value is unknown, its
            arguments are not the expected ones or its range is empty
            or invalid, ``level`` is not in ``[0, 1]``, or the template
            has a ``ramp`` and ``level`` is ``None``.

    Example usage:

    ```pycon

    >>> from coola.random import make_torch_generator
    >>> from startorch.core import sample_recipe
    >>> template = {
    ...     "_target_": "startorch.datasets.tabular.friedman1_regression",
    ...     "feature_size": {"_sample_": "int", "low": 5, "high": 100},
    ...     "noise_std": {"_sample_": "log_uniform", "low": 0.01, "high": 1.0},
    ... }
    >>> sample_recipe(template, rng=make_torch_generator(1))
    {'_target_': 'startorch.datasets.tabular.friedman1_regression', 'feature_size': ..., 'noise_std': ...}

    ```
    """
    if level is not None:
        validate_finite(level, name="level")
        validate_range(level, 0.0, 1.0, name="level")
    stream = Stream.from_rng(rng)
    if isinstance(template, dict):
        if _SAMPLE_KEY in template:
            return _sample_value(template, stream=stream, level=level)
        return {
            key: sample_recipe(value, rng=stream.child(repr(key)), level=level)
            for key, value in template.items()
        }
    if isinstance(template, (list, tuple)):
        return type(template)(
            sample_recipe(item, rng=stream.child(str(i)), level=level)
            for i, item in enumerate(template)
        )
    return template


def _sample_value(spec: dict[str, Any], *, stream: Stream, level: float | None = None) -> Any:
    r"""Sample the value of a dictionary with the key ``_sample_``.

    Args:
        spec: The description of the random value.
        stream: The random stream of the value.
        level: The difficulty of a ``ramp``.

    Returns:
        The value.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if the kind or an argument is invalid, or a
            ``ramp`` has no ``level``.
    """
    kind = spec[_SAMPLE_KEY]
    if kind not in _ARGUMENTS:
        msg = f"Unknown kind of random value: {kind!r} (the kinds are {sorted(_ARGUMENTS)})"
        raise ValueError(msg)
    received = set(spec) - {_SAMPLE_KEY}
    if received != _ARGUMENTS[kind]:
        msg = (
            f"A {kind!r} value needs the keys {sorted(_ARGUMENTS[kind])} "
            f"(received {sorted(received, key=str)})"
        )
        raise ValueError(msg)
    if kind == "choice":
        return _sample_choice(spec["values"], stream=stream, level=level)
    low, high = spec["low"], spec["high"]
    validate = validate_int if kind == "int" else validate_finite
    validate(low, name="low")
    validate(high, name="high")
    if low > high:
        msg = f"`low` has to be lower or equal to `high` (received {low} and {high})"
        raise ValueError(msg)
    if kind == "ramp":
        return _ramp_value(low, high, level)
    rng = stream.torch("cpu")
    if kind == "int":
        return int(torch.randint(low, high + 1, (1,), generator=rng, device="cpu").item())
    uniform = torch.rand(1, generator=rng, device="cpu").item()
    if kind == "uniform":
        validate_finite(high - low, name="high - low")
        return low + uniform * (high - low)
    if low <= 0:
        msg = f"`low` has to be greater than 0 for a log-uniform value (received {low})"
        raise ValueError(msg)
    return math.exp(math.log(low) + uniform * (math.log(high) - math.log(low)))


def _sample_choice(values: Any, *, stream: Stream, level: float | None) -> Any:
    r"""Sample one of the values of a ``choice``.

    Args:
        values: The values.
        stream: The random stream of the value.
        level: The difficulty of the ``ramp`` values.

    Returns:
        The value, whose own random values are sampled.

    Raises:
        TypeError: if ``values`` is not a list or a tuple.
        ValueError: if ``values`` is empty.
    """
    if not isinstance(values, (list, tuple)):
        msg = f"`values` has to be a list or a tuple (received {type(values).__name__})"
        raise TypeError(msg)
    if not values:
        msg = "`values` cannot be empty"
        raise ValueError(msg)
    rng = stream.child("index").torch("cpu")
    index = torch.randint(len(values), (1,), generator=rng, device="cpu")
    return sample_recipe(values[int(index.item())], rng=stream.child("value"), level=level)


def _ramp_value(low: float, high: float, level: float | None) -> float:
    r"""Compute the value of a ``ramp``.

    Args:
        low: The value of the level 0.
        high: The value of the level 1.
        level: The difficulty, in ``[0, 1]``.

    Returns:
        The value, an integer if the bounds are integers.

    Raises:
        ValueError: if ``level`` is ``None``.
    """
    if level is None:
        msg = "`level` is required by a 'ramp' value"
        raise ValueError(msg)
    value = low + level * (high - low)
    return round(value) if isinstance(low, int) and isinstance(high, int) else value
